"""Grava cada partida em logs/runs/, para saber depois onde a vida foi perdida e por que o bot parou.

Cada partida vira uma pasta com run.log (o que saiu no console), frames.jsonl (a decisão de cada frame), images/
(a tela limpa, cerca de uma por segundo), run.json (fase, resultado e duração) e o resumo feito pelo run_report.

O loop do bot só monta os dados e os põe em uma fila. Codificar e gravar fica com uma thread à parte, e nenhuma
falha aqui chega ao bot.
"""

from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime
import functools
import json
import logging
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, TextIO

import cv2
import numpy as np

from src.tools import run_report
from src.tools.stuck_recorder import StuckSnapshot
from src.vision.detector import Detection
from src.vision.navigator import VisualNavigator
from src.vision.odometry import VIEW_H, VIEW_W
from src.vision.screens import GameScreen
from src.vision.spikes import SpikeTracker, SpikeTrap

logger = logging.getLogger(__name__)

RUNS_DIR = Path(__file__).resolve().parents[2] / "logs" / "runs"

RESULTS = {GameScreen.VICTORY: run_report.VICTORY, GameScreen.KNOCKED_OUT: run_report.DEFEAT}
OUTSIDE = (GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM)
# Depois do resultado, o HUD da fase ainda pode aparecer antes do resumo. Sem passar pelos menus, só conta como
# partida nova depois deste tempo.
SAME_RUN_SECONDS = 60.0
# Placas de espinhos mais longe que isto do personagem entram só na contagem
TRAP_RADIUS = 300
MAX_PENDING_RECORDS = 2000
MAX_PENDING_IMAGES = 4  # cada uma ocupa 2,7 MB de memória até ser gravada
MAX_FAILURES = 5
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def _never_raises(method: Callable[..., None]) -> Callable[..., None]:
    """Uma falha na gravação desliga o gravador em vez de derrubar o bot no meio de uma fase."""

    @functools.wraps(method)
    def guarded(self: "RunRecorder", *args: Any, **kwargs: Any) -> None:
        if not self.enabled:
            return
        try:
            method(self, *args, **kwargs)
        except Exception as error:
            self.enabled = False
            logger.warning("Gravação das partidas desligada por uma falha: %r", error)

    return guarded


class _RunLogHandler(logging.Handler):
    def __init__(self, emit_line: Callable[[str], None]) -> None:
        super().__init__(logging.INFO)
        self.setFormatter(logging.Formatter(LOG_FORMAT))
        self._emit_line = emit_line

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._emit_line(self.format(record))
        except Exception:
            self.handleError(record)


class RunRecorder:
    """Lado do bot: decide quando a partida começa e termina e manda os dados para a thread de gravação."""

    def __init__(
        self,
        enabled: bool = True,
        image_interval_seconds: float = 0.75,
        jpeg_quality: int = 80,
        max_images_mb: float = 3000.0,
        mode: str = "completo",
        directory: Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.image_interval_seconds = image_interval_seconds
        self.mode = mode
        self.active = False
        self._armed = True  # False entre o resultado e a saída da tela dele
        self._ended_at = -math.inf
        self._recent_log: deque[str] = deque(maxlen=40)  # o que veio antes da partida: menus e cliques
        if not enabled:
            return
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._image_slots = threading.Semaphore(MAX_PENDING_IMAGES)
        self._writer = _Writer(
            self._queue, self._image_slots, directory or RUNS_DIR, jpeg_quality, max_images_mb * 1e6
        )
        self._writer.start()
        self._log_handler = _RunLogHandler(self._log)
        logging.getLogger().addHandler(self._log_handler)

    @_never_raises
    def before_step(self, screen: GameScreen, dungeon: str) -> None:
        """Chamado com a tela de cada frame, antes de o bot agir. Começa a partida ao entrar na fase."""
        if screen in OUTSIDE:
            self._armed = True
        elif screen in RESULTS and self.active:
            self._armed = False  # aqui, e não no after_step: o bot pode dispensar a tela neste mesmo frame
        if screen != GameScreen.IN_DUNGEON or self.active:
            return
        now = time.monotonic()
        if not self._armed and now - self._ended_at < SAME_RUN_SECONDS:
            return
        self.active, self._armed = True, True
        self._started_at = now
        self._image_at = -math.inf
        self._records = self._dropped = 0
        self._cost_total = self._cost_max = 0.0
        info = {
            "dungeon": dungeon,
            "mode": self.mode,
            "started": datetime.now().isoformat(timespec="seconds"),
        }
        self._queue.put(("start", (info, list(self._recent_log))))
        self._recent_log.clear()

    @_never_raises
    def after_step(self, screen: GameScreen) -> None:
        """Chamado depois de o bot agir, para o log do resultado entrar na partida certa."""
        if not self.active:
            return
        if screen in RESULTS:
            self._finish(RESULTS[screen], "")
        elif screen in OUTSIDE:
            self._finish(run_report.INTERRUPTED, f"saiu da fase para {screen.name}")

    def expect_run(self) -> None:
        """A tela de resultado foi dispensada: a próxima fase pode começar sem passar pelos menus."""
        self._armed = True

    @_never_raises
    def observe(
        self,
        snapshot: StuckSnapshot,
        now: float,
        enemies: Sequence[Detection] = (),
        traps: Sequence[SpikeTrap] = (),
        fire_lanes: Sequence[tuple[int, int, int, int]] = (),
        floor_model: bool = False,
        barriers: tuple[int, int] = (0, 0),
        step_ms: float = 0.0,
    ) -> None:
        """Chamado uma vez por frame. enemies são os que o bot considerou, entre os detectados.

        barriers conta, desde o começo da fase, as barreiras quebráveis abertas e as abandonadas.
        """
        if not self.active:
            return
        began = time.perf_counter()
        elapsed = now - self._started_at
        if self._queue.qsize() < MAX_PENDING_RECORDS:
            record = describe(snapshot, now, enemies, traps, fire_lanes, floor_model)
            record["t"] = round(elapsed, 3)
            record["barriers"] = list(barriers)
            record["ms"] = round(step_ms, 1)
            self._queue.put(("record", record))
            self._records += 1
        else:
            self._dropped += 1
        if now - self._image_at >= self.image_interval_seconds and self._image_slots.acquire(blocking=False):
            self._image_at = now
            # Cópia: a captura pode reaproveitar a memória do frame antes de a thread codificá-lo
            self._queue.put(("image", (elapsed, snapshot.frame.copy())))
        cost = (time.perf_counter() - began) * 1000
        self._cost_total += cost
        self._cost_max = max(self._cost_max, cost)

    def close(self) -> None:
        """Encerra a partida em curso e espera a gravação terminar."""
        handler = getattr(self, "_log_handler", None)
        if handler is None:
            return
        if self.active:
            try:
                self._finish(run_report.INTERRUPTED, "bot encerrado")
            except Exception as error:
                logger.warning("Não foi possível encerrar a gravação da partida: %r", error)
        logging.getLogger().removeHandler(handler)
        self.enabled = False
        self._queue.put(("stop", None))
        self._writer.join(timeout=10.0)

    def _finish(self, result: str, reason: str) -> None:
        self.active = False
        self._ended_at = time.monotonic()
        self._queue.put(("finish", {
            "result": result,
            "reason": reason,
            "duration": round(self._ended_at - self._started_at, 1),
            "records": self._records,
            "dropped": self._dropped,
            "recorder_ms": {
                "mean": round(self._cost_total / max(1, self._records + self._dropped), 3),
                "max": round(self._cost_max, 3),
            },
        }))

    def _log(self, line: str) -> None:
        if self.active:
            self._queue.put(("log", line))
        else:
            self._recent_log.append(line)


def describe(
    snapshot: StuckSnapshot,
    now: float,
    enemies: Sequence[Detection],
    traps: Sequence[SpikeTrap],
    fire_lanes: Sequence[tuple[int, int, int, int]],
    floor_model: bool,
) -> dict[str, Any]:
    """A decisão do frame. Distâncias em pixels de uma tela 1280x720, relativas ao personagem.

    Só "pos" e "target" são posições no mapa da fase.
    """
    memory, hud, grid = snapshot.memory, snapshot.hud, snapshot.grid
    height, width = snapshot.frame.shape[:2]
    scale_x, scale_y = VIEW_W / width, VIEW_H / height
    considered = {id(enemy) for enemy in enemies}
    seen = [
        [
            round(d.center[0] * scale_x - VIEW_W / 2),
            round(d.center[1] * scale_y - VIEW_H / 2),
            round(float(d.confidence), 2),
            int(id(d) in considered),
        ]
        for d in snapshot.detections
        if d.label == "enemy"
    ]

    target = None
    if snapshot.path is not None:
        target = VisualNavigator.cell_offset(grid, *snapshot.path.goal)
    elif any(enemy[3] for enemy in seen):
        target = min((enemy[:2] for enemy in seen if enemy[3]), key=lambda offset: math.hypot(*offset))

    near_traps = []
    for trap in traps:
        dx, dy = trap.x - memory.world_x, trap.y - memory.world_y
        if math.hypot(dx, dy) <= TRAP_RADIUS:
            near_traps.append([round(dx), round(dy), _trap_state(trap, now)])
    return {
        "state": snapshot.state.name,
        "pos": [round(memory.world_x), round(memory.world_y)],
        "dir": [round(float(v), 2) for v in snapshot.direction],
        "hp": round(float(hud.hp_ratio), 3),
        "mana": round(float(hud.mana_ratio), 2),
        "rampage": round(float(hud.rampage_ratio), 2),
        "enemies": seen,
        "target": None if target is None else [
            round(float(target[0]) + memory.world_x), round(float(target[1]) + memory.world_y)
        ],
        "path": None if snapshot.path is None else len(snapshot.path.cells) - 1,
        "spikes": near_traps,
        "spikes_known": len(traps),
        "fire": [
            [x1 - VIEW_W // 2, y1 - VIEW_H // 2, x2 - VIEW_W // 2, y2 - VIEW_H // 2] for x1, y1, x2, y2 in fire_lanes
        ],
        "grid": "modelo" if floor_model else "contornos",
        "discovered": memory.discovered,
    }


def _trap_state(trap: SpikeTrap, now: float) -> str:
    if now - trap.up_at <= SpikeTracker.DOWN_VALID_SECONDS:
        return "up"
    return "down" if now - trap.down_at <= SpikeTracker.DOWN_VALID_SECONDS else "?"


class _Writer(threading.Thread):
    """Lado do disco: recebe os dados em ordem e cuida dos arquivos de uma partida por vez."""

    def __init__(
        self,
        items: "queue.Queue[tuple[str, Any]]",
        image_slots: threading.Semaphore,
        directory: Path,
        jpeg_quality: int,
        max_image_bytes: float,
    ) -> None:
        super().__init__(name="run-recorder", daemon=True)
        self._items = items
        self._image_slots = image_slots
        self._directory = directory
        self._jpeg_quality = jpeg_quality
        self._max_image_bytes = max_image_bytes
        self._image_bytes: dict[Path, int] | None = None  # por pasta de partida; medido na primeira
        self._run: Path | None = None  # None também depois de falhas seguidas, até a próxima partida
        self._files: dict[str, TextIO] = {}
        self._info: dict[str, Any] = {}
        self._images = 0
        self._images_full = False
        self._failures = 0
        self._flushed_at = 0.0

    def run(self) -> None:
        while True:
            kind, data = self._items.get()
            try:
                if kind == "stop":
                    self._close_files()
                    return
                if kind == "start" or self._run is not None:
                    getattr(self, f"_on_{kind}")(data)
                if kind in ("record", "image"):
                    self._failures = 0
            except Exception as error:
                self._note_failure(kind, error)
            finally:
                if kind == "image":
                    self._image_slots.release()

    def _note_failure(self, kind: str, error: Exception) -> None:
        self._failures += 1
        if self._failures == 1:
            logger.warning("Falha ao gravar a partida (%s): %r", kind, error)
        if kind in ("start", "finish") or self._failures >= MAX_FAILURES:
            self._run = None
            try:
                self._close_files()
            except OSError:
                pass  # o disco já falhou, e o aviso já saiu

    def _on_start(self, data: tuple[dict[str, Any], list[str]]) -> None:
        self._info, recent_log = data
        self._run = None
        self._close_files()
        self._images, self._images_full, self._failures = 0, False, 0
        base = f"run_{datetime.now():%Y%m%d_%H%M%S}"
        run = self._directory / base
        suffix = 2
        while run.exists():
            run = self._directory / f"{base}_{suffix}"
            suffix += 1
        (run / "images").mkdir(parents=True)
        self._files = {
            "log": (run / "run.log").open("w", encoding="utf-8"),
            "records": (run / "frames.jsonl").open("w", encoding="utf-8"),
        }
        self._files["log"].writelines(f"{line}\n" for line in recent_log)
        self._run = run
        self._save_info()

    def _on_log(self, line: str) -> None:
        self._files["log"].write(f"{line}\n")

    def _on_record(self, record: dict[str, Any]) -> None:
        self._files["records"].write(json.dumps(record, separators=(",", ":")) + "\n")
        now = time.monotonic()
        if now - self._flushed_at >= 1.0:  # se o computador travar, perde-se no máximo 1 s
            self._flushed_at = now
            for file in self._files.values():
                file.flush()

    def _on_image(self, data: tuple[float, np.ndarray]) -> None:
        elapsed, frame = data
        assert self._run is not None
        if self._images_full:
            return
        # imencode + write_bytes: o imwrite falha no Windows em caminhos com acento
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        if not ok:
            raise OSError("falha ao codificar o JPEG")
        if not self._make_room(encoded.size):
            self._images_full = True
            logger.warning("Limite de disco das imagens atingido. Esta partida segue só com os dados.")
            return
        (self._run / "images" / f"{elapsed:07.2f}.jpg").write_bytes(encoded.tobytes())
        assert self._image_bytes is not None
        self._image_bytes[self._run] = self._image_bytes.get(self._run, 0) + encoded.size
        self._images += 1

    def _make_room(self, size: int) -> bool:
        """Apaga as imagens das partidas mais antigas até caber. Os dados e o log delas ficam."""
        if self._image_bytes is None:
            self._image_bytes = {
                run: sum(image.stat().st_size for image in run.glob("images/*.jpg"))
                for run in self._directory.glob("run_*")
            }
        while sum(self._image_bytes.values()) + size > self._max_image_bytes:
            others = sorted(run for run, used in self._image_bytes.items() if used and run != self._run)
            if not others:
                return False
            for image in others[0].glob("images/*.jpg"):
                image.unlink(missing_ok=True)
            self._image_bytes[others[0]] = 0
        return True

    def _on_finish(self, outcome: dict[str, Any]) -> None:
        run = self._run
        assert run is not None
        self._close_files()
        self._info |= outcome | {"images": self._images}
        self._save_info()
        self._run = None
        summary = run_report.write_summary(run)
        logger.info("Partida gravada em %s: %s", run, run_report.headline(summary))

    def _save_info(self) -> None:
        assert self._run is not None
        (self._run / run_report.INFO_FILE).write_text(
            json.dumps(self._info, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _close_files(self) -> None:
        files, self._files = self._files, {}
        for file in files.values():
            file.close()
