"""Grava snapshots anotados em logs/stuck/ quando a Micro-FSM trava, para diagnóstico posterior."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import logging
import math
from pathlib import Path
import cv2
import numpy as np

from src.fsm.states import MicroState
from src.vision import overlay
from src.vision.detector import Detection
from src.vision.hud import HudState
from src.vision.navigator import NavGrid, NavPath, RayResult
from src.vision.odometry import ExplorationMemory

logger = logging.getLogger(__name__)

STUCK_DIR = Path(__file__).resolve().parents[2] / "logs" / "stuck"

# Estados em que o personagem deveria estar mudando de posição no mapa
WALKING_STATES = frozenset(
    {MicroState.CHASE, MicroState.EXPLORE, MicroState.STEP_ON_SWITCH, MicroState.UNSTUCK, MicroState.GO_TO_EXIT}
)
# Estados que não consultam o A*: a ausência de caminho neles não é uma falha
PATHLESS_STATES = frozenset({MicroState.COMBAT, MicroState.RETREAT_AND_HEAL, MicroState.UNSTUCK})
# Pausa entre frames (jogo sem foco, tela de carregamento) que não conta como tempo parado
MAX_FRAME_GAP_SECONDS = 1.0


@dataclass(frozen=True)
class StuckSnapshot:
    """O que a Micro-FSM viu e decidiu em um frame."""

    frame: np.ndarray
    state: MicroState
    hud: HudState
    detections: list[Detection]
    rays: list[RayResult]
    grid: NavGrid
    path: NavPath | None
    memory: ExplorationMemory
    direction: tuple[float, float]  # movimento comandado, (0, 0) se parado


class StuckRecorder:
    """Decide quando houve travamento e salva o snapshot, com intervalo mínimo e limite de arquivos."""

    def __init__(
        self,
        enabled: bool = True,
        no_progress_seconds: float = 4.0,
        min_progress: float = 80.0,
        no_discovery_seconds: float = 20.0,
        unstuck_repeat_count: int = 2,
        unstuck_window_seconds: float = 8.0,
        min_interval_seconds: float = 10.0,
        max_files: int = 50,
        directory: Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.no_progress_seconds = no_progress_seconds
        self.min_progress = min_progress
        self.no_discovery_seconds = no_discovery_seconds
        self.unstuck_window_seconds = unstuck_window_seconds
        self.min_interval_seconds = min_interval_seconds
        self.max_files = max(1, max_files)
        self.directory = directory or STUCK_DIR
        self._unstuck_times: deque[float] = deque(maxlen=max(1, unstuck_repeat_count))
        # Fora do reset: o intervalo mínimo protege o disco também entre uma fase e outra
        self._saved_at = -math.inf
        self.reset()

    def reset(self) -> None:
        """Descarta o histórico da fase atual."""
        self._anchor: tuple[float, float] | None = None
        self._anchor_at = 0.0
        self._observed_at = 0.0
        self._discovered = -1
        self._aimless_seconds = 0.0
        self._unstuck_times.clear()
        self._unstuck_pending = False

    def note_unstuck(self, now: float) -> None:
        """Registra uma manobra de destravamento. O snapshot sai no observe do mesmo frame."""
        self._unstuck_times.append(now)
        self._unstuck_pending = True

    def observe(self, snapshot: StuckSnapshot, now: float) -> Path | None:
        """Chamado uma vez por frame. Devolve o arquivo salvo, se este frame gerou um."""
        if not self.enabled:
            return None
        aimless_seconds = self._count_aimless(snapshot, now)  # antes de _still_seconds atualizar o relógio
        still_seconds = self._still_seconds(snapshot, now)
        repeated_unstuck = self._consume_repeated_unstuck()
        if repeated_unstuck:
            reason = f"UNSTUCK {len(self._unstuck_times)}x em {self._unstuck_times[-1] - self._unstuck_times[0]:.1f}s"
        elif still_seconds > self.no_progress_seconds:
            reason = f"sem progresso ha {still_seconds:.1f}s"
        elif aimless_seconds > self.no_discovery_seconds:
            reason = f"sem area nova ha {aimless_seconds:.0f}s"
        else:
            return None
        if now - self._saved_at < self.min_interval_seconds:
            return None
        self._saved_at = now  # vale também para falha de gravação, que não deve se repetir a cada frame
        return self._save(snapshot, reason)

    def _count_aimless(self, snapshot: StuckSnapshot, now: float) -> float:
        """Tempo explorando sem descobrir nenhum bloco do mapa. Pega quem anda em círculos largos."""
        if snapshot.memory.discovered != self._discovered:
            self._discovered = snapshot.memory.discovered
            self._aimless_seconds = 0.0
        elif snapshot.state == MicroState.EXPLORE:
            self._aimless_seconds += min(now - self._observed_at, MAX_FRAME_GAP_SECONDS)
        return self._aimless_seconds

    def _still_seconds(self, snapshot: StuckSnapshot, now: float) -> float:
        """Tempo andando sem se afastar min_progress do ponto de referência. Pega também voltas curtas."""
        paused = now - self._observed_at > MAX_FRAME_GAP_SECONDS
        self._observed_at = now
        if snapshot.state not in WALKING_STATES:
            self._anchor = None
            return 0.0
        position = (snapshot.memory.world_x, snapshot.memory.world_y)
        if self._anchor is None or paused or math.dist(self._anchor, position) >= self.min_progress:
            self._anchor = position
            self._anchor_at = now
        return now - self._anchor_at

    def _consume_repeated_unstuck(self) -> bool:
        pending, self._unstuck_pending = self._unstuck_pending, False
        times = self._unstuck_times
        return pending and len(times) == times.maxlen and times[-1] - times[0] <= self.unstuck_window_seconds

    def _save(self, snapshot: StuckSnapshot, reason: str) -> Path | None:
        # Diagnóstico nunca pode derrubar o bot no meio de uma fase
        try:
            # imencode + write_bytes: o imwrite falha no Windows em caminhos com acento
            ok, data = cv2.imencode(".jpg", render_snapshot(snapshot, reason), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise OSError("falha ao codificar o JPEG")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = self.directory / f"stuck_{timestamp}_{snapshot.state.name}.jpg"
            self.directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.tobytes())
            self._prune()
        except (OSError, cv2.error) as error:
            logger.warning("Não foi possível gravar o snapshot de travamento: %s", error)
            return None
        logger.info("Travamento (%s) registrado em %s", reason, path)
        return path

    def _prune(self) -> None:
        """Mantém só os max_files mais recentes. O timestamp no nome já ordena por data."""
        for old in sorted(self.directory.glob("stuck_*.jpg"))[: -self.max_files]:
            old.unlink(missing_ok=True)


def render_snapshot(snapshot: StuckSnapshot, reason: str) -> np.ndarray:
    canvas = snapshot.frame.copy()
    overlay.draw_grid(canvas, snapshot.grid, snapshot.memory)
    overlay.draw_rays(canvas, snapshot.rays)
    if snapshot.path is not None:
        overlay.draw_path(canvas, snapshot.grid, snapshot.path)
    overlay.draw_detections(canvas, snapshot.detections)
    dx, dy = snapshot.direction
    if dx or dy:
        overlay.draw_direction(canvas, snapshot.direction)

    if snapshot.path is not None:
        path_line = f"A*: {len(snapshot.path.cells) - 1} celulas"
    elif snapshot.state in PATHLESS_STATES:
        path_line = "A*: nao usado neste estado"
    else:
        path_line = "A*: SEM CAMINHO (raios)"
    hud, memory = snapshot.hud, snapshot.memory
    labels = [d.label for d in snapshot.detections]
    overlay.draw_status(
        canvas,
        [
            f"ESTADO: {snapshot.state.name}",
            f"MOTIVO: {reason}",
            f"MUNDO: ({memory.world_x:+.0f}, {memory.world_y:+.0f})",
            f"DIRECAO: ({dx:+.2f}, {dy:+.2f})",
            f"HP: {hud.hp_ratio:.0%} | MANA: {hud.mana_ratio:.0%} | RAMPAGE: {hud.rampage_ratio:.0%}",
            f"YOLO: {labels.count('enemy')} enemy | {labels.count('loot')} loot",
            path_line,
        ],
    )
    return canvas
