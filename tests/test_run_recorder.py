"""Gravação das partidas em segundo plano, acionada pela Macro-FSM e pela Micro-FSM."""

from collections.abc import Iterator
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.capture.windows import WindowRegion
from src.config import load_config
from src.fsm.macro import MacroFSM
from src.input.controller import InputController
from src.tools import run_recorder
from src.tools.run_recorder import RunRecorder
from src.tools.run_report import DEFEAT, INTERRUPTED, VICTORY
from src.vision.detector import Detection
from src.vision.hud import HudState
from src.vision.screens import GameScreen
from src.vision.spikes import SpikeTrap
from tests.scenes import make_frame

REGION = WindowRegion(0, 0, 1280, 720)
ENEMY = Detection("enemy", 0.9, 620, 110, 660, 150)
ONLY_IN_MENUS = (GameScreen.TOWN, GameScreen.WORLD_MAP)


class Game:
    """Bot completo com o relógio e a tela controlados pelo teste."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, directory: Path, **options: Any) -> None:
        self.now = 100.0
        self.screen = GameScreen.TOWN
        self.detections: list[Detection] = []
        self.frame = make_frame([(400, 80, 440, 640), (840, 80, 880, 640)])
        for module in ("src.fsm.micro", "src.fsm.macro"):
            monkeypatch.setattr(f"{module}.time.monotonic", lambda: self.now)
        config = load_config()
        self.recorder = RunRecorder(directory=directory, **options)
        controller = InputController(config["controls"], dry_run=True)
        self.macro = MacroFSM(
            config, self, self, self, controller, recorder=self.recorder  # type: ignore[arg-type]
        )

    def detect_screen(self, _frame: np.ndarray) -> GameScreen:
        return self.screen

    def read(self, _frame: np.ndarray) -> HudState:
        return HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)

    def detect(self, _frame: np.ndarray) -> list[Detection]:
        return self.detections

    def find_template(self, _frame: np.ndarray, name: str, *_args: object, **_kw: object) -> tuple[int, int, float] | None:
        return (640, 600, 1.0) if name == "victory_continue_btn" else None

    def find_all(self, *_args: object) -> list[tuple[float, float, float]]:
        return []

    def score_near(self, *_args: object, **_kw: object) -> float:
        return -1.0

    def play(self, screen: GameScreen, seconds: float = 0.05) -> None:
        self.screen = screen
        for _ in range(max(1, round(seconds / 0.05))):
            self.now += 0.05
            self.macro.step(self.frame, REGION)


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture(autouse=True)
def clean_log_handlers() -> Iterator[None]:
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    root.setLevel(logging.INFO)
    yield
    root.setLevel(level)
    for handler in set(root.handlers) - set(before):
        root.removeHandler(handler)


def infos(directory: Path) -> list[dict[str, Any]]:
    return [json.loads((run / "run.json").read_text(encoding="utf-8")) for run in sorted(directory.glob("run_*"))]


def records(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines()]


def test_partida_completa_vira_uma_pasta(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    game = Game(monkeypatch, runs)
    game.detections = [ENEMY]
    game.play(GameScreen.TOWN)
    logging.getLogger("menu").info("antes da fase")
    game.play(GameScreen.IN_DUNGEON, 3.0)
    game.play(GameScreen.KNOCKED_OUT)
    game.recorder.close()

    (run,) = runs.iterdir()
    (info,) = infos(runs)
    assert info["result"] == DEFEAT and info["dungeon"] == "Knight Fortress 1-2"
    assert info["duration"] == pytest.approx(3.0, abs=0.1) and info["dropped"] == 0
    rows = records(run)
    assert len(rows) == info["records"] == 60
    assert rows[0]["t"] == 0 and rows[-1]["t"] == pytest.approx(2.95)
    assert rows[5]["state"] == "CHASE" and rows[5]["enemies"] == [[0, -230, 0.9, 1]]
    assert rows[5]["grid"] == "contornos" and rows[5]["target"][1] < -150
    images = sorted((run / "images").iterdir())
    times = [float(image.stem) for image in images]
    assert len(times) == 4 and all(0.74 <= b - a <= 0.81 for a, b in zip(times, times[1:]))
    image = cv2.imdecode(np.frombuffer(images[0].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert np.abs(image.astype(int) - game.frame).mean() < 3  # limpa, sem nada desenhado
    log = (run / "run.log").read_text(encoding="utf-8")
    assert "antes da fase" in log and "derrota registrada" in log
    assert "Resultado: derrota" in (run / "resumo.txt").read_text(encoding="utf-8")
    assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["result"] == DEFEAT


def test_hud_entre_a_faixa_de_vitoria_e_o_resumo_nao_cria_outra_partida(
    monkeypatch: pytest.MonkeyPatch, runs: Path
) -> None:
    game = Game(monkeypatch, runs)
    monkeypatch.setattr(game, "find_template", lambda *_a, **_k: None)  # o botão NEXT ainda não apareceu
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.play(GameScreen.VICTORY)
    game.play(GameScreen.IN_DUNGEON, 2.0)
    game.play(GameScreen.VICTORY)
    monkeypatch.undo()
    game.recorder.close()
    assert [info["result"] for info in infos(runs)] == [VICTORY]


def test_next_leva_direto_a_partida_seguinte(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    game = Game(monkeypatch, runs)
    game.macro.metrics.dungeon_index = 0
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.play(GameScreen.VICTORY)
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.recorder.close()
    first, second = infos(runs)
    assert (first["result"], first["dungeon"]) == (VICTORY, "Knight Fortress 1-1")
    assert (second["result"], second["dungeon"]) == (INTERRUPTED, "Knight Fortress 1-2")
    assert second["reason"] == "bot encerrado"


@pytest.mark.parametrize("screen", ONLY_IN_MENUS)
def test_sair_da_fase_sem_resultado_interrompe(monkeypatch: pytest.MonkeyPatch, runs: Path, screen: GameScreen) -> None:
    game = Game(monkeypatch, runs)
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.play(GameScreen.UNKNOWN)  # carregamento ou efeito na tela não encerra
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.play(screen)
    game.recorder.close()
    (info,) = infos(runs)
    assert info["result"] == INTERRUPTED and screen.name in info["reason"]


def test_disco_sem_permissao_nao_para_o_bot(
    monkeypatch: pytest.MonkeyPatch, runs: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runs.write_text("um arquivo onde deveria estar a pasta")
    game = Game(monkeypatch, runs)
    game.play(GameScreen.IN_DUNGEON, 2.0)
    game.play(GameScreen.VICTORY)
    game.recorder.close()
    assert len([r for r in caplog.records if "Falha ao gravar" in r.message]) == 1


def test_erro_ao_montar_os_dados_desliga_sem_derrubar(
    monkeypatch: pytest.MonkeyPatch, runs: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*_args: object) -> dict[str, Any]:
        raise ValueError("dado inesperado")

    monkeypatch.setattr(run_recorder, "describe", broken)
    game = Game(monkeypatch, runs)
    game.play(GameScreen.IN_DUNGEON, 1.0)
    game.recorder.close()
    assert len([r for r in caplog.records if "desligada por uma falha" in r.message]) == 1
    assert infos(runs)[0]["result"] == INTERRUPTED


def test_falha_nas_imagens_para_de_insistir(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    calls: list[int] = []

    def broken(*_args: object) -> None:
        calls.append(1)
        raise cv2.error("sem memória")

    monkeypatch.setattr(run_recorder.cv2, "imencode", broken)
    game = Game(monkeypatch, runs, image_interval_seconds=0.0)
    game.play(GameScreen.IN_DUNGEON, 1.0)
    game.recorder.close()
    assert calls
    assert len(records(next(runs.iterdir()))) > 0


def test_limite_de_disco_apaga_so_as_imagens_mais_antigas(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    for name in ("run_20200101_000000", "run_20200102_000000"):
        (runs / name / "images").mkdir(parents=True)
        (runs / name / "images" / "0000.00.jpg").write_bytes(b"x" * 400_000)
        (runs / name / "run.log").write_text("log")
    size = cv2.imencode(".jpg", make_frame([(400, 80, 440, 640), (840, 80, 880, 640)]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].size
    game = Game(monkeypatch, runs, max_images_mb=(800_000 + size // 2) / 1e6)
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.recorder.close()
    oldest, newer, current = sorted(runs.iterdir())
    assert not list(oldest.glob("images/*")) and (oldest / "run.log").exists()
    assert list(newer.glob("images/*")) and list(current.glob("images/*"))


def test_imagem_maior_que_o_limite_mantem_os_dados(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    game = Game(monkeypatch, runs, max_images_mb=0.001)
    game.play(GameScreen.IN_DUNGEON, 2.0)
    game.recorder.close()
    (run,) = runs.iterdir()
    assert not list(run.glob("images/*")) and len(records(run)) == 40


def test_fila_cheia_descarta_em_vez_de_esperar(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    monkeypatch.setattr(run_recorder, "MAX_PENDING_RECORDS", 0)
    game = Game(monkeypatch, runs)
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.recorder.close()
    (info,) = infos(runs)
    assert (info["records"], info["dropped"]) == (0, 10)


def test_desligado_nao_cria_nada(monkeypatch: pytest.MonkeyPatch, runs: Path) -> None:
    handlers = list(logging.getLogger().handlers)
    game = Game(monkeypatch, runs, enabled=False)
    game.play(GameScreen.IN_DUNGEON, 0.5)
    game.recorder.close()
    assert not runs.exists() and logging.getLogger().handlers == handlers


def test_estado_das_placas_de_espinhos() -> None:
    now = 50.0
    states = [
        run_recorder._trap_state(trap, now)
        for trap in (SpikeTrap(0, 0, up_at=now), SpikeTrap(0, 0, down_at=now - 0.1), SpikeTrap(0, 0, down_at=now - 2))
    ]
    assert states == ["up", "down", "?"]


def test_ligado_por_padrao() -> None:
    settings = load_config()["run_recorder"]
    assert settings["enabled"] is True
    RunRecorder(**(settings | {"enabled": False}))  # os nomes do settings.yaml são os do construtor
