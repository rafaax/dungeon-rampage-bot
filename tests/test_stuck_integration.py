"""Gravador de travamentos acionado pela Micro-FSM."""

from pathlib import Path
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.tools.stuck_recorder import StuckSnapshot
from src.vision.detector import Detection
from src.vision.hud import HudState
from tests.scenes import make_frame

HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
ENEMY = Detection("enemy", 0.9, 620, 110, 660, 150)  # no corredor, fora do alcance de ataque


class Game:
    """Frame parado: a câmera nunca se desloca, como contra uma parede."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, enabled: bool = True, unstuck: bool = True) -> None:
        self.now = 100.0
        self.detections: list[Detection] = []
        self.frame = make_frame([(400, 80, 440, 640), (840, 80, 880, 640)])
        monkeypatch.setattr(micro.time, "monotonic", lambda: self.now)
        config = load_config()
        config["stuck_recorder"]["enabled"] = enabled
        self.fsm = MicroFSM(config, self, InputController(config["controls"], dry_run=True))  # type: ignore[arg-type]
        if not unstuck:
            monkeypatch.setattr(self.fsm.stuck_detector, "update", lambda shift, moving: False)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detections

    def play(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.05)):
            self.now += 0.05
            self.fsm.step(self.frame, HUD)


def test_unstuck_repetido_grava_o_estado_que_travou(monkeypatch: pytest.MonkeyPatch, stuck_dir: Path) -> None:
    game = Game(monkeypatch)
    game.play(1.5)  # só o primeiro destravamento
    assert not stuck_dir.exists()
    game.play(2.0)
    files = list(stuck_dir.glob("stuck_*.jpg"))
    assert len(files) == 1 and files[0].name.endswith("_EXPLORE.jpg")


def test_falta_de_progresso_grava_sem_depender_do_unstuck(monkeypatch: pytest.MonkeyPatch, stuck_dir: Path) -> None:
    game = Game(monkeypatch, unstuck=False)
    game.detections = [ENEMY]
    game.play(3.9)
    assert not stuck_dir.exists()
    game.play(0.3)
    assert [f.name.endswith("_CHASE.jpg") for f in stuck_dir.iterdir()] == [True]


def test_reset_run_zera_os_gatilhos(monkeypatch: pytest.MonkeyPatch, stuck_dir: Path) -> None:
    game = Game(monkeypatch, unstuck=False)
    game.play(3.5)
    game.fsm.reset_run()
    game.play(3.5)
    assert not stuck_dir.exists()


def test_desligado_na_configuracao(monkeypatch: pytest.MonkeyPatch, stuck_dir: Path) -> None:
    Game(monkeypatch, enabled=False).play(8.0)
    assert not stuck_dir.exists()


def test_ligado_por_padrao() -> None:
    assert load_config()["stuck_recorder"]["enabled"] is True


def test_snapshot_recebe_caminho_e_direcao_do_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Game(monkeypatch, unstuck=False)
    seen: list[StuckSnapshot] = []
    monkeypatch.setattr(game.fsm.stuck_recorder, "observe", lambda snapshot, now: seen.append(snapshot))
    game.play(0.05)
    game.fsm._trigger_unstuck((0.0, -1.0))
    game.now += micro.UNSTUCK_HIT_SECONDS  # primeiro golpeia o obstáculo, depois recua
    game.play(0.05)
    explore, unstuck = seen
    assert explore.state == MicroState.EXPLORE and explore.path is not None
    assert explore.direction == pytest.approx(explore.path.direction)
    # Durante a manobra não há A*: o caminho do frame anterior não pode aparecer
    assert unstuck.state == MicroState.UNSTUCK and unstuck.path is None
    assert unstuck.direction == (0.0, 1.0)
