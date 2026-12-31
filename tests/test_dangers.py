"""Fogo, enfeites confundidos com inimigos e descanso com pouca vida."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.decoys import DecoyFilter
from src.vision.detector import Detection
from src.vision.fire import FireTracker
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import make_frame, normalized

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"
SIZE = (1280, 720)


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(TEMPLATES_DIR)


def paste(frame: np.ndarray, name: str, x: int, y: int) -> None:
    template = cv2.imread(str(TEMPLATES_DIR / f"{name}.png"))
    h, w = template.shape[:2]
    frame[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = template


def enemy(x: int, y: int, confidence: float) -> Detection:
    return Detection("enemy", confidence, x - 20, y - 30, x + 20, y + 30)


@pytest.mark.parametrize(
    ("name", "lane"),
    [("fire_down", (565, 300, 635, 570)), ("fire_left", (330, 265, 600, 335)), ("fire_right", (600, 265, 870, 335))],
)
def test_faixa_de_fogo_segue_a_direcao_do_lancador(
    screens: ScreenDetector, name: str, lane: tuple[int, int, int, int]
) -> None:
    frame = make_frame([])
    paste(frame, name, 600, 300)
    fire, memory = FireTracker(screens), ExplorationMemory()
    fire.update(frame, memory, search_all=True)
    assert len(fire.lanes(memory)) == 1
    assert fire.lanes(memory)[0] == pytest.approx(lane, abs=3)
    memory.move(100, 0)
    assert fire.lanes(memory)[0][0] == pytest.approx(lane[0] - 100, abs=3)


def test_desvia_do_fogo_mas_passa_se_for_o_unico_caminho() -> None:
    nav, target = VisualNavigator(), normalized(1100, 360)
    grid = nav.build_grid(nav.build_obstacle_mask(make_frame([])))
    nav.mark_danger(grid, [(800, 200, 870, 470)], SIZE)
    detour = nav.plan_to(grid, target)
    assert detour is not None and grid.danger is not None
    assert not any(grid.danger[y, x] for x, y in detour.cells)
    nav.mark_danger(grid, [(800, 0, 870, 720)], SIZE)
    assert nav.plan_to(grid, target) is not None


def watch(decoys: DecoyFilter, detection: Detection, seconds: float, memory: ExplorationMemory) -> bool:
    """O inimigo ainda é considerado depois de tanto tempo parado no mesmo lugar?"""
    kept = True
    for i in range(int(seconds / 0.05) + 1):
        kept = bool(decoys.keep_enemies([detection], SIZE, memory, 100.0 + i * 0.05))
    return kept


def test_pilha_de_caveiras_deixa_de_ser_inimigo() -> None:
    memory = ExplorationMemory()
    decoys = DecoyFilter()
    skulls = enemy(900, 150, 0.72)
    assert watch(decoys, skulls, 1.0, memory)
    assert not watch(decoys, skulls, 3.0, memory)
    # Com a câmera em outro ponto, continua sendo a mesma pilha
    memory.move(200, 0)
    assert not decoys.keep_enemies([enemy(700, 150, 0.72)], SIZE, memory, 200.0)


def test_inimigo_de_verdade_continua_valendo() -> None:
    memory = ExplorationMemory()
    assert watch(DecoyFilter(), enemy(900, 150, 0.83), 10.0, memory)  # parado, com confiança alta
    decoys = DecoyFilter()
    for i in range(200):  # confiança baixa, mas andando
        assert decoys.keep_enemies([enemy(400 + 5 * i % 500, 150, 0.6)], SIZE, memory, 100.0 + i * 0.05)


def test_o_proprio_personagem_nao_e_inimigo() -> None:
    assert not DecoyFilter().keep_enemies([enemy(630, 350, 0.6)], SIZE, ExplorationMemory(), 100.0)
    assert DecoyFilter().keep_enemies([enemy(630, 350, 0.85)], SIZE, ExplorationMemory(), 100.0)


class Rig:
    """MicroFSM com relógio e vida controlados."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, screens: ScreenDetector | None = None) -> None:
        self.now = 100.0
        monkeypatch.setattr(micro.time, "monotonic", lambda: self.now)
        self.detections: list[Detection] = []
        config = load_config()
        config["stuck_recorder"] = config["frame_collector"] = {"enabled": False}
        controller = InputController(config["controls"], dry_run=True)
        self.fsm = MicroFSM(config, self, controller, screens)  # type: ignore[arg-type]
        self.fsm.stuck_detector.update = lambda shift, moving: False  # type: ignore[method-assign]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detections

    def run(self, seconds: float, hp: float, frame: np.ndarray | None = None) -> MicroState:
        for _ in range(int(seconds / 0.05)):
            self.now += 0.05
            self.fsm.step(make_frame([]) if frame is None else frame, HudState(hp, 1.0, 0.0, False))
        return self.fsm.state


def test_descansa_com_pouca_vida_ate_se_recuperar(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(monkeypatch)
    assert rig.run(0.5, hp=0.9) == MicroState.EXPLORE
    assert rig.run(1.0, hp=0.2) == MicroState.REST
    assert not rig.fsm.controller._held_keys
    assert rig.run(1.0, hp=0.5) == MicroState.REST
    assert rig.run(0.2, hp=micro.REST_UNTIL) == MicroState.EXPLORE


def test_inimigo_ou_dano_interrompe_o_descanso(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(monkeypatch)
    assert rig.run(1.0, hp=0.3) == MicroState.REST
    assert rig.run(1.0, hp=0.2) == MicroState.EXPLORE  # algo o acertou: aquele lugar não é seguro
    rig = Rig(monkeypatch)
    assert rig.run(1.0, hp=0.3) == MicroState.REST
    rig.detections = [enemy(900, 360, 0.9)]
    assert rig.run(0.2, hp=0.3) == MicroState.RETREAT_AND_HEAL


def test_descanso_tem_limite_por_causa_do_kick(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(monkeypatch)
    assert rig.run(1.0, hp=0.2) == MicroState.REST
    rig.now += micro.REST_MAX_SECONDS
    assert rig.run(0.2, hp=0.2) == MicroState.EXPLORE


def test_nao_descansa_na_faixa_de_fogo(monkeypatch: pytest.MonkeyPatch, screens: ScreenDetector) -> None:
    rig = Rig(monkeypatch, screens)
    frame = make_frame([])
    paste(frame, "fire_down", 640, 200)
    rig.run(1.0, hp=0.9, frame=frame)
    assert rig.run(1.0, hp=0.2, frame=frame) != MicroState.REST
