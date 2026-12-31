from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.exit_gate import ExitGate
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import camera_view, make_frame, make_masonry

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"
HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)


class FakeDetector:
    def __init__(self) -> None:
        self.detections: list[Detection] = []

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detections


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(TEMPLATES_DIR)


def room_with_gate(x: int = 640, y: int = 140) -> np.ndarray:
    """Sala fechada com o portão no muro de cima, com o nariz da caveira em (x, y)."""
    frame = make_frame([(300, 80, 980, 110), (300, 80, 330, 640), (950, 80, 980, 640), (300, 600, 980, 630)])
    nose = cv2.imread(str(TEMPLATES_DIR / "exit_gate.png"))
    h, w = nose.shape[:2]
    frame[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = nose
    return frame


def make_fsm(screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch) -> tuple[MicroFSM, FakeDetector, list[float]]:
    now = [100.0]
    monkeypatch.setattr(micro.time, "monotonic", lambda: now[0])
    config = load_config()
    config["stuck_recorder"] = {"enabled": False}
    detector = FakeDetector()
    fsm = MicroFSM(config, detector, InputController(config["controls"], dry_run=True), screens)  # type: ignore[arg-type]
    fsm.stuck_detector.update = lambda shift, moving: False  # type: ignore[method-assign]
    return fsm, detector, now


def run(fsm: MicroFSM, frame: np.ndarray, now: list[float], frames: int = 6) -> None:
    for _ in range(frames):
        now[0] += 0.05
        fsm.step(frame, HUD)


@pytest.mark.parametrize("height", [720, 1080])
def test_localiza_o_portao_e_guarda_a_posicao(screens: ScreenDetector, height: int) -> None:
    gate, memory = ExitGate(screens), ExplorationMemory()
    frame = cv2.resize(room_with_gate(700, 160), (height * 16 // 9, height))
    for _ in range(ExitGate.SEARCH_INTERVAL_FRAMES):
        gate.update(frame, memory)
    assert gate.offset(memory) == pytest.approx((60, 160 - 360 + ExitGate.THRESHOLD_BELOW), abs=4)
    memory.move(50, -20)
    assert gate.offset(memory) == pytest.approx((10, 180 - 360 + ExitGate.THRESHOLD_BELOW), abs=4)


def test_vai_ao_portao_mesmo_com_a_sala_toda_explorada(
    screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsm, _, now = make_fsm(screens, monkeypatch)
    fsm.odometry.memory._visits[:] = 1
    run(fsm, room_with_gate(), now)
    assert fsm.state == MicroState.GO_TO_EXIT
    assert fsm.controller._held_keys == {"w"}


def test_inimigo_tem_prioridade_sobre_a_saida(screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch) -> None:
    fsm, detector, now = make_fsm(screens, monkeypatch)
    detector.detections = [Detection("enemy", 0.9, 840, 480, 890, 540)]
    run(fsm, room_with_gate(), now)
    assert fsm.state == MicroState.CHASE


def test_portao_fechado_e_deixado_para_depois(screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch) -> None:
    fsm, _, now = make_fsm(screens, monkeypatch)
    frame = room_with_gate()
    run(fsm, frame, now)
    fsm.stuck_detector.update = lambda shift, moving: True  # type: ignore[method-assign]
    run(fsm, frame, now, frames=1)
    fsm.stuck_detector.update = lambda shift, moving: False  # type: ignore[method-assign]
    run(fsm, frame, now, frames=60)
    assert fsm.state == MicroState.EXPLORE
    now[0] += micro.EXIT_RETRY_SECONDS
    run(fsm, frame, now)
    assert fsm.state == MicroState.GO_TO_EXIT


def hall_above_the_gate() -> np.ndarray:
    """Salão com um muro de lado a lado embaixo e o portão do outro lado dele. Há uma descida à esquerda."""
    frame = make_frame([(0, 150, 1280, 180)])
    bricks = camera_view(make_masonry(), 0, 0)
    for area in (np.s_[450:560, 420:], np.s_[450:, :240], np.s_[560:, 420:480]):
        frame[area] = bricks[area]
    nose = cv2.imread(str(TEMPLATES_DIR / "exit_gate.png"))
    h, w = nose.shape[:2]
    frame[500 - h // 2 : 500 - h // 2 + h, 800 - w // 2 : 800 - w // 2 + w] = nose
    return frame


def test_portao_visto_por_tras_do_muro_so_orienta_a_exploracao(
    screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsm, _, now = make_fsm(screens, monkeypatch)
    memory = fsm.odometry.memory
    memory._visits[: memory.TILES // 2 + 3] = 1  # o salão já foi todo explorado
    run(fsm, hall_above_the_gate(), now, frames=20)
    assert fsm.state == MicroState.EXPLORE
    assert memory.attractor == pytest.approx((160, 140 + ExitGate.FRONT_BELOW), abs=6)
    assert fsm._path is not None
    assert 240 / 20 <= fsm._path.goal[0] < 420 / 20 and fsm._path.goal[1] > 24  # pela descida


def test_inimigos_do_outro_lado_do_muro_nao_interrompem_a_exploracao(
    screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsm, detector, now = make_fsm(screens, monkeypatch)
    detector.detections = [Detection("enemy", 0.9, 700 + 60 * i, 590, 740 + 60 * i, 640) for i in range(3)]
    frame = hall_above_the_gate()
    states = set()
    for _ in range(80):
        run(fsm, frame, now, frames=1)
        states.add(fsm.state)
    assert states == {MicroState.EXPLORE}


def test_inimigo_alcancavel_nao_some_por_uma_falha_curta_da_grade(
    screens: ScreenDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsm, detector, now = make_fsm(screens, monkeypatch)
    detector.detections = [Detection("enemy", 0.9, 900, 290, 940, 350)]
    run(fsm, make_frame([]), now)
    assert fsm.state == MicroState.CHASE
    monkeypatch.setattr(fsm.navigator, "plan_to", lambda *args, **kwargs: None)
    monkeypatch.setattr(fsm.navigator, "plan_through", lambda *args, **kwargs: None)
    run(fsm, make_frame([]), now, frames=5)
    assert fsm.state == MicroState.CHASE
    run(fsm, make_frame([]), now, frames=20)
    assert fsm.state == MicroState.EXPLORE


def test_entre_duas_areas_novas_prefere_a_que_aproxima_do_portao() -> None:
    nav, memory = VisualNavigator(), ExplorationMemory()
    memory.move(0, 0)
    grid = nav.build_grid(nav.build_obstacle_mask(make_frame([(0, 240, 1280, 280), (0, 440, 1280, 480)])))
    for attractor, side in (((-900.0, 300.0), -1), ((900.0, 300.0), 1)):
        memory.goal, memory.attractor = None, attractor
        path = nav.plan_explore(grid, preferred=(0.0, -1.0), current_heading=(0.0, -1.0), memory=memory)
        assert path is not None
        assert np.sign(path.goal[0] - grid.start[0]) == side
