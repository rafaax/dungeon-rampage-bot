import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudState
from tests.scenes import CLOSED_ROOM, L_WALL, camera_view, draw_player, make_floor, make_frame, make_world


class FakeDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detections


class FakeScreens:
    def __init__(self, switch: tuple[int, int, float] | None = None) -> None:
        self.switch = switch

    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[int, int, float]]:
        return [self.switch] if self.switch is not None and name == "floor_switch" else []

    def score_near(self, frame: np.ndarray, name: str, *args: object) -> float:
        return self.switch[2] if self.switch is not None and name == "floor_switch" else -1.0


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(micro, "time", fake)
    return fake


def make_fsm(detections: list[Detection], switch: tuple[int, int, float] | None = None) -> MicroFSM:
    config = load_config()
    config["combat"]["collect_loot"] = True
    controller = InputController(config["controls"], dry_run=True)
    fsm = MicroFSM(config, FakeDetector(detections), controller, FakeScreens(switch))  # type: ignore[arg-type]
    # O frame sintético é estático; o travamento real tem detector próprio
    fsm.stuck_detector.update = lambda frame, moving: False  # type: ignore[method-assign]
    return fsm


def box(label: str, x: int, y: int) -> Detection:
    return Detection(label, 0.9, x - 20, y - 20, x + 20, y + 20)


def see_target(fsm: MicroFSM, frame: np.ndarray) -> None:
    """Frames suficientes para confirmar um botão de chão, que precisa de duas buscas."""
    for _ in range(micro.SWITCH_SEARCH_FRAMES + 1):
        fsm.step(frame, HUD)


HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)


@pytest.mark.parametrize(
    ("detections", "switch", "state"),
    [
        ([box("enemy", 1000, 360)], None, MicroState.CHASE),
        ([box("loot", 1000, 360)], None, MicroState.COLLECT_LOOT),
        ([], (1000, 360, 0.9), MicroState.STEP_ON_SWITCH),
    ],
)
def test_contorna_muro_em_vez_de_andar_contra_ele(
    clock: Clock, detections: list[Detection], switch: tuple[int, int, float] | None, state: MicroState
) -> None:
    fsm = make_fsm(detections, switch)
    see_target(fsm, make_frame(L_WALL))
    assert fsm.state == state
    # Alvo exatamente à direita, atrás do muro: o desvio curto é por cima
    assert "w" in fsm.controller._held_keys
    assert "s" not in fsm.controller._held_keys


@pytest.mark.parametrize(
    ("detections", "switch", "state"),
    [
        ([box("loot", 1100, 360)], None, MicroState.COLLECT_LOOT),
        ([], (1100, 360, 0.9), MicroState.STEP_ON_SWITCH),
    ],
)
def test_desiste_de_alvo_isolado_e_explora(
    clock: Clock, detections: list[Detection], switch: tuple[int, int, float] | None, state: MicroState
) -> None:
    fsm = make_fsm(detections, switch)
    frame = make_frame(CLOSED_ROOM)
    see_target(fsm, frame)
    assert fsm.state == state
    assert fsm.controller._held_keys  # reserva pelos raios mantém o personagem em movimento

    for _ in range(33):
        clock.now += 0.05
        fsm.step(frame, HUD)
    assert fsm.state == MicroState.EXPLORE

    clock.now += 8.5
    fsm.step(frame, HUD)
    assert fsm.state == state  # volta a tentar depois da pausa


def test_explora_ate_a_saida(clock: Clock) -> None:
    fsm = make_fsm([])
    fsm.step(make_frame([]), HUD)
    assert fsm.state == MicroState.EXPLORE
    assert fsm.controller._held_keys == {"w"}


def test_nao_planeja_atraves_da_parede_em_que_encostou(clock: Clock) -> None:
    fsm = make_fsm([])
    floor = make_floor(make_world())
    for remaining in [*range(160, 0, -8), *[0] * 5]:
        clock.now += 0.05
        frame = camera_view(floor, 0, -remaining)
        # Bloco maciço logo abaixo do personagem, com a face terminando em y=395
        cv2.rectangle(frame, (0, 395 + remaining), (1280, 720), (40, 40, 40), -1)
        draw_player(frame)
        fsm.step(frame, HUD)

    fsm.detector.detections = [box("loot", 640, 560)]  # type: ignore[attr-defined]
    fsm.step(frame, HUD)
    assert fsm.state == MicroState.COLLECT_LOOT
    assert fsm._path is None


def test_larga_o_inimigo_depois_de_bater_tres_vezes(clock: Clock) -> None:
    fsm = make_fsm([box("enemy", 1100, 360)])
    fsm.stuck_detector.update = lambda shift, moving: moving  # type: ignore[method-assign]
    frame = make_frame(CLOSED_ROOM)
    bumps = 0
    for _ in range(400):
        clock.now += 0.05
        fsm.step(frame, HUD)
        bumps = max(bumps, len(fsm.odometry.memory.bumps))
        if fsm.state == MicroState.EXPLORE:
            break
    assert fsm.state == MicroState.EXPLORE
    # Ao voltar a explorar, a própria exploração já registra uma batida
    assert bumps in (micro.MAX_CHASE_BUMPS, micro.MAX_CHASE_BUMPS + 1)
