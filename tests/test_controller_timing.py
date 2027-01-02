"""As teclas de movimento e de combate não podem segurar o loop principal."""

import time
import numpy as np
import pydirectinput
import pytest

from src.capture.windows import WindowRegion
from src.config import load_config
from src.fsm import micro
from src.fsm.macro import MacroFSM
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudReader, HudState
from src.vision.screens import GameScreen
from tests.scenes import make_frame

Keys = list[tuple[str, str]]
HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)


class Clock:
    """Relógio que só anda quando alguém dorme ou quando o teste manda."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.slept += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(time, "monotonic", lambda: fake.now)
    monkeypatch.setattr(time, "sleep", fake.sleep)
    return fake


@pytest.fixture
def controller() -> InputController:
    config = load_config()
    return InputController(config["controls"], **config["input"])


def test_trocar_de_direcao_nao_espera(controller: InputController, clock: Clock, sent_keys: Keys) -> None:
    controller.set_movement(1.0, 1.0)
    controller.set_movement(-1.0, -1.0)
    assert sorted(sent_keys[:2]) == [("down", "d"), ("down", "s")]
    assert sorted(sent_keys[2:4]) == [("up", "d"), ("up", "s")]
    assert sorted(sent_keys[4:]) == [("down", "a"), ("down", "w")]
    assert clock.slept == 0.0


def test_trocar_de_direcao_custa_no_maximo_5_ms(controller: InputController) -> None:
    controller.set_movement(1.0, 1.0)
    costs = []
    for i in range(50):
        began = time.perf_counter()
        controller.set_movement(*((-1.0, -1.0) if i % 2 == 0 else (1.0, 1.0)))
        costs.append(time.perf_counter() - began)
    assert float(np.median(costs)) < 0.005


def test_golpe_fica_apertado_pelo_tempo_configurado_sem_esperar(
    controller: InputController, clock: Clock, sent_keys: Keys
) -> None:
    assert controller.tap("weapon_1")
    clock.now += controller.tap_seconds - 0.01
    controller.release_due()
    assert not controller.tap("weapon_1")  # ainda apertada
    assert sent_keys == [("down", "j")]
    clock.now += 0.02
    controller.release_due()
    assert sent_keys == [("down", "j"), ("up", "j")]
    assert controller.tap("weapon_1")
    assert clock.slept == 0.0


def test_andar_nao_solta_o_golpe(controller: InputController, clock: Clock, sent_keys: Keys) -> None:
    controller.tap("weapon_1")
    controller.set_movement(1.0, 0.0)
    controller.set_movement(0.0, 0.0)
    assert ("up", "j") not in sent_keys
    assert controller.direction == (0.0, 0.0)


def test_tecla_de_menu_mantem_o_ritmo(controller: InputController, clock: Clock, sent_keys: Keys) -> None:
    controller.press("esc")
    assert sent_keys == [("down", "esc"), ("up", "esc")]
    assert clock.slept == pytest.approx(0.25)


def test_failsafe_interrompe_mas_as_teclas_sao_soltas(
    controller: InputController, sent_keys: Keys, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller.set_movement(1.0, 0.0)
    controller.tap("weapon_1")
    monkeypatch.setattr(pydirectinput, "position", lambda: (0, 0))
    with pytest.raises(pydirectinput.FailSafeException):
        controller.set_movement(-1.0, 0.0)
    with pytest.raises(pydirectinput.FailSafeException):
        controller.tap("weapon_2")
    controller.release_all()
    assert sorted(sent_keys[2:]) == [("up", "d"), ("up", "j")]
    assert pydirectinput.FAILSAFE is True
    controller.release_all()
    assert len(sent_keys) == 4


def test_dry_run_nao_envia_teclas(sent_keys: Keys) -> None:
    controller = InputController(load_config()["controls"], dry_run=True)
    controller.tap("weapon_1")
    controller.set_movement(1.0, 0.0)
    controller.release_due()
    controller.release_all()
    assert sent_keys == []


class UnknownScreen:
    def detect_screen(self, _frame: np.ndarray) -> GameScreen:
        return GameScreen.UNKNOWN


def test_todo_frame_solta_os_golpes_vencidos(controller: InputController, clock: Clock, sent_keys: Keys) -> None:
    config = load_config()
    macro = MacroFSM(config, UnknownScreen(), HudReader(config["hud_rois"]), None, controller)  # type: ignore[arg-type]
    controller.tap("weapon_1")
    clock.now += controller.tap_seconds + 0.01
    macro.step(np.zeros((720, 1280, 3), np.uint8), WindowRegion(0, 0, 1280, 720))
    assert sent_keys == [("down", "j"), ("up", "j")]


class Detector:
    def __init__(self, *detections: Detection) -> None:
        self.detections = list(detections)

    def detect(self, _frame: np.ndarray) -> list[Detection]:
        return self.detections


def play(fsm: MicroFSM, controller: InputController, clock: Clock, seconds: float) -> None:
    frame = make_frame([])
    for _ in range(round(seconds / 0.05)):
        clock.now += 0.05
        controller.release_due()
        fsm.step(frame, HUD)


def test_combate_golpeia_sem_esperar(controller: InputController, clock: Clock, sent_keys: Keys) -> None:
    enemy = Detection("enemy", 0.9, 700, 340, 740, 380)
    fsm = MicroFSM(load_config(), Detector(enemy), controller)  # type: ignore[arg-type]
    play(fsm, controller, clock, 1.0)
    assert fsm.state == MicroState.COMBAT
    assert sent_keys.count(("down", "j")) >= 3
    assert clock.slept == 0.0


def test_destravamento_golpeia_duas_vezes_antes_de_recuar(
    controller: InputController, clock: Clock, sent_keys: Keys
) -> None:
    fsm = MicroFSM(load_config(), Detector(), controller)  # type: ignore[arg-type]
    fsm._trigger_unstuck((0.0, -1.0))
    play(fsm, controller, clock, micro.UNSTUCK_HIT_SECONDS - 0.05)
    assert sent_keys.count(("down", "j")) == 2
    assert controller.direction == (0.0, -1.0)
    play(fsm, controller, clock, 0.1)
    assert controller.direction == (0.0, 1.0)
    assert fsm.state == MicroState.UNSTUCK
    assert clock.slept == 0.0
