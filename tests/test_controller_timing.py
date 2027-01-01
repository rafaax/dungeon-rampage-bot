"""As teclas de movimento e de combate não podem segurar o loop principal."""

import time
import numpy as np
import pydirectinput
import pytest

from src.config import load_config
from src.input.controller import InputController

Keys = list[tuple[str, str]]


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
    return InputController(load_config()["controls"])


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


def test_tecla_de_menu_mantem_o_ritmo(controller: InputController, clock: Clock, sent_keys: Keys) -> None:
    controller.press("esc")
    assert sent_keys == [("down", "esc"), ("up", "esc")]
    assert clock.slept == pytest.approx(0.25)


def test_failsafe_interrompe_mas_as_teclas_sao_soltas(
    controller: InputController, sent_keys: Keys, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller.set_movement(1.0, 0.0)
    monkeypatch.setattr(pydirectinput, "position", lambda: (0, 0))
    with pytest.raises(pydirectinput.FailSafeException):
        controller.set_movement(-1.0, 0.0)
    controller.release_all()
    assert sent_keys[1:] == [("up", "d")]
    assert pydirectinput.FAILSAFE is True
    controller.release_all()
    assert len(sent_keys) == 2


def test_dry_run_nao_envia_teclas(sent_keys: Keys) -> None:
    controller = InputController(load_config()["controls"], dry_run=True)
    controller.set_movement(1.0, 0.0)
    controller.release_all()
    assert sent_keys == []
