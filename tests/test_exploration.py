"""Memória de exploração integrada ao navegador, às FSMs e ao overlay."""

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.macro import MacroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudReader, HudState
from src.vision.screens import GameScreen
from tests.scenes import make_frame

HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)


class NoDetections:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


class FakeScreens:
    def __init__(self, screen: GameScreen = GameScreen.IN_DUNGEON) -> None:
        self.screen = screen
        self.templates: dict[str, tuple[int, int, float]] = {}

    def detect_screen(self, frame: np.ndarray) -> GameScreen:
        return self.screen

    def find_template(self, frame: np.ndarray, name: str, *args: object, **kwargs: object) -> tuple | None:
        return self.templates.get(name)


def make_macro(screens: FakeScreens) -> MacroFSM:
    config = load_config()
    controller = InputController(config["controls"], dry_run=True)
    return MacroFSM(config, screens, HudReader(config["hud_rois"]), NoDetections(), controller)  # type: ignore[arg-type]


def test_um_unico_phase_correlate_por_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = cv2.phaseCorrelate
    monkeypatch.setattr(cv2, "phaseCorrelate", lambda *args: calls.append(1) or original(*args))
    macro = make_macro(FakeScreens())
    for _ in range(6):
        macro.micro.step(make_frame([]), HUD)
    assert macro.micro.state == MicroState.EXPLORE
    assert len(calls) == 5  # o primeiro frame não tem anterior
