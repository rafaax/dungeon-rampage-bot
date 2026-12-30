"""Memória de exploração integrada ao navegador, às FSMs e ao overlay."""

import cv2
import numpy as np
import pytest

from src.capture.screen import WindowRegion
from src.config import load_config
from src.fsm import micro
from src.fsm.macro import MacroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudReader, HudState
from src.vision.screens import GameScreen
from tests.scenes import camera_view, make_frame, make_world

HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
REGION = WindowRegion(left=0, top=0, width=1280, height=720)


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


def walk_right(macro: MacroFSM, world: np.ndarray) -> None:
    for i in range(11):
        macro.step(camera_view(world, 30 * i, 0), REGION)


@pytest.mark.parametrize(
    "screen",
    [GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM, GameScreen.KNOCKED_OUT, GameScreen.VICTORY],
)
def test_memoria_zera_entre_fases(screen: GameScreen) -> None:
    world, screens = make_world(), FakeScreens()
    macro = make_macro(screens)
    walk_right(macro, world)
    memory = macro.micro.odometry.memory
    assert memory.world_x == pytest.approx(300, abs=20)

    screens.screen = screen
    screens.templates = {"dungeon_confirm_battle": (640, 500, 0.9)}
    macro.step(np.zeros((720, 1280, 3), dtype=np.uint8), REGION)
    assert (memory.world_x, memory.world_y) == (0.0, 0.0)
    assert not memory.visits_at(np.zeros(1), np.zeros(1)).any()


def test_tela_desconhecida_preserva_a_memoria() -> None:
    world, screens = make_world(), FakeScreens()
    macro = make_macro(screens)
    walk_right(macro, world)
    screens.screen = GameScreen.UNKNOWN
    macro.step(np.zeros((720, 1280, 3), dtype=np.uint8), REGION)
    assert macro.micro.odometry.memory.world_x == pytest.approx(300, abs=20)


def test_um_unico_phase_correlate_por_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = cv2.phaseCorrelate
    monkeypatch.setattr(cv2, "phaseCorrelate", lambda *args: calls.append(1) or original(*args))
    macro = make_macro(FakeScreens())
    for _ in range(6):
        macro.micro.step(make_frame([]), HUD)
    assert macro.micro.state == MicroState.EXPLORE
    assert len(calls) == 5  # o primeiro frame não tem anterior
