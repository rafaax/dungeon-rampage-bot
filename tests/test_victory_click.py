import numpy as np
import pytest

from src.capture.windows import WindowRegion
from src.config import load_config
from src.fsm.macro import MacroFSM
from src.input.controller import InputController
from src.vision.hud import HudReader
from src.vision.screens import GameScreen


class VictoryScreen:
    def detect_screen(self, _frame: np.ndarray) -> GameScreen:
        return GameScreen.VICTORY

    def find_template(self, *_args: object, **_kwargs: object) -> tuple[int, int, float]:
        return 640, 600, 1.0


def test_next_recusado_nao_pula_de_fase(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config()
    config["progression"]["start_dungeon_index"] = 0
    controller = InputController(config["controls"], dry_run=True)
    macro = MacroFSM(config, VictoryScreen(), HudReader(config["hud_rois"]), None, controller)  # type: ignore[arg-type]
    monkeypatch.setattr(macro, "_can_act", lambda: True)
    frame, region = np.zeros((720, 1280, 3), np.uint8), WindowRegion(0, 0, 1280, 720)

    monkeypatch.setattr(controller, "click_pixel", lambda *_: False)
    macro.step(frame, region)
    assert macro.metrics.dungeon_index == 0
    monkeypatch.setattr(controller, "click_pixel", lambda *_: True)
    macro.step(frame, region)
    assert macro.metrics.dungeon_index == 1
