import numpy as np
import pytest

from src.config import load_config
from src.debug_overlay import annotate_frame
from src.vision.detector import Detection
from src.vision.hud import HudReader
from src.vision.navigator import VisualNavigator
from src.vision.screens import GameScreen
from tests.scenes import CLOSED_ROOM, L_WALL, Rect, make_frame

PATH_COLOR = (255, 255, 0)


class FakeScreens:
    def detect_screen(self, frame: np.ndarray) -> GameScreen:
        return GameScreen.IN_DUNGEON

    def find_all(self, *args: object, **kwargs: object) -> list:
        return []

    def score_near(self, *args: object, **kwargs: object) -> float:
        return -1.0

    def find_template(self, *args: object, **kwargs: object) -> None:
        return None


class FakeDetector:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [Detection("enemy", 0.9, 1080, 340, 1120, 380)]


@pytest.mark.parametrize(("walls", "has_path"), [(L_WALL, True), (CLOSED_ROOM, False)])
def test_desenha_caminho_somente_quando_existe(walls: list[Rect], has_path: bool) -> None:
    config = load_config()
    frame = make_frame(walls)
    original = frame.copy()
    canvas = annotate_frame(
        frame, config, FakeScreens(), HudReader(config["hud_rois"]),  # type: ignore[arg-type]
        object_detector=FakeDetector(), navigator=VisualNavigator(),  # type: ignore[arg-type]
    )
    assert bool((canvas == PATH_COLOR).all(axis=2).any()) == has_path
    # Célula de parede tingida de vermelho (canal R acima do B)
    assert canvas[175, 860, 2] > canvas[175, 860, 0] or canvas[300, 820, 2] > canvas[300, 820, 0]
    assert np.array_equal(frame, original)
