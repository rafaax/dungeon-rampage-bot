from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.exit_gate import ExitGate
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import make_frame

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"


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


@pytest.mark.parametrize("height", [720, 1080])
def test_localiza_o_portao_e_guarda_a_posicao(screens: ScreenDetector, height: int) -> None:
    gate, memory = ExitGate(screens), ExplorationMemory()
    frame = cv2.resize(room_with_gate(700, 160), (height * 16 // 9, height))
    for _ in range(ExitGate.SEARCH_INTERVAL_FRAMES):
        gate.update(frame, memory)
    assert gate.offset(memory) == pytest.approx((60, 160 - 360 + ExitGate.THRESHOLD_BELOW), abs=4)
    memory.move(50, -20)
    assert gate.offset(memory) == pytest.approx((10, 180 - 360 + ExitGate.THRESHOLD_BELOW), abs=4)
