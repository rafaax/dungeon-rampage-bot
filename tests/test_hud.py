import cv2
import numpy as np
import pytest

from src.config import load_config
from src.vision.hud import HudReader

RED, TRAIL, EMPTY, BORDER = (15, 0, 250), (40, 45, 180), (25, 45, 85), (0, 110, 240)


def frame_with_hp(ratio: float, trail: float = 0.0) -> np.ndarray:
    """Barra de vida como a do jogo: números brancos de borda avermelhada por cima, visíveis até sem vida."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    x1, y1, x2, y2 = (int(v * s) for v, s in zip(load_config()["hud_rois"]["hp_bar"], (1280, 720) * 2))
    width = x2 - x1
    frame[y1:y2, x1:x2] = EMPTY
    frame[y1:y2, x1 : x1 + int(width * (ratio + trail))] = TRAIL
    frame[y1:y2, x1 : x1 + int(width * ratio)] = RED
    frame[y1 : y1 + 2, x1:x2] = BORDER
    for color, thickness in ((RED, 4), ((255, 255, 255), 2)):
        cv2.putText(frame, "037 / 243", (x1 + 20, y2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)
    return frame


@pytest.mark.parametrize("ratio", [0.1, 0.15, 0.8, 1.0])
@pytest.mark.parametrize("trail", [0.0, 0.1])
def test_le_a_vida_sem_contar_numeros_nem_rastro_de_dano(ratio: float, trail: float) -> None:
    hud = HudReader(load_config()["hud_rois"]).read(frame_with_hp(ratio, trail))
    assert hud.hp_ratio == pytest.approx(ratio, abs=0.1)
