from dataclasses import dataclass
from typing import Sequence
import cv2
import numpy as np


@dataclass
class HudState:
    hp_ratio: float
    mana_ratio: float
    rampage_ratio: float
    rampage_ready: bool


def _crop_normalized(frame: np.ndarray, roi: Sequence[float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    return frame[y1:y2, x1:x2]


def _bar_fill_ratio(crop: np.ndarray, lower_hsv: tuple[int, int, int], upper_hsv: tuple[int, int, int]) -> float:
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))
    # Verifica preenchimento por coluna para estimar o percentual horizontal da barra
    col_filled = (mask > 0).mean(axis=0) > 0.35
    return float(col_filled.mean())


class HudReader:
    """Extrai métricas da HUD (HP, Mana, Rampage) via segmentação de cor HSV."""

    def __init__(self, hud_rois: dict[str, list[float]]) -> None:
        self.hud_rois = hud_rois

    def read(self, frame: np.ndarray) -> HudState:
        hp_crop = _crop_normalized(frame, self.hud_rois["hp_bar"])
        mana_crop = _crop_normalized(frame, self.hud_rois["mana_bar"])
        rampage_crop = _crop_normalized(frame, self.hud_rois["rampage_bar"])

        # Vermelho no espaço HSV cobre faixas próximas a 0 e 180
        hp_low = _bar_fill_ratio(hp_crop, (0, 120, 100), (10, 255, 255))
        hp_high = _bar_fill_ratio(hp_crop, (170, 120, 100), (180, 255, 255))
        hp_ratio = max(hp_low, hp_high)

        mana_ratio = _bar_fill_ratio(mana_crop, (125, 80, 80), (160, 255, 255))
        rampage_ratio = _bar_fill_ratio(rampage_crop, (10, 140, 120), (30, 255, 255))

        return HudState(
            hp_ratio=hp_ratio,
            mana_ratio=mana_ratio,
            rampage_ratio=rampage_ratio,
            rampage_ready=rampage_ratio >= 0.95,
        )
