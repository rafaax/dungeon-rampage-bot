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


def _rightmost_fill_ratio(
    crop: np.ndarray,
    hsv_ranges: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]],
    col_threshold: float = 0.15,
) -> float:
    """Mede o preenchimento da barra pela coluna mais à direita com cor ativa.

    Usar a borda direita evita que o texto branco central (ex.: '198 / 198')
    reduza artificialmente o percentual lido.
    """
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in hsv_ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lower), np.array(upper)))

    # A borda dos números tem a cor da barra, mas só 1 ou 2 pixels de espessura. Sem descartá-la, uma
    # barra quase vazia é lida até o fim do texto (37/243 virava 73%).
    thickness = max(2, round(crop.shape[0] * 0.2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((thickness, thickness), dtype=np.uint8))

    col_hits = (mask > 0).mean(axis=0) > col_threshold
    indices = np.where(col_hits)[0]
    if len(indices) == 0:
        return 0.0
    return float((indices[-1] + 1) / crop.shape[1])


class HudReader:
    """Extrai métricas da HUD (HP, Mana, Rampage) via segmentação de cor HSV."""

    def __init__(self, hud_rois: dict[str, list[float]]) -> None:
        self.hud_rois = hud_rois

    def read(self, frame: np.ndarray) -> HudState:
        hp_crop = _crop_normalized(frame, self.hud_rois["hp_bar"])
        mana_crop = _crop_normalized(frame, self.hud_rois["mana_bar"])
        rampage_crop = _crop_normalized(frame, self.hud_rois["rampage_bar"])

        hp_ratio = _rightmost_fill_ratio(
            hp_crop,
            # O brilho mínimo exclui o rastro escuro do dano recente, que ainda encolhe até a vida real
            [((0, 140, 205), (10, 255, 255)), ((170, 140, 205), (180, 255, 255))],
        )
        mana_ratio = _rightmost_fill_ratio(
            mana_crop,
            [((125, 100, 140), (155, 255, 255))],
        )
        rampage_ratio = _rightmost_fill_ratio(
            rampage_crop,
            [((10, 150, 170), (35, 255, 255))],
        )

        return HudState(
            hp_ratio=hp_ratio,
            mana_ratio=mana_ratio,
            rampage_ratio=rampage_ratio,
            rampage_ready=rampage_ratio >= 0.95,
        )
