from dataclasses import dataclass
from typing import Sequence
import cv2
import numpy as np

# Partes do recorte das barras de vida e mana, em fração da altura ou da largura
BORDER_COLUMNS = (0.06, 0.23)  # moldura laranja, na primeira linha
ABOVE_TEXT_ROWS = (0.1875, 0.25)  # faixa da barra acima dos números
LEFT_ROWS = (0.5625, 0.9375)  # parte de baixo da barra, usada só à esquerda dos números
LEFT_COLUMNS = 0.13

# Onde a barra começa e termina, em fração da largura do recorte. O começo fica atrás do retrato, fora do
# recorte. Valores ajustados em capturas reais, comparando a borda da barra com o número escrito nela.
BAR_START, BAR_END = -0.067, 0.985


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


def _bar_ratio(crop: np.ndarray, channel: int, above_text_min: float, left_min: float) -> float:
    """Mede uma barra com números por cima (vida ou mana) pela borda direita do preenchimento.

    A cor é lida só onde o texto não chega: na faixa acima dos números e, à esquerda deles, na parte de baixo
    da barra. O brilho da HUD muda de uma partida para outra, então os limiares são relativos ao da moldura.

    `channel` é o canal BGR da cor da barra. Ele entra menos o verde, o que zera o branco dos números.
    """
    if crop.size == 0:
        return 0.0
    height, width = crop.shape[:2]
    pixels = crop.astype(np.float32)

    def rows(span: tuple[float, float]) -> slice:
        top = round(span[0] * height)
        return slice(top, max(top + 1, round(span[1] * height)))

    border = float(np.median(pixels[0, round(BORDER_COLUMNS[0] * width) : round(BORDER_COLUMNS[1] * width), 2]))
    if not border > 0:
        return 0.0

    color = (pixels[:, :, channel] - pixels[:, :, 1]) / border
    filled = color[rows(ABOVE_TEXT_ROWS)].mean(axis=0) > above_text_min
    left = round(LEFT_COLUMNS * width)
    filled[:left] |= color[rows(LEFT_ROWS), :left].mean(axis=0) > left_min

    indices = np.flatnonzero(filled)
    if len(indices) == 0:
        # O que resta está atrás do retrato: entre zero e BAR_START. Fica o meio desse intervalo.
        return -BAR_START / (BAR_END - BAR_START) / 2
    edge = (indices[-1] + 1) / width
    return float(np.clip((edge - BAR_START) / (BAR_END - BAR_START), 0.0, 1.0))


class HudReader:
    """Extrai métricas da HUD (HP, Mana, Rampage) via segmentação de cor HSV."""

    def __init__(self, hud_rois: dict[str, list[float]]) -> None:
        self.hud_rois = hud_rois

    def read(self, frame: np.ndarray) -> HudState:
        hp_crop = _crop_normalized(frame, self.hud_rois["hp_bar"])
        mana_crop = _crop_normalized(frame, self.hud_rois["mana_bar"])
        rampage_crop = _crop_normalized(frame, self.hud_rois["rampage_bar"])

        # Os limiares ficam entre o preenchimento e o rastro escuro do dano recente, que ainda encolhe até o
        # valor real
        hp_ratio = _bar_ratio(hp_crop, channel=2, above_text_min=0.60, left_min=0.72)
        mana_ratio = _bar_ratio(mana_crop, channel=0, above_text_min=0.3, left_min=0.55)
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
