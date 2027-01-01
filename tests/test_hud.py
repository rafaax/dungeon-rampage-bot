from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.vision.hud import HudReader

RED, TRAIL, EMPTY, BORDER = (15, 0, 250), (40, 45, 180), (25, 45, 85), (0, 110, 240)

# Recortes reais só da barra, com o valor escrito nela no nome do arquivo: hp_195_243.png é 195 / 243
CROPS = Path(__file__).parent / "data" / "hud"
NUMBERED = sorted(path.stem for path in CROPS.glob("*_*_*.png") if path.stem[-3:].isdigit())


def read_crop(name: str) -> float:
    """Põe o recorte no lugar da barra em uma tela vazia e devolve o valor lido."""
    bar = name.split("_")[0]
    crop = cv2.imread(str(CROPS / f"{name}.png"))
    rois = load_config()["hud_rois"]
    x, y = int(rois[f"{bar}_bar"][0] * 1280), int(rois[f"{bar}_bar"][1] * 720)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
    return getattr(HudReader(rois).read(frame), f"{bar}_ratio")


def test_ha_recortes_das_duas_barras() -> None:
    assert {name.split("_")[0] for name in NUMBERED} == {"hp", "mana"}


@pytest.mark.parametrize("name", NUMBERED)
def test_le_o_valor_escrito_na_barra(name: str) -> None:
    _, value, total = name.split("_")
    assert read_crop(name) == pytest.approx(int(value) / int(total), abs=0.05)


@pytest.mark.parametrize("name", ["mana_enchendo_clara", "mana_enchendo_escura"])
def test_le_a_mana_com_a_borda_atras_dos_numeros(name: str) -> None:
    """A barra ainda enche no começo da fase: o preenchimento para no primeiro número e o resto é rastro."""
    assert read_crop(name) == pytest.approx(0.43, abs=0.05)


def test_tela_sem_hud_le_zero() -> None:
    hud = HudReader(load_config()["hud_rois"]).read(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert (hud.hp_ratio, hud.mana_ratio) == (0.0, 0.0)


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
