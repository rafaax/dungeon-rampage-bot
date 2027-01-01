"""Os botões dos menus mudam de tamanho com o mouse em cima."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.screens import CLICKABLE, HOVER_GROWTH, TEMPLATE_SEARCH_ROIS, GameScreen, ScreenDetector

TEMPLATES = Path(__file__).resolve().parents[1] / "assets" / "templates"
# O limiar real do EXIT TO TOWN. Só vale em 1280x720: ampliar o recorte aqui borra o botão, o que o jogo não faz
STRICT = {("exit_to_town_btn", 1280): 0.92}
SIZES = [(1280, 720), (1568, 882)]


@pytest.fixture(scope="module")
def detector() -> ScreenDetector:
    return ScreenDetector(TEMPLATES)


def draw(name: str, scale: float, size: tuple[int, int] = (1280, 720)) -> tuple[np.ndarray, tuple[float, float]]:
    """Tela com o botão no meio da região em que ele é procurado. Devolve também o centro dele."""
    frame = np.random.default_rng(1).integers(60, 120, (720, 1280, 3), np.uint8)
    button = cv2.imread(str(TEMPLATES / f"{name}.png"))
    button = cv2.resize(button, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = button.shape[:2]
    x1, y1, x2, y2 = TEMPLATE_SEARCH_ROIS[name]
    left, top = round((x1 + x2) * 640 - width / 2), round((y1 + y2) * 360 - height / 2)
    frame[top:top + height, left:left + width] = button
    zoom = size[0] / 1280
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR), (
        (left + width / 2) * zoom, (top + height / 2) * zoom
    )


@pytest.mark.parametrize("size", SIZES, ids=["1280", "1568"])
@pytest.mark.parametrize("scale", [1.0, 1 / HOVER_GROWTH, HOVER_GROWTH], ids=["igual", "menor", "maior"])
@pytest.mark.parametrize("name", sorted(CLICKABLE))
def test_botao_reconhecido_nos_dois_tamanhos_com_o_centro_certo(
    detector: ScreenDetector, name: str, scale: float, size: tuple[int, int]
) -> None:
    frame, center = draw(name, scale, size)
    found = detector.find_template(frame, name, threshold=STRICT.get((name, size[0])))
    assert found is not None
    assert found[:2] == pytest.approx(center, abs=4)


def test_tela_sem_botao_nao_e_confundida(detector: ScreenDetector) -> None:
    frame = np.random.default_rng(2).integers(0, 255, (720, 1280, 3), np.uint8)
    assert all(detector.find_template(frame, name) is None for name in CLICKABLE)
    assert detector.detect_screen(frame) == GameScreen.UNKNOWN
