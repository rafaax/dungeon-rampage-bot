"""Fogo e enfeites confundidos com inimigos."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.decoys import DecoyFilter
from src.vision.detector import Detection
from src.vision.fire import FireTracker
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import make_frame, normalized

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"
SIZE = (1280, 720)


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(TEMPLATES_DIR)


def paste(frame: np.ndarray, name: str, x: int, y: int) -> None:
    template = cv2.imread(str(TEMPLATES_DIR / f"{name}.png"))
    h, w = template.shape[:2]
    frame[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = template


def enemy(x: int, y: int, confidence: float) -> Detection:
    return Detection("enemy", confidence, x - 20, y - 30, x + 20, y + 30)


@pytest.mark.parametrize(
    ("name", "lane"),
    [("fire_down", (565, 300, 635, 570)), ("fire_left", (330, 265, 600, 335)), ("fire_right", (600, 265, 870, 335))],
)
def test_faixa_de_fogo_segue_a_direcao_do_lancador(
    screens: ScreenDetector, name: str, lane: tuple[int, int, int, int]
) -> None:
    frame = make_frame([])
    paste(frame, name, 600, 300)
    fire, memory = FireTracker(screens), ExplorationMemory()
    fire.update(frame, memory, search_all=True)
    assert len(fire.lanes(memory)) == 1
    assert fire.lanes(memory)[0] == pytest.approx(lane, abs=3)
    memory.move(100, 0)
    assert fire.lanes(memory)[0][0] == pytest.approx(lane[0] - 100, abs=3)


def test_desvia_do_fogo_mas_passa_se_for_o_unico_caminho() -> None:
    nav, target = VisualNavigator(), normalized(1100, 360)
    grid = nav.build_grid(nav.build_obstacle_mask(make_frame([])))
    nav.mark_danger(grid, [(800, 200, 870, 470)], SIZE)
    detour = nav.plan_to(grid, target)
    assert detour is not None and grid.danger is not None
    assert not any(grid.danger[y, x] for x, y in detour.cells)
    nav.mark_danger(grid, [(800, 0, 870, 720)], SIZE)
    assert nav.plan_to(grid, target) is not None


def watch(decoys: DecoyFilter, detection: Detection, seconds: float, memory: ExplorationMemory) -> bool:
    """O inimigo ainda é considerado depois de tanto tempo parado no mesmo lugar?"""
    kept = True
    for i in range(int(seconds / 0.05) + 1):
        kept = bool(decoys.keep_enemies([detection], SIZE, memory, 100.0 + i * 0.05))
    return kept


def test_pilha_de_caveiras_deixa_de_ser_inimigo() -> None:
    memory = ExplorationMemory()
    decoys = DecoyFilter()
    skulls = enemy(900, 150, 0.72)
    assert watch(decoys, skulls, 1.0, memory)
    assert not watch(decoys, skulls, 3.0, memory)
    # Com a câmera em outro ponto, continua sendo a mesma pilha
    memory.move(200, 0)
    assert not decoys.keep_enemies([enemy(700, 150, 0.72)], SIZE, memory, 200.0)


def test_inimigo_de_verdade_continua_valendo() -> None:
    memory = ExplorationMemory()
    assert watch(DecoyFilter(), enemy(900, 150, 0.83), 10.0, memory)  # parado, com confiança alta
    decoys = DecoyFilter()
    for i in range(200):  # confiança baixa, mas andando
        assert decoys.keep_enemies([enemy(400 + 5 * i % 500, 150, 0.6)], SIZE, memory, 100.0 + i * 0.05)


def test_o_proprio_personagem_nao_e_inimigo() -> None:
    assert not DecoyFilter().keep_enemies([enemy(630, 350, 0.6)], SIZE, ExplorationMemory(), 100.0)
    assert DecoyFilter().keep_enemies([enemy(630, 350, 0.85)], SIZE, ExplorationMemory(), 100.0)
