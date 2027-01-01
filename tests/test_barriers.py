"""Barreiras de caixotes: reconhecimento em recortes de duas partidas reais."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.barriers import BarrierTracker
from src.vision.floor import FLOOR, WALL
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import camera_view, make_floor, make_masonry, make_world

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "tests" / "data" / "barriers"
CRATE = cv2.imread(str(ROOT / "assets" / "templates" / "crate.png"))
CENTER = 1500  # o personagem começa no centro do mundo, e as posições abaixo são relativas a ele


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(ROOT / "assets" / "templates")


class World:
    """Corredor com caixotes. Faz o papel da tela e do modelo de chão."""

    def __init__(self, corridor: tuple[int, int, int, int]) -> None:
        self.image = make_masonry()
        self.plain = make_floor(make_world())
        self.classes = np.full(self.image.shape[:2], WALL, np.uint8)
        self.open(corridor)

    def open(self, area: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = (v + CENTER for v in area)
        self.image[y1:y2, x1:x2] = self.plain[y1:y2, x1:x2]
        self.classes[y1:y2, x1:x2] = FLOOR

    def add_crate(self, x: int, y: int) -> None:
        area = np.s_[CENTER + y - 24 : CENTER + y + 24, CENTER + x - 20 : CENTER + x + 20]
        self.classes[area] = WALL
        self.image[area] = CRATE

    def predict(self, frame: np.ndarray) -> np.ndarray:
        strip = camera_view(self.classes, 0, 0)[80:640]
        return cv2.resize(strip, (320, 144), interpolation=cv2.INTER_NEAREST)

    def view(self) -> np.ndarray:
        frame = camera_view(self.image, 0, 0)
        # Corpo e nome, que encobrem os caixotes quando ele encosta
        cv2.ellipse(frame, (640, 345), (22, 40), 0, 0, 360, (90, 30, 90), -1)
        cv2.putText(frame, "player name", (575, 296), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 230), 2)
        return frame


@pytest.mark.parametrize("brightness", [1.0, 1.35])
@pytest.mark.parametrize("name, rows", [("fileiras_coladas.png", 2), ("fileiras_separadas.png", 2)])
def test_reconhece_as_fileiras_das_partidas_reais(
    screens: ScreenDetector, name: str, rows: int, brightness: float
) -> None:
    crop = cv2.convertScaleAbs(cv2.imread(str(CROPS / name)), alpha=brightness)
    frame = camera_view(make_floor(make_world()), 0, 0)
    frame[150 : 150 + crop.shape[0], 300 : 300 + crop.shape[1]] = crop
    tracker = BarrierTracker(screens)
    tracker.search(frame, ExplorationMemory())
    assert 5 * rows - 1 <= len(tracker.pieces) <= 5 * rows  # o último pode estar atrás do muro


def test_ignora_enfeite_encostado_na_parede(screens: ScreenDetector) -> None:
    world = World((-300, -200, 300, 200))  # sala fechada, com a fileira colada no muro de cima
    for x in (-80, -40, 0, 40):
        world.add_crate(x, -176)
    memory, tracker, navigator = ExplorationMemory(), BarrierTracker(screens), VisualNavigator()
    frame = world.view()
    tracker.search(frame, memory)
    assert len(tracker.pieces) == 4
    _, grid = navigator.grid_for(frame, [], [], [], world.predict(frame))
    assert navigator.find_breach(grid, [p.box(memory) for p in tracker.pieces], True, memory) is None


def test_peca_que_some_da_tela_e_esquecida(screens: ScreenDetector) -> None:
    world = World((-300, -300, 300, 300))
    world.add_crate(0, -200)
    memory, tracker = ExplorationMemory(), BarrierTracker(screens)
    tracker.search(world.view(), memory)
    assert len(tracker.pieces) == 1
    world.open((-20, -224, 20, -176))
    tracker.search(world.view(), memory)
    assert tracker.pieces == []


def test_peca_atras_do_personagem_continua_guardada(screens: ScreenDetector) -> None:
    world = World((-300, -300, 300, 300))
    world.add_crate(0, -70)
    memory, tracker = ExplorationMemory(), BarrierTracker(screens)
    plain = camera_view(world.image, 0, 0)
    tracker.search(plain, memory)
    plain[240:340, 600:680] = 90
    tracker.search(plain, memory)
    assert len(tracker.pieces) == 1
