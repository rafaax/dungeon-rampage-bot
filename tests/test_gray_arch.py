"""Arco cinza que um botão de chão abre: a grade fechada, a aberta e a sequência botão, arco e caixotes.

Os recortes do arco são de uma partida real. O chão em volta, as classes do modelo e a física são simulados: isto
cobre as decisões do bot, e não o movimento do jogo.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.fsm.states import MicroState
from src.vision.floor import FLOOR, WALL
from src.vision.navigator import NavGrid, VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.passages import GRAY_ARCH, PassageTracker
from src.vision.screens import ScreenDetector
from tests.test_barriers import CENTER, Clock, Simulation, World, clock, screens  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
CLOSED, OPEN = (
    cv2.imread(str(ROOT / "tests" / "data" / "passages" / f"arco_cinza_{name}.png")) for name in ("fechado", "aberto")
)
SWITCH = cv2.imread(str(ROOT / "assets" / "templates" / "floor_switch.png"))
ARCH_IN_CROP = 140, 53  # centro do template do arco nos recortes


class ArchWorld(World):
    """Corredor com um botão e o arco. O modelo lê o alto dele como parede, mas com a grade aberta dá para passar."""

    def __init__(self, arch_y: int, switch_y: int | None = None) -> None:
        super().__init__((-100, -1100, 100, 200))
        self.arch_y, self.switch_y, self.is_open = arch_y, switch_y, False
        self._draw(CLOSED)
        self.gate = np.s_[CENTER + arch_y + 95 : CENTER + arch_y + 117, CENTER - 100 : CENTER + 100]
        self.classes[self.gate] = WALL
        if switch_y is not None:
            h, w = SWITCH.shape[:2]
            top, left = CENTER + switch_y - h // 2, CENTER - w // 2
            self.image[top : top + h, left : left + w] = SWITCH

    def _draw(self, crop: np.ndarray) -> None:
        h, w = crop.shape[:2]
        top, left = CENTER + self.arch_y - ARCH_IN_CROP[1], CENTER - ARCH_IN_CROP[0]
        self.image[top : top + h, left : left + w] = crop

    def open_gate(self) -> None:
        self.is_open = True
        self._draw(OPEN)
        self.classes[self.gate] = FLOOR

    def add_crate_rows(self, rows: int = 3) -> None:
        """Fileiras logo depois do arco, na distância da partida."""
        for row in range(rows):
            for x in range(-80, 81, 40):
                self.add_crate(x, self.arch_y - 89 - 48 * row)

    def predict(self, frame: np.ndarray) -> np.ndarray:
        classes = super().predict(frame).copy()
        bottom = 30 if self.is_open else 117
        y1, y2 = (360 + self.arch_y + edge - round(self.y) - 80 for edge in (-57, bottom))
        scale = classes.shape[0] / 560
        classes[max(0, round(y1 * scale)) : max(0, round(y2 * scale))] = WALL
        return classes

    def move(self, dx: float, dy: float) -> None:
        super().move(dx, dy)
        if self.switch_y is not None and not self.is_open:
            if abs(self.x) <= 20 and abs(self.y + 25 - self.switch_y) <= 16:
                self.open_gate()


def read(world: World, tracker: PassageTracker, memory: ExplorationMemory) -> tuple[list, NavGrid]:
    frame = world.view()
    boxes = tracker.update(frame, memory, search_all=True)
    return boxes, VisualNavigator().grid_for(frame, [], boxes, [], world.predict(frame))[1]


BEYOND = 0.5, 130 / 720  # um ponto do chão depois do arco, que fica a 130 px do personagem


def test_grade_fechada_nao_e_passagem_e_aberta_e(screens: ScreenDetector) -> None:  # noqa: F811
    world, tracker, memory = ArchWorld(arch_y=-130), PassageTracker(screens), ExplorationMemory()
    boxes, grid = read(world, tracker, memory)
    assert boxes == []
    assert VisualNavigator().plan_to(grid, BEYOND) is None

    world.open_gate()
    boxes, grid = read(world, tracker, memory)
    assert len(boxes) == len(GRAY_ARCH.areas)
    assert VisualNavigator().plan_to(grid, BEYOND) is not None


def test_vao_encoberto_so_vale_se_ja_foi_visto_aberto(screens: ScreenDetector) -> None:  # noqa: F811
    world, memory = ArchWorld(arch_y=-130), ExplorationMemory()
    world.open_gate()
    seen, unseen = PassageTracker(screens), PassageTracker(screens)
    before, _ = read(world, seen, memory)
    sign = np.s_[CENTER - 130 + 42 : CENTER - 130 + 117, CENTER - 100 : CENTER + 100]
    world.image[sign] = (40, 120, 40)  # o dragão na frente do vão
    assert read(world, seen, memory)[0] == before != []
    assert read(world, unseen, memory)[0] == []


def test_grade_fechada_em_outro_arco_nao_herda_a_aberta(screens: ScreenDetector) -> None:  # noqa: F811
    """Na entrada há dois arcos iguais: o que o botão abre e o de trás, que nunca abre."""
    world, tracker, memory = ArchWorld(arch_y=-130), PassageTracker(screens), ExplorationMemory()
    world.open_gate()
    h, w = CLOSED.shape[:2]
    top, left = CENTER + 150 - ARCH_IN_CROP[1], CENTER - ARCH_IN_CROP[0]
    world.image[top : top + h, left : left + w] = CLOSED
    assert len(read(world, tracker, memory)[0]) == len(GRAY_ARCH.areas)


def test_pisa_no_botao_passa_pelo_arco_e_abre_os_caixotes(
    screens: ScreenDetector, clock: Clock  # noqa: F811
) -> None:
    world = ArchWorld(arch_y=-462, switch_y=-290)  # distâncias da partida
    world.add_crate_rows()
    sim = Simulation(world, screens, clock)
    assert sim.run(15, until=lambda: MicroState.BREAK_BARRIER in sim.states)
    assert world.is_open
    assert sim.run(25, until=lambda: world.y < world.arch_y - 300)


def test_sem_reconhecer_o_arco_fica_na_primeira_sala(
    screens: ScreenDetector, clock: Clock, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(PassageTracker, "KINDS", tuple(k for k in PassageTracker.KINDS if k is not GRAY_ARCH))
    world = ArchWorld(arch_y=-462, switch_y=-290)
    assert not Simulation(world, screens, clock).run(12, until=lambda: world.y < world.arch_y)
    assert world.is_open


def test_nao_empurra_a_grade_que_nao_abriu(screens: ScreenDetector, clock: Clock) -> None:  # noqa: F811
    world = ArchWorld(arch_y=-300)
    world.add_crate_rows()
    sim = Simulation(world, screens, clock)
    pushing = 0
    for _ in range(200):
        before = world.y
        sim.step()
        pushing += sim.controller.direction[1] < 0 and world.y == before
    assert sim.fsm.passages.update(world.view(), sim.fsm.odometry.memory, search_all=True) == []
    assert MicroState.BREAK_BARRIER not in sim.states
    assert pushing <= 20  # um segundo em dez
