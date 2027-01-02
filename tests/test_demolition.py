"""Barril explosivo: reconhecimento na pilha real e a sequência golpear, recuar, esperar e passar.

A sala repete as posições de uma partida: um muro em degraus separa o bot dos inimigos, e a pilha de barris fecha a
ponta de cima. O alcance do golpe, o pavio de 2,5 s e o que a explosão derruba são supostos.
"""

import math

import cv2
import numpy as np
import pytest

from src.fsm.demolition import Demolition
from src.fsm.states import MicroState
from src.vision.barriers import EXPLOSIVE, BarrierTracker
from src.vision.floor import WALL
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import make_masonry
from tests.test_barriers import CENTER, CROPS, STEP, Clock, Simulation, World, clock, screens  # noqa: F401

PILE_LEFT, PILE_TOP = 290, -155
STAIRS = [
    (235, -30, 275, 90), (155, 60, 275, 100), (155, 60, 195, 180), (75, 140, 195, 180), (75, 140, 115, 260),
    (-5, 220, 115, 260), (-5, 220, 35, 310),
]
FOES = [(150, 290), (230, 190), (310, 170), (360, 230)]


class PileWorld(World):
    FUSE_FRAMES = round(2.5 / STEP)

    def __init__(self, explodes: bool = True, chain: bool = True) -> None:
        super().__init__((-500, -135, 430, 300))
        stone = make_masonry()
        for x1, y1, x2, y2 in STAIRS:
            area = np.s_[CENTER + y1 : CENTER + y2, CENTER + x1 : CENTER + x2]
            self.image[area], self.classes[area] = stone[area], WALL
        crop = cv2.imread(str(CROPS / "pilha_de_barris.png"))
        h, w = crop.shape[:2]
        self.image[CENTER + PILE_TOP : CENTER + PILE_TOP + h, CENTER + PILE_LEFT : CENTER + PILE_LEFT + w] = crop
        self.classes[CENTER + PILE_TOP : CENTER + PILE_TOP + h, CENTER + PILE_LEFT : CENTER + 430] = WALL
        # Cada barril explosivo e a parte da pilha que ele derruba
        self.explosives = {(317, -80): (290, -135, 430, -40), (363, 24): (290, -40, 430, 85)}
        self.explodes, self.chain = explodes, chain
        self.fuses: dict[tuple[int, int], int] = {}
        self.hits: list[tuple[int, int]] = []
        self.facing = (1.0, 0.0)  # parado, continua virado para onde andou
        self.blasts: list[float] = []  # distância do personagem em cada explosão

    def view(self) -> np.ndarray:
        for barrel in list(self.fuses):
            self.fuses[barrel] -= 1
            if self.fuses[barrel] <= 0:
                self._explode(barrel)
        return super().view()

    def _explode(self, barrel: tuple[int, int]) -> None:
        del self.fuses[barrel]
        for other in list(self.explosives) if self.chain else [barrel]:
            self.open(self.explosives.pop(other))
            self.blasts.append(math.dist(other, (self.x, self.y)))

    def hit(self, direction: tuple[float, float], needed: int) -> None:
        self.facing = direction = self.facing if direction == (0.0, 0.0) else direction
        before = len(self.hits)
        self._hit_explosive(direction)
        # Sem explosivo ao alcance, quebra o que houver da pilha logo à frente
        x, y = round(self.x + 45 * direction[0]), round(self.y + 25 + 45 * direction[1])
        on_pile = PILE_LEFT <= x < 430 and PILE_TOP <= y < 85 and self.classes[CENTER + y, CENTER + x] == WALL
        if len(self.hits) == before and on_pile and self.explodes:
            self.open((max(PILE_LEFT, x - 20), max(-135, y - 24), min(430, x + 20), min(85, y + 24)))

    def _hit_explosive(self, direction: tuple[float, float]) -> None:
        for x, y in self.explosives:
            gap = min(max(self.x, x - 20), x + 20) - self.x, min(max(self.y + 25, y - 24), y + 24) - self.y - 25
            distance = math.hypot(*gap)
            if distance < 60 and gap[0] * direction[0] + gap[1] * direction[1] >= 0.5 * distance:
                self.hits.append((x, y))
                if self.explodes:
                    self.fuses.setdefault((x, y), self.FUSE_FRAMES)


def test_reconhece_so_os_barris_com_caveira(screens: ScreenDetector) -> None:  # noqa: F811
    tracker = BarrierTracker(screens, kinds=(EXPLOSIVE,))
    tracker.search(PileWorld().view(), ExplorationMemory())
    found = sorted((round(p.x), round(p.y)) for p in tracker.pieces)
    assert len(found) == 2
    assert all(math.dist(a, b) < 10 for a, b in zip(found, [(317, -80), (363, 24)]))


@pytest.mark.parametrize("chain", [True, False])
def test_explode_a_pilha_de_longe_e_passa(screens: ScreenDetector, clock: Clock, chain: bool) -> None:  # noqa: F811
    world = PileWorld(chain=chain)
    world.foes = FOES
    sim = Simulation(world, screens, clock)
    assert sim.run(40, until=lambda: len(world.blasts) == 2 and world.x > 270)
    assert min(world.blasts) >= 200
    assert sim.fsm.demolition.explosions >= 1


def test_desiste_do_barril_que_nao_explode(screens: ScreenDetector, clock: Clock) -> None:  # noqa: F811
    world = PileWorld(explodes=False)
    world.foes = FOES
    sim = Simulation(world, screens, clock)
    sim.run(50)
    assert 2 <= len(world.hits) <= 2 * Demolition.HITS * Demolition.MAX_DUDS
    assert sim.fsm.demolition.target is None and sim.fsm.demolition.explosions == 0


def test_inimigo_ao_alcance_vem_antes_do_barril(screens: ScreenDetector, clock: Clock) -> None:  # noqa: F811
    world = PileWorld()
    world.foes = [(-130, 40), *FOES]
    sim = Simulation(world, screens, clock)
    sim.run(3)
    assert MicroState.BREAK_BARRIER not in sim.states and MicroState.COMBAT in sim.states
    assert world.hits == []


def test_golpe_de_combate_perto_do_barril_afasta(screens: ScreenDetector, clock: Clock) -> None:  # noqa: F811
    world = PileWorld()
    world.x, world.y = 255.0, -85.0
    world.foes = [(290, -115)]
    sim = Simulation(world, screens, clock)
    sim.fsm.odometry.memory.world_x, sim.fsm.odometry.memory.world_y = world.x, world.y
    assert sim.run(8, until=lambda: bool(world.blasts))
    assert min(world.blasts) >= 200


def test_nao_luta_atraves_do_muro_em_degraus(screens: ScreenDetector, clock: Clock) -> None:  # noqa: F811
    """Encostado no muro, com inimigos a menos de 90 px do outro lado, ele contorna até os barris."""
    world = PileWorld()
    world.x, world.y = 130.0, 90.0
    world.foes = [(215, 140), *FOES]
    sim = Simulation(world, screens, clock)
    sim.fsm.odometry.memory.world_x, sim.fsm.odometry.memory.world_y = world.x, world.y
    assert sim.run(15, until=lambda: bool(world.hits))
    fighting = sim.states.count(MicroState.COMBAT) * STEP
    assert fighting < 2


def test_sem_modelo_de_chao_nao_explode_nada(screens: ScreenDetector) -> None:  # noqa: F811
    world, memory = PileWorld(), ExplorationMemory()
    demolition = Demolition(VisualNavigator(), screens)
    demolition._votes = 5
    navigator = demolition._navigator
    frame = world.view()
    _, grid = navigator.grid_for(frame, [], [], [], world.predict(frame))
    demolition._frames = 9
    demolition.update(frame, grid, False, memory, 1.0, 0.0)
    assert len(demolition.barrels) == 2
    assert not demolition.consider(grid, False, memory, [(0.9, 0.9)], False, 0.0)
