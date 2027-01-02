"""Barreiras de caixotes e barris: reconhecimento em recortes reais e travessia em um corredor simulado.

O corredor usa os recortes de partidas reais, mas o chão em volta, as classes do modelo e o que o golpe quebra
são simulados. Isto cobre as decisões do bot, e não o alcance do golpe nem a física do jogo.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import BARRIER_MAX_HITS, MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision import stuck
from src.vision.barriers import BarrierTracker
from src.vision.detector import Detection
from src.vision.floor import FLOOR, WALL
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from tests.scenes import camera_view, make_floor, make_masonry, make_world

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "tests" / "data" / "barriers"
CRATE = cv2.imread(str(ROOT / "assets" / "templates" / "crate.png"))
BARREL = cv2.imread(str(ROOT / "assets" / "templates" / "barrel.png"))
HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
STEP = 0.05
CENTER = 1500  # o personagem começa no centro do mundo, e as posições abaixo são relativas a ele


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(ROOT / "assets" / "templates")


class Clock:
    now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(micro, "time", fake)
    monkeypatch.setattr(stuck, "time", fake)
    return fake


class World:
    """Corredor com caixotes. Faz o papel da tela, do modelo de chão e do jogo."""

    def __init__(self, corridor: tuple[int, int, int, int]) -> None:
        self.image = make_masonry()
        self.plain = make_floor(make_world())
        self.classes = np.full(self.image.shape[:2], WALL, np.uint8)
        self.x = self.y = 0.0
        self.crates: dict[tuple[int, int], int] = {}
        self.enemies: list[Detection] = []
        self.foes: list[tuple[int, int]] = []  # inimigos parados em um ponto do mundo
        self.open(corridor)

    def open(self, area: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = (v + CENTER for v in area)
        self.image[y1:y2, x1:x2] = self.plain[y1:y2, x1:x2]
        self.classes[y1:y2, x1:x2] = FLOOR

    def add_crate(self, x: int, y: int, draw: bool = True) -> None:
        self.crates[x, y] = 0
        area = np.s_[CENTER + y - 24 : CENTER + y + 24, CENTER + x - 20 : CENTER + x + 20]
        self.classes[area] = WALL
        if draw:
            self.image[area] = CRATE

    def paste_real_rows(self, name: str, left: int, top: int, piece: np.ndarray = CRATE) -> int:
        """Cola o recorte de uma partida, com as peças no lugar em que aparecem nele. Devolve quantas são."""
        crop = cv2.imread(str(CROPS / name))
        h, w = crop.shape[:2]
        self.image[CENTER + top : CENTER + top + h, CENTER + left : CENTER + left + w] = crop
        before, (piece_h, piece_w) = len(self.crates), piece.shape[:2]
        scores = cv2.matchTemplate(crop, piece, cv2.TM_CCOEFF_NORMED)
        while (best := cv2.minMaxLoc(scores))[1] >= 0.5:
            x, y = best[3]
            scores[max(0, y - 15) : y + 16, max(0, x - 15) : x + 16] = -1
            self.add_crate(left + x + piece_w // 2, top + y + piece_h // 2, draw=False)
        return len(self.crates) - before

    def predict(self, frame: np.ndarray) -> np.ndarray:
        strip = camera_view(self.classes, round(self.x), round(self.y))[80:640]
        return cv2.resize(strip, (320, 144), interpolation=cv2.INTER_NEAREST)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        placed = [(640 + x - round(self.x), 360 + y - round(self.y)) for x, y in self.foes]
        return self.enemies + [
            Detection("enemy", 0.9, x - 20, y - 30, x + 20, y + 30)
            for x, y in placed if 20 < x < 1260 and 110 < y < 610
        ]

    def view(self) -> np.ndarray:
        frame = camera_view(self.image, round(self.x), round(self.y))
        # Corpo e nome, que encobrem os caixotes quando ele encosta
        cv2.ellipse(frame, (640, 345), (22, 40), 0, 0, 360, (90, 30, 90), -1)
        cv2.putText(frame, "player name", (575, 296), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 230), 2)
        return frame

    def move(self, dx: float, dy: float) -> None:
        for step_x, step_y in ((dx, 0.0), (0.0, dy)):  # um eixo por vez, para deslizar rente às paredes
            x, y = self.x + step_x, self.y + step_y
            left, top = round(CENTER + x - 14), round(CENTER + y + 19)
            feet = self.classes[top : top + 12, left : left + 28]
            if (feet != WALL).all():
                self.x, self.y = x, y

    def hit(self, direction: tuple[float, float], needed: int) -> None:
        """O golpe acerta um caixote só, o mais próximo na direção em que ele está virado."""
        reachable = []
        for x, y in self.crates:
            gap = min(max(self.x, x - 20), x + 20) - self.x, min(max(self.y + 25, y - 24), y + 24) - self.y - 25
            distance = math.hypot(*gap)
            if distance < 50 and gap[0] * direction[0] + gap[1] * direction[1] >= 0.7 * distance:
                reachable.append((distance, (x, y)))
        if reachable:
            crate = min(reachable)[1]
            self.crates[crate] += 1
            if self.crates[crate] >= needed:
                del self.crates[crate]
                self.open((crate[0] - 20, crate[1] - 24, crate[0] + 20, crate[1] + 24))


class Simulation:
    def __init__(self, world: World, screens: ScreenDetector, clock: Clock, hits_needed: int = 2) -> None:
        config = load_config()
        config["stuck_recorder"]["enabled"] = config["frame_collector"]["enabled"] = False
        self.world, self.clock, self.hits_needed = world, clock, hits_needed
        self.controller = InputController(config["controls"], dry_run=True)
        self.taps: list[str] = []
        self.controller.tap = lambda key: self.taps.append(key) or True  # type: ignore[method-assign,func-returns-value]
        self.fsm = MicroFSM(config, world, self.controller, screens, floor_segmenter=world)  # type: ignore[arg-type]
        self.states: list[MicroState] = []

    def step(self) -> None:
        self.taps.clear()
        self.fsm.step(self.world.view(), HUD)
        self.states.append(self.fsm.state)
        dx, dy = self.controller.direction
        if "weapon_1" in self.taps:
            self.world.hit((dx, dy), self.hits_needed)
        self.world.move(7.5 * dx, 7.5 * dy)
        self.clock.now += STEP

    def run(self, seconds: float, until=lambda: False) -> bool:
        for _ in range(round(seconds / STEP)):
            self.step()
            if until():
                return True
        return False

    @property
    def breaking_seconds(self) -> float:
        return self.states.count(MicroState.BREAK_BARRIER) * STEP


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


@pytest.mark.parametrize("hits_needed", [1, 2])
@pytest.mark.parametrize("name, left, top", [
    ("fileiras_coladas.png", -108, -320), ("fileiras_separadas.png", -140, -440),
])
def test_abre_as_barreiras_reais_e_segue(
    screens: ScreenDetector, clock: Clock, name: str, left: int, top: int, hits_needed: int
) -> None:
    world = World((-100, -1100, 100, 100))
    assert world.paste_real_rows(name, left, top) >= 9
    sim = Simulation(world, screens, clock, hits_needed)
    assert sim.run(15, until=lambda: world.y < top - 80)
    assert MicroState.BREAK_BARRIER in sim.states


def test_sem_reconhecer_a_barreira_fica_preso(
    screens: ScreenDetector, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(BarrierTracker, "KINDS", ())
    world = World((-100, -1100, 100, 100))
    world.paste_real_rows("fileiras_coladas.png", -108, -320)
    assert not Simulation(world, screens, clock, hits_needed=99).run(8, until=lambda: world.y < -400)


def test_abre_barreira_ao_lado(screens: ScreenDetector, clock: Clock) -> None:
    world = World((-100, -100, 1100, 100))
    for y in range(-80, 101, 40):
        world.add_crate(420, y)
    assert Simulation(world, screens, clock).run(15, until=lambda: world.x > 500)


def test_desiste_se_nada_quebra(screens: ScreenDetector, clock: Clock) -> None:
    world = World((-100, -1100, 100, 100))
    world.paste_real_rows("fileiras_coladas.png", -108, -320)
    sim = Simulation(world, screens, clock, hits_needed=10_000)
    sim.run(15)
    assert sim.fsm._barriers_failed == 1 and sim.fsm._barriers_opened == 0
    assert sum(world.crates.values()) <= BARRIER_MAX_HITS + 3  # mais os do destravamento, que também golpeia
    assert sim.states[-1] != MicroState.BREAK_BARRIER


def test_ignora_caixotes_com_saida_livre(screens: ScreenDetector, clock: Clock) -> None:
    world = World((-100, -1100, 100, 100))
    for x in (-80, -40):
        world.add_crate(x, -250)
    sim = Simulation(world, screens, clock)
    assert sim.run(10, until=lambda: world.y < -400)
    assert MicroState.BREAK_BARRIER not in sim.states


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


def test_inimigo_ao_alcance_interrompe_a_quebra(screens: ScreenDetector, clock: Clock) -> None:
    world = World((-100, -1100, 100, 100))
    world.paste_real_rows("fileiras_coladas.png", -108, -320)
    sim = Simulation(world, screens, clock, hits_needed=2)
    assert sim.run(10, until=lambda: any(world.crates.values()))
    world.enemies = [Detection("enemy", 0.9, 690, 340, 730, 400)]
    sim.run(0.5)
    assert sim.states[-1] == MicroState.COMBAT
    world.enemies = []
    assert sim.run(10, until=lambda: world.y < -400)  # depois da luta, termina de abrir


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


def standing_barrier(shift: int = 0) -> World:
    """Sala da terceira partida: a única saída é à esquerda, fechada por duas colunas de caixotes."""
    world = World((-100, -100, 100, 112))
    world.open((-900, -100, -100, 112))
    assert world.paste_real_rows("fileiras_em_pe.png", -210 + shift, -102) >= 9
    return world


@pytest.mark.parametrize("shift", range(0, 20, 4))
def test_acha_a_passagem_em_uma_barreira_em_pe(screens: ScreenDetector, shift: int) -> None:
    """Com a borda dos caixotes no meio de uma célula, sobrava ao lado uma coluna que fechava o vão."""
    world = standing_barrier(shift)
    memory, tracker, navigator = ExplorationMemory(), BarrierTracker(screens), VisualNavigator()
    frame = world.view()
    tracker.search(frame, memory)
    _, grid = navigator.grid_for(frame, [], [], [], world.predict(frame))
    goal = navigator.find_breach(grid, [p.box(memory) for p in tracker.pieces], True, memory)
    assert goal is not None and goal[0] < -200


def test_barreira_a_vista_vem_antes_de_voltar(screens: ScreenDetector, clock: Clock) -> None:
    world = standing_barrier()
    world.open((-100, -100, 100, 700))
    sim = Simulation(world, screens, clock)
    memory = sim.fsm.odometry.memory
    for y in range(600, -1, -20):  # subiu até a sala, e deixou uma saída por ver no começo do caminho
        memory.world_y = float(y)
        memory.move(0.0, 0.0)
        if y == 500:
            for _ in range(20):
                memory.trail.walk_to(0.0, 500.0)
                memory.trail.note_frontiers({(5, 6)}, behind_hazard=False)
    assert sim.run(15, until=lambda: world.x < -300)


def test_volta_a_barreira_que_ficou_para_tras(screens: ScreenDetector, clock: Clock) -> None:
    world = standing_barrier()
    world.open((-100, -700, 100, 100))  # corredor sem saída, que ele explora primeiro
    sim = Simulation(world, screens, clock)
    assert sim.run(12, until=lambda: world.y < -350)
    assert MicroState.BREAK_BARRIER not in sim.states
    assert sim.run(25, until=lambda: world.x < -300)


def test_desiste_da_barreira_pendente_que_nao_abre(screens: ScreenDetector, clock: Clock) -> None:
    world = standing_barrier()
    world.open((-100, -700, 100, 100))
    sim = Simulation(world, screens, clock, hits_needed=10_000)
    sim.run(50)  # vê a barreira, volta a ela, desiste e só tenta de novo depois da espera
    assert 1 <= sim.fsm._barriers_failed <= 2
    assert sim.breaking_seconds < 15


def test_quebra_a_barreira_entre_ele_e_os_inimigos(screens: ScreenDetector, clock: Clock) -> None:
    world = standing_barrier()
    world.foes = [(-330, -20), (-400, 40)]
    sim = Simulation(world, screens, clock)
    assert sim.run(10, until=lambda: world.x < -200)
    assert MicroState.BREAK_BARRIER in sim.states
    assert sim.states.count(MicroState.CHASE) * STEP < 2


def test_inimigo_com_caminho_livre_vem_antes_da_barreira(screens: ScreenDetector, clock: Clock) -> None:
    world = standing_barrier()
    world.open((-100, -400, 100, 100))
    world.foes = [(-330, -20), (0, -230)]
    sim = Simulation(world, screens, clock)
    sim.run(1.5)
    assert MicroState.BREAK_BARRIER not in sim.states and sim.states[-1] in (MicroState.CHASE, MicroState.COMBAT)


def test_peca_encoberta_por_inimigo_continua_guardada(screens: ScreenDetector) -> None:
    world = World((-300, -300, 300, 300))
    world.add_crate(0, -200)
    memory, tracker = ExplorationMemory(), BarrierTracker(screens)
    frame = world.view()
    tracker.search(frame, memory)
    frame[130:190, 610:670] = 90
    tracker.search(frame, memory, still_there=lambda box: True)
    assert len(tracker.pieces) == 1
    tracker.search(frame, memory, still_there=lambda box: False)
    assert tracker.pieces == []


def barrel_column(world: World, left: int, top: int) -> None:
    """A coluna de barris em zigue-zague da quarta partida. Do último, atrás do muro, só aparece a tampa."""
    assert world.paste_real_rows("barris_em_pe.png", left, top, BARREL) == 4
    x1, y1 = CENTER + left + 8, CENTER + top + 168
    world.classes[y1 : y1 + 30, x1 : x1 + 40] = WALL


def test_reconhece_a_coluna_de_barris(screens: ScreenDetector) -> None:
    world = World((-900, -100, 100, 84))
    barrel_column(world, -300, -102)
    memory, tracker, navigator = ExplorationMemory(), BarrierTracker(screens), VisualNavigator()
    frame = world.view()
    tracker.search(frame, memory)
    assert [piece.kind.template for piece in tracker.pieces] == ["barrel"] * 4
    _, grid = navigator.grid_for(frame, [], [], [], world.predict(frame))
    goal = navigator.find_breach(grid, [p.box(memory) for p in tracker.pieces], True, memory)
    assert goal is not None and goal[0] < -300


def test_ignora_barril_com_caveira(screens: ScreenDetector) -> None:
    """Parece explosivo: não é peça para golpear de perto."""
    frame = camera_view(make_floor(make_world()), 0, 0)
    crop = cv2.imread(str(CROPS / "barril_com_caveira.png"))
    frame[200 : 200 + crop.shape[0], 300 : 300 + crop.shape[1]] = crop
    tracker = BarrierTracker(screens)
    tracker.search(frame, ExplorationMemory())
    assert tracker.pieces == []


def test_ignora_barris_encostados_na_parede(screens: ScreenDetector) -> None:
    world = World((-300, -200, 300, 200))
    for x in range(-260, 260, 40):
        world.add_crate(x, -176, draw=False)
        world.image[CENTER - 198 : CENTER - 154, CENTER + x - 17 : CENTER + x + 17] = BARREL
    memory, tracker, navigator = ExplorationMemory(), BarrierTracker(screens), VisualNavigator()
    frame = world.view()
    tracker.search(frame, memory)
    assert len(tracker.pieces) == 13
    _, grid = navigator.grid_for(frame, [], [], [], world.predict(frame))
    assert navigator.find_breach(grid, [p.box(memory) for p in tracker.pieces], True, memory) is None


def fourth_run() -> World:
    """Fileira de caixotes, coluna de caixotes e coluna de barris, na ordem e nas distâncias da quarta partida."""
    world = World((-100, -530, 100, 100))
    world.open((-1100, -530, -100, -318))
    world.paste_real_rows("fileiras_coladas.png", -108, -320)
    world.paste_real_rows("fileiras_em_pe.png", -210, -532)
    barrel_column(world, -395, -520)
    return world


@pytest.mark.parametrize("hits_needed", [1, 2])
def test_abre_caixotes_e_barris_em_sequencia(screens: ScreenDetector, clock: Clock, hits_needed: int) -> None:
    world = fourth_run()
    sim = Simulation(world, screens, clock, hits_needed)
    assert sim.run(25, until=lambda: world.x < -500)
    assert sim.fsm._barriers_opened >= 3 and sim.fsm._barriers_failed == 0


def test_desiste_dos_barris_que_nao_quebram(screens: ScreenDetector, clock: Clock) -> None:
    world = World((-900, -100, 100, 84))
    barrel_column(world, -300, -102)
    sim = Simulation(world, screens, clock, hits_needed=10_000)
    sim.run(20)
    assert sim.fsm._barriers_failed == 1
    assert sim.breaking_seconds < 10 and sim.states[-1] != MicroState.BREAK_BARRIER
