"""Simulação de salas com espinhos que recolhem em ciclo, com as medidas de partidas gravadas.

O chão, as placas e o estado delas entram no lugar do modelo de segmentação e dos templates. A exploração, a
espera e a travessia são as do bot. Não prova o comportamento no jogo: o cenário real varia mais do que isto.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision import stuck
from src.vision.detector import Detection
from src.vision.floor import FLOOR, SPIKES, STRIP_BOTTOM, STRIP_TOP, WALL
from src.vision.hud import HudState
from src.vision.odometry import VIEW_H, VIEW_W, CameraShift, VisualOdometry
from src.vision.spikes import SpikeTracker

HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
FRAME = np.zeros((VIEW_H, VIEW_W, 3), dtype=np.uint8)
FPS = 18
SPEED = 156.0  # mediana em linha reta nas gravações, em pixels por segundo
TRANSITION_SECONDS = 0.1  # subindo ou descendo, a placa não se parece com nenhum dos dois estados
BODY = 10  # meia largura dos pés
FEET = SpikeTracker.FEET_Y

Area = tuple[int, int, int, int]  # x1, y1, x2, y2 no mapa


@dataclass
class Room:
    floors: list[Area]
    plates: list[tuple[int, int]]
    up_seconds: float
    down_seconds: float
    start: tuple[int, int] = (0, 0)
    hidden: Callable[[float, float], bool] = lambda seconds, feet_distance: False  # algo encobre todas as placas?
    phase: float = 0.0  # em que ponto do ciclo, que começa com os espinhos para cima, a simulação começa


def row(x1: int, x2: int, y: int) -> list[tuple[int, int]]:
    """Fileira de placas de um lado ao outro de uma passagem."""
    count = math.ceil((x2 - x1) / 48)
    return [(round(x1 + (i + 0.5) * (x2 - x1) / count), y) for i in range(count)]


# Segunda partida: a única saída é um corredor no alto à esquerda, com duas fileiras e um vão entre elas. À
# direita dele há uma área que se vê por cima do muro, mas a que só se chega depois de cruzar.
TWO_ROWS = Room(
    floors=[
        (-140, -970, 260, -420), (-40, -420, 140, 130), (-215, -1560, -65, -920),
        (-215, -1560, 560, -1440), (440, -1440, 560, -1090), (20, -1280, 560, -1090),
    ],
    plates=row(-215, -65, -1050) + row(-215, -65, -1240),
    up_seconds=1.7, down_seconds=1.3, start=(50, -400),
)
# Primeira partida: corredor até uma antessala com uma abertura estreita à direita, que dá em uma faixa de
# 200 px de placas. À esquerda há uma sala que só se vê por cima do muro.
LONG_STRIP = Room(
    floors=[
        (-110, -1110, 50, 60), (-110, -1110, 130, -1070), (130, -1150, 240, -1050),
        (130, -1700, 240, -1150), (-700, -1400, -220, -1080),
    ],
    plates=[(x, y) for y in range(-1327, -1150, 40) for x in (161, 209)],
    up_seconds=3.3, down_seconds=2.8, start=(-24, -700),
)
# Uma fileira só, no fim de um corredor
SINGLE_ROW = Room(
    floors=[(-120, -300, 120, 140), (-75, -900, 75, -300)], plates=row(-75, 75, -420), up_seconds=2.0, down_seconds=2.0,
)

# Sala gravada em que os espinhos nunca recolhem: colunas de placas com vãos nas pontas, a contornar em zigue-zague
FIXED_COLUMNS = Room(
    floors=[(960, -860, 1520, -340), (1520, -460, 1900, -360)],
    plates=[
        *((1081, y) for y in range(-668, -340, 40)), *((1241, y) for y in range(-850, -500, 40)),
        *((1401, y) for y in range(-666, -340, 40)),
    ],
    up_seconds=10_000.0, down_seconds=1.0, start=(1010, -460),
)

# Posições do personagem em cada partida, a cada WALK_STEP segundos, até ele ir embora dos espinhos
WALK_STEP = 0.5
LONG_STRIP_WALK = [
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, -29), (-2, -96), (-1, -173), (0, -255), (-1, -341), (1, -357), (0, -305), (1, -367), (0, -319), (1, -398), (5, -368), (6, -311), (4, -348), (6, -305), (5, -329),
    (8, -244), (-27, -178), (-19, -205), (-15, -285), (-14, -363), (-15, -285), (-14, -261), (-15, -342), (-13, -419), (34, -481), (2, -457), (-39, -505), (-41, -454), (-35, -520), (-37, -600), (-32, -672), (-30, -747),
    (-20, -814), (-24, -893), (-25, -969), (2, -1044), (-19, -1057), (-26, -1004), (-41, -1029), (-35, -995),
    (-26, -1025), (-42, -1036), (-46, -1025), (-24, -995), (24, -1036), (91, -1090), (40, -1100), (-29, -1087),
    (-9, -1105), (-32, -1088), (-22, -1110), (-67, -1112), (-86, -1105), (-89, -1102), (-82, -1112), (-34, -1112), (-34, -1112), (-34, -1112), (15, -1114), (-33, -1115), (-85, -1115), (-31, -1115), (-12, -1115),
    (76, -1112), (118, -1093), (123, -1091), (134, -1087), (142, -1095), (163, -1108), (149, -1106), (77, -1108), (17, -1078), (18, -1001),
]
TWO_ROWS_WALK = [
    (0, 0), (-1, -35), (0, -118), (-2, -192), (-2, -270), (-4, -348), (-12, -416), (-8, -496), (2, -517), (-15, -535), (-16, -588), (-27, -598), (-36, -630), (-9, -655), (45, -700), (107, -743), (168, -797), (135, -809),
    (112, -831), (110, -868), (89, -934), (44, -953), (-36, -946), (-98, -978), (-96, -981), (-28, -938), (33, -884), (88, -836), (120, -751), (144, -674), (176, -655), (163, -742), (130, -803), (69, -860), (13, -914),
    (-35, -946), (-77, -854), (-77, -773), (-75, -688), (-61, -663), (-58, -761), (-32, -832), (-73, -887),
    (-94, -953), (-63, -974), (-115, -1005), (-77, -956), (-102, -981), (-62, -942), (-73, -955), (-119, -983),
    (-105, -949), (-103, -950), (-132, -972), (-145, -1023), (-99, -976), (-38, -918), (37, -883), (93, -827),
    (144, -768), (130, -725), (135, -673),
]


@dataclass
class Result:
    x: float
    y: float
    seconds: float
    hurt_seconds: float = 0.0  # em cima de uma placa com os espinhos para cima
    still_seconds: float = 0.0  # parado em cima de uma placa
    states: set[MicroState] = field(default_factory=set)
    path: list[tuple[float, float]] = field(default_factory=list)
    fsm: Any = None


class SpikeWorld:
    """Faz os papéis do modelo de chão, dos templates, do detector e da câmera."""

    def __init__(self, room: Room, enemies: list[tuple[int, int]] | None = None) -> None:
        self.room = room
        self.x, self.y = map(float, room.start)
        self.now = 100.0
        self.enemies = enemies or []
        areas = [*room.floors, (room.start[0], room.start[1], room.start[0], room.start[1])]
        self.left, self.top = min(a[0] for a in areas) - 800, min(a[1] for a in areas) - 500
        right, bottom = max(a[2] for a in areas) + 800, max(a[3] for a in areas) + 500
        self.classes = np.full(((bottom - self.top) // 4, (right - self.left) // 4), WALL, dtype=np.uint8)
        for area in room.floors:
            self._fill(area, FLOOR)
        for x, y in room.plates:
            self._fill((x - 24, y - 20, x + 24, y + 20), SPIKES, only=FLOOR)

    def _fill(self, area: Area, value: int, only: int | None = None) -> None:
        x1, x2 = ((x - self.left) // 4 for x in (area[0], area[2]))
        y1, y2 = ((y - self.top) // 4 for y in (area[1], area[3]))
        part = self.classes[y1:y2, x1:x2]
        part[slice(None) if only is None else part == only] = value

    def state(self) -> str:
        phase = (self.now - 100.0 + self.room.phase) % (self.room.up_seconds + self.room.down_seconds)
        down = phase >= self.room.up_seconds
        since = phase - self.room.up_seconds if down else phase
        return "moving" if since < TRANSITION_SECONDS else "down" if down else "up"

    # Modelo de chão
    def predict(self, frame: np.ndarray) -> np.ndarray:
        cols = ((self.x - VIEW_W / 2 + (np.arange(320) + 0.5) * 4 - self.left) // 4).astype(int)
        strip = (STRIP_BOTTOM - STRIP_TOP) * VIEW_H
        rows = ((self.y - VIEW_H / 2 + STRIP_TOP * VIEW_H + (np.arange(144) + 0.5) * strip / 144 - self.top) // 4)
        rows = np.clip(rows.astype(int), 0, self.classes.shape[0] - 1)
        return self.classes[np.ix_(rows, np.clip(cols, 0, self.classes.shape[1] - 1))]

    # Templates
    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[float, float, float]]:
        shown = {"down": SpikeTracker.DOWN, "up": SpikeTracker.UP}.get(self.state())
        if name != shown:
            return []
        rise = SpikeTracker.UP_OFFSET if name == SpikeTracker.UP else 0
        return [(x, y - rise, 0.9) for x, y in self._visible() if 60 < y < 660 and 24 < x < VIEW_W - 24]

    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float:
        if name not in (SpikeTracker.DOWN, SpikeTracker.UP):
            return -1.0
        shown = {"down": SpikeTracker.DOWN, "up": SpikeTracker.UP}.get(self.state())
        y = center[1] + (SpikeTracker.UP_OFFSET if name == SpikeTracker.UP else 0)
        near = any(math.dist((px, py), (center[0], y)) <= radius + 4 for px, py in self._visible())
        return 0.9 if near and name == shown else 0.2

    def _visible(self) -> list[tuple[float, float]]:
        """Placas na tela que o corpo e o nome do personagem não encobrem."""
        near = min((math.dist((self.x, self.y + FEET), plate) for plate in self.room.plates), default=math.inf)
        if self.room.hidden(self.now - 100.0, near):
            return []
        placed = [(VIEW_W / 2 + x - self.x, VIEW_H / 2 + y - self.y) for x, y in self.room.plates]
        return [(x, y) for x, y in placed if not (abs(x - 640) < 75 and -65 < y - 360 < 55)]

    # Detector
    def detect(self, frame: np.ndarray) -> list[Detection]:
        found = []
        for ex, ey in self.enemies:
            x, y = round(VIEW_W / 2 + ex - self.x), round(VIEW_H / 2 + ey - self.y)
            if 30 < x < VIEW_W - 30 and 110 < y < 620:
                found.append(Detection("enemy", 0.9, x - 25, y - 30, x + 25, y + 30))
        return found

    def is_floor(self, x: float, y: float) -> bool:
        return all(
            any(x1 <= px <= x2 and y1 <= py <= y2 for x1, y1, x2, y2 in self.room.floors)
            for px in (x - BODY, x + BODY) for py in (y - 4, y + 4)
        )

    def walk(self, direction: tuple[float, float]) -> tuple[float, float]:
        """Anda um frame, deslizando na parede. Devolve o deslocamento."""
        norm = math.hypot(*direction) or 1.0
        dx, dy = (v / norm * SPEED / FPS for v in direction)
        if not self.is_floor(self.x + dx, self.y + FEET):
            dx = 0.0
        if not self.is_floor(self.x + dx, self.y + dy + FEET):
            dy = 0.0
        self.x, self.y = self.x + dx, self.y + dy
        return dx, dy

    def on_plate(self) -> bool:
        return any(abs(self.x - x) <= 24 and abs(self.y + FEET - y) <= 20 for x, y in self.room.plates)


def simulate(
    room: Room,
    monkeypatch: pytest.MonkeyPatch,
    seconds: float,
    until: Any = lambda world: False,
    enemies: list[tuple[int, int]] | None = None,
    each: Any = None,
    walk: list[tuple[int, int]] | None = None,
) -> Result:
    """Roda o bot na sala até until(world) ou o tempo acabar. each(world, fsm) é chamado a cada frame.

    Com walk, ele antes é levado por essas posições gravadas, sem que as decisões dele contem.
    """
    world = SpikeWorld(room, enemies)
    if walk:
        world.x, world.y = map(float, walk[0])
    for module in (micro, stuck):
        monkeypatch.setattr(module.time, "monotonic", lambda: world.now)
    config = load_config()
    config["stuck_recorder"] = config["frame_collector"] = {"enabled": False}
    controller = InputController(config["controls"], dry_run=True)
    fsm = MicroFSM(config, world, controller, world, floor_segmenter=world)  # type: ignore[arg-type]
    memory = fsm.odometry.memory
    memory.world_x, memory.world_y = world.x, world.y
    step = [0.0, 0.0]

    def update(frame: np.ndarray) -> CameraShift:
        memory.move(*step)
        return CameraShift(-step[0] / VisualOdometry.SCALE_X, -step[1] / VisualOdometry.SCALE_Y, 1.0)

    fsm.odometry.update = update  # type: ignore[method-assign]
    for index in range(round((len(walk or ()) - 1) * WALK_STEP * FPS)):
        assert walk is not None
        fsm.step(FRAME, HUD)
        done = (index + 1) / FPS / WALK_STEP
        (x1, y1), (x2, y2) = walk[int(done)], walk[min(int(done) + 1, len(walk) - 1)]
        x, y = x1 + (x2 - x1) * (done % 1), y1 + (y2 - y1) * (done % 1)
        step[:] = x - world.x, y - world.y
        world.x, world.y = x, y
        world.now += 1 / FPS
    began = world.now
    result = Result(world.x, world.y, 0.0, fsm=fsm)
    for frame in range(round(seconds * FPS)):
        fsm.step(FRAME, HUD)
        result.states.add(fsm.state)
        step[:] = world.walk(controller.direction)
        if world.on_plate():
            result.hurt_seconds += (world.state() == "up") / FPS
            result.still_seconds += (step == [0.0, 0.0]) / FPS
        result.path.append((world.x, world.y))
        if each is not None:
            each(world, fsm)
        world.now += 1 / FPS
        if until(world):
            break
    result.x, result.y, result.seconds = world.x, world.y, world.now - began
    return result
