"""Simulação do trecho final de uma partida gravada, em que o bot viu o portão por trás e foi embora.

As salas vêm do modelo de chão passado nas imagens da partida. Ninguém viu por onde se entra na sala do portão, então as
duas continuações são hipóteses. Não prova o comportamento no jogo.
"""

import math
from typing import Any

import numpy as np
import pytest

from src.fsm.micro import MicroFSM
from src.vision.detector import Detection
from src.vision.exit_gate import ExitGate
from src.vision.floor import EXIT_GATE
from src.vision.odometry import VIEW_H, VIEW_W
from tests import spike_rooms
from tests.spike_rooms import FPS, Area, Result, Room, SpikeWorld

NOSE = (2325, -1285)  # nariz da caveira, na mediana das 18 vezes em que foi reconhecido
FRONT = (NOSE[0], NOSE[1] + ExitGate.FRONT_BELOW)
INSIDE_Y = NOSE[1] + ExitGate.THRESHOLD_BELOW + 5  # acima disto ele passou pelo portão

SEEN: list[Area] = [
    (600, -1140, 1480, -1020), (1480, -1130, 1600, -990),  # corredor por onde ele chegou
    (1600, -1320, 2020, -840),  # sala ao lado da do portão. A parte de baixo nunca foi visitada
    (1760, -1700, 1890, -1320), (1720, -1660, 2170, -1540), (2130, -1660, 2220, -1400),
    (2130, -1510, 2480, -1400),  # corredor logo atrás do portão
    (2310, -1960, 2480, -1400), (2080, -2500, 2560, -1960),  # subida e sala em que ele morreu
    (2130, -1130, 2440, -900), (2250, -1170, 2400, -1130),  # sala do portão e o recuo dele
]
# Entrada por baixo, a partir da sala em que ele já estava
NEAR_WAY = Room(floors=[*SEEN, (1900, -900, 2200, -840), (2130, -920, 2200, -840)], plates=[], up_seconds=1, down_seconds=1)
# A sala ao lado não tem saída: só se chega dando a volta pela sala do norte
FAR_WAY = Room(
    floors=[*SEEN, (2560, -2300, 2900, -2180), (2780, -2300, 2900, -900), (2440, -1040, 2900, -920)],
    plates=[], up_seconds=1, down_seconds=1,
)
# Nada leva ao portão, e a única área nova fica depois da sala do norte
NO_WAY = Room(
    floors=[*SEEN, (2560, -2300, 3600, -2180)], plates=[], up_seconds=1, down_seconds=1,
)

# Posições dele a cada meio segundo, dos 30 s aos 54 s, pouco antes de ir embora
GATE_WALK = [
    (795, -1113), (847, -1099), (915, -1100), (1006, -1098), (1084, -1097), (1106, -1107), (1121, -1084),
    (1135, -1083), (1204, -1081), (1286, -1081), (1334, -1083), (1401, -1087), (1465, -1092), (1540, -1138),
    (1567, -1116), (1579, -1121), (1609, -1151), (1630, -1165), (1676, -1214), (1720, -1247), (1763, -1270),
    (1786, -1254), (1771, -1261), (1781, -1270), (1786, -1292), (1739, -1322), (1780, -1339), (1793, -1420),
    (1813, -1467), (1826, -1516), (1859, -1578), (1926, -1554), (1969, -1554), (1935, -1557), (1967, -1590),
    (2030, -1650), (2078, -1654), (2102, -1672), (2083, -1648), (2060, -1621), (2028, -1615), (1980, -1596),
    (1910, -1585), (1890, -1558), (1856, -1524), (1835, -1506), (1857, -1555), (1844, -1527), (1822, -1505),
]


class GateWorld(SpikeWorld):
    """O portão entra no lugar do template. Com closed, a grade não deixa passar."""

    def __init__(self, room: Room, enemies: list[tuple[int, int]] | None = None, closed: bool = False) -> None:
        super().__init__(room, enemies)
        self.closed = closed
        self._fill((NOSE[0] - 90, NOSE[1] - 10, NOSE[0] + 90, NOSE[1] + 115), EXIT_GATE)

    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[float, float, float]]:
        x, y = VIEW_W / 2 + NOSE[0] - self.x, VIEW_H / 2 + NOSE[1] - self.y
        if name != ExitGate.TEMPLATE or not (40 < x < VIEW_W - 40 and 110 < y < 610):
            return []
        return [(x, y, 0.9)]

    def is_floor(self, x: float, y: float) -> bool:
        inside = abs(x - NOSE[0]) < 60 and INSIDE_Y - 60 < y < NOSE[1] + 120
        return super().is_floor(x, y) or (inside and not self.closed)


def simulate_gate(
    room: Room, monkeypatch: pytest.MonkeyPatch, seconds: float, closed: bool = False, **options: Any
) -> Result:
    monkeypatch.setattr(spike_rooms, "SpikeWorld", lambda room, enemies: GateWorld(room, enemies, closed))
    return spike_rooms.simulate(room, monkeypatch, seconds, **options)


def through_gate(world: SpikeWorld) -> bool:
    return INSIDE_Y - 60 < world.y < INSIDE_Y and abs(world.x - NOSE[0]) < 60


class Fight:
    """Inimigos que andam até o personagem quando o veem e caem depois de alguns golpes."""

    REACH, SIGHT, SPEED = 140, 420, 90

    def __init__(self, hits: int, moves: bool = True, sight: float = SIGHT) -> None:
        self.hits, self.moves, self.sight = hits, moves, sight
        self.fought_at: list[float] = []
        self._last = 0.0

    def __call__(self, world: Any, fsm: MicroFSM) -> None:
        attacked, self._last = fsm._next_attack_at > self._last, max(self._last, fsm._next_attack_at)
        if not world.enemies:
            return
        x, y = world.enemies[0]
        distance = math.dist((x, y), (world.x, world.y))
        if attacked and distance <= self.REACH:
            self.hits -= 1
            self.fought_at.append(world.now)
            if self.hits <= 0:
                world.enemies.pop(0)
                world.closed = False  # o chefe morreu
        elif self.moves and 60 < distance < self.sight:
            step = self.SPEED / FPS / distance
            moved = x + (world.x - x) * step, y + (world.y - y) * step
            if world.is_floor(*moved):
                world.enemies[0] = moved
