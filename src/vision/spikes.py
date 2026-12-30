"""Armadilhas de espinhos: placas no chão que só podem ser pisadas com os espinhos recolhidos.

O contorno da placa é tão forte quanto o de um muro, e uma fileira delas fecharia o caminho para o A*.
Aqui a placa conta como chão, e quem impede o passo com os espinhos para cima é o blocks().
"""

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 em pixels do frame
Match = tuple[float, float, float]  # centro x, centro y (na tela 1280x720) e semelhança


class TrapMatcher(Protocol):
    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[Match]: ...

    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float: ...


@dataclass
class SpikeTrap:
    """Placa em coordenadas do mapa. Desconhecida até ser vista recolhida, portanto perigosa."""

    x: float
    y: float
    down_at: float = -math.inf  # última vez em que foi vista com os espinhos recolhidos
    down_since: float = -math.inf  # início da sequência atual de leituras com eles recolhidos
    seen_up: bool = False
    safe_until: float = -math.inf  # travessia já liberada até este instante
    misses: int = 0


class SpikeTracker:
    """Localiza as placas, guarda a posição delas no mapa e lê o estado de cada uma a cada frame."""

    DOWN, UP = "spike_trap_down", "spike_trap_up"
    # Metade da placa, e quanto o centro do template com espinhos fica acima do centro dela
    HALF_W, HALF_H = 24, 20
    UP_OFFSET = 10
    FIND_THRESHOLD = 0.6
    # O template recolhido marca até 0.79 em uma placa com espinhos, então o limiar não basta: precisa
    # também ganhar do outro template com folga. Em prints reais a folga é de 0.3 ou mais.
    DOWN_THRESHOLD, DOWN_MARGIN = 0.80, 0.20
    # Por quanto tempo vale a última leitura quando algo encobre a placa por alguns frames
    DOWN_VALID_SECONDS = 0.3
    # Placa que sobe e desce: só começa a atravessar logo depois de ela recolher, para ter a janela
    # inteira. Se está recolhida há muito tempo, parou de alternar.
    FRESH_SECONDS, SETTLED_SECONDS = 0.7, 5.0
    # Duração de uma travessia liberada. Durante ela o corpo encobre a placa e não dá para reler o
    # estado, mas ver os espinhos subirem cancela na hora.
    CROSSING_SECONDS = 1.5
    SEARCH_INTERVAL_FRAMES = 5
    SAME_TRAP_RADIUS = 20
    MAX_MISSES = 4
    STATE_RADIUS = 300  # só lê o estado das placas perto do personagem

    # Os pés ficam abaixo do centro da tela. Folga em volta da placa.
    FEET_Y = 25
    MARGIN = 12
    # Distância em que ele para antes da placa, e abaixo da qual recua, para o corpo não a encobrir.
    # Subindo é maior, porque o nome flutua acima da cabeça.
    STOP_DISTANCE, BACK_OFF_DISTANCE = 100, 65
    STOP_DISTANCE_UP, BACK_OFF_DISTANCE_UP = 135, 100

    def __init__(self, matcher: TrapMatcher | None) -> None:
        self._matcher = matcher
        self.reset()

    def reset(self) -> None:
        self.traps: list[SpikeTrap] = []
        self._frames_to_search = 0

    def update(self, frame: np.ndarray, memory: ExplorationMemory, now: float) -> None:
        if self._matcher is None:
            return
        if self._frames_to_search == 0:
            self._search(frame, memory)
            self._frames_to_search = self.SEARCH_INTERVAL_FRAMES
        self._frames_to_search -= 1
        for trap in self.traps:
            dx, dy = trap.x - memory.world_x, trap.y - memory.world_y
            if math.hypot(dx, dy) > self.STATE_RADIUS:
                continue
            x, y = VIEW_W / 2 + dx, VIEW_H / 2 + dy
            down = self._matcher.score_near(frame, self.DOWN, (x, y), radius=8)
            up = self._matcher.score_near(frame, self.UP, (x, y - self.UP_OFFSET), radius=8)
            if down >= self.DOWN_THRESHOLD and down - up >= self.DOWN_MARGIN:
                if now - trap.down_at > self.DOWN_VALID_SECONDS:
                    trap.down_since = now
                trap.down_at = now
            elif up >= self.FIND_THRESHOLD and up >= down:
                trap.seen_up = True
                trap.down_at = trap.safe_until = -math.inf

    def boxes(self, frame: np.ndarray, memory: ExplorationMemory, spikes: bool = False) -> list[Box]:
        """Área de cada placa neste frame. Com spikes, inclui a altura que os espinhos ocupam na tela."""
        h, w = frame.shape[:2]
        scale_x, scale_y = w / VIEW_W, h / VIEW_H
        above = self.HALF_H + (2 * self.UP_OFFSET if spikes else 0)
        found = []
        for trap in self.traps:
            x, y = VIEW_W / 2 + trap.x - memory.world_x, VIEW_H / 2 + trap.y - memory.world_y
            if -self.HALF_W < x < VIEW_W + self.HALF_W and -self.HALF_H < y < VIEW_H + self.HALF_H:
                found.append((
                    int(max(0, x - self.HALF_W) * scale_x), int(max(0, y - above) * scale_y),
                    int(min(VIEW_W, x + self.HALF_W) * scale_x), int(min(VIEW_H, y + self.HALF_H) * scale_y),
                ))
        return found

    def blocks(self, direction: tuple[float, float], memory: ExplorationMemory, now: float) -> float | None:
        """Distância até a primeira placa perigosa nesta direção, ou None se dá para andar.

        Quem já está em cima de uma placa nunca é parado: o lugar mais perigoso para esperar é ali.
        """
        norm = math.hypot(*direction)
        if norm == 0 or not self.traps:
            return None
        ux, uy = direction[0] / norm, direction[1] / norm
        feet_x, feet_y = memory.world_x, memory.world_y + self.FEET_Y
        if any(self._touches(trap, feet_x, feet_y) for trap in self.traps):
            return None
        for distance in range(0, self._by_direction(uy, self.STOP_DISTANCE, self.STOP_DISTANCE_UP) + 1, 6):
            x, y = feet_x + ux * distance, feet_y + uy * distance
            for trap in self.traps:
                if self._touches(trap, x, y) and not self._can_cross(trap, now):
                    return float(distance)
        return None

    def too_close(self, distance: float, direction: tuple[float, float]) -> bool:
        """A placa está tão perto que o próprio corpo impede de ler o estado dela?"""
        uy = direction[1] / (math.hypot(*direction) or 1.0)
        return distance < self._by_direction(uy, self.BACK_OFF_DISTANCE, self.BACK_OFF_DISTANCE_UP)

    @staticmethod
    def _by_direction(uy: float, sideways: int, upwards: int) -> int:
        return upwards if uy < -0.5 else sideways

    def _can_cross(self, trap: SpikeTrap, now: float) -> bool:
        if now <= trap.safe_until:
            return True
        if now - trap.down_at > self.DOWN_VALID_SECONDS:
            return False
        down_for = now - trap.down_since
        if trap.seen_up and self.FRESH_SECONDS < down_for < self.SETTLED_SECONDS:
            return False
        trap.safe_until = now + self.CROSSING_SECONDS
        return True

    def _touches(self, trap: SpikeTrap, x: float, y: float) -> bool:
        return abs(x - trap.x) <= self.HALF_W + self.MARGIN and abs(y - trap.y) <= self.HALF_H + self.MARGIN

    def _search(self, frame: np.ndarray, memory: ExplorationMemory) -> None:
        assert self._matcher is not None
        found = [(x, y, s) for x, y, s in self._matcher.find_all(frame, self.DOWN, self.FIND_THRESHOLD)]
        found += [(x, y + self.UP_OFFSET, s) for x, y, s in self._matcher.find_all(frame, self.UP, self.FIND_THRESHOLD)]
        seen: set[int] = set()
        for x, y, _ in sorted(found, key=lambda match: -match[2]):
            world = (memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2)
            trap = min(self.traps, key=lambda t: math.dist((t.x, t.y), world), default=None)
            if trap is None or math.dist((trap.x, trap.y), world) > self.SAME_TRAP_RADIUS:
                trap = SpikeTrap(*world)
                self.traps.append(trap)
            elif id(trap) not in seen:
                trap.x, trap.y = world  # corrige a deriva da odometria
            trap.misses = 0
            seen.add(id(trap))

        # Placa que deveria estar à vista e não está era engano ou ficou no lugar errado
        for trap in self.traps:
            dx, dy = trap.x - memory.world_x, trap.y - memory.world_y
            in_view = abs(dx) < VIEW_W * 0.45 and -VIEW_H * 0.36 < dy < VIEW_H * 0.34
            near_player = abs(dx) < 120 and abs(dy) < 130
            if id(trap) not in seen and in_view and not near_player:
                trap.misses += 1
        self.traps = [trap for trap in self.traps if trap.misses < self.MAX_MISSES]
