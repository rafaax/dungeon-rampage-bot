"""Botões de chão e as salas em que eles exigem dois jogadores.

Um botão sozinho pode abrir um portão. Dois na mesma sala abrem um prêmio cercado de espinhos só se pressionados ao
mesmo tempo, o que é impossível jogando solo. De perto o personagem encobre um deles, então a posição de cada um fica
guardada no mapa, e o par é reconhecido mesmo que os dois nunca apareçam no mesmo frame.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import logging
import math
from typing import Protocol

import numpy as np

from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory
from src.vision.spikes import SpikeTracker, SpikeTrap

logger = logging.getLogger(__name__)

WorldBox = tuple[float, float, float, float]  # x1, y1, x2, y2 em coordenadas do mapa


class SwitchFinder(Protocol):
    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[float, float, float]]: ...

    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float: ...


@dataclass
class FloorSwitch:
    """Botão em coordenadas do mapa."""

    x: float
    y: float
    sightings: int = 1
    misses: int = 0  # buscas seguidas sem vê-lo
    paired: bool = False  # há outro na mesma sala
    done: bool = False  # já pisado ou abandonado
    pursued_seconds: float = 0.0
    pursued_at: float | None = None

    @property
    def confirmed(self) -> bool:
        return self.sightings >= SwitchTracker.MIN_SIGHTINGS


@dataclass
class _Cage:
    """Cercado entre os botões de um par, relativo ao ponto médio deles, que segue a correção da deriva."""

    first: FloorSwitch
    second: FloorSwitch
    # Últimas medidas. Vale a mediana: de longe só se vê uma parte dele, e a deriva pode deixar por instantes uma
    # placa fora do lugar.
    seen: deque[WorldBox] = field(default_factory=lambda: deque(maxlen=15))
    box: WorldBox = (0.0, 0.0, 0.0, 0.0)

    def measure(self, box: WorldBox) -> None:
        self.seen.append(box)
        x1, y1, x2, y2 = np.median(self.seen, axis=0).tolist()
        self.box = x1, y1, x2, y2

    def world_box(self) -> WorldBox:
        x, y = _middle(self.first, self.second)
        return self.box[0] + x, self.box[1] + y, self.box[2] + x, self.box[3] + y


class SwitchTracker:
    """Guarda os botões vistos na fase e diz em qual deles vale pisar."""

    TEMPLATE = "floor_switch"
    # A busca na tela toda usa metade da resolução, e ali um botão real cai até 0.57. Em resolução cheia, 163
    # de 172 leituras de uma partida passam de 0.74. Nos prints de salas sem botão, nada passou de 0.50.
    COARSE_THRESHOLD, THRESHOLD = 0.55, 0.72
    REFINE_RADIUS = 4
    TOP, BOTTOM = 80, 640  # faixa da tela sem a HUD
    # Um engano de um frame só não pode virar o segundo botão de uma sala
    MIN_SIGHTINGS = 2
    MAX_MISSES = 4
    # Até esta distância é o mesmo botão visto de novo. A deriva medida ao voltar a uma sala chega a uns 50 px, e os
    # botões mais próximos já vistos ficam a 120 px.
    SAME_SWITCH_RADIUS = 100
    # Os pares vistos ficam a 120 e a 320 px. A folga é para a deriva.
    PAIR_RADIUS = 400
    # Tempo total tentando pisar em um botão. Cruzar meia tela leva cerca de 4.3 s, a 150 px/s.
    MAX_PURSUIT_SECONDS = 12.0
    # Quanto uma interrupção (combate, manobra de destravamento) pode somar a esse tempo. Somar algo garante que
    # idas curtas e repetidas também cheguem ao limite.
    MAX_PURSUIT_GAP = 1.0
    # Metade do botão. Ele conta como pisado com os pés aqui dentro.
    HALF_W, HALF_H = 20, 16
    # O cercado visto é um quadrado de 5x5 placas. Menor que isto é uma fileira, que alterna e pode ser atravessada.
    CAGE_MIN_SPAN = 80
    CAGE_MARGIN = 30  # folga para reconhecer uma placa do cercado, apesar da deriva
    CAGE_STOP = 18  # distância dos pés ao cercado em que ele não avança mais

    def __init__(self, finder: SwitchFinder | None) -> None:
        self._finder = finder
        self.reset()

    def reset(self) -> None:
        self.switches: list[FloorSwitch] = []
        self._pairs: list[tuple[FloorSwitch, FloorSwitch]] = []
        self._cages: list[_Cage] = []

    def search(self, frame: np.ndarray, memory: ExplorationMemory) -> None:
        """Procura botões na tela toda. Custa cerca de 7 ms: quem chama escolhe quando vale a pena."""
        if self._finder is None:
            return
        found = [
            (x, y)
            for x, y, _ in self._finder.find_all(frame, self.TEMPLATE, self.COARSE_THRESHOLD)
            if self.TOP < y < self.BOTTOM
            and self._finder.score_near(frame, self.TEMPLATE, (x, y), self.REFINE_RADIUS) >= self.THRESHOLD
        ]
        self.observe([(memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2) for x, y in found])

    def observe(self, found: Sequence[tuple[float, float]]) -> None:
        """Atualiza os botões conhecidos com os vistos em uma busca, em coordenadas do mapa."""
        candidates = sorted(
            (math.dist((switch.x, switch.y), point), known, seen)
            for known, switch in enumerate(self.switches)
            for seen, point in enumerate(found)
        )
        matched: dict[int, int] = {}
        for distance, known, seen in candidates:
            # Dois vistos no mesmo frame são sempre botões diferentes
            if distance <= self.SAME_SWITCH_RADIUS and known not in matched and seen not in matched.values():
                matched[known] = seen

        corrections = []
        for known, seen in matched.items():
            switch, (x, y) = self.switches[known], found[seen]
            corrections.append((x - switch.x, y - switch.y))
            switch.x, switch.y = x, y
            switch.sightings += 1
            switch.misses = 0
        # A deriva é da câmera, então vale também para os que estão encobertos ou fora da tela
        shift_x, shift_y = np.median(corrections, axis=0) if corrections else (0.0, 0.0)
        for known, switch in enumerate(self.switches):
            if known not in matched:
                switch.x, switch.y = switch.x + float(shift_x), switch.y + float(shift_y)
                switch.misses += 1

        self.switches = [s for s in self.switches if s.confirmed or s.misses < self.MAX_MISSES]
        self.switches += [FloorSwitch(*point) for seen, point in enumerate(found) if seen not in matched.values()]
        self._find_pairs()

    def _find_pairs(self) -> None:
        confirmed = [switch for switch in self.switches if switch.confirmed]
        for index, first in enumerate(confirmed):
            for second in confirmed[index + 1 :]:
                if first.paired and second.paired:
                    continue
                if math.dist((first.x, first.y), (second.x, second.y)) > self.PAIR_RADIUS:
                    continue
                first.paired = second.paired = True
                self._pairs.append((first, second))
                logger.info("Sala com dois botões de chão, que exige dois jogadores. Ignorando até o fim da fase.")

    def find_cages(self, spikes: SpikeTracker) -> None:
        """Reconhece o cercado de cada par: placas que nunca recolheram, em volta do ponto médio dos botões."""
        if not self._pairs:
            return
        groups = spikes.groups()
        for first, second in self._pairs:
            known = next((cage for cage in self._cages if cage.first is first and cage.second is second), None)
            for group in groups:
                box = self._cage_box(group, first, second)
                if box is None:
                    continue
                if known is None:
                    known = _Cage(first, second)
                    self._cages.append(known)
                known.measure(box)

    def _cage_box(self, group: list[SpikeTrap], first: FloorSwitch, second: FloorSwitch) -> WorldBox | None:
        """Área do grupo de placas relativa ao ponto médio do par, ou None se ele não é o cercado."""
        if any(trap.ever_down for trap in group):
            return None
        x, y = _middle(first, second)
        xs, ys = [trap.x - x for trap in group], [trap.y - y for trap in group]
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        if min(right - left, bottom - top) < self.CAGE_MIN_SPAN:
            return None
        if not (left < 0 < right and top < 0 < bottom):
            return None
        # Os botões ficam do lado de fora
        half = math.dist((first.x, first.y), (second.x, second.y)) / 2
        along = (right, -left) if abs(first.x - second.x) >= abs(first.y - second.y) else (bottom, -top)
        if max(along) >= half:
            return None
        half_w, half_h = SpikeTracker.HALF_W, SpikeTracker.HALF_H
        return left - half_w, top - half_h, right + half_w, bottom + half_h

    def cages(self) -> list[WorldBox]:
        """Áreas cercadas, em coordenadas do mapa."""
        return [cage.world_box() for cage in self._cages]

    def in_cage(self, x: float, y: float) -> bool:
        """Este ponto do mapa fica no cercado, com folga para a deriva?"""
        return any(_inside(box, x, y, self.CAGE_MARGIN) for box in self.cages())

    def solid_boxes(self, memory: ExplorationMemory) -> list[tuple[int, int, int, int]]:
        """Cercados à vista, em pixels de 1280x720, para a grade tratar como parede.

        Um em que o personagem já está não conta: ele precisa achar o caminho para fora.
        """
        feet_x, feet_y = memory.world_x, memory.world_y + SpikeTracker.FEET_Y
        left, top = memory.world_x - VIEW_W / 2, memory.world_y - VIEW_H / 2
        boxes = []
        for box in self.cages():
            if _inside(box, feet_x, feet_y, 0):
                continue
            x1, x2 = (round(min(max(x - left, 0), VIEW_W)) for x in (box[0], box[2]))
            y1, y2 = (round(min(max(y - top, 0), VIEW_H)) for y in (box[1], box[3]))
            if x1 < x2 and y1 < y2:
                boxes.append((x1, y1, x2, y2))
        return boxes

    def keep_out(self, direction: tuple[float, float], memory: ExplorationMemory) -> tuple[float, float]:
        """A direção sem a parte que entraria no cercado: (0, 0) se ela vai direto para dentro dele."""
        for x, y in (direction, (direction[0], 0.0), (0.0, direction[1])):
            if (x or y) and not self._enters_cage((x, y), memory):
                return x, y
        return 0.0, 0.0

    def _enters_cage(self, direction: tuple[float, float], memory: ExplorationMemory) -> bool:
        norm = math.hypot(*direction)
        feet_x, feet_y = memory.world_x, memory.world_y + SpikeTracker.FEET_Y
        x = feet_x + direction[0] / norm * self.CAGE_STOP
        y = feet_y + direction[1] / norm * self.CAGE_STOP
        return any(_inside(box, x, y, 0) and not _inside(box, feet_x, feet_y, 0) for box in self.cages())

    def target(self, memory: ExplorationMemory) -> FloorSwitch | None:
        """O botão mais próximo em que ainda vale pisar, se estiver na tela."""
        pending = [
            s for s in self.switches
            if s.confirmed and not s.paired and not s.done and s.misses < self.MAX_MISSES
            and abs(s.x - memory.world_x) < VIEW_W / 2
            and self.TOP < s.y - memory.world_y + VIEW_H / 2 < self.BOTTOM
        ]
        return min(pending, key=lambda s: math.dist((s.x, s.y), (memory.world_x, memory.world_y)), default=None)

    def pursue(self, switch: FloorSwitch, memory: ExplorationMemory, now: float) -> bool:
        """Registra mais um frame indo até o botão. False se ele já foi pisado ou passou do tempo."""
        if switch.pursued_at is not None:
            switch.pursued_seconds += min(now - switch.pursued_at, self.MAX_PURSUIT_GAP)
        switch.pursued_at = now
        feet_y = memory.world_y + SpikeTracker.FEET_Y
        if abs(switch.x - memory.world_x) <= self.HALF_W and abs(switch.y - feet_y) <= self.HALF_H:
            logger.info("Botão de chão pisado. Seguindo a exploração.")
            switch.done = True
        elif switch.pursued_seconds >= self.MAX_PURSUIT_SECONDS:
            logger.info("Não consegui pisar no botão de chão. Desistindo dele até o fim da fase.")
            switch.done = True
        return not switch.done


def _middle(first: FloorSwitch, second: FloorSwitch) -> tuple[float, float]:
    return (first.x + second.x) / 2, (first.y + second.y) / 2


def _inside(box: WorldBox, x: float, y: float, margin: float) -> bool:
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin
