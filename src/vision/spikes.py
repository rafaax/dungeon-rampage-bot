"""Armadilhas de espinhos: placas no chão que só podem ser pisadas com os espinhos recolhidos.

O contorno da placa é tão forte quanto o de um muro, e uma fileira delas fecharia o caminho para o A*.
Aqui a placa conta como chão, e quem impede o passo com os espinhos para cima é o blocks().
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import math
from typing import Protocol

import numpy as np

from src.vision.floor import SPIKES, STRIP_BOTTOM, STRIP_TOP
from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 em pixels do frame
Point = tuple[float, float]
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
    up_at: float = -math.inf  # última vez em que foi vista com os espinhos para cima
    settled: bool = False  # ficou recolhida por mais tempo que um ciclo: não alterna, até ser vista levantada
    saw_it_lower: bool = False  # a sequência atual começou com os espinhos descendo à vista
    down_length: float | None = None  # quanto durou o período abaixado, quando visto do começo ao fim
    up_since: float = -math.inf  # início da sequência atual de leituras com os espinhos para cima
    fixed: bool = False  # levantada por bem mais tempo que um ciclo: não recolhe, e vale como parede
    misses: int = 0
    deduced: bool = False  # só o modelo de chão a vê, encostada em outra que o template reconhece

    @property
    def ever_down(self) -> bool:
        """Já foi vista recolhida alguma vez?"""
        return self.down_since > -math.inf


class SpikeTracker:
    """Localiza as placas, guarda a posição delas no mapa e lê o estado de cada uma a cada frame."""

    DOWN, UP = "spike_trap_down", "spike_trap_up"
    # Metade da placa, e quanto o centro do template com espinhos fica acima do centro dela
    HALF_W, HALF_H = 24, 20
    UP_OFFSET = 10
    FIND_THRESHOLD = 0.6
    # Mais baixo para ler uma placa já conhecida: em fileira, os espinhos de uma cobrem a de trás
    UP_THRESHOLD = 0.5
    # O que separa os dois estados é a folga sobre o outro template, e não a semelhança em si, que varia com a
    # vizinha da fileira e a iluminação. Em 109 placas de prints reais: recolhidas, semelhança de 0.61 a 0.92 e
    # folga de 0.22 ou mais; com espinhos, a folga nunca é positiva.
    DOWN_THRESHOLD, DOWN_MARGIN = 0.60, 0.20
    # Por quanto tempo vale a última leitura quando algo encobre a placa por alguns frames
    DOWN_VALID_SECONDS = 0.3
    # Falha de leitura que não interrompe um período abaixado. O menor tempo medido entre duas leituras abaixadas com
    # os espinhos levantados no meio é 1.65 s: em uma falha até aqui, não cabe uma subida que ninguém viu.
    MAX_BLIND_SECONDS = 1.2
    # Enquanto os espinhos descem, por uns 0.2 s a placa não se parece com nenhum dos dois estados
    LOWERING_SECONDS = 0.8
    # Só começa a atravessar se viu a placa recolher e o que resta do período abaixado dá para chegar ao outro
    # lado. Se ela já estava recolhida quando apareceu, não se sabe quanto falta: espera o próximo ciclo ou que ela
    # fique assim por muito tempo, sinal de que não alterna.
    # Medido em partidas gravadas: de 1.2 a 2.8 s abaixados e de 1.6 a 3.2 s levantados. Antes de medir o período da
    # placa, supõe o menor.
    SHORTEST_DOWN, SETTLED_SECONDS = 1.2, 3.1
    SPEED = 150.0  # do personagem, em pixels por segundo; a mediana medida em linha reta é 156
    # Faixa que não dá para cruzar inteira em nenhum ciclo: sai neste tempo depois de ela recolher, para pisar o
    # mínimo possível com os espinhos para cima
    FRESH_SECONDS = 0.25
    # Folga além do tempo de percurso em que uma travessia liberada continua valendo. Durante ela o corpo encobre a
    # placa e não dá para reler o estado, mas ver os espinhos subirem cancela na hora.
    CROSSING_SLACK = 0.5
    MAX_CROSSING = 600  # até onde procurar o fim das placas
    MIN_REFUGE = 24  # vão entre duas fileiras, já sem as margens, em que dá para parar e esperar
    # Levantada por este tempo sem interrupção, a placa não recolhe. O ciclo mais longo medido tem 6 s.
    FIXED_SECONDS, MAX_READING_GAP = 8.0, 1.0
    FIXED_STOP = 16  # distância dos pés em que ele não avança mais contra uma placa dessas
    THREAT_RADIUS = 130  # um inimigo a esta distância do percurso pode prendê-lo em cima das placas
    SEARCH_INTERVAL_FRAMES = 5
    SAME_TRAP_RADIUS = 20
    MAX_MISSES = 4
    # Distância entre placas vizinhas e fração da área delas que o modelo de chão precisa ver como espinhos
    SPACING = 40
    MIN_SEEN, MAX_UNSEEN = 0.6, 0.2
    STATE_RADIUS = 300  # só lê o estado das placas perto do personagem

    # Os pés ficam abaixo do centro da tela. Folga em volta da placa.
    FEET_Y = 25
    MARGIN = 12
    # Distância em que ele passa a esperar antes da placa, até onde ainda chega mais perto, e abaixo da qual recua,
    # para o corpo não a encobrir. Subindo é maior, porque o nome flutua acima da cabeça.
    # A 150 px/s, cada 15 px a mais custam 0.1 s, e a placa pode ficar só 1.2 s recolhida. Nas gravações, a 75 px o
    # estado ainda é lido em mais de 80% dos frames.
    STOP_DISTANCE, WAIT_DISTANCE, BACK_OFF_DISTANCE = 75, 60, 45
    STOP_DISTANCE_UP, WAIT_DISTANCE_UP, BACK_OFF_DISTANCE_UP = 100, 84, 70

    def __init__(self, matcher: TrapMatcher | None) -> None:
        self._matcher = matcher
        self.reset()

    def reset(self) -> None:
        self.traps: list[SpikeTrap] = []
        self._frames_to_search = 0
        # Travessia já liberada: até que instante e por quais placas
        self._crossing_until = -math.inf
        self._released: list[SpikeTrap] = []
        self._released_at = -math.inf
        self._blocking: SpikeTrap | None = None  # a placa que o fez esperar por último
        self._announced: list[Point] = []  # onde já avisou que os espinhos não recolhem
        # Placas de um cercado que não abre jogando solo: são parede, e não algo que valha esperar
        self._sealed: Callable[[float, float], bool] = lambda x, y: False

    def seal(self, sealed: Callable[[float, float], bool]) -> None:
        """Deixa de tratar como armadilha, até o fim da fase, as placas nestes pontos do mapa."""
        self._sealed = sealed

    def update(self, frame: np.ndarray, memory: ExplorationMemory, now: float) -> None:
        if self._matcher is None:
            return
        if self._frames_to_search == 0:
            self._search(frame, memory)
            self._frames_to_search = self.SEARCH_INTERVAL_FRAMES
        self._frames_to_search -= 1
        down_now: set[int] = set()
        up_now: set[int] = set()
        for trap in self.traps:
            dx, dy = trap.x - memory.world_x, trap.y - memory.world_y
            if math.hypot(dx, dy) > self.STATE_RADIUS:
                continue
            x, y = VIEW_W / 2 + dx, VIEW_H / 2 + dy
            down = self._matcher.score_near(frame, self.DOWN, (x, y), radius=8)
            up = self._matcher.score_near(frame, self.UP, (x, y - self.UP_OFFSET), radius=8)
            if max(down, up) >= self.UP_THRESHOLD:
                trap.misses = 0  # continua ali, mesmo que a busca na tela inteira não a reconheça
            if down >= self.DOWN_THRESHOLD and down - up >= self.DOWN_MARGIN:
                down_now.add(id(trap))
            elif up >= self.UP_THRESHOLD and up >= down:
                up_now.add(id(trap))
        # As placas encostadas mudam juntas (68 pares em prints reais, nenhum diferente). De perto, o nome e o
        # corpo encobrem as da frente, e vale o que se lê nas outras. Uma só levantada basta para todas.
        for group in self.groups():
            read = {id(trap) for trap in group}
            if read & up_now:
                for trap in group:
                    if trap.saw_it_lower and now - trap.down_at <= self.DOWN_VALID_SECONDS:
                        # Uma leitura que falhou no meio faz o período parecer menor, nunca maior
                        trap.down_length = max(trap.down_length or 0.0, trap.down_at - trap.down_since)
                    if now - trap.up_at > self.MAX_READING_GAP or trap.down_at > -math.inf:
                        trap.up_since = now
                    trap.up_at = now
                    trap.down_at = -math.inf
                    trap.settled = False
                since = min(trap.up_since for trap in group)
                fixed = now - since >= self.FIXED_SECONDS and not any(trap.ever_down for trap in group)
                if fixed:
                    self._announce_fixed(group)
                for trap in group:
                    trap.fixed = trap.fixed or fixed
            elif read & down_now:
                for trap in group:
                    if now - trap.down_at > self.MAX_BLIND_SECONDS:
                        trap.down_since = now
                        trap.saw_it_lower = now - trap.up_at <= self.LOWERING_SECONDS
                    trap.down_at = now
                    trap.fixed = False
                longest = now - min(trap.down_since for trap in group)
                if longest >= self.SETTLED_SECONDS or any(trap.settled for trap in group):
                    for trap in group:
                        trap.settled = True

    def _announce_fixed(self, group: list[SpikeTrap]) -> None:
        """Avisa uma vez por lugar: as placas da mesma sala entram e saem do grupo conforme são reconhecidas."""
        places = [(trap.x, trap.y) for trap in group]
        if not any(math.dist(place, known) <= self.STATE_RADIUS for place in places for known in self._announced):
            logger.info("Espinhos que não recolhem. Contornando as placas.")
            self._announced += places

    def groups(self) -> list[list[SpikeTrap]]:
        """Placas separadas em grupos de encostadas."""
        groups, left = [], list(self.traps)
        while left:
            group = [left.pop()]
            for trap in group:  # cresce durante o laço
                touching = [
                    t for t in left if math.dist((t.x, t.y), (trap.x, trap.y)) <= self.SPACING + self.MARGIN
                ]
                left = [t for t in left if all(t is not other for other in touching)]
                group += touching
            groups.append(group)
        return groups

    def complete_rows(self, classes: np.ndarray, memory: ExplorationMemory) -> None:
        """Acrescenta as placas que o modelo de chão vê ao lado das conhecidas.

        O template não reconhece a placa da ponta quando um pilar encosta nela, e o bot tentaria passar por ali
        sem esperar. classes cobre a faixa jogável da tela.
        """
        pending = list(self.traps)
        while pending:
            trap = pending.pop()
            for dx, dy in ((self.SPACING, 0), (-self.SPACING, 0), (0, self.SPACING), (0, -self.SPACING)):
                x, y = trap.x + dx, trap.y + dy
                if any(math.dist((t.x, t.y), (x, y)) <= self.SAME_TRAP_RADIUS for t in self.traps):
                    continue
                seen = self._seen_by_model(classes, x, y, memory)
                if seen is not None and seen >= self.MIN_SEEN:
                    self.traps.append(SpikeTrap(x, y, deduced=True))
                    pending.append(self.traps[-1])
        for trap in self.traps:
            seen = self._seen_by_model(classes, trap.x, trap.y, memory) if trap.deduced else None
            if seen is not None:
                trap.misses = trap.misses + 1 if seen <= self.MAX_UNSEEN else 0
        self._forget_missing()

    @staticmethod
    def _seen_by_model(classes: np.ndarray, x: float, y: float, memory: ExplorationMemory) -> float | None:
        """Fração de uma placa que o modelo vê como espinhos, ou None se ela não está toda à vista."""
        sx, sy = VIEW_W / 2 + x - memory.world_x, VIEW_H / 2 + y - memory.world_y
        if abs(sx - VIEW_W / 2) < 60 and abs(sy - VIEW_H / 2) < 90:
            return None  # o corpo e o nome do personagem passam por cima
        rows, cols = classes.shape
        scale_x, scale_y = cols / VIEW_W, rows / ((STRIP_BOTTOM - STRIP_TOP) * VIEW_H)
        left, right = (sx - 14) * scale_x, (sx + 14) * scale_x
        top, bottom = ((sy + d - STRIP_TOP * VIEW_H) * scale_y for d in (-12, 12))
        if left < 0 or top < 0 or right > cols or bottom > rows:
            return None
        return float((classes[int(top) : math.ceil(bottom), int(left) : math.ceil(right)] == SPIKES).mean())

    def _active(self) -> list[SpikeTrap]:
        """Placas que valem como armadilha, sem as de um cercado."""
        return [trap for trap in self.traps if not trap.fixed and not self._sealed(trap.x, trap.y)]

    def _forget_missing(self) -> None:
        self.traps = [trap for trap in self.traps if trap.misses < self.MAX_MISSES]

    def boxes(self, frame: np.ndarray, memory: ExplorationMemory, spikes: bool = False) -> list[Box]:
        """Área de cada placa neste frame. Com spikes, inclui a altura que os espinhos ocupam na tela."""
        return self._boxes_of(self._active(), frame, memory, spikes)

    def solid_boxes(self, frame: np.ndarray, memory: ExplorationMemory) -> list[Box]:
        """Área das placas que nunca recolhem, para a grade tratar como parede. A que ele está pisando não conta."""
        x, y = memory.world_x, memory.world_y + self.FEET_Y
        return self._boxes_of([t for t in self.traps if t.fixed and not self._is_on(t, x, y)], frame, memory)

    def _boxes_of(
        self, traps: list[SpikeTrap], frame: np.ndarray, memory: ExplorationMemory, spikes: bool = False
    ) -> list[Box]:
        h, w = frame.shape[:2]
        scale_x, scale_y = w / VIEW_W, h / VIEW_H
        above = self.HALF_H + (2 * self.UP_OFFSET if spikes else 0)
        found = []
        for trap in traps:
            x, y = VIEW_W / 2 + trap.x - memory.world_x, VIEW_H / 2 + trap.y - memory.world_y
            if -self.HALF_W < x < VIEW_W + self.HALF_W and -self.HALF_H < y < VIEW_H + self.HALF_H:
                found.append((
                    int(max(0, x - self.HALF_W) * scale_x), int(max(0, y - above) * scale_y),
                    int(min(VIEW_W, x + self.HALF_W) * scale_x), int(min(VIEW_H, y + self.HALF_H) * scale_y),
                ))
        return found

    def keep_off(self, direction: tuple[float, float], memory: ExplorationMemory) -> tuple[float, float]:
        """A direção sem a parte que pisaria em uma placa que nunca recolhe: (0, 0) se ela vai direto para cima."""
        x, y = memory.world_x, memory.world_y + self.FEET_Y
        fixed = [trap for trap in self.traps if trap.fixed and not self._is_on(trap, x, y)]
        if not fixed:
            return direction
        for dx, dy in (direction, (direction[0], 0.0), (0.0, direction[1])):
            norm = math.hypot(dx, dy)
            if norm and not any(
                self._is_on(trap, x + dx / norm * self.FIXED_STOP, y + dy / norm * self.FIXED_STOP) for trap in fixed
            ):
                return dx, dy
        return 0.0, 0.0

    def blocks(
        self,
        direction: tuple[float, float],
        memory: ExplorationMemory,
        now: float,
        route: Sequence[Point] = (),
        threats: Sequence[Point] = (),
    ) -> float | None:
        """Distância até a primeira placa perigosa nesta direção, ou None se dá para andar.

        Quem já está em cima de uma placa nunca é parado: o lugar mais perigoso para esperar é ali. Só na margem dela,
        ainda dá para não entrar.
        route é o caminho planejado, que diz até onde vão as placas, e threats, os inimigos: os dois em pontos
        relativos ao personagem. Não começa a travessia com um inimigo perto do percurso.
        """
        norm = math.hypot(*direction)
        traps = self._active()
        if norm == 0 or not traps:
            return None
        ux, uy = direction[0] / norm, direction[1] / norm
        feet_x, feet_y = memory.world_x, memory.world_y + self.FEET_Y
        if any(self._is_on(trap, feet_x, feet_y) for trap in traps):
            return None
        beside = {id(trap) for trap in traps if self._touches(trap, feet_x, feet_y)}
        for distance in range(0, self._by_direction(uy, self.STOP_DISTANCE, self.STOP_DISTANCE_UP) + 1, 6):
            x, y = feet_x + ux * distance, feet_y + uy * distance
            for trap in traps:
                reached = self._is_on(trap, x, y) if id(trap) in beside else self._touches(trap, x, y)
                if reached and not self._is_released(trap, now):
                    if not self._can_cross(trap, now, (ux, uy), (feet_x, feet_y), route, threats):
                        self._blocking = trap
                        return float(distance)
        return None

    def blind_for(self, now: float) -> float:
        """Há quanto tempo não se lê a placa que o faz esperar."""
        trap = self._blocking
        return 0.0 if trap is None else now - max(trap.down_at, trap.up_at)

    def is_clear(self, memory: ExplorationMemory) -> bool:
        """O personagem está fora de qualquer placa?"""
        feet_x, feet_y = memory.world_x, memory.world_y + self.FEET_Y
        return not any(self._touches(trap, feet_x, feet_y) for trap in self.traps)

    def on_plate(self, memory: ExplorationMemory, margin: bool = False) -> bool:
        """Os pés estão em cima de uma placa que pode subir, ou com margin, encostados nela?"""
        inside = self._touches if margin else self._is_on
        return any(inside(trap, memory.world_x, memory.world_y + self.FEET_Y) for trap in self._active())

    def finish_crossing(self) -> None:
        """Saiu das placas. Pisar nelas de novo, mesmo logo em seguida, precisa de outra liberação."""
        self._crossing_until = -math.inf

    def too_close(self, distance: float, direction: tuple[float, float]) -> bool:
        """A placa está tão perto que o próprio corpo impede de ler o estado dela?"""
        uy = direction[1] / (math.hypot(*direction) or 1.0)
        return distance < self._by_direction(uy, self.BACK_OFF_DISTANCE, self.BACK_OFF_DISTANCE_UP)

    def too_far(self, distance: float, direction: tuple[float, float]) -> bool:
        """Dá para esperar mais perto? Cada passo a menos conta quando a placa fica pouco tempo recolhida."""
        uy = direction[1] / (math.hypot(*direction) or 1.0)
        return distance > self._by_direction(uy, self.WAIT_DISTANCE, self.WAIT_DISTANCE_UP)

    @staticmethod
    def _by_direction(uy: float, sideways: int, upwards: int) -> int:
        return upwards if uy < -0.5 else sideways

    def _is_released(self, trap: SpikeTrap, now: float) -> bool:
        """Faz parte da travessia em curso? Parar no meio é o pior lugar.

        Só uma placa vista subindo à frente o detém, e não uma encoberta pelo corpo ou recém-reconhecida ao lado das
        outras. A fileira seguinte, depois de um vão, precisa da própria liberação.
        """
        if now > self._crossing_until or trap.up_at > self._released_at:
            return False
        reach = self.SPACING + self.MARGIN
        return any(math.dist((t.x, t.y), (trap.x, trap.y)) <= reach for t in self._released)

    def _can_cross(
        self,
        first: SpikeTrap,
        now: float,
        heading: Point = (0.0, 0.0),
        feet: Point = (0.0, 0.0),
        route: Sequence[Point] = (),
        threats: Sequence[Point] = (),
    ) -> bool:
        """Libera a travessia que começa nesta placa, se ela recolheu e dá tempo de chegar ao outro lado."""
        if not self._reads_down(first, now):
            return False
        line = [(heading[0] * d, heading[1] * d) for d in range(0, self.MAX_CROSSING + 1, 6)]
        length, traps, walked = self._stretch(line, feet)
        if route:
            by_route = self._stretch(self._points_along(route), feet)
            if by_route[1]:
                length, traps, walked = by_route
        if first not in traps:
            traps.append(first)
        if not all(self._reads_down(trap, now) for trap in traps):
            return False
        if any(math.dist(threat, point) <= self.THREAT_RADIUS for threat in threats for point in walked[::4]):
            return False
        down_for = max(now - trap.down_since for trap in traps)
        known = [trap.down_length for trap in traps if trap.down_length is not None]
        needed = length / self.SPEED
        if not all(trap.settled for trap in traps) and down_for < max([self.SETTLED_SECONDS, *known]):
            if not all(trap.saw_it_lower for trap in traps):
                return False
            total = max(self.SHORTEST_DOWN, min(known, default=0.0))
            too_long = bool(known) and needed > total
            if down_for > self.FRESH_SECONDS if too_long else down_for + needed > total:
                return False
        self._crossing_until = now + needed + self.CROSSING_SLACK
        self._released, self._released_at = traps, now
        return True

    def _reads_down(self, trap: SpikeTrap, now: float) -> bool:
        """Está recolhida agora? A que não alterna tolera uma falha maior de leitura."""
        return now - trap.down_at <= (self.MAX_BLIND_SECONDS if trap.settled else self.DOWN_VALID_SECONDS)

    def _stretch(self, line: Sequence[Point], feet: Point) -> tuple[float, list[SpikeTrap], list[Point]]:
        """Do personagem até sair das primeiras placas desta linha: distância, placas pisadas e pontos do percurso.

        Duas fileiras separadas por um vão em que não cabe esperar contam como uma só.
        """
        active, traps, walked = self._active(), [], []
        length = gap = total = 0.0
        last = (0.0, 0.0)
        for x, y in line:
            step = math.dist(last, (x, y))
            last = x, y
            total += step
            walked.append(last)
            touched = [trap for trap in active if self._touches(trap, feet[0] + x, feet[1] + y)]
            if touched:
                traps += [trap for trap in touched if all(trap is not other for other in traps)]
                length, gap = total, 0.0
            elif traps:
                gap += step
                if gap >= self.MIN_REFUGE:
                    break
        # As margens são folga, e não placa
        return max(0.0, length - self.MARGIN), traps, walked

    @staticmethod
    def _points_along(route: Sequence[Point], spacing: float = 6.0) -> list[Point]:
        """Pontos a cada spacing ao longo de um caminho que começa no personagem."""
        points, last = [(0.0, 0.0)], (0.0, 0.0)
        for target in route:
            steps = math.ceil(math.dist(last, target) / spacing)
            points += [
                (last[0] + (target[0] - last[0]) * i / steps, last[1] + (target[1] - last[1]) * i / steps)
                for i in range(1, steps + 1)
            ]
            last = target
        return points

    def _is_on(self, trap: SpikeTrap, x: float, y: float) -> bool:
        return abs(x - trap.x) <= self.HALF_W and abs(y - trap.y) <= self.HALF_H

    def _touches(self, trap: SpikeTrap, x: float, y: float) -> bool:
        return abs(x - trap.x) <= self.HALF_W + self.MARGIN and abs(y - trap.y) <= self.HALF_H + self.MARGIN

    def _search(self, frame: np.ndarray, memory: ExplorationMemory) -> None:
        assert self._matcher is not None
        found = [(x, y, s) for x, y, s in self._matcher.find_all(frame, self.DOWN, self.FIND_THRESHOLD)]
        found += [(x, y + self.UP_OFFSET, s) for x, y, s in self._matcher.find_all(frame, self.UP, self.FIND_THRESHOLD)]
        seen: set[int] = set()
        corrections: list[tuple[float, float]] = []
        for x, y, _ in sorted(found, key=lambda match: -match[2]):
            world = (memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2)
            trap = min(self.traps, key=lambda t: math.dist((t.x, t.y), world), default=None)
            if trap is None or math.dist((trap.x, trap.y), world) > self.SAME_TRAP_RADIUS:
                trap = SpikeTrap(*world)
                self.traps.append(trap)
            elif id(trap) not in seen:
                corrections.append((world[0] - trap.x, world[1] - trap.y))
                trap.x, trap.y = world  # corrige a deriva da odometria
            trap.misses = 0
            trap.deduced = False
            seen.add(id(trap))

        # A deriva é da câmera, então vale também para as placas que o corpo encobre agora
        if corrections:
            shift_x, shift_y = np.median(np.array(corrections), axis=0)
            for trap in self.traps:
                if id(trap) not in seen:
                    trap.x, trap.y = trap.x + float(shift_x), trap.y + float(shift_y)

        # Placa que deveria estar à vista e não está era engano ou ficou no lugar errado
        for trap in self.traps:
            if trap.deduced:
                continue  # quem confere esta é o complete_rows
            dx, dy = trap.x - memory.world_x, trap.y - memory.world_y
            in_view = abs(dx) < VIEW_W * 0.45 and -VIEW_H * 0.36 < dy < VIEW_H * 0.34
            near_player = abs(dx) < 120 and abs(dy) < 130
            if id(trap) not in seen and in_view and not near_player:
                trap.misses += 1
        self._forget_missing()
