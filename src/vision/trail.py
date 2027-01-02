"""Rastro do caminho andado e pontos inexplorados que ficaram para trás.

O A* só enxerga a tela atual. Quando tudo nela já foi visitado, o rastro diz por onde voltar até o
último lugar de onde se via área nova. Ele é transitável por definição: o personagem passou por ali.
"""

from dataclasses import dataclass
import heapq
import math

Point = tuple[float, float]
Tile = tuple[int, int]


@dataclass
class Frontier:
    """Bloco inexplorado que pareceu alcançável a partir de um ponto do rastro."""

    node: int
    behind_hazard: bool
    seen_at: int  # contador de frames da última vez
    sightings: int = 1
    streak: int = 1  # frames seguidos à vista até agora
    misses: int = 0  # frames em que estava na tela, mas sem acesso
    free_at: int = -1  # última vez em que foi vista com acesso sem espinhos
    retries: int = 0  # vezes em que voltou a valer depois de descartada


class Trail:
    NODE_SPACING = 60  # distância entre os pontos guardados, na unidade do espaço global
    MERGE_RADIUS = 45  # passar tão perto de um ponto antigo é voltar a ele; menor que a grossura de um muro
    ARRIVAL_RADIUS = 100
    # Frames quase seguidos em que um bloco precisa ser visto para valer. Falhas da máscara duram poucos.
    MIN_SIGHTINGS = 5
    MAX_SIGHTING_GAP = 3
    # Frames no ponto de retorno sem ver a área nova para dá-la por perdida
    MAX_ARRIVED_FRAMES = 8
    # Uma saída que de perto se mostra fechada é descartada. A conta não zera quando ela volta a parecer
    # aberta de longe, senão ele iria e voltaria para sempre. A proporção protege uma saída real que o
    # dragão ou um inimigo cobriu por instantes.
    MIN_MISSES, MISSES_PER_SIGHTING = 8, 0.25
    RECENT_FRAMES = 100  # além disso, pode ser vista de outra sala, onde não ter acesso é normal
    # Vezes em que a área atrás de espinhos, que pode ser a única saída, volta a valer depois de descartada
    MAX_RETRIES = 2
    SAME_LEAD_TILES = 3  # blocos tão próximos são a mesma saída, vista de outro lugar

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.nodes: list[Point] = []
        self._links: list[set[int]] = []
        self._current = -1
        self._frame = 0
        self.frontiers: dict[Tile, Frontier] = {}
        self._shelved: dict[Tile, Frontier] = {}  # atrás de espinhos e descartadas sem ele ter ido lá
        # Para onde está voltando: ponto do rastro e se a área nova de lá fica atrás de espinhos
        self.target: tuple[int, bool] | None = None
        self.lead: Tile | None = None  # área nova em curso rumo ao portão já visto
        self.arrived_frames = 0  # frames no ponto de retorno sem achar a área nova
        self.remaining = 0.0  # quanto falta andar até ele
        self.crossing: Point | None = None  # destino além dos espinhos, enquanto os atravessa
        self.crossing_from: Point = (0.0, 0.0)  # de onde saiu para atravessar
        self.crossing_stepped = False  # já pisou nas placas nesta travessia
        self.crossing_lost = 0  # frames seguidos sem caminho até ele

    def walk_to(self, x: float, y: float) -> None:
        """Registra a posição do personagem. Chamado uma vez por frame."""
        self._frame += 1
        if self.nodes and math.dist(self.nodes[self._current], (x, y)) < self.NODE_SPACING:
            return
        nearest = min(range(len(self.nodes)), key=lambda i: math.dist(self.nodes[i], (x, y)), default=None)
        if nearest is None or math.dist(self.nodes[nearest], (x, y)) > self.MERGE_RADIUS:
            nearest = len(self.nodes)
            self.nodes.append((x, y))
            self._links.append(set())
        if self._current >= 0 and nearest != self._current:
            self._links[self._current].add(nearest)
            self._links[nearest].add(self._current)
        self._current = nearest

    def note_frontiers(
        self, tiles: set[Tile], behind_hazard: bool, tile_size: float = 0.0, closest: bool = False
    ) -> None:
        """Anota os blocos inexplorados que estão alcançáveis agora.

        Para os atrás de espinhos, com tile_size, guarda o ponto mais perto deles: de longe, eles podem estar fora da
        tela, e é ali que se espera. Com closest, faz o mesmo com os livres.
        """
        for tile in tiles:
            known = self.frontiers.get(tile)
            if known is None:
                self.frontiers[tile] = Frontier(
                    self._current, behind_hazard, self._frame, free_at=-1 if behind_hazard else self._frame
                )
                continue
            if known.seen_at != self._frame:
                lapsed = self._frame - known.seen_at > self.MAX_SIGHTING_GAP
                known.sightings = 1 if lapsed and not self.is_confirmed(tile) else known.sightings + 1
                known.streak = known.streak + 1 if self._frame - known.seen_at == 1 else 1
                known.seen_at = self._frame
            if not behind_hazard:
                known.free_at = self._frame
            # Vale o acesso atual. As placas de espinhos podem ser reconhecidas só depois de a área ser
            # anotada, e um acesso livre que aparece depois passa a ser o preferido.
            lost_access = behind_hazard and self._frame - known.free_at > self.MAX_SIGHTING_GAP
            if known.behind_hazard != behind_hazard and (lost_access or not behind_hazard):
                known.node, known.behind_hazard = self._current, behind_hazard
            elif known.behind_hazard == behind_hazard and (behind_hazard or closest) and tile_size:
                center = (tile[0] + 0.5) * tile_size, (tile[1] + 0.5) * tile_size
                if math.dist(self.nodes[self._current], center) < math.dist(self.nodes[known.node], center):
                    known.node = self._current

    def find_closed(self, on_screen: set[Tile]) -> list[Tile]:
        """Retira e devolve os blocos na tela que se mostraram inalcançáveis."""
        closed = []
        open_now = {tile for tile, frontier in self.frontiers.items() if frontier.seen_at == self._frame}
        for tile in on_screen & self.frontiers.keys():
            frontier = self.frontiers[tile]
            # Com um vizinho acessível, a saída continua ali, só que um pouco ao lado
            around = {(tile[0] + dx, tile[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
            if around & open_now or self._frame - frontier.seen_at > self.RECENT_FRAMES:
                continue
            frontier.misses += 1
            if frontier.misses >= max(self.MIN_MISSES, frontier.sightings * self.MISSES_PER_SIGHTING):
                closed.append(tile)
                self.drop(tile)
        return closed

    def drop(self, tile: Tile) -> None:
        """Descarta um bloco. Atrás de espinhos, guarda-o para quando não houver mais nada a explorar."""
        confirmed = self.is_confirmed(tile)
        frontier = self.frontiers.pop(tile)
        if frontier.behind_hazard and confirmed and frontier.retries < self.MAX_RETRIES:
            self._shelved[tile] = frontier

    def take_shelved(self) -> list[Tile]:
        """Devolve aos blocos inexplorados os que estavam guardados."""
        shelved, self._shelved = self._shelved, {}
        for tile, frontier in shelved.items():
            frontier.misses = 0
            frontier.retries += 1
            self.frontiers[tile] = frontier
        return list(shelved)

    def is_steady(self, tile: Tile) -> bool:
        """Está à vista sem falhas nos últimos frames? Basta para largar o que se estava fazendo."""
        frontier = self.frontiers.get(tile)
        return frontier is not None and frontier.streak >= self.MIN_SIGHTINGS

    def is_confirmed(self, tile: Tile) -> bool:
        frontier = self.frontiers.get(tile)
        return frontier is not None and frontier.sightings >= self.MIN_SIGHTINGS

    def forget_target(self) -> list[Tile]:
        """Desiste do ponto de retorno: chegou lá e não havia nada novo, ou não conseguiu chegar.

        Devolve os blocos que ele prometia.
        """
        dropped = [tile for tile, frontier in self.frontiers.items() if (frontier.node, frontier.behind_hazard) == self.target]
        if self.lead in dropped:
            # Do mesmo ponto se viam outras saídas, que continuam valendo
            dropped = [tile for tile in dropped if math.dist(tile, self.lead) <= self.SAME_LEAD_TILES]
        for tile in dropped:
            self.drop(tile)
        self.target = self.crossing = None
        return dropped

    def route_back(self, attractor: Point | None = None, tile_size: float = 0.0) -> tuple[list[Point], bool] | None:
        """Pontos do rastro até a área inexplorada mais próxima e se ela fica atrás de espinhos.

        Cruzar espinhos fica para quando não há outra área. Com attractor, a distância até ele também pesa.
        """
        # Um mesmo ponto pode ter área nova livre e atrás de espinhos: são alvos distintos
        goals = {(f.node, f.behind_hazard) for tile, f in self.frontiers.items() if self.is_confirmed(tile)}
        if goals and self._current >= 0:
            distance, parent = self._distances()
            goals = {goal for goal in goals if goal[0] in distance}
        if not goals or self._current < 0:
            self.target = None
            return None

        # Mantém o alvo em curso para não ficar alternando entre dois de custo parecido
        if self.target not in goals:
            extra = dict.fromkeys(goals, 0.0)
            if attractor is not None:
                for goal in goals:
                    extra[goal] = min(
                        math.dist(((col + 0.5) * tile_size, (row + 0.5) * tile_size), attractor)
                        for (col, row), f in self.frontiers.items()
                        if (f.node, f.behind_hazard) == goal
                    )
            self.target = min(goals, key=lambda goal: (goal[1], distance[goal[0]] + extra[goal]))
            self.arrived_frames = 0
        node, behind_hazard = self.target
        self.remaining = distance[node]
        return self._points_to(node, parent), behind_hazard

    @property
    def here(self) -> int:
        """Ponto do rastro em que o personagem está, ou -1 no começo."""
        return self._current

    def best_lead(
        self, usable: dict[Tile, float], tile_size: float, weight: float, hazard_cost: float, keep: float
    ) -> tuple[Tile, float] | None:
        """Área nova que mais promete levar a um lugar e o custo dela. usable diz quanto falta a partir de cada bloco.

        O custo soma o que há para andar e, com peso maior, o que ainda faltará ao chegar. A escolha em curso só muda
        por outra que custe pelo menos keep a menos, para não ficar alternando entre duas parecidas.
        """
        if self._current < 0:
            return None
        distance, _ = self._distances()
        here = self.nodes[self._current]
        costs = {}
        for tile, remaining in usable.items():
            frontier = self.frontiers[tile]
            center = (tile[0] + 0.5) * tile_size, (tile[1] + 0.5) * tile_size
            if frontier.seen_at == self._frame and not frontier.behind_hazard:
                walk = math.dist(here, center)
            elif frontier.node in distance:
                walk = distance[frontier.node] + math.dist(self.nodes[frontier.node], center)
            else:
                continue
            costs[tile] = walk + weight * remaining + hazard_cost * frontier.behind_hazard
        if not costs:
            self.lead = None
            return None
        if self.lead is not None and not (self.lead in costs and self.is_reachable_now(self.lead)):
            # Um bloco depois da borda da tela sai de vista quando ele anda. A mesma saída continua em um vizinho.
            near = [t for t in costs if self.is_reachable_now(t) and math.dist(t, self.lead) <= self.SAME_LEAD_TILES]
            self.lead = min(near, key=lambda tile: costs[tile], default=self.lead)
        best = min(costs, key=lambda tile: costs[tile])
        if self.lead in costs and costs[self.lead] < costs[best] + keep:
            best = self.lead
        self.lead = best
        return best, costs[best]

    def is_reachable_now(self, tile: Tile) -> bool:
        """Está na tela, com acesso sem espinhos, neste frame?"""
        frontier = self.frontiers[tile]
        return frontier.seen_at == self._frame and not frontier.behind_hazard

    def route_to(self, node: int) -> tuple[list[Point], float] | None:
        """Pontos do rastro até este e quanto falta andar."""
        if self._current < 0:
            return None
        distance, parent = self._distances()
        return (self._points_to(node, parent), distance[node]) if node in distance else None

    def _points_to(self, node: int, parent: dict[int, int]) -> list[Point]:
        route = [node]
        while route[-1] != self._current:
            route.append(parent[route[-1]])
        return [self.nodes[n] for n in reversed(route)]

    def _distances(self) -> tuple[dict[int, float], dict[int, int]]:
        distance, parent = {self._current: 0.0}, {self._current: self._current}
        heap = [(0.0, self._current)]
        while heap:
            base, node = heapq.heappop(heap)
            if base > distance[node]:
                continue
            for other in self._links[node]:
                cost = base + math.dist(self.nodes[node], self.nodes[other])
                if cost < distance.get(other, math.inf):
                    distance[other], parent[other] = cost, node
                    heapq.heappush(heap, (cost, other))
        return distance, parent
