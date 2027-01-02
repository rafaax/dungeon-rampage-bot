"""Barris explosivos: golpear, sair de perto, esperar a explosão e só então passar.

Eles quebram os barris em volta. Segundo quem joga, explodem de 2 a 3 segundos depois do golpe. O alcance da explosão
ainda não foi medido, então a distância segura é folgada, e cada explosão vai para o log com o que dá para medir.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math

import numpy as np

from src.vision.barriers import EXPLOSIVE, BarrierTracker, Piece, TemplateFinder
from src.vision.navigator import NavGrid, NavPath, VisualNavigator
from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory

logger = logging.getLogger(__name__)

Point = tuple[float, float]


@dataclass
class Fuse:
    """Barril golpeado, que pode explodir a qualquer momento."""

    piece: Piece
    hit_at: float
    hp: float  # vida no momento do golpe
    on_purpose: bool = False  # para abrir passagem, e não por um golpe perdido
    chained: bool = False  # vizinho de um que explodiu, que pode ter sido aceso por ele
    unseen: int = 0  # buscas seguidas em que o barril não apareceu


@dataclass
class Target:
    """Barril escolhido para abrir passagem, enquanto vai até ele e golpeia."""

    piece: Piece
    progress_at: float
    best: float = math.inf
    hits: int = 0
    heading: Point = (0.0, 0.0)  # última direção do caminho


class Demolition:
    SEARCH_FRAMES = 10  # busca os barris; com um aceso, na metade do intervalo
    DECIDE_FRAMES = 5
    CONFIRMATIONS = 2
    BLAST = 100  # meia largura da área que a explosão pode abrir. Só serve para decidir se vale a pena.
    SAFE = 230  # distância a manter de um barril aceso e dos vizinhos dele
    CHAIN = 180  # até esta distância, uma explosão pode acender outro
    PASS_SECONDS = 8.0  # para chegar aonde o barril estava, depois da explosão
    REACH = 60  # do tronco ao barril para golpear
    THROUGH = 110  # sem chão livre ao lado dele, golpeia desta distância os barris comuns que estão no meio
    HITS = 2  # golpes antes de recuar: um pode errar, e dois saem em menos de meio segundo
    MIN_FUSE, MAX_FUSE = 0.8, 5.0  # antes disso ainda não explodiu; depois disso, não vai explodir
    CHAIN_FUSE = 3.5  # o mesmo para o vizinho, que pode nem ter sido aceso
    STALL_SECONDS = 6.0  # sem chegar mais perto do barril
    RETRY_SECONDS = 30.0
    MAX_DUDS = 3  # golpes sem explosão até deixar um barril de lado
    SAME_BARREL = 30

    def __init__(self, navigator: VisualNavigator, finder: TemplateFinder | None) -> None:
        self._navigator = navigator
        self._tracker = BarrierTracker(finder, kinds=(EXPLOSIVE,))
        self.reset()

    def reset(self) -> None:
        self._tracker.reset()
        self.fuse: Fuse | None = None
        self.target: Target | None = None
        self.explosions = 0
        self._opened: tuple[Point, float] | None = None  # onde o último barril explodiu, e até quando ir para lá
        self._frames = 0
        self._votes = 0
        self._ignore_until = 0.0
        self._duds: list[Point] = []

    @property
    def barrels(self) -> list[Piece]:
        return [p for p in self._tracker.pieces if sum(self._is_same(p, dud) for dud in self._duds) < self.MAX_DUDS]

    def update(
        self, frame: np.ndarray, grid: NavGrid, feet: bool, memory: ExplorationMemory, hp: float, now: float
    ) -> None:
        """Atualiza os barris à vista e confere se o que está aceso já explodiu."""
        self._frames += 1
        if self._frames % (self.SEARCH_FRAMES // 2 if self.fuse else self.SEARCH_FRAMES):
            return
        still_there = (lambda box: self._navigator.looks_solid(grid, box, feet)) if feet else None
        self._tracker.search(frame, memory, still_there)
        if self.fuse is not None:
            self._check_fuse(self.fuse, frame, grid, feet, memory, hp, now)

    def _check_fuse(
        self, fuse: Fuse, frame: np.ndarray, grid: NavGrid, feet: bool, memory: ExplorationMemory, hp: float, now: float
    ) -> None:
        elapsed = now - fuse.hit_at
        box = fuse.piece.box(memory)
        visible = self._tracker.is_visible(frame, fuse.piece, memory)
        fuse.unseen = 0 if visible or not self._tracker.is_on_screen(fuse.piece, memory) else fuse.unseen + 1
        # O dragão pode passar na frente: só vale de imediato se o chão embaixo dele apareceu
        cleared = fuse.unseen >= 1 and feet and not self._navigator.looks_solid(grid, box, feet)
        if elapsed >= self.MIN_FUSE and (cleared or fuse.unseen >= 4):
            logger.info(
                "O barril explodiu %.1f s depois do golpe. Eu estava a %.0f px, e a vida foi de %.0f%% para %.0f%%.",
                elapsed, self._distance(fuse.piece, memory), fuse.hp * 100, hp * 100,
            )
            self.explosions += 1
            if fuse.on_purpose:
                self._opened = (fuse.piece.x, fuse.piece.y), now
            self._tracker.forget(fuse.piece)
            near = [p for p in self.barrels if math.dist((p.x, p.y), (fuse.piece.x, fuse.piece.y)) <= self.CHAIN]
            self.fuse = Fuse(near[0], now, hp, fuse.on_purpose, chained=True) if near else None
        elif elapsed >= (self.CHAIN_FUSE if fuse.chained else self.MAX_FUSE):
            if not fuse.chained:
                logger.info("O barril não explodiu em %.1f s.", elapsed)
                self._duds.append((fuse.piece.x, fuse.piece.y))
            self.fuse = None

    def note_hit(self, direction: Point, feet: bool, memory: ExplorationMemory, hp: float, now: float) -> None:
        """Um golpe qualquer, mesmo de um combate, pode ter acendido um barril por perto."""
        if self.fuse is not None or self.target is not None:
            return
        for piece in self.barrels:
            x, y = self._gap(piece, feet, memory)
            gap = math.hypot(x, y)
            # Parado, não se sabe para onde ele está virado
            facing = direction == (0.0, 0.0) or x * direction[0] + y * direction[1] >= 0.5 * gap
            if gap <= self.REACH and facing:
                logger.info("Golpe perto de um barril explosivo. Afastando por precaução.")
                self.fuse = Fuse(piece, now, hp)
                return

    def consider(
        self, grid: NavGrid, feet: bool, memory: ExplorationMemory, enemies: Sequence[Point], exploring: bool, now: float
    ) -> bool:
        """Vale a pena explodir um barril? Nesse caso, escolhe o alvo.

        enemies são posições normalizadas, do mais perto ao mais longe. Com inimigos, a explosão precisa abrir caminho
        até algum, e nenhum pode estar ao alcance. Sem eles, e sem área nova alcançável, precisa abrir uma.
        """
        if self.target is not None:
            return True
        if now < self._ignore_until or self._frames % self.DECIDE_FRAMES:
            return False
        barrels = [p for p in self.barrels if self._tracker.is_on_screen(p, memory)]
        opens = bool(barrels) and feet and self._opens_way(grid, feet, memory, barrels, enemies, exploring)
        self._votes = self._votes + 1 if opens else 0
        if self._votes < self.CONFIRMATIONS:
            return False
        self._votes = 0
        reachable = [(path[1], piece) for piece in barrels if (path := self._way_to(piece, grid, feet, memory))]
        if not reachable:
            return False
        piece = min(reachable, key=lambda item: item[0])[1]
        self.target = Target(piece, progress_at=now)
        logger.info("Passagem fechada com um barril explosivo ao lado. Indo golpeá-lo.")
        return True

    def _opens_way(
        self,
        grid: NavGrid,
        feet: bool,
        memory: ExplorationMemory,
        barrels: list[Piece],
        enemies: Sequence[Point],
        exploring: bool,
    ) -> bool:
        boxes = []
        for x1, y1, x2, y2 in (piece.box(memory) for piece in barrels):
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            boxes.append((cx - self.BLAST, cy - self.BLAST, cx + self.BLAST, cy + self.BLAST))
        if enemies:
            near = enemies[:4]
            # Sem plan_through: um muro fino, como o de blocos em degraus, passaria por enfeite
            if any(self._navigator.reaches(grid, enemy, roomy=True) for enemy in near):
                return False
            opened = self._navigator.without(grid, boxes, feet)
            return any(self._navigator.reaches(opened, enemy) for enemy in near)
        return exploring and self._navigator.find_breach(grid, boxes, feet, memory) is not None

    def approach(
        self, grid: NavGrid, feet: bool, memory: ExplorationMemory, now: float
    ) -> tuple[Point, bool, NavPath | None] | None:
        """Direção até o barril, se é hora de golpear e o caminho. None se desistiu ou já golpeou o bastante."""
        target = self.target
        assert target is not None
        x, y = self._gap(target.piece, feet, memory)
        gap = math.hypot(x, y)
        if gap <= self.REACH:
            center = target.piece.x - memory.world_x, target.piece.y - memory.world_y
            norm = math.hypot(*center) or 1.0
            return (center[0] / norm, center[1] / norm), True, None
        found = self._way_to(target.piece, grid, feet, memory)
        if gap < target.best - 10.0:
            target.best, target.progress_at = gap, now
        elif now - target.progress_at >= self.STALL_SECONDS:
            self.give_up(now)
            return None
        if found is None:
            return target.heading, False, None  # uma falha de poucos frames na grade não o faz parar
        if len(found[0].cells) <= 1 and gap <= self.THROUGH:
            return (x / gap, y / gap), True, None
        target.heading = found[0].direction
        return found[0].direction, False, found[0]

    def count_hit(self, feet: bool, memory: ExplorationMemory, hp: float, now: float) -> None:
        target = self.target
        assert target is not None
        if math.hypot(*self._gap(target.piece, feet, memory)) > self.REACH:
            return  # acertou os barris comuns que estão na frente
        target.hits += 1
        if target.hits >= self.HITS:
            logger.info("Barril golpeado. Saindo de perto.")
            self.fuse, self.target = Fuse(target.piece, now, hp, on_purpose=True), None

    def give_up(self, now: float) -> None:
        logger.info("Não consegui chegar ao barril explosivo. Tentando de novo em %.0f s.", self.RETRY_SECONDS)
        self.target = None
        self._ignore_until = now + self.RETRY_SECONDS

    def is_safe(self, memory: ExplorationMemory) -> bool:
        return self.fuse is None or all(self._distance(p, memory) >= self.SAFE for p in self._dangerous())

    def way_out(self, grid: NavGrid, feet: bool, memory: ExplorationMemory) -> tuple[Point, NavPath | None]:
        """Direção para sair do alcance da explosão, e o caminho."""
        assert self.fuse is not None
        danger = [(p.x - memory.world_x, p.y - memory.world_y) for p in self._dangerous()]
        for cells in self._navigator.reachable_cells(grid):
            ys, xs = np.nonzero(cells)
            dx, dy = self._navigator.cell_offset(grid, xs, ys)
            # Um passo além do limite, para não parar bem em cima dele
            far = np.all([np.hypot(dx - x, dy - y) >= self.SAFE + 20 for x, y in danger], axis=0)
            if not far.any():
                continue
            # Perto dele, mas sem passar ao lado do barril
            x, y = danger[0]
            away = -(dx * x + dy * y) / (math.hypot(x, y) or 1.0)
            best = int(np.argmin(np.where(far, np.hypot(dx, dy) - 0.5 * away, np.inf)))
            path = self._navigator.plan_to(grid, (0.5 + dx[best] / VIEW_W, 0.5 + dy[best] / VIEW_H))
            if path is not None and len(path.cells) > 1:
                return path.direction, path
        x, y = danger[0]
        norm = math.hypot(x, y) or 1.0
        return (-x / norm, -y / norm), None

    def way_through(self, grid: NavGrid, memory: ExplorationMemory, now: float) -> NavPath | None:
        """Caminho até onde o barril explodiu, se a passagem abriu mesmo. None se não abriu ou se ele já chegou."""
        if self._opened is None:
            return None
        (x, y), opened_at = self._opened
        x, y = x - memory.world_x, y - memory.world_y
        path = self._navigator.plan_to(grid, (0.5 + x / VIEW_W, 0.5 + y / VIEW_H))
        if now - opened_at > self.PASS_SECONDS + self.CHAIN_FUSE or math.hypot(x, y) <= self.REACH or self.target:
            self._opened = None
            return None
        return path if path is not None and len(path.cells) > 1 else None

    def _dangerous(self) -> list[Piece]:
        assert self.fuse is not None
        lit = self.fuse.piece
        return [lit] + [p for p in self.barrels if p is not lit and math.dist((p.x, p.y), (lit.x, lit.y)) <= self.CHAIN]

    def _way_to(
        self, piece: Piece, grid: NavGrid, feet: bool, memory: ExplorationMemory
    ) -> tuple[NavPath, float] | None:
        """Caminho até o lugar de onde dá para golpear este barril, e o quanto ele custa."""
        x1, y1, x2, y2 = self._navigator.piece_area(piece.box(memory), feet)
        layers = list(self._navigator.reachable_cells(grid))
        for cells, limit in [(c, self.REACH - 10) for c in layers] + [(layers[0], self.THROUGH)]:
            ys, xs = np.nonzero(cells)
            dx, dy = self._navigator.cell_offset(grid, xs, ys)
            px, py = dx + VIEW_W / 2, dy + VIEW_H / 2
            gap = np.hypot(px - np.clip(px, x1, x2), py - np.clip(py, y1, y2))
            close = gap <= limit
            if not close.any():
                continue
            # O que vem pelos outros barris fica para quando nenhum tem acesso direto
            extra = VIEW_W if limit == self.THROUGH else 0
            cost = np.where(close, extra + np.hypot(dx, dy) + 2 * gap, np.inf)
            best = int(np.argmin(cost))
            path = self._navigator.plan_to(grid, (0.5 + dx[best] / VIEW_W, 0.5 + dy[best] / VIEW_H))
            if path is not None:
                return path, float(cost[best])
        return None

    def _gap(self, piece: Piece, feet: bool, memory: ExplorationMemory) -> Point:
        x1, y1, x2, y2 = self._navigator.piece_area(piece.box(memory), feet)
        cx, cy = VIEW_W / 2, VIEW_H / 2
        return min(max(cx, x1), x2) - cx, min(max(cy, y1), y2) - cy

    @staticmethod
    def _distance(piece: Piece, memory: ExplorationMemory) -> float:
        return math.dist((piece.x, piece.y), (memory.world_x, memory.world_y))

    def _is_same(self, piece: Piece, point: Point) -> bool:
        return math.dist((piece.x, piece.y), point) <= self.SAME_BARREL
