"""Obstáculos quebráveis que podem fechar o caminho, como as fileiras de caixotes.

Aqui só se reconhecem as peças e se guarda onde elas estão. Quem decide se elas fecham mesmo o caminho é o
VisualNavigator.find_breach: a maioria dos caixotes do jogo é enfeite encostado em uma parede.
"""

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory

Box = tuple[int, int, int, int]  # x1, y1, x2, y2


class TemplateFinder(Protocol):
    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[float, float, float]]: ...

    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float: ...


@dataclass(frozen=True)
class BarrierKind:
    """Tipo de peça quebrável: o template que a identifica e a área que ela ocupa em volta do centro dele."""

    template: str
    threshold: float
    half_w: int
    half_h: int


# Nas 130 imagens do dataset, entre claras, escuras e de gelo, tudo que passou de 0.55 na área jogável era caixote.
# Um barril, a peça mais parecida, não passa.
CRATE = BarrierKind("crate", 0.55, 20, 24)
# O template é só o miolo, porque o chão aparece nos cantos. Nas mesmas imagens e nas partidas gravadas, tudo que
# passou de 0.60 era barril. O explosivo, que tem uma caveira em chamas, fica fora: chega a 0.45.
BARREL = BarrierKind("barrel", 0.60, 20, 24)
# O emblema da caveira em chamas. Nas partidas gravadas, todos passam de 0.65, e nada mais passa de 0.50. Não entra nas
# peças comuns: golpeado, explode, e quem cuida dele é o Demolition.
EXPLOSIVE = BarrierKind("explosive_barrel", 0.62, 20, 24)


@dataclass(frozen=True)
class Piece:
    """Uma peça e o centro dela no mapa da fase."""

    kind: BarrierKind
    x: float
    y: float

    def box(self, memory: ExplorationMemory) -> Box:
        """Área que a peça ocupa na tela, em pixels de 1280x720."""
        x, y = VIEW_W / 2 + self.x - memory.world_x, VIEW_H / 2 + self.y - memory.world_y
        half_w, half_h = self.kind.half_w, self.kind.half_h
        return round(x - half_w), round(y - half_h), round(x + half_w), round(y + half_h)


class BarrierTracker:
    """Localiza as peças quebráveis da tela e guarda a posição delas no mapa."""

    KINDS = (CRATE, BARREL)
    # A busca na tela toda usa metade da resolução, e ali a semelhança cai até 0.15 conforme a posição da peça
    COARSE_MARGIN = 0.05
    REFINE_RADIUS = 4
    # Abaixo desta distância é a mesma peça vista de novo. Vizinhas ficam a 40 px uma da outra.
    SAME_PIECE_RADIUS = 28
    # Até esta distância do centro da tela, o personagem, o nome dele e o dragão podem encobrir uma peça
    COVERED_RADIUS = 130
    # Faixa da tela sem a HUD, onde um item no inventário pode parecer uma peça
    TOP, BOTTOM = 80, 640

    def __init__(self, finder: TemplateFinder | None, kinds: tuple[BarrierKind, ...] | None = None) -> None:
        self._finder = finder
        self._kinds = self.KINDS if kinds is None else kinds
        self.reset()

    def reset(self) -> None:
        self.pieces: list[Piece] = []

    def search(
        self, frame: np.ndarray, memory: ExplorationMemory, still_there: Callable[[Box], bool] | None = None
    ) -> None:
        """Procura peças na tela toda. Custa cerca de 7 ms: quem chama escolhe quando vale a pena.

        Das guardadas que deviam aparecer e não aparecem, ficam as que still_there confirma, porque um inimigo ou o
        dragão pode estar na frente. Sem ele, só ficam as perto do personagem.
        """
        if self._finder is None:
            return
        if still_there is None:
            self.pieces = [piece for piece in self.pieces if not self._should_be_visible(piece, memory)]
        else:
            self.pieces = [
                piece for piece in self.pieces
                if not self.is_on_screen(piece, memory) or still_there(piece.box(memory))
            ]
        for kind in self._kinds:
            for x, y, _ in self._finder.find_all(frame, kind.template, kind.threshold - self.COARSE_MARGIN):
                if not self.TOP < y < self.BOTTOM or not self._matches(frame, kind, (x, y), self.REFINE_RADIUS):
                    continue
                found = Piece(kind, memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2)
                self.pieces = [
                    p for p in self.pieces
                    if p.kind is not kind or math.dist((p.x, p.y), (found.x, found.y)) > self.SAME_PIECE_RADIUS
                ]
                self.pieces.append(found)

    def is_visible(self, frame: np.ndarray, piece: Piece, memory: ExplorationMemory) -> bool:
        """Confere uma peça só, perto de onde ela deveria estar. Custa bem menos que a busca."""
        x, y = VIEW_W / 2 + piece.x - memory.world_x, VIEW_H / 2 + piece.y - memory.world_y
        return self._finder is not None and self._matches(frame, piece.kind, (x, y), self.SAME_PIECE_RADIUS // 2)

    def forget(self, piece: Piece) -> None:
        self.pieces = [p for p in self.pieces if p is not piece and math.dist((p.x, p.y), (piece.x, piece.y)) > 1.0]

    def _should_be_visible(self, piece: Piece, memory: ExplorationMemory) -> bool:
        away = math.dist((piece.x, piece.y), (memory.world_x, memory.world_y))
        return self.is_on_screen(piece, memory) and away > self.COVERED_RADIUS

    def is_on_screen(self, piece: Piece, memory: ExplorationMemory) -> bool:
        x1, y1, x2, y2 = piece.box(memory)
        return x1 >= 0 and x2 <= VIEW_W and y1 >= self.TOP and y2 <= self.BOTTOM

    def _matches(self, frame: np.ndarray, kind: BarrierKind, center: tuple[float, float], radius: int) -> bool:
        assert self._finder is not None
        return self._finder.score_near(frame, kind.template, center, radius) >= kind.threshold
