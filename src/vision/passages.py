"""Passagens que a máscara de obstáculos confunde com parede: ponte, arcos no muro e portão da coroa.

As tábuas da ponte e as pedras do arco têm o mesmo contorno forte de um muro. Sem reconhecê-las, o
outro lado fica isolado para o A* e a fase não avança.
"""

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory

Box = tuple[int, int, int, int]  # x1, y1, x2, y2


class TemplateFinder(Protocol):
    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[float, float, float]]: ...


class PassageFinder(TemplateFinder, Protocol):
    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float: ...


@dataclass(frozen=True)
class OpenSign:
    """Trecho da passagem que só tem esta aparência com a grade dela aberta."""

    template: str
    threshold: float
    below: int  # do centro do template da passagem até o centro deste, na vertical


@dataclass(frozen=True)
class PassageKind:
    """Tipo de passagem: o template que a identifica e as áreas livres em volta do centro dele.

    As áreas valem para o centro da tela, que é o tronco do personagem, e não os pés. Por isso ficam
    mais para cima do que o chão desenhado. Estão na unidade do espaço global.
    """

    template: str
    threshold: float
    areas: tuple[Box, ...]
    open_sign: OpenSign | None = None  # None se a passagem está sempre aberta


# Em prints da ponte a semelhança passa de 0.80. Nos 380 prints de outras fases, no máximo 0.36.
# A área vence as estacas das pontas e não chega às bordas das muretas.
WOOD_BRIDGE = PassageKind("wood_bridge", 0.6, ((-110, -50, 110, 28),))
# Só o alto do arco, que o personagem não encobre ao entrar. Fora dele, no máximo 0.54. O caminho sobe
# pelo vão, desde o chão à frente dele, e segue para a direita pela faixa escondida atrás do muro.
STONE_ARCH = PassageKind("stone_arch", 0.7, ((-17, -49, 58, 120), (-17, -49, 190, 16)))

# O mesmo arco, 30% maior. Fora dele, no máximo 0.61. A saída é reta, por trás do muro.
STONE_ARCH_LARGE = PassageKind("stone_arch_large", 0.75, ((-52, -85, 52, 120),))
# Portão com um martelo que balança no vão. A coroa no alto não se mexe: inteira na tela, passa de 0.80, e
# fora dele fica em no máximo 0.41. O martelo é ignorado: o dano é aceitável e esperar não compensa.
CROWN_GATE = PassageKind("crown_gate", 0.7, ((-82, -75, 82, 150),))

# Dois arcos lado a lado com um pilar no meio. Fora dele, no máximo 0.56. O medalhão do meio identifica, e
# as áreas são os dois vãos, sem o pilar.
DOUBLE_ARCH = PassageKind("double_arch", 0.75, ((-100, -65, -24, 130), (24, -65, 100, 130)))

# Arco cinza com ameias, sobre uma grade que um botão de chão abre. Fechada, ela desce até o chão. Aberta, só a
# ponta aparece no alto do vão, com chão embaixo. A área vai do vão até o chão que o muro esconde, atrás das ameias,
# e para antes da barreira de caixotes que costuma vir logo depois.
# O mesmo arco, com a grade fechada, fica atrás do personagem no início das fases. Em 67 imagens de outras partidas, o
# sinal de aberto não passa de 0.66 nele. Com o vão à vista, passa de 0.80 na grade aberta.
GRAY_ARCH = PassageKind(
    "gray_arch", 0.75, ((-82, -88, 82, 60),), OpenSign("gray_arch_open", 0.75, below=68)
)


class PassageTracker:
    """Localiza passagens e guarda a posição delas no mapa, pois o personagem as encobre ao atravessar."""

    KINDS = (WOOD_BRIDGE, STONE_ARCH, STONE_ARCH_LARGE, CROWN_GATE, DOUBLE_ARCH, GRAY_ARCH)
    # Abaixo desta distância é a mesma passagem vista de novo, e só a posição é corrigida
    SAME_PASSAGE_RADIUS = 200
    # Cada busca custa cerca de 8 ms. Entre uma e outra, a posição no mapa basta.
    SEARCH_INTERVAL_FRAMES = 12
    SEARCH_SPACING = 2  # frames entre a busca de um tipo e a do seguinte
    SIGN_RADIUS = 4  # folga, em pixels, para a posição que a busca em meia resolução dá

    def __init__(self, finder: PassageFinder | None) -> None:
        self._finder = finder
        self.reset()

    def reset(self) -> None:
        self._passages: list[tuple[PassageKind, float, float]] = []
        self._frame = 0

    def update(self, frame: np.ndarray, memory: ExplorationMemory, search_all: bool = False) -> list[Box]:
        """Áreas livres das passagens conhecidas, em pixels deste frame.

        Procura um tipo por vez, em frames diferentes, para não somar os custos. Com search_all,
        procura todos agora.
        """
        if self._finder is None:
            return []
        for index, kind in enumerate(self.KINDS):
            if search_all or self._frame % self.SEARCH_INTERVAL_FRAMES == index * self.SEARCH_SPACING:
                self._search(frame, memory, kind)
        self._frame += 1

        h, w = frame.shape[:2]
        scale_x, scale_y = w / VIEW_W, h / VIEW_H
        boxes = []
        for kind, world_x, world_y in self._passages:
            x, y = VIEW_W / 2 + world_x - memory.world_x, VIEW_H / 2 + world_y - memory.world_y
            for left, top, right, bottom in kind.areas:
                x1, x2 = max(0.0, x + left), min(float(VIEW_W), x + right)
                y1, y2 = max(0.0, y + top), min(float(VIEW_H), y + bottom)
                if x1 < x2 and y1 < y2:
                    boxes.append((int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)))
        return boxes

    def _search(self, frame: np.ndarray, memory: ExplorationMemory, kind: PassageKind) -> None:
        assert self._finder is not None
        found = [
            (memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2)
            for x, y, _ in self._finder.find_all(frame, kind.template, kind.threshold)
            if self._is_open(frame, memory, kind, x, y)
        ]
        self._passages = [
            p for p in self._passages
            if p[0] is not kind or all(math.dist(p[1:], new) > self.SAME_PASSAGE_RADIUS for new in found)
        ]
        self._passages += [(kind, x, y) for x, y in found]

    def _is_open(self, frame: np.ndarray, memory: ExplorationMemory, kind: PassageKind, x: float, y: float) -> bool:
        """Dá para passar? Uma grade já vista aberta continua valendo, pois ao passar o personagem encobre o vão."""
        assert self._finder is not None
        sign = kind.open_sign
        if sign is None:
            return True
        world = memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2
        if any(known is kind and math.dist(at, world) <= self.SAME_PASSAGE_RADIUS for known, *at in self._passages):
            return True
        return self._finder.score_near(frame, sign.template, (x, y + sign.below), self.SIGN_RADIUS) >= sign.threshold
