"""Portão da caveira com argola no nariz: a saída da fase, sempre virada para baixo.

Fica com a grade fechada enquanto o chefe está vivo. Depois, passar por ele conclui a fase. Para a
exploração, é só um recuo pequeno sem nada novo, então ele precisa ser reconhecido.
"""

import math
from typing import Sequence

import numpy as np

from src.vision.detector import Detection
from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory
from src.vision.passages import TemplateFinder


class ExitGate:
    """Localiza o portão e guarda a posição dele no mapa da fase."""

    TEMPLATE = "exit_gate"
    THRESHOLD = 0.8  # em prints da fase, 0.95 ou mais. Fora do portão, no máximo 0.62.
    SEARCH_INTERVAL_FRAMES = 10
    SEARCH_OFFSET = 4  # frame do intervalo em que procura, para não coincidir com as outras buscas
    # Do nariz da caveira ao vão, para o centro da tela, que é o tronco do personagem
    THRESHOLD_BELOW = 85
    ARRIVAL_RADIUS = 45
    FRONT_BELOW = 210  # do nariz ao chão à frente da grade, por onde se chega
    MIN_BELOW = 60  # menos que isto abaixo do nariz, o personagem está ao lado ou atrás do muro do portão
    WALL_HALF = 250  # meia largura do muro em que ele fica, que é preciso contornar quando se vem de trás
    COVER_MARGIN = 40  # um inimigo tão perto do nariz pode estar encobrindo a caveira
    MAX_MISSES = 5  # buscas sem vê-lo onde deveria estar: mudou de andar ou a posição se perdeu

    def __init__(self, finder: TemplateFinder | None) -> None:
        self._finder = finder
        self.reset()

    def reset(self) -> None:
        self._position: tuple[float, float] | None = None
        self._misses = 0
        self._frame = 0

    def update(self, frame: np.ndarray, memory: ExplorationMemory, detections: Sequence[Detection] = ()) -> None:
        self._frame += 1
        if self._finder is None or self._frame % self.SEARCH_INTERVAL_FRAMES != self.SEARCH_OFFSET:
            return
        found = self._finder.find_all(frame, self.TEMPLATE, self.THRESHOLD)
        if found:
            x, y, _ = max(found, key=lambda match: match[2])
            self._position = (memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2)
            self._misses = 0
        elif self._position is not None:
            dx, dy = self._position[0] - memory.world_x, self._position[1] - memory.world_y
            if abs(dx) < VIEW_W * 0.4 and -VIEW_H * 0.35 < dy < VIEW_H * 0.35 and math.hypot(dx, dy) > 130:
                self._misses += not self._is_covered(dx, dy, frame.shape[1] / VIEW_W, detections)
                if self._misses >= self.MAX_MISSES:
                    self._position = None

    def _is_covered(self, dx: float, dy: float, scale: float, detections: Sequence[Detection]) -> bool:
        """Um chefe diante do portão esconde a caveira, e isso não prova que ela não está ali."""
        x, y, margin = (VIEW_W / 2 + dx) * scale, (VIEW_H / 2 + dy) * scale, self.COVER_MARGIN * scale
        return any(
            d.x1 - margin <= x <= d.x2 + margin and d.y1 - margin <= y <= d.y2 + margin for d in detections
        )

    def wall(self) -> tuple[float, float, float] | None:
        """Muro do portão no mapa: x inicial, x final e y, ou None se o portão não foi visto."""
        if self._position is None:
            return None
        x, y = self._position
        return x - self.WALL_HALF, x + self.WALL_HALF, y

    def offset(self, memory: ExplorationMemory) -> tuple[float, float] | None:
        """Posição do vão relativa ao personagem, na unidade do espaço global, ou None se não foi visto."""
        if self._position is None:
            return None
        return (
            self._position[0] - memory.world_x,
            self._position[1] + self.THRESHOLD_BELOW - memory.world_y,
        )

    def front(self) -> tuple[float, float] | None:
        """Ponto do mapa no chão à frente da grade, ou None se o portão não foi visto."""
        return None if self._position is None else (self._position[0], self._position[1] + self.FRONT_BELOW)

    def is_facing(self, memory: ExplorationMemory) -> bool:
        """O personagem está do lado da frente? De trás, o muro separa os dois, por mais perto que estejam."""
        return self._position is not None and memory.world_y - self._position[1] >= self.MIN_BELOW
