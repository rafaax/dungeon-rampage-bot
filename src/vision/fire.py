"""Lançadores de fogo: bocas vermelhas presas na parede que cospem um jato de tempos em tempos.

O jato não é parede, e às vezes o caminho passa por ele. O bot evita a faixa quando há outro caminho e não
fica parado nela.
"""

from dataclasses import dataclass
import math

import numpy as np

from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory
from src.vision.passages import Box, TemplateFinder


@dataclass(frozen=True)
class LauncherKind:
    """Lançador e a faixa alcançada pelo jato, em volta do centro do template, na unidade do espaço global."""

    template: str
    lane: Box


class FireTracker:
    """Localiza os lançadores e guarda a posição deles no mapa."""

    LENGTH, HALF_WIDTH = 270, 35
    KINDS = (
        LauncherKind("fire_down", (-HALF_WIDTH, 0, HALF_WIDTH, LENGTH)),
        LauncherKind("fire_left", (-LENGTH, -HALF_WIDTH, 0, HALF_WIDTH)),
        LauncherKind("fire_right", (0, -HALF_WIDTH, LENGTH, HALF_WIDTH)),
    )
    THRESHOLD = 0.72  # em prints do jogo, 0.77 ou mais. Fora deles, no máximo 0.66.
    SEARCH_INTERVAL_FRAMES = 20
    SEARCH_FRAMES = (1, 7, 13)  # quando procura cada tipo, em frames sem a busca das passagens
    SAME_LAUNCHER_RADIUS = 40

    def __init__(self, finder: TemplateFinder | None) -> None:
        self._finder = finder
        self.reset()

    def reset(self) -> None:
        self._launchers: list[tuple[LauncherKind, float, float]] = []
        self._frame = 0

    def update(self, frame: np.ndarray, memory: ExplorationMemory, search_all: bool = False) -> None:
        if self._finder is None:
            return
        for index, kind in enumerate(self.KINDS):
            if search_all or self._frame % self.SEARCH_INTERVAL_FRAMES == self.SEARCH_FRAMES[index]:
                for x, y, _ in self._finder.find_all(frame, kind.template, self.THRESHOLD):
                    self._remember(kind, memory.world_x + x - VIEW_W / 2, memory.world_y + y - VIEW_H / 2)
        self._frame += 1

    def lanes(self, memory: ExplorationMemory) -> list[Box]:
        """Faixas de fogo na posição que ocupam agora, em pixels de uma tela 1280x720."""
        boxes = []
        for kind, world_x, world_y in self._launchers:
            x, y = VIEW_W / 2 + world_x - memory.world_x, VIEW_H / 2 + world_y - memory.world_y
            left, top, right, bottom = kind.lane
            x1, x2 = max(0.0, x + left), min(float(VIEW_W), x + right)
            y1, y2 = max(0.0, y + top), min(float(VIEW_H), y + bottom)
            if x1 < x2 and y1 < y2:
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
        return boxes

    def _remember(self, kind: LauncherKind, x: float, y: float) -> None:
        self._launchers = [
            known for known in self._launchers
            if known[0] is not kind or math.dist(known[1:], (x, y)) > self.SAME_LAUNCHER_RADIUS
        ]
        self._launchers.append((kind, x, y))
