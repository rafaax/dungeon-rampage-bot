"""Separa inimigos de enfeites que o detector confunde com eles, como pilhas de caveiras.

Um enfeite tem confiança baixa e nunca sai do lugar. Um inimigo parado costuma ter confiança alta, e um
que se move troca de posição no mapa.
"""

from dataclasses import dataclass
import math

from src.vision.detector import Detection
from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory


@dataclass
class _Suspect:
    x: float
    y: float
    visible_seconds: float = 0.0


class DecoyFilter:
    # Em prints do jogo, os enfeites chegam a 0.72. Os inimigos inteiros na tela ficam de 0.77 para cima.
    SURE_CONFIDENCE = 0.75
    SAME_PLACE_RADIUS = 30
    STILL_SECONDS = 2.5
    # Colado nele pode ser um inimigo encoberto na luta, então demora mais para descartar
    NEAR_RADIUS, NEAR_STILL_SECONDS = 150, 8.0
    # O detector às vezes marca o próprio personagem, que está sempre no centro da tela
    SELF_RADIUS = 40

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._suspects: list[_Suspect] = []
        self._last_at: float | None = None

    def keep_enemies(
        self, enemies: list[Detection], frame_size: tuple[int, int], memory: ExplorationMemory, now: float
    ) -> list[Detection]:
        elapsed = 0.0 if self._last_at is None else min(now - self._last_at, 0.5)
        self._last_at = now
        kept = []
        for enemy in enemies:
            if enemy.confidence >= self.SURE_CONFIDENCE:
                kept.append(enemy)
                continue
            dx = enemy.center[0] * VIEW_W / frame_size[0] - VIEW_W / 2
            dy = enemy.center[1] * VIEW_H / frame_size[1] - VIEW_H / 2
            distance = math.hypot(dx, dy)
            if distance <= self.SELF_RADIUS:
                continue
            suspect = self._find(memory.world_x + dx, memory.world_y + dy)
            suspect.visible_seconds += elapsed
            limit = self.NEAR_STILL_SECONDS if distance <= self.NEAR_RADIUS else self.STILL_SECONDS
            if suspect.visible_seconds < limit:
                kept.append(enemy)
        return kept

    def _find(self, x: float, y: float) -> _Suspect:
        for suspect in self._suspects:
            if math.dist((suspect.x, suspect.y), (x, y)) <= self.SAME_PLACE_RADIUS:
                return suspect
        suspect = _Suspect(x, y)
        self._suspects = [*self._suspects[-60:], suspect]
        return suspect
