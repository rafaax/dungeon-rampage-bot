import math
import time
from typing import Any
import numpy as np

from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection, ObjectDetector
from src.vision.hud import HudState
from src.vision.stuck import StuckDetector


class MicroFSM:
    """Controla movimentação, combate (J/K/L), cura (1/2), loot e desvio de paredes."""

    def __init__(
        self,
        config: dict[str, Any],
        detector: ObjectDetector,
        controller: InputController,
    ) -> None:
        combat_cfg = config["combat"]
        self.retreat_hp_threshold: float = combat_cfg["retreat_hp_threshold"]
        self.potion_hp_threshold: float = combat_cfg["potion_hp_threshold"]

        self.detector = detector
        self.controller = controller
        self.stuck_detector = StuckDetector(
            timeout_seconds=combat_cfg["stuck_timeout_seconds"],
            diff_threshold=combat_cfg["stuck_diff_threshold"],
        )

        self.state = MicroState.EXPLORE
        self._unstuck_until: float = 0.0
        self._unstuck_dir: tuple[float, float] = (0.0, 1.0)

    def step(self, frame: np.ndarray, hud: HudState) -> None:
        h, w = frame.shape[:2]
        player_center = (w // 2, h // 2)
        detections = self.detector.detect(frame)

        enemies = [d for d in detections if d.label == "enemy"]
        loots = [d for d in detections if d.label == "loot"]

        now = time.monotonic()

        # 1. Manobra ativa de desvio de parede
        if now < self._unstuck_until:
            self.state = MicroState.UNSTUCK
            self.controller.set_movement(*self._unstuck_dir)
            return

        # 2. Prioridade máxima: sobrevivência
        if hud.hp_ratio <= self.retreat_hp_threshold and enemies:
            self.state = MicroState.RETREAT_AND_HEAL
            if hud.hp_ratio <= self.potion_hp_threshold:
                self.controller.press("potion_1")
            if hud.rampage_ready:
                self.controller.press("rampage")
            dx, dy = self._away_from_enemies(player_center, enemies)
            self.controller.set_movement(dx, dy)
            return

        # 3. Combate
        if enemies:
            self.state = MicroState.COMBAT
            if hud.rampage_ready:
                self.controller.press("rampage")
            nearest = self._nearest(player_center, enemies)
            dx, dy, dist = self._vector_to(player_center, nearest.center)
            moving = self.controller.set_movement(dx, dy) if dist > 90 else self.controller.set_movement(0.0, 0.0)
            # Alterna entre arma secundária (K) quando há vários inimigos e principal (J)
            if len(enemies) >= 3:
                self.controller.press("weapon_2")
            else:
                self.controller.press("weapon_1")
            self._check_stuck(frame, moving)
            return

        # 4. Coletar loot próximo
        if loots:
            self.state = MicroState.COLLECT_LOOT
            nearest_loot = self._nearest(player_center, loots)
            dx, dy, _ = self._vector_to(player_center, nearest_loot.center)
            moving = self.controller.set_movement(dx, dy)
            self._check_stuck(frame, moving)
            return

        # 5. Exploração padrão
        self.state = MicroState.EXPLORE
        moving = self.controller.set_movement(1.0, 0.0)
        self._check_stuck(frame, moving)

    def _check_stuck(self, frame: np.ndarray, is_moving: bool) -> None:
        if self.stuck_detector.update(frame, is_moving):
            self._unstuck_until = time.monotonic() + 0.7
            # Alterna direção perpendicular para contornar pilares/muros
            self._unstuck_dir = (0.0, -1.0) if self._unstuck_dir[1] > 0 else (0.0, 1.0)
            self.stuck_detector.reset()

    @staticmethod
    def _nearest(origin: tuple[int, int], items: list[Detection]) -> Detection:
        return min(items, key=lambda d: math.hypot(d.center[0] - origin[0], d.center[1] - origin[1]))

    @staticmethod
    def _vector_to(origin: tuple[int, int], target: tuple[int, int]) -> tuple[float, float, float]:
        vx = target[0] - origin[0]
        vy = target[1] - origin[1]
        dist = math.hypot(vx, vy) or 1.0
        return vx / dist, vy / dist, dist

    @staticmethod
    def _away_from_enemies(origin: tuple[int, int], enemies: list[Detection]) -> tuple[float, float]:
        avg_x = sum(e.center[0] for e in enemies) / len(enemies)
        avg_y = sum(e.center[1] for e in enemies) / len(enemies)
        vx = origin[0] - avg_x
        vy = origin[1] - avg_y
        dist = math.hypot(vx, vy) or 1.0
        return vx / dist, vy / dist
