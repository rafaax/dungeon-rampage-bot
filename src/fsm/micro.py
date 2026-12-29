import logging
import math
import time
from typing import Any
import numpy as np

from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection, ObjectDetector
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.screens import ScreenDetector
from src.vision.stuck import StuckDetector

logger = logging.getLogger(__name__)

# Direções de exploração com viés de avanço (Norte / Leste predominantes nas dungeons)
EXPLORE_DIRECTIONS: list[tuple[float, float]] = [
    (0.0, -1.0),   # Cima (avanço principal)
    (1.0, 0.0),    # Direita (avanço principal)
    (0.7, -0.7),   # Diagonal cima-direita
    (-0.7, -0.7),  # Diagonal cima-esquerda (contorno)
    (0.7, 0.7),    # Diagonal baixo-direita (contorno)
    (-1.0, 0.0),   # Esquerda (último recurso)
    (0.0, 1.0),    # Baixo (último recurso)
]


class MicroFSM:
    """Controla movimentação, perseguição, combate (J/K/L), cura (1/2), loot e desvio de paredes."""

    def __init__(
        self,
        config: dict[str, Any],
        detector: ObjectDetector,
        controller: InputController,
        screen_detector: ScreenDetector | None = None,
    ) -> None:
        combat_cfg = config["combat"]
        self.retreat_hp_threshold: float = combat_cfg["retreat_hp_threshold"]
        self.potion_hp_threshold: float = combat_cfg["potion_hp_threshold"]
        self.attack_range_ratio: float = combat_cfg.get("attack_range_ratio", 0.11)
        self.melee_stop_ratio: float = combat_cfg.get("melee_stop_ratio", 0.055)
        self.attack_cooldown: float = combat_cfg.get("attack_cooldown_seconds", 0.24)
        self.enemy_min_confidence: float = combat_cfg.get("enemy_min_confidence", 0.55)
        self.loot_min_confidence: float = combat_cfg.get("loot_min_confidence", 0.62)

        self.detector = detector
        self.controller = controller
        self.screen_detector = screen_detector
        self.navigator = VisualNavigator()
        self.stuck_detector = StuckDetector(
            timeout_seconds=combat_cfg["stuck_timeout_seconds"],
            min_camera_shift=combat_cfg.get("min_camera_shift", 0.35),
        )

        self.state = MicroState.EXPLORE
        self._next_attack_at: float = 0.0
        self._next_potion_at: float = 0.0
        self._ignore_loot_until: float = 0.0
        self._ignore_far_enemies_until: float = 0.0
        self._combat_stuck_since: float | None = None
        self._enemy_seen_frames: int = 0
        self._explore_reset_at: float = 0.0
        self._wall_slide_sign: float = 1.0
        self._explore_idx: int = 0
        self._current_heading: tuple[float, float] = (0.0, -1.0)
        self._unstuck_phase_until: float = 0.0
        self._unstuck_back_until: float = 0.0
        self._unstuck_back_dir: tuple[float, float] = (-1.0, 0.0)
        self._unstuck_alt_dir: tuple[float, float] = (0.0, -1.0)

    def step(self, frame: np.ndarray, hud: HudState) -> None:
        h, w = frame.shape[:2]
        player_center = (w // 2, h // 2)
        attack_range_px = w * self.attack_range_ratio
        melee_stop_px = w * self.melee_stop_ratio
        self_ignore_px = w * 0.04

        detections = self.detector.detect(frame)
        enemies = [
            d for d in detections
            if d.label == "enemy"
            and d.confidence >= self.enemy_min_confidence
            and (d.x2 - d.x1) < w * 0.35
        ]
        # Filtra loot por confiança mínima e ignora falsos positivos colados no personagem
        loots = [
            d for d in detections
            if d.label == "loot"
            and d.confidence >= self.loot_min_confidence
            and math.hypot(d.center[0] - player_center[0], d.center[1] - player_center[1]) > self_ignore_px
        ]

        if enemies:
            self._enemy_seen_frames += 1
        else:
            self._enemy_seen_frames = 0

        mask = self.navigator.build_obstacle_mask(frame, detections)
        rays = self.navigator.scan(mask)
        now = time.monotonic()

        # 1. Manobra ativa de desvio de parede (recua brevemente e segue numa nova direção livre)
        if now < self._unstuck_phase_until:
            self.state = MicroState.UNSTUCK
            direction = self._unstuck_back_dir if now < self._unstuck_back_until else self._unstuck_alt_dir
            self.controller.set_movement(*direction)
            return

        # 2. Prioridade máxima: sobrevivência
        if hud.hp_ratio <= self.retreat_hp_threshold and enemies:
            self.state = MicroState.RETREAT_AND_HEAL
            if hud.hp_ratio <= self.potion_hp_threshold and now >= self._next_potion_at:
                self.controller.press("potion_1")
                self._next_potion_at = now + 2.0
            if hud.rampage_ready:
                self.controller.press("rampage")
            dx, dy = self._away_from_enemies(player_center, enemies)
            sx, sy = self.navigator.steer((dx, dy), rays)
            moving = self.controller.set_movement(sx, sy)
            self._check_stuck(frame, moving, (sx, sy))
            return

        # 3. Inimigos visíveis: primeiro PERSEGUE (sem bater no ar), só ATACA dentro do alcance
        if enemies:
            nearest = self._nearest(player_center, enemies)
            dx, dy, dist = self._vector_to(player_center, nearest.center)

            if dist > attack_range_px:
                # Se acabou de travar tentando alcançar inimigos em outra sala, ignora-os para explorar a saída
                if now < self._ignore_far_enemies_until:
                    pass
                else:
                    self.state = MicroState.CHASE
                    self._combat_stuck_since = None
                    sx, sy = self.navigator.steer((dx, dy), rays)
                    moving = self.controller.set_movement(sx, sy)
                    if self._check_stuck(frame, moving, (sx, sy), perpendicular=True):
                        self._ignore_far_enemies_until = now + 3.5
                    return
            else:
                # Dentro do alcance de ataque!
                self.state = MicroState.COMBAT
                if hud.rampage_ready:
                    self.controller.press("rampage")

                # Continua se aproximando suavemente até distância corpo a corpo para manter direção voltada ao alvo
                moving = self.controller.set_movement(dx, dy) if dist > melee_stop_px else self.controller.set_movement(0.0, 0.0)

                # Detecta se está preso tentando bater através de um muro (câmera parada + alvo fora do melee_stop)
                if dist > melee_stop_px and self.stuck_detector.update(frame, True):
                    if self._combat_stuck_since is None:
                        self._combat_stuck_since = now
                    elif (now - self._combat_stuck_since) >= 1.2:
                        self._trigger_unstuck((dx, dy), perpendicular=True)
                        self._ignore_far_enemies_until = now + 3.0
                        self._combat_stuck_since = None
                        return
                else:
                    self._combat_stuck_since = None

                # Só ataca se o inimigo foi confirmado em >= 2 frames seguidos (evita golpes no ar por ruído de 1 frame)
                if self._enemy_seen_frames >= 2 and now >= self._next_attack_at:
                    nearby_count = sum(
                        1
                        for e in enemies
                        if math.hypot(e.center[0] - player_center[0], e.center[1] - player_center[1]) <= attack_range_px * 1.4
                    )
                    self.controller.press("weapon_2" if nearby_count >= 3 else "weapon_1", duration=0.03)
                    self._next_attack_at = now + self.attack_cooldown
                return

        # 4. Pisar no botão de chão (placa de pressão) para liberar portões quando não há inimigos
        if self.screen_detector is not None:
            switch = self.screen_detector.find_template(frame, "floor_switch", threshold=0.72)
            if switch is not None:
                self.state = MicroState.STEP_ON_SWITCH
                dx, dy, _ = self._vector_to(player_center, (switch[0], switch[1]))
                sx, sy = self.navigator.steer((dx, dy), rays)
                moving = self.controller.set_movement(sx, sy)
                self._check_stuck(frame, moving, (sx, sy), perpendicular=True)
                return

        # 5. Coletar loot próximo quando não há inimigos na tela (desviando de muros pelo LIDAR)
        if loots and now >= self._ignore_loot_until:
            self.state = MicroState.COLLECT_LOOT
            nearest_loot = self._nearest(player_center, loots)
            dx, dy, _ = self._vector_to(player_center, nearest_loot.center)
            sx, sy = self.navigator.steer((dx, dy), rays)
            moving = self.controller.set_movement(sx, sy)
            if self._check_stuck(frame, moving, (sx, sy)):
                # Evita insistir em loot atrás de parede ou falso positivo fora da arena
                self._ignore_loot_until = now + 3.0
            return

        # 5. Exploração guiada pelo LIDAR Visual com inércia de direção (evita zigue-zague/rodar no lugar)
        self.state = MicroState.EXPLORE
        if self._explore_idx > 1 and now >= self._explore_reset_at:
            self._explore_idx = 0
        pref_dir = EXPLORE_DIRECTIONS[self._explore_idx]
        sx, sy = self.navigator.best_open_direction(
            rays,
            preferred=pref_dir,
            current_heading=self._current_heading,
        )
        self._current_heading = (sx, sy)
        moving = self.controller.set_movement(sx, sy)
        if self._check_stuck(frame, moving, (sx, sy)):
            self._explore_reset_at = now + 4.0

    def _trigger_unstuck(self, current_dir: tuple[float, float], perpendicular: bool = False) -> None:
        # 0) Tenta quebrar caixas/barris destrutíveis à frente antes de recuar e contornar
        self.controller.set_movement(*current_dir)
        self.controller.press("weapon_1", duration=0.03)
        self.controller.press("weapon_1", duration=0.03)

        now = time.monotonic()
        # 1) Recua 0.25s na direção oposta para desencostar da parede
        self._unstuck_back_dir = (-current_dir[0], -current_dir[1])
        self._unstuck_back_until = now + 0.25

        # 2) Contorna perpendicularmente ao muro (alternando esquerda/direita) ou rotaciona exploração
        if perpendicular:
            px = -current_dir[1] * self._wall_slide_sign
            py = current_dir[0] * self._wall_slide_sign
            self._wall_slide_sign *= -1.0
            self._unstuck_alt_dir = (px, py)
        else:
            self._explore_idx = (self._explore_idx + 1) % len(EXPLORE_DIRECTIONS)
            self._unstuck_alt_dir = EXPLORE_DIRECTIONS[self._explore_idx]

        self._unstuck_phase_until = now + 1.65
        self._current_heading = self._unstuck_alt_dir
        self.stuck_detector.reset()
        logger.info("Travamento/parede detectado! Contornando na direção (%.2f, %.2f)", *self._unstuck_alt_dir)

    def _check_stuck(
        self,
        frame: np.ndarray,
        is_moving: bool,
        current_dir: tuple[float, float],
        perpendicular: bool = False,
    ) -> bool:
        if self.stuck_detector.update(frame, is_moving):
            self._trigger_unstuck(current_dir, perpendicular=perpendicular)
            return True
        return False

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
