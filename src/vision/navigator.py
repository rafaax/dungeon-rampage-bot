from dataclasses import dataclass
import math
from typing import Sequence
import cv2
import numpy as np

from src.vision.detector import Detection

# 8 direções unitárias (N, NE, L, SE, S, SO, O, NO)
RAY_DIRECTIONS: list[tuple[float, float]] = [
    (0.0, -1.0),
    (0.7071, -0.7071),
    (1.0, 0.0),
    (0.7071, 0.7071),
    (0.0, 1.0),
    (-0.7071, 0.7071),
    (-1.0, 0.0),
    (-0.7071, -0.7071),
]


@dataclass
class RayResult:
    dx: float
    dy: float
    clearance: float  # 0.0 (parede imediata) a 1.0 (caminho totalmente livre)


Cell = tuple[int, int]  # (coluna, linha) na grade de navegação


@dataclass
class NavGrid:
    """Grade 2D de navegação. As matrizes são indexadas por [linha, coluna]."""

    walls: np.ndarray  # True onde há parede detectada (sem margem) ou HUD
    blocked: np.ndarray  # walls + margem do personagem
    openness: np.ndarray  # distância, em células, até a parede mais próxima
    start: Cell  # célula do personagem

    @property
    def cols(self) -> int:
        return self.blocked.shape[1]

    @property
    def rows(self) -> int:
        return self.blocked.shape[0]


class VisualNavigator:
    """LIDAR Visual 2D por 8 raios em OpenCV para detectar paredes e portas abertas."""

    # Faixas da HUD superior e do chat inferior (fração da altura)
    HUD_TOP = 0.11
    HUD_BOTTOM = 0.89

    def __init__(
        self,
        work_size: tuple[int, int] = (320, 180),
        start_radius: int = 20,
        max_radius: int = 78,
        grid_size: tuple[int, int] = (64, 36),
        wall_fill_ratio: float = 0.25,
        inflate_cells: int = 1,
    ) -> None:
        self.work_w, self.work_h = work_size
        self.start_radius = start_radius
        self.max_radius = max_radius
        self.grid_w, self.grid_h = grid_size
        self.wall_fill_ratio = wall_fill_ratio
        size = 2 * inflate_cells + 1
        self._inflate_kernel = np.ones((size, size), dtype=np.uint8)

    def build_obstacle_mask(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection] = (),
    ) -> np.ndarray:
        orig_h, orig_w = frame.shape[:2]
        small = cv2.resize(frame, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Contornos estruturais fortes (muros, pilares, portões fechados, cercas, árvores)
        edges = cv2.Canny(blurred, 75, 175)
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.dilate(edges, kernel, iterations=1)

        # Remove o dragão pet verde da máscara para que ele nunca bloqueie os raios
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        pet_green = cv2.inRange(hsv, np.array((40, 130, 80)), np.array((85, 255, 255)))
        pet_green = cv2.dilate(pet_green, np.ones((7, 7), dtype=np.uint8), iterations=1)
        mask[pet_green > 0] = 0

        # Remove o próprio personagem e o nome flutuante acima da cabeça
        cx, cy = self.work_w // 2, self.work_h // 2
        mask[max(0, cy - 26):min(self.work_h, cy + 16), max(0, cx - 20):min(self.work_w, cx + 20)] = 0

        # Remove regiões de inimigos e loot do mapa de obstáculos (queremos ir até eles)
        sx = self.work_w / orig_w
        sy = self.work_h / orig_h
        for det in detections:
            x1 = max(0, int(det.x1 * sx) - 2)
            y1 = max(0, int(det.y1 * sy) - 2)
            x2 = min(self.work_w, int(det.x2 * sx) + 2)
            y2 = min(self.work_h, int(det.y2 * sy) + 2)
            mask[y1:y2, x1:x2] = 0

        # Marca a HUD superior e a barra de chat inferior como bloqueadas
        mask[: int(self.HUD_TOP * self.work_h), :] = 255
        mask[int(self.HUD_BOTTOM * self.work_h) :, :] = 255

        return mask

    def build_grid(self, mask: np.ndarray) -> NavGrid:
        """Reduz a máscara de obstáculos a uma grade compacta com margem ao redor das paredes."""
        fill = cv2.resize(
            (mask > 0).astype(np.float32), (self.grid_w, self.grid_h), interpolation=cv2.INTER_AREA
        )
        walls = (fill >= self.wall_fill_ratio).astype(np.uint8)

        # A HUD não é parede: bloqueia as próprias linhas, mas não recebe margem. Assim uma saída
        # colada na borda visível da tela continua alcançável.
        top = math.ceil(self.HUD_TOP * self.grid_h)
        bottom = int(self.HUD_BOTTOM * self.grid_h)
        walls[:top] = 0
        walls[bottom:] = 0
        blocked = cv2.dilate(walls, self._inflate_kernel)
        openness = cv2.distanceTransform(1 - walls, cv2.DIST_L2, 3)
        for layer in (walls, blocked):
            layer[:top] = 1
            layer[bottom:] = 1

        return NavGrid(
            walls=walls.astype(bool),
            blocked=blocked.astype(bool),
            openness=openness,
            start=(self.grid_w // 2, self.grid_h // 2),
        )

    def scan(self, mask: np.ndarray) -> list[RayResult]:
        """Dispara 8 raios a partir do centro (pés do personagem) e retorna o espaço livre [0..1]."""
        cx = self.work_w // 2
        cy = self.work_h // 2
        span = max(1, self.max_radius - self.start_radius)

        results: list[RayResult] = []
        for dx, dy in RAY_DIRECTIONS:
            consecutive_hits = 0
            free_steps = span

            for step in range(span):
                r = self.start_radius + step
                px = int(round(cx + dx * r))
                py = int(round(cy + dy * r))
                if px < 0 or px >= self.work_w or py < 0 or py >= self.work_h:
                    free_steps = step
                    break

                if mask[py, px] > 0:
                    consecutive_hits += 1
                    # Exige 2 pixels seguidos de contorno para ignorar rachaduras finas no chão
                    if consecutive_hits >= 2:
                        free_steps = max(0, step - 1)
                        break
                else:
                    consecutive_hits = 0

            results.append(RayResult(dx=dx, dy=dy, clearance=free_steps / span))
        return results

    @staticmethod
    def steer(
        desired: tuple[float, float],
        rays: Sequence[RayResult],
        min_clear: float = 0.28,
    ) -> tuple[float, float]:
        """Escolhe a direção livre mais alinhada com o objetivo desejado."""
        norm = math.hypot(desired[0], desired[1]) or 1.0
        tx, ty = desired[0] / norm, desired[1] / norm

        best_ray: RayResult | None = None
        best_score = -1e9
        for ray in rays:
            # Alinhamento [-1, 1] -> mapeado para [0.1, 2.1] para priorizar direções próximas do alvo
            dot = ray.dx * tx + ray.dy * ty
            if ray.clearance < min_clear:
                score = ray.clearance * 0.2 + dot * 0.1
            else:
                score = (dot + 1.1) * (0.4 + ray.clearance)
            if score > best_score:
                best_score = score
                best_ray = ray

        if best_ray is None:
            return tx, ty
        return best_ray.dx, best_ray.dy

    @staticmethod
    def best_open_direction(
        rays: Sequence[RayResult],
        preferred: tuple[float, float] = (0.3, -0.95),
        current_heading: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Retorna a direção mais aberta para exploração, com inércia para evitar oscilações."""
        norm = math.hypot(preferred[0], preferred[1]) or 1.0
        px, py = preferred[0] / norm, preferred[1] / norm

        if current_heading is not None:
            cn = math.hypot(current_heading[0], current_heading[1]) or 1.0
            cx, cy = current_heading[0] / cn, current_heading[1] / cn
        else:
            cx, cy = px, py

        def _score(r: RayResult) -> float:
            pref_dot = r.dx * px + r.dy * py
            curr_dot = r.dx * cx + r.dy * cy
            # Bônus forte para manter a direção atual se ainda estiver livre; penaliza reversão 180°
            inertia = (curr_dot * 0.65) if r.clearance >= 0.35 else (curr_dot * 0.10)
            reverse_penalty = -0.85 if curr_dot < -0.5 else 0.0
            return r.clearance * 1.2 + pref_dot * 0.30 + inertia + reverse_penalty

        best = max(rays, key=_score)
        return best.dx, best.dy
