"""Desenho das anotações de diagnóstico, comum ao overlay ao vivo e ao gravador de travamentos."""

from typing import Sequence
import cv2
import numpy as np

from src.vision.detector import Detection
from src.vision.navigator import NavGrid, NavPath, RayResult, VisualNavigator
from src.vision.odometry import ExplorationMemory

DETECTION_COLORS: dict[str, tuple[int, int, int]] = {
    "enemy": (0, 50, 255),
    "loot": (0, 215, 255),
    "gate": (255, 220, 0),
}

BLOCKED_COLOR = (0, 0, 200)
VISITED_COLOR = (200, 60, 0)
FRONTIER_COLOR = (0, 220, 0)
PATH_COLOR = (255, 255, 0)
DIRECTION_COLOR = (0, 140, 255)


def draw_roi(frame: np.ndarray, roi: list[float], label: str, color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_detections(canvas: np.ndarray, detections: Sequence[Detection]) -> None:
    for det in detections:
        color = DETECTION_COLORS.get(det.label, (0, 255, 100))
        cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        cv2.putText(
            canvas,
            f"{det.label} {det.confidence:.2f}",
            (det.x1, max(15, det.y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )


def draw_grid(canvas: np.ndarray, grid: NavGrid, memory: ExplorationMemory | None = None) -> None:
    """Tinge de leve as células: bloqueadas em vermelho, visitadas em azul e fronteira em verde."""
    h, w = canvas.shape[:2]
    # As cores são montadas na grade e ampliadas juntas, para custar uma única mistura por frame
    colors = np.zeros((grid.rows, grid.cols, 3), dtype=np.uint8)
    colors[grid.blocked] = BLOCKED_COLOR
    if memory is not None:
        visited, frontier = VisualNavigator.exploration_layers(grid, memory)
        colors[visited] = VISITED_COLOR
        colors[frontier] = FRONTIER_COLOR
    tinted = colors.any(axis=2).astype(np.uint8)
    tint = cv2.resize(colors, (w, h), interpolation=cv2.INTER_NEAREST)
    blended = cv2.addWeighted(canvas, 0.82, tint, 0.18, 0)
    cv2.copyTo(blended, cv2.resize(tinted, (w, h), interpolation=cv2.INTER_NEAREST), canvas)


def draw_rays(canvas: np.ndarray, rays: Sequence[RayResult]) -> None:
    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    max_len = int(w * 0.16)
    for ray in rays:
        length = max(18, int(ray.clearance * max_len))
        ex = int(cx + ray.dx * length)
        ey = int(cy + ray.dy * length)
        color = (0, 230, 80) if ray.clearance >= 0.5 else ((0, 210, 255) if ray.clearance >= 0.28 else (0, 40, 255))
        cv2.line(canvas, (cx, cy), (ex, ey), color, 2)


def draw_path(canvas: np.ndarray, grid: NavGrid, path: NavPath) -> None:
    h, w = canvas.shape[:2]

    def to_px(cell: tuple[int, int]) -> tuple[int, int]:
        return int((cell[0] + 0.5) * w / grid.cols), int((cell[1] + 0.5) * h / grid.rows)

    points = np.array([to_px(c) for c in path.cells], dtype=np.int32)
    cv2.polylines(canvas, [points], False, PATH_COLOR, 3, cv2.LINE_AA)
    cv2.circle(canvas, to_px(path.waypoint), 7, (255, 255, 255), -1)
    cv2.circle(canvas, to_px(path.goal), 10, PATH_COLOR, 3)


def draw_direction(canvas: np.ndarray, direction: tuple[float, float]) -> None:
    """Seta a partir do personagem na direção do movimento."""
    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    tip = (int(cx + direction[0] * 95), int(cy + direction[1] * 95))
    cv2.arrowedLine(canvas, (cx, cy), tip, DIRECTION_COLOR, 3, tipLength=0.25)


def draw_status(canvas: np.ndarray, lines: Sequence[str]) -> None:
    """Painel com fundo escuro no canto inferior esquerdo. O OpenCV só escreve ASCII."""
    box_h = 28 * len(lines) + 16
    cv2.rectangle(canvas, (10, canvas.shape[0] - box_h - 10), (540, canvas.shape[0] - 10), (20, 20, 20), -1)
    for idx, line in enumerate(lines):
        y = canvas.shape[0] - box_h + 22 + idx * 26
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
