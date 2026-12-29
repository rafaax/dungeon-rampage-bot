"""Cenários sintéticos em 1280x720: chão claro com paredes escuras."""

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
Rect = tuple[int, int, int, int]  # x1, y1, x2, y2 em pixels do frame

# Personagem no centro (640, 360). Muro em L à direita, com a quina embaixo.
L_WALL: list[Rect] = [(800, 160, 840, 500), (500, 460, 840, 500)]
CLOSED_ROOM: list[Rect] = [
    (400, 160, 880, 190), (400, 530, 880, 560), (400, 160, 430, 560), (850, 160, 880, 560),
]


def make_frame(walls: list[Rect]) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 210, dtype=np.uint8)
    for x1, y1, x2, y2 in walls:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 40), -1)
    return frame


def normalized(x: int, y: int) -> tuple[float, float]:
    return x / WIDTH, y / HEIGHT
