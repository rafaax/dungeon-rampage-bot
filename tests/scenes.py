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


def make_world(size: int = 3000) -> np.ndarray:
    """Chão com textura aleatória e fixa, maior que a tela, para simular a câmera andando."""
    noise = np.random.default_rng(7).integers(0, 256, (size // 20, size // 20, 3), dtype=np.uint8)
    return cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)


def camera_view(world: np.ndarray, x: int, y: int) -> np.ndarray:
    """Recorte 1280x720 com o personagem a (x, y) do centro do mundo. Copia para permitir desenhar por cima."""
    left = world.shape[1] // 2 + x - WIDTH // 2
    top = world.shape[0] // 2 + y - HEIGHT // 2
    return world[top:top + HEIGHT, left:left + WIDTH].copy()
