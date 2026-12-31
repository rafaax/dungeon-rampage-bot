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


def make_floor(world: np.ndarray) -> np.ndarray:
    """Chão claro de baixo contraste: dá referência à odometria sem gerar contornos de parede."""
    return (200 + world.astype(np.float32) * 0.15).astype(np.uint8)


def draw_player(frame: np.ndarray) -> None:
    """Corpo, arma e nome flutuante, fixos no centro da tela e maiores que o quadrado apagado da máscara."""
    cv2.ellipse(frame, (640, 345), (35, 45), 0, 0, 360, (30, 30, 30), -1)
    cv2.line(frame, (570, 335), (710, 355), (120, 20, 120), 12)
    cv2.putText(frame, "player name", (575, 296), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)


def make_masonry(size: int = 3000) -> np.ndarray:
    """Muro de tijolos com linhas contínuas, como os do jogo: nenhum vão por onde o A* possa passar.

    As linhas têm espaçamento irregular para a odometria não confundir um tijolo com o vizinho.
    """
    rng = np.random.default_rng(11)
    wall = np.full((size, size, 3), 170, dtype=np.uint8)
    for axis in (0, 1):
        at = 0
        while at < size:
            band = slice(at, at + 7)
            wall[(band, slice(None)) if axis == 0 else (slice(None), band)] = 40
            at += int(rng.integers(18, 34))
    return wall
