"""Chão andável visto pelo modelo de segmentação, com a grade de contornos como reserva.

Este módulo não importa o torch, para que o bot funcione sem ele e sem o modelo.
"""

import logging
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Classes da máscara, as mesmas do dataset
WALL, FLOOR, SPIKES, EXIT_GATE = 0, 1, 2, 3
# Faixa jogável que as classes cobrem, em fração da altura da tela
STRIP_TOP, STRIP_BOTTOM = 80 / 720, 640 / 720


class Segmenter(Protocol):
    def predict(self, frame: np.ndarray) -> np.ndarray: ...


def load_segmenter(config: dict[str, Any], root: Path) -> Segmenter | None:
    """O modelo do chão, ou None se estiver desligado, não houver arquivo ou ele não carregar."""
    settings = config.get("floor_model") or {}
    if not settings.get("enabled", False):
        return None
    path = root / settings.get("path", "models/floor.pt")
    if not path.exists():
        logger.warning("Modelo do chão não encontrado em %s. Usando a grade de contornos.", path)
        return None
    try:
        from src.vision.floor_segmenter import FloorSegmenter

        return FloorSegmenter.load(path)
    except Exception as error:  # qualquer falha aqui só tira a melhoria, não o bot
        logger.warning("Modelo do chão não carregou (%s). Usando a grade de contornos.", error)
        return None


class FloorReader:
    """Lê o chão de cada frame e descarta as leituras que não fazem sentido."""

    # Perto do personagem há sempre chão. Se o modelo não o vê, não conhece esta fase ou algo cobre a tela.
    # A área é larga porque, encostado em um muro abaixo dele, o desenho do muro cobre os pés.
    FEET_Y = 385 / 720
    HALF_W, HALF_H = 80 / 1280, 70 / 720
    MIN_FLOOR_NEARBY = 0.1
    # Lê um frame a cada tantos. Nos outros, desloca a última leitura conforme o personagem andou.
    INTERVAL_FRAMES = 2

    def __init__(self, segmenter: Segmenter | None) -> None:
        self._segmenter = segmenter
        self.reset()

    def reset(self) -> None:
        self._last: tuple[np.ndarray, tuple[float, float]] | None = None
        self._age = 0

    def read(self, frame: np.ndarray, position: tuple[float, float] | None = None) -> np.ndarray | None:
        """Classes da faixa jogável, ou None para usar a grade de contornos neste frame.

        position é a do personagem no mapa, em pixels de uma tela 1280x720. Sem ela, lê todos os frames.
        """
        if self._segmenter is None:
            return None
        self._age += 1
        if position is not None and self._last is not None and self._age < self.INTERVAL_FRAMES:
            classes, (x, y) = self._last
            return self._moved(classes, position[0] - x, position[1] - y)
        try:
            classes = self._segmenter.predict(frame)
        except Exception as error:  # por exemplo, falta de memória na GPU
            logger.warning("Modelo do chão falhou (%s). Usando a grade de contornos até o fim.", error)
            self._segmenter = None
            return None
        self._age = 0
        reliable = self._is_reliable(classes)
        self._last = (classes, position) if reliable and position is not None else None
        return classes if reliable else None

    def _moved(self, classes: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """As classes depois de o personagem andar (dx, dy): o cenário vai para o lado oposto."""
        rows, cols = classes.shape
        px, py = -dx * cols / 1280, -dy * rows / ((STRIP_BOTTOM - STRIP_TOP) * 720)
        shift = np.array([[1, 0, round(px)], [0, 1, round(py)]], dtype=np.float32)
        return cv2.warpAffine(classes, shift, (cols, rows), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    def _is_reliable(self, classes: np.ndarray) -> bool:
        rows, cols = classes.shape
        y = (self.FEET_Y - STRIP_TOP) / (STRIP_BOTTOM - STRIP_TOP) * rows
        half_h = self.HALF_H / (STRIP_BOTTOM - STRIP_TOP) * rows
        half_w = self.HALF_W * cols
        feet = classes[int(y - half_h) : int(y + half_h) + 1, int(cols / 2 - half_w) : int(cols / 2 + half_w) + 1]
        return float((feet != WALL).mean()) >= self.MIN_FLOOR_NEARBY
