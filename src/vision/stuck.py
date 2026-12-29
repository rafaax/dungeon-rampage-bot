import time
from typing import Optional
import cv2
import numpy as np


class StuckDetector:
    """Detecta se o personagem travou em paredes/obstáculos comparando frames."""

    def __init__(self, timeout_seconds: float = 0.6, diff_threshold: float = 3.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.diff_threshold = diff_threshold
        self._prev_gray: Optional[np.ndarray] = None
        self._still_since: Optional[float] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._still_since = None

    def update(self, frame: np.ndarray, is_moving: bool) -> bool:
        """Retorna True se o personagem está tentando andar mas o cenário não se move."""
        if not is_moving:
            self.reset()
            return False

        # Usa região central reduzida para comparar deslocamento do cenário
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90))

        if self._prev_gray is None:
            self._prev_gray = small
            return False

        mean_diff = float(np.mean(cv2.absdiff(self._prev_gray, small)))
        self._prev_gray = small

        now = time.monotonic()
        if mean_diff < self.diff_threshold:
            if self._still_since is None:
                self._still_since = now
            return (now - self._still_since) >= self.timeout_seconds

        self._still_since = None
        return False
