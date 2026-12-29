import math
import time
from typing import Optional
import cv2
import numpy as np


class StuckDetector:
    """Detecta travamento em paredes medindo o deslocamento global da câmera via phaseCorrelate.

    Diferente de absdiff simples, ignora animações locais (dragão pet batendo asas,
    tochas, projéteis e torcida) e dispara sempre que o cenário não desloca.
    """

    def __init__(self, timeout_seconds: float = 0.55, min_camera_shift: float = 0.35) -> None:
        self.timeout_seconds = timeout_seconds
        self.min_camera_shift = min_camera_shift
        self._prev_f32: Optional[np.ndarray] = None
        self._still_since: Optional[float] = None
        self._hann: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_f32 = None
        self._still_since = None

    def update(self, frame: np.ndarray, is_moving: bool) -> bool:
        """Retorna True se o personagem está tentando andar mas a câmera não se desloca."""
        if not is_moving:
            self.reset()
            return False

        h, w = frame.shape[:2]
        # Recorta a área de jogo (ignora HUD superior e barra de chat inferior)
        play_area = frame[int(0.12 * h):int(0.86 * h), int(0.05 * w):int(0.95 * w)]
        gray = cv2.cvtColor(play_area, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)

        if self._hann is None:
            self._hann = cv2.createHanningWindow((160, 90), cv2.CV_32F)

        if self._prev_f32 is None:
            self._prev_f32 = small
            return False

        (shift_x, shift_y), _response = cv2.phaseCorrelate(self._prev_f32, small, self._hann)
        self._prev_f32 = small

        shift = math.hypot(shift_x, shift_y)
        now = time.monotonic()
        if shift < self.min_camera_shift:
            if self._still_since is None:
                self._still_since = now
            return (now - self._still_since) >= self.timeout_seconds

        self._still_since = None
        return False
