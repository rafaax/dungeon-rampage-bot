import time
from typing import Optional

from src.vision.odometry import CameraShift


class StuckDetector:
    """Detecta travamento em paredes pelo deslocamento global da câmera medido na odometria.

    Diferente de absdiff simples, ignora animações locais (dragão pet batendo asas,
    tochas, projéteis e torcida) e dispara sempre que o cenário não desloca.
    """

    def __init__(self, timeout_seconds: float = 0.55, min_camera_shift: float = 0.35) -> None:
        self.timeout_seconds = timeout_seconds
        self.min_camera_shift = min_camera_shift
        self._still_since: Optional[float] = None

    def reset(self) -> None:
        self._still_since = None

    def update(self, shift: CameraShift | None, is_moving: bool) -> bool:
        """Retorna True se o personagem está tentando andar mas a câmera não se desloca."""
        if not is_moving:
            self.reset()
            return False
        if shift is None:
            return False

        now = time.monotonic()
        if shift.magnitude < self.min_camera_shift:
            if self._still_since is None:
                self._still_since = now
            return (now - self._still_since) >= self.timeout_seconds

        self._still_since = None
        return False
