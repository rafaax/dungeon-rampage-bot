import logging
import math
import time
from src.capture.screen import WindowRegion

logger = logging.getLogger(__name__)


class InputController:
    """Envia comandos de teclado e mouse para o jogo usando pydirectinput."""

    def __init__(self, controls: dict[str, str], dry_run: bool = False) -> None:
        self.controls = controls
        self.dry_run = dry_run
        self._held_keys: set[str] = set()

    @property
    def direction(self) -> tuple[float, float]:
        """Direção unitária das teclas WASD seguradas agora, ou (0, 0) se parado."""
        def axis(positive: str, negative: str) -> int:
            return (self.controls[positive] in self._held_keys) - (self.controls[negative] in self._held_keys)

        dx, dy = axis("move_right", "move_left"), axis("move_down", "move_up")
        norm = math.hypot(dx, dy) or 1.0
        return dx / norm, dy / norm

    def click_normalized(self, region: WindowRegion, nx: float, ny: float) -> None:
        x = int(region.left + region.width * nx)
        y = int(region.top + region.height * ny)
        if self.dry_run:
            logger.info("[DRY-RUN] click_normalized (%d, %d)", x, y)
            return
        import pydirectinput

        pydirectinput.click(x=x, y=y)

    def click_pixel(self, region: WindowRegion, px: int, py: int) -> None:
        x = region.left + px
        y = region.top + py
        if self.dry_run:
            logger.info("[DRY-RUN] click_pixel (%d, %d)", x, y)
            return
        import pydirectinput

        pydirectinput.click(x=x, y=y)

    def press(self, key_name: str, duration: float = 0.05) -> None:
        key = self.controls.get(key_name, key_name)
        if self.dry_run:
            logger.info("[DRY-RUN] press '%s'", key)
            return
        import pydirectinput

        pydirectinput.keyDown(key)
        time.sleep(duration)
        pydirectinput.keyUp(key)

    def set_movement(self, dx: float, dy: float, deadzone: float = 0.15) -> bool:
        """Segura as teclas WASD conforme o vetor direcional (dx, dy)."""
        desired: set[str] = set()
        if dx > deadzone:
            desired.add(self.controls["move_right"])
        elif dx < -deadzone:
            desired.add(self.controls["move_left"])
        if dy > deadzone:
            desired.add(self.controls["move_down"])
        elif dy < -deadzone:
            desired.add(self.controls["move_up"])

        if self.dry_run:
            self._held_keys = desired
            return bool(self._held_keys)

        import pydirectinput

        for key in list(self._held_keys - desired):
            pydirectinput.keyUp(key)
            self._held_keys.remove(key)

        for key in desired - self._held_keys:
            pydirectinput.keyDown(key)
            self._held_keys.add(key)

        return bool(self._held_keys)

    def release_all(self) -> None:
        """Solta todas as teclas pressionadas (chamado em trocas de tela e no kill switch)."""
        if not self._held_keys:
            return
        if self.dry_run:
            self._held_keys.clear()
            return
        import pydirectinput

        for key in list(self._held_keys):
            pydirectinput.keyUp(key)
        self._held_keys.clear()
