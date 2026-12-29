import time
from typing import Optional
from src.capture.screen import WindowRegion


class InputController:
    """Envia comandos de teclado e mouse para o jogo usando pydirectinput."""

    def __init__(self, controls: dict[str, str]) -> None:
        self.controls = controls
        self._held_keys: set[str] = set()

    def click_normalized(self, region: WindowRegion, nx: float, ny: float) -> None:
        import pydirectinput

        x = int(region.left + region.width * nx)
        y = int(region.top + region.height * ny)
        pydirectinput.click(x=x, y=y)

    def click_pixel(self, region: WindowRegion, px: int, py: int) -> None:
        import pydirectinput

        pydirectinput.click(x=region.left + px, y=region.top + py)

    def press(self, key_name: str, duration: float = 0.05) -> None:
        import pydirectinput

        key = self.controls.get(key_name, key_name)
        pydirectinput.keyDown(key)
        time.sleep(duration)
        pydirectinput.keyUp(key)

    def set_movement(self, dx: float, dy: float, deadzone: float = 0.15) -> bool:
        """Segura as teclas WASD conforme o vetor direcional (dx, dy)."""
        import pydirectinput

        desired: set[str] = set()
        if dx > deadzone:
            desired.add(self.controls["move_right"])
        elif dx < -deadzone:
            desired.add(self.controls["move_left"])
        if dy > deadzone:
            desired.add(self.controls["move_down"])
        elif dy < -deadzone:
            desired.add(self.controls["move_up"])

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
        import pydirectinput

        for key in list(self._held_keys):
            pydirectinput.keyUp(key)
        self._held_keys.clear()
