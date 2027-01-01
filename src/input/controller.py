import logging
import math
import threading
import time
from typing import Optional, Protocol

from src.capture.windows import WindowRegion
from src.input import mouse

logger = logging.getLogger(__name__)

_HOVER_SECONDS = 0.1
# Com a pausa do pydirectinput, os golpes ficavam cerca de 0,13 s apertados, e o jogo os registrava
DEFAULT_TAP_SECONDS = 0.12


class ClickGuard(Protocol):
    """Quem conhece a janela do jogo e diz se um clique cairia nela."""

    def click_blocker(self, region: WindowRegion, x: int, y: int) -> Optional[str]: ...


class InputController:
    """Envia comandos de teclado e mouse para o jogo."""

    def __init__(
        self,
        controls: dict[str, str],
        dry_run: bool = False,
        window: Optional[ClickGuard] = None,
        stop_event: Optional[threading.Event] = None,
        tap_seconds: float = DEFAULT_TAP_SECONDS,
    ) -> None:
        self.controls = controls
        self.dry_run = dry_run
        self._window = window
        self._stop_event = stop_event or threading.Event()
        self.tap_seconds = tap_seconds
        self._held_keys: set[str] = set()
        self._taps: dict[str, float] = {}  # teclas de toque apertadas e o instante de soltar cada uma

    @property
    def direction(self) -> tuple[float, float]:
        """Direção unitária das teclas WASD seguradas agora, ou (0, 0) se parado."""
        def axis(positive: str, negative: str) -> int:
            return (self.controls[positive] in self._held_keys) - (self.controls[negative] in self._held_keys)

        dx, dy = axis("move_right", "move_left"), axis("move_down", "move_up")
        norm = math.hypot(dx, dy) or 1.0
        return dx / norm, dy / norm

    def click_normalized(self, region: WindowRegion, nx: float, ny: float) -> bool:
        return self.click_pixel(region, int(region.width * nx), int(region.height * ny))

    def click_pixel(self, region: WindowRegion, px: int, py: int) -> bool:
        """Clica em um ponto da área do jogo. Devolve False se o clique não foi enviado."""
        x, y = region.left + px, region.top + py
        blocker = self._click_blocker(region, x, y)
        if self.dry_run:
            logger.info("[DRY-RUN] clique em (%d, %d)%s", x, y, f" seria recusado: {blocker}" if blocker else "")
            return True
        if blocker is None:
            import pydirectinput

            pydirectinput.failSafeCheck()
            mouse.move_to(x, y)
            # O jogo precisa de um instante com o cursor sobre o botão; o foco pode mudar nesse meio-tempo
            if self._stop_event.wait(_HOVER_SECONDS):
                return False
            blocker = self._click_blocker(region, x, y)
        if blocker is not None:
            logger.warning("Clique em (%d, %d) cancelado: %s.", x, y, blocker)
            return False
        if not mouse.click_at(x, y):
            logger.warning("O Windows recusou o clique em (%d, %d).", x, y)
            return False
        return True

    def _click_blocker(self, region: WindowRegion, x: int, y: int) -> Optional[str]:
        if self._window is None:
            return "nenhuma janela do jogo para conferir"
        return self._window.click_blocker(region, x, y)

    def tap(self, key_name: str) -> bool:
        """Aperta uma tecla sem esperar: quem a solta é o release_due, tap_seconds depois.

        Devolve False se ela ainda está apertada do toque anterior.
        """
        key = self.controls.get(key_name, key_name)
        if self.dry_run:
            logger.info("[DRY-RUN] toque em '%s'", key)
            return True
        if key in self._taps:
            return False
        import pydirectinput

        pydirectinput.keyDown(key, _pause=False)
        self._taps[key] = time.monotonic() + self.tap_seconds
        return True

    def release_due(self) -> None:
        """Solta os toques que já duraram o bastante. Chamado no começo de cada frame."""
        if not self._taps:
            return
        import pydirectinput

        now = time.monotonic()
        for key in [key for key, until in self._taps.items() if now >= until]:
            pydirectinput.keyUp(key, _pause=False)
            del self._taps[key]

    def press(self, key_name: str, duration: float = 0.05) -> None:
        """Aperta e solta uma tecla de menu, esperando a pausa do pydirectinput. Em combate, use tap."""
        key = self.controls.get(key_name, key_name)
        if self.dry_run:
            logger.info("[DRY-RUN] press '%s'", key)
            return
        import pydirectinput

        pydirectinput.keyDown(key)
        self._taps[key] = 0.0  # se algo falhar antes do keyUp, o release_all a solta
        time.sleep(duration)
        pydirectinput.keyUp(key)
        del self._taps[key]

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
            pydirectinput.keyUp(key, _pause=False)
            self._held_keys.remove(key)

        for key in desired - self._held_keys:
            pydirectinput.keyDown(key, _pause=False)
            self._held_keys.add(key)

        return bool(self._held_keys)

    def release_all(self) -> None:
        """Solta todas as teclas pressionadas (chamado em trocas de tela e no kill switch).

        Ignora o failsafe: com o cursor no canto da tela, ele impediria de soltar as teclas.
        """
        if not self._held_keys and not self._taps:
            return
        if self.dry_run:
            self._held_keys.clear()
            return
        import pydirectinput

        failsafe, pydirectinput.FAILSAFE = pydirectinput.FAILSAFE, False
        try:
            for key in self._held_keys | self._taps.keys():
                pydirectinput.keyUp(key, _pause=False)
        finally:
            pydirectinput.FAILSAFE = failsafe
        self._held_keys.clear()
        self._taps.clear()
