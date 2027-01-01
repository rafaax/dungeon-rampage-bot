from collections.abc import Collection
import logging
import math
import threading
import time
from typing import Optional, Protocol

from src.capture.windows import WindowRegion
from src.input.focused import FocusedInput

logger = logging.getLogger(__name__)

_HOVER_SECONDS = 0.1
# Com a pausa do pydirectinput, os golpes ficavam cerca de 0,13 s apertados, e o jogo os registrava
DEFAULT_TAP_SECONDS = 0.12


class ClickGuard(Protocol):
    """Quem conhece a janela do jogo e diz se um clique cairia nela."""

    def click_blocker(self, region: WindowRegion, x: int, y: int) -> Optional[str]: ...


class InputOutput(Protocol):
    """Por onde os comandos saem: o teclado do Windows (FocusedInput) ou a janela do jogo (WindowMessages)."""

    def key_down(self, key: str, pause: bool = False) -> None: ...
    def key_up(self, key: str, pause: bool = False) -> None: ...
    def repeat(self, keys: Collection[str]) -> None: ...
    def release(self, keys: Collection[str]) -> None: ...
    def move_to(self, x: int, y: int) -> bool: ...
    def click_at(self, x: int, y: int) -> bool: ...


class InputController:
    """Envia comandos de teclado e mouse para o jogo."""

    def __init__(
        self,
        controls: dict[str, str],
        dry_run: bool = False,
        window: Optional[ClickGuard] = None,
        stop_event: Optional[threading.Event] = None,
        tap_seconds: float = DEFAULT_TAP_SECONDS,
        output: Optional[InputOutput] = None,
    ) -> None:
        self.controls = controls
        self.dry_run = dry_run
        self._window = window
        self._stop_event = stop_event or threading.Event()
        self.tap_seconds = tap_seconds
        self._output = output or FocusedInput()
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
            self._output.move_to(x, y)
            # O jogo precisa de um instante com o cursor sobre o botão; o foco pode mudar nesse meio-tempo
            if self._stop_event.wait(_HOVER_SECONDS):
                return False
            blocker = self._click_blocker(region, x, y)
        if blocker is not None:
            logger.warning("Clique em (%d, %d) cancelado: %s.", x, y, blocker)
            return False
        if not self._output.click_at(x, y):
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
        self._output.key_down(key)
        self._taps[key] = time.monotonic() + self.tap_seconds
        return True

    def release_due(self) -> None:
        """Solta os toques que já duraram o bastante e renova as teclas seguradas. Chamado no começo de cada frame."""
        if self.dry_run:
            return
        now = time.monotonic()
        for key in [key for key, until in self._taps.items() if now >= until]:
            self._output.key_up(key)
            del self._taps[key]
        self._output.repeat(self._held_keys)

    def press(self, key_name: str, duration: float = 0.05) -> None:
        """Aperta e solta uma tecla de menu, esperando a pausa do pydirectinput. Em combate, use tap."""
        key = self.controls.get(key_name, key_name)
        if self.dry_run:
            logger.info("[DRY-RUN] press '%s'", key)
            return
        self._output.key_down(key, pause=True)
        self._taps[key] = 0.0  # se algo falhar antes do keyUp, o release_all a solta
        time.sleep(duration)
        self._output.key_up(key, pause=True)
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

        for key in list(self._held_keys - desired):
            self._output.key_up(key)
            self._held_keys.remove(key)

        for key in desired - self._held_keys:
            self._output.key_down(key)
            self._held_keys.add(key)

        return bool(self._held_keys)

    def release_all(self) -> None:
        """Solta todas as teclas pressionadas (chamado em trocas de tela e no kill switch)."""
        if not self._held_keys and not self._taps:
            return
        if self.dry_run:
            self._held_keys.clear()
            return
        self._output.release(self._held_keys | self._taps.keys())
        self._held_keys.clear()
        self._taps.clear()
