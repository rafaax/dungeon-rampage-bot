"""Teclas e cliques enviados direto à janela do jogo, sem foco e sem mover o cursor do usuário.

Cada mensagem tem a janela como destino. Nada passa pelo teclado nem pelo mouse do Windows, então nada pode cair
em outro programa.
"""

from collections.abc import Callable, Collection, Iterable
import ctypes
from ctypes import wintypes
import logging
import time
from typing import Optional

from src.capture import windows

logger = logging.getLogger(__name__)

WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
_MK_LBUTTON = 0x0001
_PAUSE_SECONDS = 0.1  # a pausa padrão do pydirectinput
_EXTENDED, _WAS_DOWN, _RELEASED = 1 << 24, 1 << 30, 1 << 31

_NAMED_KEYS = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "shift": 0x10, "ctrl": 0x11, "esc": 0x1B, "space": 0x20,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
}
_EXTENDED_KEYS = {"left", "up", "right", "down"}

_user32 = ctypes.WinDLL("user32")
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]


def virtual_key(key: str) -> int:
    name = key.lower()
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name.upper())
    if name in _NAMED_KEYS:
        return _NAMED_KEYS[name]
    raise ValueError(f"A tecla '{key}' não funciona com window.background. Use letras, números ou {list(_NAMED_KEYS)}.")


def key_details(key: str, down: bool, repeat: bool = False) -> int:
    """lParam de uma tecla de verdade: repetição, scan code e os bits de estado."""
    details = 1 | _user32.MapVirtualKeyW(virtual_key(key), 0) << 16
    if key.lower() in _EXTENDED_KEYS:
        details |= _EXTENDED
    if repeat or not down:
        details |= _WAS_DOWN
    if not down:
        details |= _RELEASED
    return ctypes.c_int32(details).value


class WindowMessages:
    """Mesma interface do FocusedInput. `target` devolve a janela do jogo, ou None se ela foi fechada."""

    def __init__(self, target: Callable[[], Optional[int]], keys: Iterable[str] = ()) -> None:
        self._target = target
        self._refused = False
        for key in keys:
            virtual_key(key)  # melhor recusar a configuração agora do que no meio de uma fase

    def key_down(self, key: str, pause: bool = False) -> None:
        self._post(WM_KEYDOWN, virtual_key(key), key_details(key, down=True))
        self._keep_pace(pause)

    def key_up(self, key: str, pause: bool = False) -> None:
        self._post(WM_KEYUP, virtual_key(key), key_details(key, down=False))
        self._keep_pace(pause)

    @staticmethod
    def _keep_pace(pause: bool) -> None:
        """Mesmo ritmo das teclas de menu no modo com foco."""
        if pause:
            time.sleep(_PAUSE_SECONDS)

    def repeat(self, keys: Collection[str]) -> None:
        """Reenvia as teclas seguradas, como um teclado faz.

        O jogo esquece as teclas quando o usuário troca de janela, e o personagem pararia até a próxima mudança
        de direção.
        """
        for key in keys:
            self._post(WM_KEYDOWN, virtual_key(key), key_details(key, down=True, repeat=True))

    def release(self, keys: Collection[str]) -> None:
        for key in keys:
            self.key_up(key)

    def move_to(self, x: int, y: int) -> bool:
        position = self._client_position(x, y)
        return position is not None and self._post(WM_MOUSEMOVE, 0, position)

    def click_at(self, x: int, y: int) -> bool:
        position = self._client_position(x, y)
        return (
            position is not None
            and self._post(WM_MOUSEMOVE, 0, position)
            and self._post(WM_LBUTTONDOWN, _MK_LBUTTON, position)
            and self._post(WM_LBUTTONUP, 0, position)
        )

    def _client_position(self, x: int, y: int) -> Optional[int]:
        """Ponto da tela no formato das mensagens, relativo à janela. None se ele cai fora dela."""
        hwnd = self._target()
        client = windows.client_region(hwnd) if hwnd else None
        if client is None or not client.contains(x, y):
            return None
        return (y - client.top) << 16 | (x - client.left)

    def _post(self, message: int, wparam: int, lparam: int) -> bool:
        hwnd = self._target()
        if not hwnd:  # com destino nulo, o PostMessage iria para a fila do próprio bot
            return False
        sent = bool(_user32.PostMessageW(hwnd, message, wparam, lparam))
        if not sent and not self._refused:
            logger.warning(
                "O Windows recusou um comando para a janela do jogo. Se o jogo roda como administrador, "
                "ele não aceita comandos do bot."
            )
        self._refused = not sent
        return sent
