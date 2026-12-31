"""Mouse em coordenadas da área de trabalho virtual, válido em qualquer monitor.

O pydirectinput converte a posição pelo tamanho do monitor principal, e o clique para na borda dele
quando o alvo está em outro.
"""

import ctypes
from ctypes import wintypes

from src.capture.windows import WindowRegion, virtual_desktop

_INPUT_MOUSE = 0
_MOVE, _LEFT_DOWN, _LEFT_UP, _VIRTUALDESK, _ABSOLUTE = 0x0001, 0x0002, 0x0004, 0x4000, 0x8000


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _Input(ctypes.Structure):
    # A união do Windows tem o tamanho do MOUSEINPUT, o maior dos membros
    _fields_ = [("type", wintypes.DWORD), ("mi", _MouseInput)]


_user32 = ctypes.WinDLL("user32")
_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT


def to_absolute(x: int, y: int, desktop: WindowRegion) -> tuple[int, int]:
    """Converte pixels para a escala 0-65535 do SendInput sobre todos os monitores.

    Aponta para o centro do pixel, para o arredondamento do Windows não cair no vizinho.
    """
    def scale(offset: int, size: int) -> int:
        return (2 * offset + 1) * 65536 // (2 * size)

    return scale(x - desktop.left, desktop.width), scale(y - desktop.top, desktop.height)


def _send(x: int, y: int, *extra_flags: int) -> bool:
    dx, dy = to_absolute(x, y, virtual_desktop())
    flags = (_MOVE | _ABSOLUTE | _VIRTUALDESK, *extra_flags)
    events = (_Input * len(flags))(*(_Input(_INPUT_MOUSE, _MouseInput(dx, dy, 0, f, 0, 0)) for f in flags))
    return _user32.SendInput(len(events), events, ctypes.sizeof(_Input)) == len(events)


def move_to(x: int, y: int) -> bool:
    return _send(x, y)


def click_at(x: int, y: int) -> bool:
    """Move e clica em um envio só, para o usuário não deslocar o cursor entre as duas coisas."""
    return _send(x, y, _LEFT_DOWN, _LEFT_UP)
