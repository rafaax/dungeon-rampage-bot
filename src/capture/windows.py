"""Consultas somente leitura às janelas e aos monitores do Windows.

Todas as posições são pixels físicos da área de trabalho virtual, que junta todos os monitores: o
principal começa em (0, 0) e os que ficam à esquerda ou acima dele têm coordenadas negativas.
"""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from typing import Optional

# Instâncias próprias: declarar argtypes em ctypes.windll afetaria as outras bibliotecas do processo
_user32 = ctypes.WinDLL("user32")
_kernel32 = ctypes.WinDLL("kernel32")
_dwmapi = ctypes.WinDLL("dwmapi")

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_PER_MONITOR_DPI_AWARE = 2
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x80
_DWMWA_CLOAKED = 14
_GA_ROOT = 2
_MONITOR_DEFAULTTONEAREST = 2
_MONITORINFOF_PRIMARY = 1
_SM_XVIRTUALSCREEN, _SM_YVIRTUALSCREEN, _SM_CXVIRTUALSCREEN, _SM_CYVIRTUALSCREEN = 76, 77, 78, 79


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
_user32.IsWindow.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.WindowFromPoint.argtypes = [wintypes.POINT]
_user32.WindowFromPoint.restype = wintypes.HWND
_user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetAncestor.restype = wintypes.HWND
_user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
_user32.MonitorFromWindow.restype = wintypes.HMONITOR
_user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)]
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
]
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]


@dataclass(frozen=True)
class WindowRegion:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def encloses(self, other: "WindowRegion") -> bool:
        return (
            self.left <= other.left and self.top <= other.top
            and other.right <= self.right and other.bottom <= self.bottom
        )


@dataclass(frozen=True)
class Monitor:
    device: str
    region: WindowRegion
    is_primary: bool


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    process_name: str
    title: str
    region: Optional[WindowRegion]  # None enquanto minimizada
    monitor: Optional[Monitor]
    is_tool: bool = False


def fit_game_area(region: WindowRegion) -> WindowRegion:
    """Recorta as faixas que o jogo desenha para manter 16:9 quando a janela tem outra proporção.

    Com elas dentro do frame, todas as posições normalizadas da HUD saem do lugar.
    """
    width = min(region.width, round(region.height * 16 / 9))
    height = min(region.height, round(region.width * 9 / 16))
    return WindowRegion(
        left=region.left + (region.width - width) // 2,
        top=region.top + (region.height - height) // 2,
        width=width,
        height=height,
    )


def enable_dpi_awareness() -> None:
    """Faz o Windows informar pixels físicos, os mesmos da captura, em monitores com escala.

    Se o processo já definiu o modo, a chamada só devolve erro e nada muda.
    """
    ctypes.windll.shcore.SetProcessDpiAwareness(_PROCESS_PER_MONITOR_DPI_AWARE)


def _region_from_rect(rect: wintypes.RECT) -> WindowRegion:
    return WindowRegion(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)


def _process_name(pid: int) -> str:
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(len(buf))
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1]
        return ""
    finally:
        _kernel32.CloseHandle(handle)


def _window_pid(hwnd: int) -> int:
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _is_cloaked(hwnd: int) -> bool:
    """Janela que o Windows dá como visível mas não desenha, como apps suspensos da loja."""
    cloaked = wintypes.DWORD()
    _dwmapi.DwmGetWindowAttribute(hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
    return cloaked.value != 0


def client_region(hwnd: int) -> Optional[WindowRegion]:
    """Área útil da janela, ou None se ela está minimizada, escondida ou fechada."""
    if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    origin = wintypes.POINT(0, 0)
    if rect.right <= 0 or rect.bottom <= 0 or not _user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    return WindowRegion(left=origin.x, top=origin.y, width=rect.right, height=rect.bottom)


def window_monitor(hwnd: int) -> Optional[Monitor]:
    """Monitor que contém a maior parte da janela."""
    info = _MonitorInfo()
    info.cbSize = ctypes.sizeof(info)
    handle = _user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
    if not handle or not _user32.GetMonitorInfoW(handle, ctypes.byref(info)):
        return None
    return Monitor(info.szDevice, _region_from_rect(info.rcMonitor), bool(info.dwFlags & _MONITORINFOF_PRIMARY))


def window_exists(hwnd: int, pid: int) -> bool:
    """O pid evita confundir com outra janela que tenha herdado o mesmo identificador."""
    return bool(_user32.IsWindow(hwnd)) and _window_pid(hwnd) == pid


def list_windows() -> list[WindowInfo]:
    """Janelas abertas na área de trabalho, inclusive as minimizadas, menos as deste processo."""
    found: list[WindowInfo] = []

    @_WNDENUMPROC
    def _collect(hwnd: int, _lparam: int) -> bool:
        if not _user32.IsWindowVisible(hwnd) or _is_cloaked(hwnd):
            return True
        pid = _window_pid(hwnd)
        region = client_region(hwnd)
        if pid == os.getpid() or (region is None and not _user32.IsIconic(hwnd)):
            return True
        title = ctypes.create_unicode_buffer(512)
        _user32.GetWindowTextW(hwnd, title, len(title))
        found.append(
            WindowInfo(
                hwnd=hwnd,
                pid=pid,
                process_name=_process_name(pid),
                title=title.value,
                region=region,
                monitor=window_monitor(hwnd),
                is_tool=bool(_user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW),
            )
        )
        return True

    _user32.EnumWindows(_collect, 0)
    return found


def foreground_window() -> Optional[int]:
    return _user32.GetForegroundWindow()


def top_window_at(x: int, y: int) -> Optional[int]:
    """Janela principal que receberia um clique neste ponto."""
    hwnd = _user32.WindowFromPoint(wintypes.POINT(x, y))
    return _user32.GetAncestor(hwnd, _GA_ROOT) if hwnd else None


def virtual_desktop() -> WindowRegion:
    """Retângulo que envolve todos os monitores."""
    metrics = (_SM_XVIRTUALSCREEN, _SM_YVIRTUALSCREEN, _SM_CXVIRTUALSCREEN, _SM_CYVIRTUALSCREEN)
    return WindowRegion(*(_user32.GetSystemMetrics(metric) for metric in metrics))
