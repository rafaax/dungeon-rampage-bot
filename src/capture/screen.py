import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


@dataclass
class WindowRegion:
    left: int
    top: int
    width: int
    height: int


def _get_process_name(pid: int) -> Optional[str]:
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(len(buf))
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1]
        return None
    finally:
        _kernel32.CloseHandle(handle)


def _get_client_region(hwnd: int) -> Optional[WindowRegion]:
    rect = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    pt = wintypes.POINT(0, 0)
    if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return WindowRegion(left=pt.x, top=pt.y, width=width, height=height)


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


def find_window_by_process(process_name: str) -> Optional[tuple[int, WindowRegion]]:
    """Localiza (hwnd, client_rect) da janela principal pertencente ao .exe."""
    target = process_name.lower()
    best: Optional[tuple[int, WindowRegion]] = None

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        nonlocal best
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        exe = _get_process_name(pid.value)
        if exe and exe.lower() == target:
            region = _get_client_region(hwnd)
            if region and (best is None or region.width * region.height > best[1].width * best[1].height):
                best = (hwnd, region)
        return True

    _user32.EnumWindows(_enum_cb, 0)
    return best


class ScreenCapture:
    """Captura frames da janela do jogo via dxcam (GPU/DXGI) com fallback para mss."""

    def __init__(
        self,
        window_title: str,
        process_name: Optional[str] = None,
        backend: str = "dxcam",
        target_fps: int = 60,
    ) -> None:
        self.window_title = window_title
        self.process_name = process_name
        self.backend = backend.lower()
        self.target_fps = target_fps
        self._hwnd: Optional[int] = None
        self._region: Optional[WindowRegion] = None
        self._cam = None
        self._sct = None

    def locate_window(self) -> Optional[WindowRegion]:
        """Localiza a janela pelo .exe (preferencial) ou pelo título."""
        if self.process_name:
            found = find_window_by_process(self.process_name)
            if found is not None:
                self._hwnd = found[0]
                self._region = fit_game_area(found[1])
                return self._region

        import pygetwindow as gw

        windows = gw.getWindowsWithTitle(self.window_title)
        if not windows:
            return None

        win = windows[0]
        self._hwnd = getattr(win, "_hWnd", None)
        self._region = WindowRegion(
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
        )
        return self._region

    def is_window_focused(self) -> bool:
        """Retorna True se a janela do jogo está em primeiro plano (foco ativo)."""
        if self._hwnd is None:
            return False
        return int(_user32.GetForegroundWindow()) == int(self._hwnd)

    def _start_dxcam(self, region: WindowRegion) -> bool:
        try:
            import dxcam

            cam = dxcam.create(output_color="BGR")
            if cam is None:
                return False

            # Garante que a região está dentro dos limites do monitor capturado
            mon_w, mon_h = cam.width, cam.height
            left = max(0, region.left)
            top = max(0, region.top)
            right = min(mon_w, region.left + region.width)
            bottom = min(mon_h, region.top + region.height)
            if right <= left or bottom <= top:
                return False

            cam.start(region=(left, top, right, bottom), target_fps=self.target_fps, video_mode=True)
            self._cam = cam
            return True
        except Exception as exc:
            logger.warning("Falha ao iniciar dxcam (%s); usando fallback mss.", exc)
            return False

    def grab(self) -> Optional[np.ndarray]:
        """Captura um frame BGR da área útil da janela do jogo."""
        if self._region is None:
            if self.locate_window() is None:
                return None

        assert self._region is not None

        if self.backend == "dxcam":
            if self._cam is None:
                if not self._start_dxcam(self._region):
                    self.backend = "mss"
            if self._cam is not None:
                return self._cam.get_latest_frame()

        import mss

        if self._sct is None:
            self._sct = mss.MSS()

        monitor = {
            "left": self._region.left,
            "top": self._region.top,
            "width": self._region.width,
            "height": self._region.height,
        }
        raw = np.asarray(self._sct.grab(monitor))
        return np.ascontiguousarray(raw[:, :, :3])

    def close(self) -> None:
        if self._cam is not None:
            self._cam.stop()
            self._cam = None
        if self._sct is not None:
            self._sct.close()
            self._sct = None

    @property
    def region(self) -> Optional[WindowRegion]:
        return self._region
