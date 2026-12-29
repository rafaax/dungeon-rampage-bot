from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class WindowRegion:
    left: int
    top: int
    width: int
    height: int


class ScreenCapture:
    """Captura frames da janela do Dungeon Rampage via mss ou dxcam."""

    def __init__(self, window_title: str) -> None:
        self.window_title = window_title
        self._region: Optional[WindowRegion] = None

    def locate_window(self) -> Optional[WindowRegion]:
        """Localiza a janela do jogo pelo título e atualiza a região de captura."""
        import pygetwindow as gw

        windows = gw.getWindowsWithTitle(self.window_title)
        if not windows:
            return None

        win = windows[0]
        self._region = WindowRegion(
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
        )
        return self._region

    def grab(self) -> Optional[np.ndarray]:
        """Captura um frame BGR da região da janela do jogo."""
        import cv2
        import mss

        if self._region is None:
            if self.locate_window() is None:
                return None

        assert self._region is not None
        monitor = {
            "left": self._region.left,
            "top": self._region.top,
            "width": self._region.width,
            "height": self._region.height,
        }
        with mss.mss() as sct:
            raw = np.array(sct.grab(monitor))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    @property
    def region(self) -> Optional[WindowRegion]:
        return self._region
