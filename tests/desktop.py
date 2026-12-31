"""Área de trabalho falsa: monitores, janelas e capturas sem depender do computador."""

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any, Optional
import mss
import numpy as np
import pytest

from src.capture import windows
from src.capture.windows import Monitor, WindowInfo, WindowRegion

PRIMARY = Monitor("\\\\.\\DISPLAY1", WindowRegion(0, 0, 1920, 1080), True)
RIGHT = Monitor("\\\\.\\DISPLAY2", WindowRegion(1920, 0, 1920, 1080), False)
LEFT = Monitor("\\\\.\\DISPLAY3", WindowRegion(-1920, 0, 1920, 1080), False)
ABOVE = Monitor("\\\\.\\DISPLAY4", WindowRegion(0, -1080, 1920, 1080), False)

GAME_EXE = "Game.exe"
GAME_TITLE = "Meu Jogo"


def frame_color(source: str) -> int:
    return {"dxcam": 10, "mss": 20}[source]


class FakeCamera:
    def __init__(self, output_idx: int) -> None:
        self.output_idx = output_idx
        self.region: Optional[tuple[int, int, int, int]] = None
        self.is_capturing = False
        self.released = False
        self.has_frame = True

    def start(self, region: tuple[int, int, int, int], target_fps: int, video_mode: bool) -> None:
        assert not self.is_capturing
        self.region, self.is_capturing = region, True

    def stop(self) -> None:
        self.is_capturing = False

    def release(self) -> None:
        self.stop()
        self.released = True

    def grab(self) -> Optional[np.ndarray]:
        if not self.has_frame or self.region is None:
            return None
        left, top, right, bottom = self.region
        return np.full((bottom - top, right - left, 3), frame_color("dxcam"), np.uint8)


class FakeDesktop:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, monitors: list[Monitor]) -> None:
        self.monitors = monitors
        self.windows: dict[int, WindowInfo] = {}
        self.focused: Optional[int] = None
        self.covering: Optional[int] = None
        self.cameras: list[FakeCamera] = []
        self.mss_monitors: list[dict[str, int]] = []

        monkeypatch.setattr(windows, "enable_dpi_awareness", lambda: None)
        monkeypatch.setattr(windows, "list_windows", lambda: list(self.windows.values()))
        monkeypatch.setattr(
            windows, "window_exists", lambda hwnd, pid: hwnd in self.windows and self.windows[hwnd].pid == pid
        )
        monkeypatch.setattr(windows, "client_region", lambda hwnd: self.windows[hwnd].region)
        monkeypatch.setattr(windows, "window_monitor", lambda hwnd: self.windows[hwnd].monitor)
        monkeypatch.setattr(windows, "foreground_window", lambda: self.focused)
        monkeypatch.setattr(windows, "top_window_at", lambda x, y: self.covering or self.focused)

        def desc(monitor: Monitor) -> SimpleNamespace:
            r = monitor.region
            return SimpleNamespace(
                DesktopCoordinates=SimpleNamespace(left=r.left, top=r.top, right=r.right, bottom=r.bottom)
            )

        outputs = [
            SimpleNamespace(devicename=m.device, desc=desc(m), update_desc=lambda: None) for m in monitors
        ]
        dxcam: Any = ModuleType("dxcam")
        setattr(dxcam, "__factory", SimpleNamespace(outputs=[outputs]))
        dxcam.create = self._create_camera
        monkeypatch.setitem(sys.modules, "dxcam", dxcam)
        monkeypatch.setattr(mss, "MSS", lambda: SimpleNamespace(grab=self._grab_mss, close=lambda: None))

    def _create_camera(self, device_idx: int, output_idx: int, output_color: str) -> FakeCamera:
        self.cameras.append(FakeCamera(output_idx))
        return self.cameras[-1]

    def _grab_mss(self, monitor: dict[str, int]) -> np.ndarray:
        self.mss_monitors.append(monitor)
        return np.full((monitor["height"], monitor["width"], 4), frame_color("mss"), np.uint8)

    def open(
        self,
        hwnd: int,
        region: Optional[WindowRegion],
        title: str = GAME_TITLE,
        exe: str = GAME_EXE,
        is_tool: bool = False,
    ) -> WindowInfo:
        window = WindowInfo(hwnd, hwnd * 10, exe, title, region, self._monitor_of(region), is_tool)
        self.windows[hwnd] = window
        return window

    def move(self, hwnd: int, region: Optional[WindowRegion]) -> None:
        self.windows[hwnd] = replace(self.windows[hwnd], region=region, monitor=self._monitor_of(region))

    def close(self, hwnd: int) -> None:
        del self.windows[hwnd]

    def _monitor_of(self, region: Optional[WindowRegion]) -> Monitor:
        if region is None:
            return self.monitors[0]
        center = region.left + region.width // 2, region.top + region.height // 2
        return next((m for m in self.monitors if m.region.contains(*center)), self.monitors[0])
