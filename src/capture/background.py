"""Captura da própria janela do jogo, mesmo coberta por outra, com o PrintWindow.

Em uma janela de 1568x903 a captura leva cerca de 30 ms, e a decisão do bot já ocupa quase todo o frame de 50 ms.
Por isso ela roda em uma thread à parte, que prepara o próximo frame enquanto o bot decide sobre o atual.
"""

import ctypes
from ctypes import wintypes
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from src.capture import windows
from src.capture.windows import WindowRegion, fit_game_area

logger = logging.getLogger(__name__)

_PW_CLIENTONLY, _PW_RENDERFULLCONTENT = 1, 2
# Frame mais velho que isto é descartado: o bot demorou, e o cenário já mudou
_MAX_AGE_SECONDS = 0.1
# Se o jogo travar, o PrintWindow não volta. O loop segue, para atender o F12 e soltar as teclas.
_TIMEOUT_SECONDS = 0.5

# Instâncias próprias, pelo mesmo motivo de src.capture.windows
_user32 = ctypes.WinDLL("user32")
_gdi32 = ctypes.WinDLL("gdi32")
_user32.GetDC.argtypes, _user32.GetDC.restype = [wintypes.HWND], wintypes.HDC
_user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
_gdi32.CreateCompatibleDC.argtypes, _gdi32.CreateCompatibleDC.restype = [wintypes.HDC], wintypes.HDC
_gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
]
_gdi32.CreateDIBSection.restype = wintypes.HBITMAP
_gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_gdi32.SelectObject.restype = wintypes.HGDIOBJ
_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_gdi32.DeleteDC.argtypes = [wintypes.HDC]

Shot = tuple[np.ndarray, WindowRegion]


class _Canvas:
    """Imagem na memória em que o Windows desenha a janela."""

    def __init__(self, width: int, height: int) -> None:
        self.size = width, height
        header = np.zeros(10, np.uint32)  # BITMAPINFOHEADER de 32 bits por pixel, com a primeira linha no alto
        header[:4] = 40, width, -height & 0xFFFFFFFF, 1 | 32 << 16
        bits = ctypes.c_void_p()
        screen = _user32.GetDC(None)
        try:
            self._dc = _gdi32.CreateCompatibleDC(screen)
            self._bitmap = _gdi32.CreateDIBSection(screen, header.ctypes.data, 0, ctypes.byref(bits), None, 0)
        finally:
            _user32.ReleaseDC(None, screen)
        if not self._dc or not self._bitmap or not bits.value:
            self.close()
            raise OSError("o Windows não criou a imagem para a captura")
        self._previous = _gdi32.SelectObject(self._dc, self._bitmap)
        buffer = (ctypes.c_uint8 * (width * height * 4)).from_address(bits.value)
        self.pixels = np.frombuffer(buffer, np.uint8).reshape(height, width, 4)

    def draw(self, hwnd: int) -> bool:
        return bool(_user32.PrintWindow(hwnd, self._dc, _PW_CLIENTONLY | _PW_RENDERFULLCONTENT))

    def close(self) -> None:
        if getattr(self, "_previous", None):
            _gdi32.SelectObject(self._dc, self._previous)
        if self._bitmap:
            _gdi32.DeleteObject(self._bitmap)
        if self._dc:
            _gdi32.DeleteDC(self._dc)


class WindowPrinter:
    """Uma captura por vez. Deve ser usada sempre pela mesma thread."""

    def __init__(self, hwnd: int) -> None:
        self._hwnd = hwnd
        self._canvas: Optional[_Canvas] = None

    def capture(self) -> Optional[Shot]:
        """Frame BGR da área do jogo e a posição dela, ou None se a janela está minimizada ou fechada."""
        client = windows.client_region(self._hwnd)
        if client is None:
            return None
        size = client.width, client.height
        if self._canvas is None or self._canvas.size != size:
            self.close()
            self._canvas = _Canvas(*size)
        if not self._canvas.draw(self._hwnd):
            return None
        after = windows.client_region(self._hwnd)
        if after is None or (after.width, after.height) != size:
            return None  # mudou de tamanho no meio: a imagem sairia cortada
        game = fit_game_area(client)
        left, top = game.left - client.left, game.top - client.top
        pixels = self._canvas.pixels[top:top + game.height, left:left + game.width]
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR), game

    def close(self) -> None:
        if self._canvas is not None:
            self._canvas.close()
            self._canvas = None


class BackgroundGrabber:
    """Mantém o próximo frame pronto. Cada grab devolve um frame novo e já encomenda o seguinte."""

    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        self._changed = threading.Condition()
        self._wanted = self._closed = False
        self._ready: Optional[tuple[float, Optional[Shot]]] = None  # início da captura e o resultado
        self._thread = threading.Thread(target=self._run, name="window-capture", daemon=True)
        self._thread.start()

    def grab(self) -> Optional[Shot]:
        with self._changed:
            if self._ready is not None and time.monotonic() - self._ready[0] > _MAX_AGE_SECONDS:
                self._ready = None
            if self._ready is None:
                self._order()
                self._changed.wait_for(lambda: self._ready is not None, timeout=_TIMEOUT_SECONDS)
            if self._ready is None:
                return None
            shot = self._ready[1]
            self._ready = None
            self._order()
            return shot

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._thread.join(timeout=_TIMEOUT_SECONDS)

    def _order(self) -> None:
        self._wanted = True
        self._changed.notify_all()

    def _run(self) -> None:
        printer = WindowPrinter(self.hwnd)
        failed = False
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._wanted or self._closed)
                    if self._closed:
                        return
                    self._wanted = False
                began = time.monotonic()
                shot = None
                try:
                    shot = printer.capture()
                except Exception as exc:
                    if not failed:
                        logger.warning("Falha na captura da janela do jogo: %s", exc)
                    failed = True
                with self._changed:
                    self._ready = began, shot
                    self._changed.notify_all()
        finally:
            printer.close()
