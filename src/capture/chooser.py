"""Escolha da janela do jogo no terminal."""

import msvcrt
import sys
import threading
from typing import Optional

from src.capture.windows import WindowInfo

_POLL_SECONDS = 0.05
_CTRL_C, _ESC, _BACKSPACE = "\x03", "\x1b", "\x08"
_SPECIAL_KEY_PREFIXES = ("\x00", "\xe0")


class WindowSelectionCancelled(Exception):
    """A escolha foi interrompida (kill switch, ESC ou terminal sem teclado)."""


def describe_window(window: WindowInfo) -> str:
    size = f"{window.region.width}x{window.region.height}" if window.region else "minimizada"
    monitor = "monitor desconhecido"
    if window.monitor is not None:
        monitor = window.monitor.device.rsplit("\\", 1)[-1]
        if window.monitor.is_primary:
            monitor += " (principal)"
    return f"{window.title or '(sem título)'} | {window.process_name or '?'} | {monitor} | {size}"


def _read_line(stop_event: threading.Event) -> str:
    """Lê uma linha sem bloquear: com input(), o kill switch só valeria depois do ENTER."""
    text = ""
    while not stop_event.is_set():
        if not msvcrt.kbhit():
            stop_event.wait(_POLL_SECONDS)
            continue
        char = msvcrt.getwch()
        if char in _SPECIAL_KEY_PREFIXES:
            msvcrt.getwch()  # segunda metade de setas e teclas de função
        elif char == _CTRL_C:
            raise KeyboardInterrupt
        elif char == _ESC:
            break
        elif char in "\r\n":
            print()
            return text
        elif char == _BACKSPACE:
            if text:
                text = text[:-1]
                print("\b \b", end="", flush=True)
        elif char.isprintable():
            text += char
            print(char, end="", flush=True)
    print()
    raise WindowSelectionCancelled("Escolha da janela cancelada.")


def choose_window(windows: list[WindowInfo], stop_event: Optional[threading.Event] = None) -> WindowInfo:
    """Lista as janelas e espera o número digitado. O kill switch e o ESC cancelam."""
    stop = stop_event or threading.Event()
    print("\nJanelas encontradas:")
    for number, window in enumerate(windows, start=1):
        print(f"  {number}. {describe_window(window)}")
    if not sys.stdin.isatty():
        raise WindowSelectionCancelled("Para escolher a janela, execute em um terminal interativo.")

    while True:
        print(f"Número da janela do jogo [1-{len(windows)}] (ESC cancela): ", end="", flush=True)
        answer = _read_line(stop).strip()
        if answer.isdecimal() and 1 <= int(answer) <= len(windows):
            return windows[int(answer) - 1]
        print("Opção inválida.")
