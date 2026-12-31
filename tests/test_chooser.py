import sys
import threading
import time
import pytest

from src.capture import chooser
from src.capture.chooser import WindowSelectionCancelled, choose_window
from src.capture.windows import WindowInfo, WindowRegion
from tests.desktop import PRIMARY, RIGHT

WINDOWS = [
    WindowInfo(1, 10, "Game.exe", "Jogo A", WindowRegion(0, 0, 1280, 720), PRIMARY),
    WindowInfo(2, 20, "Game.exe", "Jogo B", WindowRegion(1920, 0, 1600, 900), RIGHT),
    WindowInfo(3, 30, "Game.exe", "Jogo C", None, PRIMARY),
]


def type_keys(monkeypatch: pytest.MonkeyPatch, keys: str) -> None:
    pending = list(keys)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(chooser.msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(chooser.msvcrt, "getwch", lambda: pending.pop(0))


@pytest.mark.parametrize(
    "keys",
    ["2\r", "9\r0\rabc\r\r2\r", "1\x082\r", "\x00;\xe0H2\r"],
    ids=["direto", "invalidas-antes", "backspace", "teclas-especiais"],
)
def test_devolve_a_janela_do_numero_digitado(monkeypatch: pytest.MonkeyPatch, keys: str) -> None:
    type_keys(monkeypatch, keys)
    assert choose_window(WINDOWS) is WINDOWS[1]


def test_lista_titulo_monitor_e_tamanho(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    type_keys(monkeypatch, "1\r")
    choose_window(WINDOWS)
    output = capsys.readouterr().out
    assert "1. Jogo A | Game.exe | DISPLAY1 (principal) | 1280x720" in output
    assert "2. Jogo B | Game.exe | DISPLAY2 | 1600x900" in output
    assert "3. Jogo C | Game.exe | DISPLAY1 (principal) | minimizada" in output


def test_kill_switch_interrompe_a_espera(monkeypatch: pytest.MonkeyPatch) -> None:
    type_keys(monkeypatch, "")
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    started = time.monotonic()
    with pytest.raises(WindowSelectionCancelled):
        choose_window(WINDOWS, stop)
    assert time.monotonic() - started < 1.0


def test_esc_e_terminal_sem_teclado_cancelam(monkeypatch: pytest.MonkeyPatch) -> None:
    type_keys(monkeypatch, "\x1b")
    with pytest.raises(WindowSelectionCancelled):
        choose_window(WINDOWS)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(WindowSelectionCancelled, match="terminal interativo"):
        choose_window(WINDOWS)
