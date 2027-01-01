from pathlib import Path
import pydirectinput
import pytest

from src.input import mouse, window_messages
from src.tools import frame_collector, stuck_recorder


@pytest.fixture(autouse=True)
def stuck_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """O gravador vem ligado por padrão: sem isto, os testes escreveriam no logs/stuck/ real."""
    directory = tmp_path / "stuck"
    monkeypatch.setattr(stuck_recorder, "STUCK_DIR", directory)
    return directory


@pytest.fixture(autouse=True)
def frames_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pelo mesmo motivo, para as imagens de treino em dataset/raw_auto/."""
    directory = tmp_path / "frames"
    monkeypatch.setattr(frame_collector, "FRAMES_DIR", directory)
    return directory


@pytest.fixture(autouse=True)
def sent_mouse_events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """Registra (dx, dy, flags) em vez de mexer no mouse de verdade de quem roda os testes."""
    events: list[tuple[int, int, int]] = []

    class FakeUser32:
        @staticmethod
        def SendInput(count: int, inputs: object, _size: int) -> int:
            events.extend((i.mi.dx, i.mi.dy, i.mi.dwFlags) for i in inputs)  # type: ignore[attr-defined]
            return count

    monkeypatch.setattr(mouse, "_user32", FakeUser32)
    return events


@pytest.fixture(autouse=True)
def sent_keys(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Registra ("down" ou "up", tecla) em vez de mandar teclas de verdade para a janela em foco.

    Troca só o envio ao Windows: a pausa e o failsafe do pydirectinput continuam valendo.
    """
    events: list[tuple[str, str]] = []
    names = {code: name for name, code in pydirectinput.KEYBOARD_MAPPING.items()}

    def send_input(count: int, inputs: object, _size: int) -> int:
        key = inputs.contents.ii.ki  # type: ignore[attr-defined]
        events.append(("up" if key.dwFlags & pydirectinput.KEYEVENTF_KEYUP else "down", names[key.wScan]))
        return count

    monkeypatch.setattr(pydirectinput, "SendInput", send_input)
    monkeypatch.setattr(pydirectinput, "position", lambda: (500, 500))
    return events


@pytest.fixture(autouse=True)
def posted_messages(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int, int]]:
    """Registra (janela, mensagem, wparam, lparam) em vez de mandar mensagens a uma janela de verdade."""
    messages: list[tuple[int, int, int, int]] = []
    real = window_messages._user32

    class FakeUser32:
        MapVirtualKeyW = staticmethod(real.MapVirtualKeyW)

        @staticmethod
        def PostMessageW(hwnd: int, message: int, wparam: int, lparam: int) -> int:
            messages.append((hwnd, message, wparam, lparam))
            return 1

    monkeypatch.setattr(window_messages, "_user32", FakeUser32)
    return messages
