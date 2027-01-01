"""No modo sem foco, tudo vai para a janela do jogo, e nada passa pelo teclado e pelo mouse do Windows."""

import time
from typing import Optional

import pytest

from src.capture.screen import ScreenCapture
from src.capture.windows import WindowRegion
from src.config import load_config
from src.input import controller as controller_module
from src.input import window_messages
from src.input.controller import InputController
from src.input.window_messages import (
    WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WindowMessages, key_details, virtual_key,
)
from tests.desktop import GAME_EXE, GAME_TITLE, PRIMARY, RIGHT, FakeDesktop

Messages = list[tuple[int, int, int, int]]
GAME, OTHER = 1, 9
CLIENT = WindowRegion(2064, 90, 1568, 903)  # mais larga que 16:9 por pouco
WAS_DOWN, RELEASED = 1 << 30, 1 << 31


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> FakeDesktop:
    """O jogo está sem foco e coberto pela janela em que o usuário trabalha."""
    fake = FakeDesktop(monkeypatch, [PRIMARY, RIGHT])
    fake.open(GAME, CLIENT)
    fake.open(OTHER, RIGHT.region, title="Editor", exe="editor.exe")
    fake.focused = fake.covering = OTHER
    monkeypatch.setattr(controller_module, "_HOVER_SECONDS", 0.0)
    return fake


@pytest.fixture
def capture(desktop: FakeDesktop) -> ScreenCapture:
    found = ScreenCapture(GAME_TITLE, GAME_EXE, background=True)
    found.locate_window()
    return found


@pytest.fixture
def controller(capture: ScreenCapture) -> InputController:
    config = load_config()
    output = WindowMessages(capture.target_window, config["controls"].values())
    return InputController(config["controls"], window=capture, output=output, **config["input"])


def keys(messages: Messages) -> list[tuple[str, str]]:
    return [("down" if m == WM_KEYDOWN else "up", chr(code).lower()) for _, m, code, _ in messages]


def point(lparam: int) -> tuple[int, int]:
    return lparam & 0xFFFF, lparam >> 16


def test_lparam_igual_ao_de_uma_tecla_de_verdade() -> None:
    scan_w = 0x11 << 16
    assert key_details("w", down=True) == 1 | scan_w
    assert key_details("w", down=True, repeat=True) == 1 | scan_w | WAS_DOWN
    assert key_details("w", down=False) & 0xFFFFFFFF == 1 | scan_w | WAS_DOWN | RELEASED
    assert key_details("up", down=True) & 1 << 24  # setas são teclas estendidas


def test_tecla_sem_suporte_e_recusada_ao_iniciar() -> None:
    assert [virtual_key(key) for key in ("w", "1", "esc")] == [0x57, 0x31, 0x1B]
    with pytest.raises(ValueError, match="f13"):
        WindowMessages(lambda: GAME, ["w", "f13"])


def test_diagonal_golpe_e_repeticao_vao_so_para_o_jogo(
    controller: InputController, posted_messages: Messages, sent_keys: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now)
    controller.set_movement(1.0, -1.0)
    controller.tap("weapon_1")
    assert sorted(keys(posted_messages)) == [("down", "d"), ("down", "j"), ("down", "w")]

    posted_messages.clear()
    controller.release_due()  # as de movimento são renovadas; o golpe, não
    assert sorted(keys(posted_messages)) == [("down", "d"), ("down", "w")]
    assert all(details & WAS_DOWN for *_, details in posted_messages)

    posted_messages.clear()
    now += controller.tap_seconds + 0.01
    controller.set_movement(0.0, 0.0)
    controller.release_due()
    assert sorted(keys(posted_messages)) == [("up", "d"), ("up", "j"), ("up", "w")]
    assert {hwnd for hwnd, *_ in posted_messages} == {GAME}
    assert sent_keys == []


def test_release_all_solta_movimento_e_golpe(controller: InputController, posted_messages: Messages) -> None:
    controller.set_movement(-1.0, 0.0)
    controller.tap("weapon_1")
    posted_messages.clear()
    controller.release_all()
    assert sorted(keys(posted_messages)) == [("up", "a"), ("up", "j")]
    controller.release_due()
    assert len(posted_messages) == 2


def test_tecla_de_menu(controller: InputController, posted_messages: Messages, sent_keys: list) -> None:
    controller.press("esc")
    assert [(m, code) for _, m, code, _ in posted_messages] == [(WM_KEYDOWN, 0x1B), (WM_KEYUP, 0x1B)]
    assert sent_keys == []


def test_clique_vai_para_o_jogo_coberto_sem_mover_o_cursor(
    capture: ScreenCapture, controller: InputController, posted_messages: Messages, sent_mouse_events: list
) -> None:
    region = capture.region
    assert region is not None
    assert controller.click_pixel(region, 100, 50)
    assert [m for _, m, _, _ in posted_messages] == [WM_MOUSEMOVE, WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP]
    assert {hwnd for hwnd, *_ in posted_messages} == {GAME}
    # Relativo à janela inteira, contando a faixa fora de 16:9
    expected = region.left + 100 - CLIENT.left, region.top + 50 - CLIENT.top
    assert {point(lparam) for *_, lparam in posted_messages} == {expected}
    assert sent_mouse_events == []


def test_clique_fora_da_janela_nao_e_enviado(
    desktop: FakeDesktop, capture: ScreenCapture, controller: InputController, posted_messages: Messages
) -> None:
    region = capture.region
    assert region is not None
    assert not controller.click_pixel(region, region.width, 50)
    assert not controller.click_pixel(region, -1, 50)
    assert not WindowMessages(capture.target_window).click_at(CLIENT.right, CLIENT.top)
    for changed in (WindowRegion(2000, 90, 1568, 903), None):  # movida; minimizada
        desktop.move(GAME, changed)
        assert not controller.click_pixel(region, 100, 50)
    assert posted_messages == []


@pytest.mark.parametrize("recycled", [False, True], ids=["fechada", "identificador-reaproveitado"])
def test_jogo_fechado_nao_recebe_nada(
    desktop: FakeDesktop, capture: ScreenCapture, controller: InputController, posted_messages: Messages, recycled: bool
) -> None:
    region = capture.region
    assert region is not None
    controller.set_movement(1.0, 0.0)
    posted_messages.clear()
    desktop.close(GAME)
    if recycled:
        desktop.open(GAME, CLIENT, exe="outro.exe")
        desktop.windows[GAME] = type(desktop.windows[OTHER])(GAME, 777, "outro.exe", "Outro", CLIENT, RIGHT)
    controller.release_due()
    controller.tap("weapon_1")
    controller.press("esc")
    assert not controller.click_pixel(region, 100, 50)
    controller.release_all()
    assert posted_messages == []


def test_comando_recusado_pelo_windows_avisa_uma_vez(
    capture: ScreenCapture, controller: InputController, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(window_messages._user32, "PostMessageW", staticmethod(lambda *_: 0))
    controller.set_movement(1.0, 0.0)
    controller.release_due()
    region: Optional[WindowRegion] = capture.region
    assert region is not None and not controller.click_pixel(region, 100, 50)
    assert caplog.text.count("administrador") == 1
