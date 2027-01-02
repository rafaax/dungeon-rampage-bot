import threading
import time
from typing import Any, Optional

import numpy as np
import pytest

from src.capture import background, windows
from src.capture.background import BackgroundGrabber, WindowPrinter
from src.capture.screen import ScreenCapture
from src.capture.windows import WindowRegion, fit_game_area
from tests.desktop import GAME_EXE, GAME_TITLE, PRIMARY, RIGHT, FakeDesktop

CLIENT = WindowRegion(100, 50, 1280, 800)  # faixas de 40 px em cima e embaixo


class FakeCanvas:
    """Desenha uma imagem cujo azul é o número da captura."""

    draws = 0
    works = True

    def __init__(self, width: int, height: int) -> None:
        self.size = width, height
        self.pixels = np.zeros((height, width, 4), np.uint8)

    def draw(self, _hwnd: int) -> bool:
        type(self).draws += 1
        self.pixels[...] = (type(self).draws, 0, 0, 255)
        self.pixels[40, 0] = (0, 0, 200, 255)  # primeiro pixel da área do jogo
        return type(self).works

    def close(self) -> None:
        pass


@pytest.fixture
def canvas(monkeypatch: pytest.MonkeyPatch) -> type[FakeCanvas]:
    FakeCanvas.draws, FakeCanvas.works = 0, True
    monkeypatch.setattr(background, "_Canvas", FakeCanvas)
    return FakeCanvas


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch, canvas: type[FakeCanvas]) -> FakeDesktop:
    fake = FakeDesktop(monkeypatch, [PRIMARY, RIGHT])
    fake.open(1, CLIENT)
    fake.focused = fake.covering = 9
    return fake


def test_frame_sem_as_faixas_e_com_a_posicao_na_tela(desktop: FakeDesktop) -> None:
    shot = WindowPrinter(1).capture()
    assert shot is not None
    frame, region = shot
    assert region == fit_game_area(CLIENT) == WindowRegion(100, 90, 1280, 720)
    assert frame.shape == (720, 1280, 3)
    assert frame[0, 0].tolist() == [0, 0, 200]


def test_janela_que_muda_de_tamanho_na_captura_e_descartada(
    desktop: FakeDesktop, canvas: type[FakeCanvas], monkeypatch: pytest.MonkeyPatch
) -> None:
    regions = iter([CLIENT, WindowRegion(100, 50, 1000, 600)])
    monkeypatch.setattr(windows, "client_region", lambda _hwnd: next(regions))
    assert WindowPrinter(1).capture() is None


def test_jogo_coberto_e_sem_foco_e_capturado_e_recebe_comandos(desktop: FakeDesktop) -> None:
    capture = ScreenCapture(GAME_TITLE, GAME_EXE, background=True)
    try:
        frame = capture.grab()
        assert frame is not None and frame.shape == (720, 1280, 3)
        assert capture.accepts_input() and not capture.is_window_focused()
        assert desktop.cameras == [] and desktop.mss_monitors == []  # nunca captura a tela do usuário
        desktop.move(1, None)  # minimizada
        assert capture.grab() is None and not capture.accepts_input()
        desktop.move(1, CLIENT)
        assert capture.grab() is not None
        desktop.close(1)
        assert capture.grab() is None and not capture.accepts_input()
    finally:
        capture.close()


def test_modo_padrao_continua_exigindo_foco(desktop: FakeDesktop) -> None:
    capture = ScreenCapture(GAME_TITLE, GAME_EXE)
    capture.grab()
    assert not capture.accepts_input()
    desktop.focused = 1
    assert capture.accepts_input()


def test_cada_frame_e_novo_e_nenhum_e_velho(desktop: FakeDesktop) -> None:
    grabber = BackgroundGrabber(1)
    try:
        seen = []
        for pause in (0.0, 0.02, 0.15, 0.0):
            shot = grabber.grab()
            assert shot is not None
            seen.append(int(shot[0][10, 10, 0]))
            time.sleep(pause)
        assert seen == sorted(set(seen))
        assert seen[3] - seen[2] >= 2  # o que esperou 0,15 s foi descartado
    finally:
        grabber.close()


def test_janela_travada_nao_segura_o_loop(
    desktop: FakeDesktop, canvas: type[FakeCanvas], monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    monkeypatch.setattr(background, "_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(canvas, "draw", lambda *_: release.wait(5))
    grabber = BackgroundGrabber(1)
    began = time.monotonic()
    assert grabber.grab() is None
    grabber.close()
    assert time.monotonic() - began < 1.0
    release.set()


def test_falha_na_captura_nao_derruba_a_thread(
    desktop: FakeDesktop, canvas: type[FakeCanvas], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any) -> Optional[bool]:
        raise OSError("sem memória")

    working = canvas.draw
    monkeypatch.setattr(canvas, "draw", broken)
    grabber = BackgroundGrabber(1)
    try:
        assert grabber.grab() is None
        monkeypatch.setattr(canvas, "draw", working)
        grabber.grab()  # pode ser o que já estava encomendado
        assert grabber.grab() is not None
    finally:
        grabber.close()
