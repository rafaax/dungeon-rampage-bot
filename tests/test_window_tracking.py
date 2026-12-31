import threading
from typing import Optional
import pytest

from src.capture.screen import ScreenCapture
from src.capture.windows import WindowInfo, WindowRegion
from tests.desktop import ABOVE, GAME_EXE, GAME_TITLE, LEFT, PRIMARY, RIGHT, FakeDesktop, frame_color

ON_RIGHT = WindowRegion(2100, 100, 1280, 720)


class Chooser:
    """Responde à pergunta com a janela de hwnd `answer` e guarda o que foi oferecido."""

    def __init__(self, answer: int = 0) -> None:
        self.answer = answer
        self.offers: list[list[int]] = []

    def __call__(self, options: list[WindowInfo], _stop: Optional[threading.Event]) -> WindowInfo:
        self.offers.append([w.hwnd for w in options])
        return next(w for w in options if w.hwnd == self.answer)


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> FakeDesktop:
    return FakeDesktop(monkeypatch, [PRIMARY, RIGHT, LEFT, ABOVE])


def make_capture(chooser: Optional[Chooser] = None, choose_from_all: bool = False) -> ScreenCapture:
    return ScreenCapture(GAME_TITLE, GAME_EXE, choose_from_all=choose_from_all, chooser=chooser or Chooser())


# --- Escolha da janela ---


def test_janela_unica_do_exe_e_usada_sem_perguntar(desktop: FakeDesktop) -> None:
    desktop.open(1, WindowRegion(0, 0, 1920, 1080), title="Outro", exe="outro.exe")
    desktop.open(2, ON_RIGHT, exe=GAME_EXE.upper())
    chooser = Chooser()
    assert make_capture(chooser).locate_window() == ON_RIGHT
    assert chooser.offers == []


def test_com_varias_do_mesmo_exe_vale_a_escolhida_e_nao_a_maior(desktop: FakeDesktop) -> None:
    desktop.open(1, WindowRegion(0, 0, 1920, 1080))
    desktop.open(2, ON_RIGHT)
    desktop.open(3, None)  # minimizada também é uma opção
    desktop.open(4, ON_RIGHT, exe="outro.exe")
    chooser = Chooser(answer=2)
    capture = make_capture(chooser)
    capture.grab()
    capture.grab()
    assert capture.region == ON_RIGHT
    assert chooser.offers == [[1, 2, 3]]  # pergunta uma vez só


def test_titulo_e_reserva_e_precisa_ser_o_completo(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT, title=f"{GAME_TITLE} - Navegador", exe="browser.exe")
    capture = make_capture()
    assert capture.locate_window() is None
    desktop.open(2, ON_RIGHT, exe="renomeado.exe")
    assert capture.locate_window() == ON_RIGHT


def test_lista_todas_as_janelas_quando_pedido(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    desktop.open(2, WindowRegion(0, 0, 1280, 720), title="Jogo renomeado", exe="novo.exe")
    desktop.open(3, ON_RIGHT, title="")
    desktop.open(4, ON_RIGHT, title="Barra", is_tool=True)
    chooser = Chooser(answer=2)
    assert make_capture(chooser, choose_from_all=True).locate_window() == WindowRegion(0, 0, 1280, 720)
    assert chooser.offers == [[1, 2]]


def test_reaberta_apos_escolha_manual_so_volta_sozinha_com_o_mesmo_titulo(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT, title="Jogo", exe="navegador.exe")
    chooser = Chooser(answer=1)
    capture = make_capture(chooser, choose_from_all=True)
    capture.grab()

    desktop.close(1)
    desktop.open(2, ON_RIGHT, title="Jogo", exe="navegador.exe")
    capture.grab()
    assert capture.grab() is not None
    assert len(chooser.offers) == 1

    desktop.close(2)
    desktop.open(3, ON_RIGHT, title="Banco", exe="navegador.exe")
    chooser.answer = 3
    capture.grab()
    capture.grab()
    assert chooser.offers[1:] == [[3]]


# --- Acompanhamento ---


def test_segue_a_janela_movida_e_redimensionada(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    capture = make_capture()
    capture.grab()
    desktop.move(1, WindowRegion(1930, 20, 1700, 900))
    frame = capture.grab()
    assert capture.region == WindowRegion(1980, 20, 1600, 900)  # sem as faixas fora de 16:9
    assert frame is not None and frame.shape == (900, 1600, 3)
    assert len(desktop.cameras) == 1  # mesmo monitor: a câmera é reaproveitada
    assert desktop.cameras[0].region == (60, 20, 1660, 920)


def test_troca_a_saida_do_dxcam_quando_a_janela_muda_de_monitor(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    capture = make_capture()
    capture.grab()
    for index, (monitor, region) in enumerate(
        [(LEFT, WindowRegion(-1800, 50, 1280, 720)), (ABOVE, WindowRegion(100, -1000, 1280, 720))], start=1
    ):
        desktop.move(1, region)
        frame = capture.grab()
        assert frame is not None and frame[0, 0, 0] == frame_color("dxcam")
        assert desktop.cameras[index - 1].released
        assert desktop.monitors[desktop.cameras[index].output_idx] == monitor
        left, top = region.left - monitor.region.left, region.top - monitor.region.top
        assert desktop.cameras[index].region == (left, top, left + 1280, top + 720)


def test_nao_troca_de_janela_enquanto_a_escolhida_existir(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    chooser = Chooser()
    capture = make_capture(chooser)
    capture.grab()
    desktop.open(2, WindowRegion(0, 0, 1920, 1080))
    desktop.move(1, None)
    assert capture.grab() is None  # minimizada: espera por ela
    desktop.move(1, ON_RIGHT)
    assert capture.grab() is not None
    assert capture.region == ON_RIGHT
    assert chooser.offers == []


def test_jogo_fechado_devolve_none_antes_de_procurar_e_perguntar(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    chooser = Chooser(answer=3)
    capture = make_capture(chooser)
    capture.grab()
    desktop.close(1)
    desktop.open(2, ON_RIGHT)
    desktop.open(3, WindowRegion(0, 0, 1280, 720))

    assert capture.grab() is None  # quem chama solta as teclas aqui
    assert capture.region is None
    assert not capture.is_window_focused()
    assert chooser.offers == []

    assert capture.grab() is not None
    assert chooser.offers == [[2, 3]]
    assert capture.region == WindowRegion(0, 0, 1280, 720)


# --- Reserva com mss ---


@pytest.mark.parametrize(
    "region",
    [WindowRegion(1500, 100, 1280, 720), WindowRegion(3000, 100, 1280, 720)],
    ids=["entre-dois-monitores", "parte-fora-da-tela"],
)
def test_mss_captura_a_area_inteira_quando_ela_nao_cabe_em_um_monitor(
    desktop: FakeDesktop, region: WindowRegion
) -> None:
    desktop.open(1, region)
    capture = make_capture()
    frame = capture.grab()
    assert frame is not None and frame.shape == (720, 1280, 3) and frame[0, 0, 0] == frame_color("mss")
    assert desktop.mss_monitors == [{"left": region.left, "top": region.top, "width": 1280, "height": 720}]
    desktop.move(1, ON_RIGHT)
    frame = capture.grab()
    assert frame is not None and frame[0, 0, 0] == frame_color("dxcam")  # volta ao dxcam


def test_mss_cobre_tela_parada_e_captura_do_dxcam_interrompida(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    capture = make_capture()
    capture.grab()
    camera = desktop.cameras[0]
    camera.has_frame = False
    frame = capture.grab()
    assert frame is not None and frame[0, 0, 0] == frame_color("mss")
    camera.is_capturing = False
    frame = capture.grab()
    assert frame is not None and frame[0, 0, 0] == frame_color("mss")
    assert camera.released


def test_lista_de_saidas_desatualizada_usa_mss(desktop: FakeDesktop) -> None:
    moved = WindowRegion(-1920, 0, 1920, 1080)
    window = desktop.open(1, WindowRegion(-1800, 50, 1280, 720))
    desktop.windows[1] = WindowInfo(
        window.hwnd, window.pid, window.process_name, window.title, window.region,
        type(RIGHT)(RIGHT.device, moved, False),
    )
    frame = make_capture().grab()
    assert frame is not None and frame[0, 0, 0] == frame_color("mss")


# --- Clique permitido só dentro da janela do jogo, visível e em foco ---


def test_condicoes_para_clicar(desktop: FakeDesktop) -> None:
    desktop.open(1, ON_RIGHT)
    capture = make_capture()
    capture.grab()
    desktop.focused = 1
    inside = (2500, 400)
    assert capture.click_blocker(ON_RIGHT, *inside) is None
    assert "fora" in (capture.click_blocker(ON_RIGHT, 1919, 400) or "")
    assert "fora" in (capture.click_blocker(ON_RIGHT, ON_RIGHT.right, 400) or "")

    desktop.covering = 9
    assert "por cima" in (capture.click_blocker(ON_RIGHT, *inside) or "")
    desktop.covering = None
    desktop.focused = 9
    assert "foco" in (capture.click_blocker(ON_RIGHT, *inside) or "")
    desktop.focused = 1
    desktop.move(1, WindowRegion(2110, 100, 1280, 720))
    assert "mudou" in (capture.click_blocker(ON_RIGHT, *inside) or "")
    desktop.close(1)
    assert "fechada" in (capture.click_blocker(ON_RIGHT, *inside) or "")
