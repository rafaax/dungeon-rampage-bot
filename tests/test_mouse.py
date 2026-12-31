import ctypes
from typing import Optional
import pydirectinput
import pytest

from src.capture.windows import WindowRegion
from src.config import load_config
from src.input import controller as controller_module
from src.input import mouse
from src.input.controller import InputController
from src.input.mouse import to_absolute

SIDE_BY_SIDE = WindowRegion(0, 0, 3840, 1080)
MOVE = 0x0001 | 0x4000 | 0x8000  # MOVE | VIRTUALDESK | ABSOLUTE
MouseEvents = list[tuple[int, int, int]]


def to_pixel(dx: int, dy: int, desktop: WindowRegion) -> tuple[int, int]:
    """Conversão que o Windows faz ao receber a posição absoluta."""
    return desktop.left + dx * desktop.width // 65536, desktop.top + dy * desktop.height // 65536


@pytest.mark.parametrize(
    ("desktop", "points"),
    [
        (WindowRegion(0, 0, 1920, 1080), [(0, 0), (960, 540), (1919, 1079)]),
        (SIDE_BY_SIDE, [(1919, 0), (1920, 0), (2094, 124), (3643, 995), (3839, 1079)]),
        (WindowRegion(-1920, 0, 3840, 1080), [(-1920, 0), (-1, 500), (0, 500), (1919, 1079)]),
        (WindowRegion(0, -1080, 1920, 2160), [(0, -1080), (700, -1), (700, 0), (1919, 1079)]),
        (WindowRegion(-2560, -300, 4480, 1440), [(-2560, -300), (-1, -1), (1919, 1139)]),
    ],
    ids=["um-monitor", "direita", "esquerda", "acima", "tamanhos-diferentes"],
)
def test_posicao_absoluta_volta_ao_mesmo_pixel(desktop: WindowRegion, points: list[tuple[int, int]]) -> None:
    for point in points:
        dx, dy = to_absolute(*point, desktop)
        assert 0 <= dx <= 65535 and 0 <= dy <= 65535
        assert to_pixel(dx, dy, desktop) == point


def test_estrutura_tem_o_tamanho_que_o_windows_espera() -> None:
    assert ctypes.sizeof(mouse._Input) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


class Guard:
    """Libera ou recusa cada consulta, na ordem de `answers`; a última se repete."""

    def __init__(self, *answers: Optional[str]) -> None:
        self.answers = list(answers)

    def click_blocker(self, region: WindowRegion, x: int, y: int) -> Optional[str]:
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture(autouse=True)
def quick_and_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(controller_module, "_HOVER_SECONDS", 0.0)
    monkeypatch.setattr(pydirectinput, "failSafeCheck", lambda: None)
    monkeypatch.setattr(mouse, "virtual_desktop", lambda: SIDE_BY_SIDE)


def make_controller(guard: Optional[Guard], dry_run: bool = False) -> InputController:
    return InputController(load_config()["controls"], dry_run=dry_run, window=guard)


REGION = WindowRegion(2094, 124, 1550, 872)


def test_clique_chega_ao_ponto_no_segundo_monitor(sent_mouse_events: MouseEvents) -> None:
    controller = make_controller(Guard(None))
    assert controller.click_pixel(REGION, 100, 50)
    assert controller.click_normalized(REGION, 0.5, 0.5)
    assert [flags for _, _, flags in sent_mouse_events] == [MOVE, MOVE, 0x0002, 0x0004] * 2
    targets = [to_pixel(dx, dy, SIDE_BY_SIDE) for dx, dy, flags in sent_mouse_events if flags == MOVE]
    assert targets == [(2194, 174)] * 2 + [(2869, 560)] * 2


@pytest.mark.parametrize("guard", [None, Guard("sem foco")], ids=["sem-janela", "recusado"])
def test_clique_recusado_nao_mexe_no_mouse(guard: Optional[Guard], sent_mouse_events: MouseEvents) -> None:
    assert not make_controller(guard).click_pixel(REGION, 100, 50)
    assert sent_mouse_events == []


def test_foco_perdido_ou_f12_depois_de_mover_cancela_o_clique(sent_mouse_events: MouseEvents) -> None:
    assert not make_controller(Guard(None, "sem foco")).click_pixel(REGION, 100, 50)
    stopped = make_controller(Guard(None))
    stopped._stop_event.set()
    assert not stopped.click_pixel(REGION, 100, 50)
    assert [flags for _, _, flags in sent_mouse_events] == [MOVE, MOVE]


def test_dry_run_so_registra(sent_mouse_events: MouseEvents, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    assert make_controller(Guard("sem foco"), dry_run=True).click_pixel(REGION, 100, 50)
    assert "(2194, 174) seria recusado: sem foco" in caplog.text
    assert sent_mouse_events == []
