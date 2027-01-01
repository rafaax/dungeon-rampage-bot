"""Os botões dos menus mudam de tamanho com o mouse em cima, e o modo solo nunca é presumido."""

from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from src.capture.windows import WindowRegion
from src.config import load_config
from src.fsm import macro as macro_module
from src.fsm.macro import MacroFSM
from src.input.controller import InputController
from src.vision.hud import HudReader
from src.vision.screens import CLICKABLE, HOVER_GROWTH, TEMPLATE_SEARCH_ROIS, GameScreen, ScreenDetector

TEMPLATES = Path(__file__).resolve().parents[1] / "assets" / "templates"
# O limiar real do EXIT TO TOWN. Só vale em 1280x720: ampliar o recorte aqui borra o botão, o que o jogo não faz
STRICT = {("exit_to_town_btn", 1280): 0.92}
SIZES = [(1280, 720), (1568, 882)]
REGION = WindowRegion(0, 0, 1280, 720)


@pytest.fixture(scope="module")
def detector() -> ScreenDetector:
    return ScreenDetector(TEMPLATES)


def draw(name: str, scale: float, size: tuple[int, int] = (1280, 720)) -> tuple[np.ndarray, tuple[float, float]]:
    """Tela com o botão no meio da região em que ele é procurado. Devolve também o centro dele."""
    frame = np.random.default_rng(1).integers(60, 120, (720, 1280, 3), np.uint8)
    button = cv2.imread(str(TEMPLATES / f"{name}.png"))
    button = cv2.resize(button, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = button.shape[:2]
    x1, y1, x2, y2 = TEMPLATE_SEARCH_ROIS[name]
    left, top = round((x1 + x2) * 640 - width / 2), round((y1 + y2) * 360 - height / 2)
    frame[top:top + height, left:left + width] = button
    zoom = size[0] / 1280
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR), (
        (left + width / 2) * zoom, (top + height / 2) * zoom
    )


@pytest.mark.parametrize("size", SIZES, ids=["1280", "1568"])
@pytest.mark.parametrize("scale", [1.0, 1 / HOVER_GROWTH, HOVER_GROWTH], ids=["igual", "menor", "maior"])
@pytest.mark.parametrize("name", sorted(CLICKABLE))
def test_botao_reconhecido_nos_dois_tamanhos_com_o_centro_certo(
    detector: ScreenDetector, name: str, scale: float, size: tuple[int, int]
) -> None:
    frame, center = draw(name, scale, size)
    found = detector.find_template(frame, name, threshold=STRICT.get((name, size[0])))
    assert found is not None
    assert found[:2] == pytest.approx(center, abs=4)


def test_tela_sem_botao_nao_e_confundida(detector: ScreenDetector) -> None:
    frame = np.random.default_rng(2).integers(0, 255, (720, 1280, 3), np.uint8)
    assert all(detector.find_template(frame, name) is None for name in CLICKABLE)
    assert detector.detect_screen(frame) == GameScreen.UNKNOWN


class Menu:
    """MacroFSM parado em uma tela, com os botões que o teste manda existir."""

    def __init__(self, screen: GameScreen, buttons: set[str], monkeypatch: pytest.MonkeyPatch) -> None:
        self.screen, self.buttons = screen, buttons
        self.clicks = 0
        self.now = 100.0
        monkeypatch.setattr(time, "monotonic", lambda: self.now)
        config = load_config()
        controller = InputController(config["controls"], dry_run=True)
        monkeypatch.setattr(controller, "click_pixel", self._click)
        objects: Any = SimpleNamespace(
            detect_screen=lambda _frame: self.screen, find_template=self._find, threshold=0.8
        )
        self.fsm = MacroFSM(config, objects, HudReader(config["hud_rois"]), None, controller)  # type: ignore[arg-type]

    def _click(self, *_: object) -> bool:
        self.clicks += 1
        return True

    def _find(self, _frame: np.ndarray, name: str, threshold: float | None = None, **_: object) -> Any:
        if name in self.buttons:
            return 640, 360, 1.0
        return (10, 10, 0.43) if threshold == -1.0 else None

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.5)):
            self.now += 0.5
            self.fsm.step(np.zeros((720, 1280, 3), np.uint8), REGION)


def test_sem_ver_a_caixa_do_modo_solo_a_fase_nao_comeca(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    menu = Menu(GameScreen.DUNGEON_CONFIRM, {"dungeon_confirm_battle"}, monkeypatch)
    menu.wait(10)
    assert menu.clicks == 0
    assert "friends_only_unchecked" in caplog.text
    menu.buttons.add("friends_only_unchecked")
    monkeypatch.setattr(menu.fsm, "_is_checkbox_checked", lambda *_: True)
    menu.wait(0.5)
    assert menu.clicks == 1


@pytest.mark.parametrize(
    ("screen", "name"),
    [
        (GameScreen.TOWN, "town_battle_btn"),
        (GameScreen.KNOCKED_OUT, "exit_to_town_btn"),
        (GameScreen.VICTORY, "victory_continue_btn"),
    ],
)
def test_botao_que_falta_e_avisado_sem_encher_o_log(
    screen: GameScreen, name: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    menu = Menu(screen, set(), monkeypatch)
    menu.wait(macro_module.MISSING_BUTTON_SECONDS - 1)
    assert name not in caplog.text  # pode só estar demorando a aparecer
    menu.wait(30)
    assert caplog.text.count(f"'{name}'") == 1
    assert "0.43" in caplog.text
    menu.wait(macro_module.MISSING_BUTTON_REPEAT_SECONDS)
    assert caplog.text.count(f"'{name}'") == 2
