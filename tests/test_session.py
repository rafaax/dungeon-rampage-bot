"""Limite de partidas e de tempo, e o loop principal com o jogo sem foco."""

import argparse
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from src.capture.windows import WindowRegion
from src.config import load_config
from src.fsm import session
from src.fsm.macro import MacroFSM
from src.fsm.session import SessionLimit
from src.input.controller import InputController
from src.main import positive, run_loop
from src.vision.hud import HudReader
from src.vision.screens import GameScreen

FRAME, REGION = np.zeros((720, 1280, 3), np.uint8), WindowRegion(0, 0, 1280, 720)
TOWN, MAP, CONFIRM = GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM
DUNGEON, VICTORY, DEFEAT = GameScreen.IN_DUNGEON, GameScreen.VICTORY, GameScreen.KNOCKED_OUT


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    fake = SimpleNamespace(now=100.0)
    monkeypatch.setattr(time, "monotonic", lambda: fake.now)
    return fake


class Game:
    """MacroFSM diante de uma sequência de telas, com os cliques e as teclas registrados."""

    def __init__(self, limit: SessionLimit, clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
        config = load_config()
        self.screen = TOWN
        self.actions: list[str] = []
        self.clock, self.limit = clock, limit
        controller = InputController(config["controls"], dry_run=True)
        monkeypatch.setattr(controller, "click_pixel", lambda *_: self.actions.append("clique") or True)
        monkeypatch.setattr(controller, "press", self.actions.append)
        detector: Any = SimpleNamespace(
            detect_screen=lambda _frame: self.screen,
            find_template=lambda *_args, **_kwargs: (640, 600, 1.0),
            threshold=0.8,
        )
        objects: Any = None
        self.fsm = MacroFSM(
            config, detector, HudReader(config["hud_rois"]), objects, controller, macro_only=True, limit=limit
        )
        monkeypatch.setattr(self.fsm, "_is_checkbox_checked", lambda *_: True)

    def show(self, *screens: GameScreen) -> list[str]:
        """Mostra cada tela por um frame, com folga entre elas, e devolve o que o bot fez."""
        self.actions.clear()
        for self.screen in screens:
            self.clock.now += 5.0
            self.limit.tick()
            self.fsm.step(FRAME, REGION)
        return list(self.actions)


@pytest.fixture
def play(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> Any:
    return lambda **limits: Game(SessionLimit(**limits), clock, monkeypatch)


def test_sem_limite_continua_jogando(play: Any) -> None:
    game = play()
    for _ in range(3):
        assert game.show(TOWN, MAP, CONFIRM, DUNGEON, DEFEAT) == ["clique"] * 4
    assert not game.limit.tick()


def test_para_na_cidade_depois_da_ultima_partida(play: Any) -> None:
    game = play(max_runs=2)
    game.show(TOWN, MAP, CONFIRM, DUNGEON, DEFEAT, TOWN, MAP, CONFIRM, DUNGEON)
    assert game.limit.runs == 1 and not game.limit.reached
    assert game.show(DEFEAT, DEFEAT) == ["clique", "clique"]  # EXIT TO TOWN, repetido se preciso
    assert not game.limit.tick()
    assert game.show(TOWN) == []
    assert game.limit.tick() and game.limit.runs == 2


def test_vitoria_na_ultima_partida_sai_com_esc_em_vez_de_next(play: Any) -> None:
    game = play(max_runs=2)
    assert game.show(DUNGEON, VICTORY) == ["clique"]  # NEXT
    assert game.show(DUNGEON, VICTORY) == ["esc"]
    assert game.show(MAP) == []
    assert game.limit.tick()


def test_hud_entre_a_vitoria_e_o_resumo_nao_conta_duas_partidas(play: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    game = play(max_runs=5)
    monkeypatch.setattr(game.fsm.screen_detector, "find_template", lambda *_args, **_kwargs: None)
    game.show(DUNGEON, VICTORY, DUNGEON, VICTORY)
    assert game.limit.runs == 1


def test_tempo_esgotado_termina_a_partida_em_curso(play: Any) -> None:
    game = play(max_seconds=8.0)
    game.show(DUNGEON, DUNGEON, DUNGEON)
    assert game.limit.reached and not game.limit.tick()
    assert game.show(DEFEAT) == ["clique"]
    assert game.show(TOWN) == [] and game.limit.tick()


def test_tempo_esgotado_nos_menus_nao_abre_outra_fase(play: Any) -> None:
    game = play(max_seconds=8.0)
    assert game.show(TOWN) == ["clique"]
    assert game.show(CONFIRM) == []
    assert game.limit.tick()


def test_fase_recem_escolhida_nao_e_abandonada(play: Any, clock: SimpleNamespace) -> None:
    game = play(max_seconds=8.0)
    assert game.show(CONFIRM) == ["clique"]
    clock.now += 4.0
    game.limit.tick()
    game.fsm._next_action_at = clock.now + 1.0  # o BATTLE acabou de ser clicado, e a tela ainda não mudou
    game.fsm.step(FRAME, REGION)
    assert game.limit.reached and not game.limit.tick()


@pytest.mark.parametrize(
    ("limits", "grace"),
    [({"max_seconds": 1.0}, session.FINISH_RUN_SECONDS), ({"max_runs": 1}, session.BACK_TO_TOWN_SECONDS)],
    ids=["tempo", "partidas"],
)
def test_bot_preso_para_mesmo_assim(play: Any, clock: SimpleNamespace, limits: dict, grace: float) -> None:
    game = play(**limits)
    game.show(DUNGEON, VICTORY if "max_runs" in limits else DUNGEON, GameScreen.UNKNOWN)
    clock.now += grace - 20.0
    assert not game.limit.tick()
    clock.now += 20.0
    assert game.limit.tick()


@pytest.mark.parametrize("text", ["0", "-1", "abc", "nan", "inf"])
def test_limites_invalidos_sao_recusados(text: str) -> None:
    for kind in (int, float):
        with pytest.raises(argparse.ArgumentTypeError):
            positive(kind)(text)
    assert positive(int)("3") == 3 and positive(float)("0.5") == 0.5


class Loop:
    """Roda o loop principal por alguns frames e registra o que ele chamou."""

    def __init__(self, frames: list[Optional[np.ndarray]], accepts: bool) -> None:
        self.calls: list[str] = []
        self.stop = threading.Event()
        pending = list(frames)

        def grab() -> Optional[np.ndarray]:
            frame = pending.pop(0)
            if not pending:
                self.stop.set()
            return frame

        capture: Any = SimpleNamespace(grab=grab, region=REGION, accepts_input=lambda: accepts)
        fsm: Any = SimpleNamespace(step=lambda *_: self.calls.append("jogou"))
        controller: Any = SimpleNamespace(release_all=lambda: self.calls.append("soltou"))
        run_loop(capture, fsm, controller, SessionLimit(), self.stop, 0.0)


def test_loop_joga_se_os_comandos_chegam_ao_jogo_e_solta_se_nao() -> None:
    assert Loop([FRAME, FRAME], accepts=True).calls == ["jogou", "jogou"]
    assert Loop([FRAME, FRAME], accepts=False).calls == ["soltou", "soltou"]
    assert Loop([FRAME, None], accepts=True).calls == ["jogou", "soltou"]  # minimizado ou fechado


def test_loop_para_no_f12_e_no_limite() -> None:
    def never(*_: Any) -> None:
        raise AssertionError("não devia jogar")

    fsm: Any = SimpleNamespace(step=never)
    nothing: Any = SimpleNamespace(grab=never)
    stopped = threading.Event()
    stopped.set()
    run_loop(nothing, fsm, nothing, SessionLimit(), stopped, 0.0)
    limit = SessionLimit()
    limit.done = True
    run_loop(nothing, fsm, nothing, limit, threading.Event(), 0.0)
