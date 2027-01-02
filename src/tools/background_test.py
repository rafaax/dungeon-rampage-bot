"""Confere se o jogo obedece ao bot sem estar em foco. Cada teste dura menos de 30 segundos.

Na cidade, com a tela principal aberta (abre o mapa e volta, sem começar nenhuma fase):
    python -m src.tools.background_test menus
Dentro de uma fase, parado em um lugar aberto e sem inimigos:
    python -m src.tools.background_test teclas

O resultado sai no terminal e em logs/background_test_<teste>.txt. F12 interrompe.
"""

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
import threading
import time

import cv2

from src.capture import windows
from src.capture.screen import ScreenCapture
from src.config import load_config
from src.input.controller import InputController
from src.input.window_messages import WindowMessages
from src.main import start_kill_switch
from src.vision.odometry import VIEW_H, VIEW_W, VisualOdometry
from src.vision.screens import GameScreen, ScreenDetector

ROOT = Path(__file__).resolve().parents[2]
HOLD_SECONDS = 0.8
SCREEN_TIMEOUT = 4.0
DIRECTIONS = {"W": (0, -1), "S": (0, 1), "W+A": (-1, -1), "S+D": (1, 1)}


class Stopped(Exception):
    """F12 ou uma condição que impede o teste."""


class Bench:
    def __init__(self, stop_event: threading.Event) -> None:
        config = load_config()
        config["window"]["background"] = True
        self.stop_event = stop_event
        self.capture = ScreenCapture.from_config(config["window"], config["loop"]["target_fps"], stop_event=stop_event)
        output = WindowMessages(self.capture.target_window, config["controls"].values())
        self.controller = InputController(
            config["controls"], window=self.capture, stop_event=stop_event, output=output, **config["input"]
        )
        self.screens = ScreenDetector(ROOT / "assets" / "templates")
        self.lines: list[str] = []

    def say(self, line: str) -> None:
        print(line, flush=True)
        self.lines.append(line)

    def wait(self, seconds: float) -> None:
        if self.stop_event.wait(seconds):
            raise Stopped("Interrompido pelo F12.")

    def screen(self) -> GameScreen:
        frame = self.capture.grab()
        return GameScreen.UNKNOWN if frame is None else self.screens.detect_screen(frame)

    def wait_screen(self, leaving: GameScreen) -> GameScreen:
        """Espera o jogo sair de uma tela para outra conhecida. Devolve a tela em que ele ficou."""
        until = time.monotonic() + SCREEN_TIMEOUT
        while time.monotonic() < until:
            self.wait(0.1)
            screen = self.screen()
            if screen not in (leaving, GameScreen.UNKNOWN):
                return screen
        return self.screen()

    def walk(self, name: str, repeat: bool) -> tuple[float, float]:
        """Quanto o cenário andou segurando a direção, em pixels de uma tela 1280x720."""
        odometry = VisualOdometry()
        until = time.monotonic() + HOLD_SECONDS
        self.controller.set_movement(*DIRECTIONS[name])
        while time.monotonic() < until:
            frame = self.capture.grab()
            if frame is not None:
                odometry.update(cv2.resize(frame, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA))
            if repeat:
                self.controller.release_due()
            self.wait(0.03)
        self.controller.release_all()
        self.wait(0.3)
        dx, dy = odometry.memory.world_x, odometry.memory.world_y
        self.say(f"  {name:<3} {'com' if repeat else 'sem'} repetição: {dx:+5.0f}, {dy:+5.0f} px")
        return dx, dy


def cursor() -> tuple[int, int]:
    point = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
    return point.x, point.y


def check_menus(bench: Bench) -> None:
    screen = bench.screen()
    if screen != GameScreen.TOWN:
        raise Stopped(f"O jogo precisa estar na cidade, e a tela vista foi {screen.name}.")
    frame, region = bench.capture.grab(), bench.capture.region
    button = None if frame is None else bench.screens.find_template(frame, "town_battle_btn")
    if button is None or region is None:
        closest = None if frame is None else bench.screens.find_template(frame, "town_battle_btn", threshold=-1.0)
        raise Stopped(f"O botão BATTLE! não foi encontrado (semelhança {closest[2] if closest else 0:.2f}).")
    mouse_before = cursor()
    sent = bench.controller.click_pixel(region, button[0], button[1])
    mouse_after = cursor()
    after_click = bench.wait_screen(GameScreen.TOWN)
    clicked = after_click == GameScreen.WORLD_MAP
    bench.say(f"Clique em BATTLE!: {'FUNCIONOU' if clicked else 'NÃO funcionou'} "
              f"(enviado: {sent}, tela: {after_click.name})")
    bench.say(f"Cursor do usuário: {mouse_before} -> {mouse_after}")
    if not clicked:
        return
    bench.wait(1.0)
    bench.controller.press("esc")
    after_esc = bench.wait_screen(GameScreen.WORLD_MAP)
    bench.say(f"ESC no mapa: {'FUNCIONOU' if after_esc == GameScreen.TOWN else 'NÃO voltou à cidade'} "
              f"(tela: {after_esc.name})")


def check_keys(bench: Bench) -> None:
    screen = bench.screen()
    if screen != GameScreen.IN_DUNGEON:
        raise Stopped(f"O personagem precisa estar em uma fase, e a tela vista foi {screen.name}.")
    bench.say("Deslocamento (x, y). Sem repetição, a tecla é enviada uma vez só:")
    first, _, again, _ = [bench.walk(name, repeat=False) for name in ("W", "S", "W", "S")]
    repeated = bench.walk("W", repeat=True)
    bench.walk("S", repeat=True)
    diagonals = [bench.walk(name, repeat=True) for name in ("W+A", "S+D")]
    bench.say("Três golpes: veja se o personagem ataca.")
    for _ in range(3):
        bench.controller.tap("weapon_1")
        bench.wait(bench.controller.tap_seconds)
        bench.controller.release_due()
        bench.wait(0.4)
    if max(abs(again[1]), abs(repeated[1])) < 40:
        bench.say("O personagem não andou: ou o jogo ignorou as teclas, ou há uma parede acima. Repita em outro lugar.")
        return
    bench.say(f"Primeira tecla se perdeu: {'SIM' if abs(first[1]) < 0.5 * abs(again[1]) else 'não'}")
    bench.say(f"Repetição necessária: {'SIM' if abs(again[1]) < 0.6 * abs(repeated[1]) else 'não'}")
    both = any(min(abs(dx), abs(dy)) > 25 for dx, dy in diagonals)
    bench.say(f"Diagonais: {'FUNCIONAM' if both else 'NÃO andou nos dois eixos'}")
    bench.say("Uma parede por perto também reduz os números. Na dúvida, repita em outro lugar.")


TESTS = {"menus": check_menus, "teclas": check_keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Teste do modo sem foco")
    parser.add_argument("test", choices=TESTS)
    args = parser.parse_args()

    stop_event = threading.Event()
    listener = start_kill_switch(stop_event, load_config()["loop"]["kill_switch_key"])
    bench = Bench(stop_event)
    try:
        if bench.capture.locate_window() is None:
            raise Stopped("O jogo não está aberto ou está minimizado.")
        print("Clique em outra janela e não mexa no mouse. O jogo pode ficar coberto, mas não minimizado.")
        for left in range(5, 0, -1):
            print(f"  começa em {left}...", flush=True)
            bench.wait(1)
        if bench.capture.is_window_focused():
            raise Stopped("O jogo está em foco. Rode de novo e clique em outra janela.")
        focused = windows.foreground_window()
        TESTS[args.test](bench)
        bench.say(f"O foco mudou durante o teste: {'SIM' if windows.foreground_window() != focused else 'não'}")
    except Stopped as reason:
        bench.say(str(reason))
    finally:
        bench.controller.release_all()
        bench.capture.close()
        listener.stop()
        path = ROOT / "logs" / f"background_test_{args.test}.txt"
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(bench.lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
