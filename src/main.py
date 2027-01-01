import argparse
import logging
import threading
import time
from pathlib import Path
from pynput import keyboard

from src.capture.chooser import WindowSelectionCancelled
from src.capture.screen import ScreenCapture
from src.config import load_config
from src.fsm.macro import MacroFSM
from src.input.controller import InputController
from src.tools.run_recorder import RunRecorder
from src.vision.detector import ObjectDetector
from src.vision.floor import load_segmenter
from src.vision.hud import HudReader
from src.vision.screens import ScreenDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bot")


def _start_kill_switch(stop_event: threading.Event, key_name: str) -> keyboard.Listener:
    target_key = getattr(keyboard.Key, key_name.lower(), None)

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key == target_key:
            logger.warning("Kill switch (%s) acionado. Encerrando bot...", key_name.upper())
            stop_event.set()

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()
    return listener


def main() -> None:
    parser = argparse.ArgumentParser(description="Dungeon Rampage Bot")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas registra no log os cliques/teclas que seriam executados, sem enviar inputs.",
    )
    parser.add_argument(
        "--macro-only",
        action="store_true",
        help="Executa apenas a Macro-FSM (menus, seleção/regressão de dungeon, derrota/vitória), sem combate.",
    )
    parser.add_argument(
        "--choose-window",
        action="store_true",
        help="Lista todas as janelas abertas para escolher a do jogo, sem depender do nome do .exe.",
    )
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent

    stop_event = threading.Event()
    kill_key = config["loop"]["kill_switch_key"]
    listener = _start_kill_switch(stop_event, kill_key)

    capture = ScreenCapture.from_config(
        config["window"],
        target_fps=config["loop"]["target_fps"],
        choose_from_all=args.choose_window,
        stop_event=stop_event,
    )
    screen_detector = ScreenDetector(root / "assets" / "templates")
    hud_reader = HudReader(config["hud_rois"])
    object_detector = ObjectDetector(root / "models" / "best.pt")
    controller = InputController(
        config["controls"],
        dry_run=args.dry_run,
        window=capture,
        stop_event=stop_event,
        **(config.get("input") or {}),
    )
    mode_label = "DRY-RUN" if args.dry_run else ("MACRO-ONLY" if args.macro_only else "COMPLETO")
    recorder = RunRecorder(**(config.get("run_recorder") or {}), mode=mode_label.lower())
    macro_fsm = MacroFSM(
        config,
        screen_detector,
        hud_reader,
        object_detector,
        controller,
        macro_only=args.macro_only,
        floor_segmenter=load_segmenter(config, root),
        recorder=recorder,
    )

    frame_interval = 1.0 / max(1, config["loop"]["target_fps"])
    logger.info("Bot iniciado [%s]. Pressione %s para parar imediatamente.", mode_label, kill_key.upper())

    try:
        while not stop_event.is_set():
            tick_start = time.monotonic()
            frame = capture.grab()
            if frame is not None and capture.region is not None:
                if args.dry_run or capture.is_window_focused():
                    macro_fsm.step(frame, capture.region)
                else:
                    controller.release_all()
            else:
                # Jogo fechado ou minimizado: solta as teclas antes de procurar a janela de novo
                controller.release_all()
                stop_event.wait(0.5)

            elapsed = time.monotonic() - tick_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    except WindowSelectionCancelled as exc:
        logger.warning("%s", exc)
    finally:
        controller.release_all()
        capture.close()
        listener.stop()
        recorder.close()  # por último: espera o disco, com as teclas já soltas
        logger.info("Bot encerrado com segurança.")


if __name__ == "__main__":
    main()
