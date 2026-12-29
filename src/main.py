import logging
import threading
import time
from pathlib import Path
from pynput import keyboard

from src.capture.screen import ScreenCapture
from src.config import load_config
from src.fsm.macro import MacroFSM
from src.input.controller import InputController
from src.vision.detector import ObjectDetector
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
    config = load_config()
    root = Path(__file__).resolve().parent.parent

    stop_event = threading.Event()
    kill_key = config["loop"]["kill_switch_key"]
    listener = _start_kill_switch(stop_event, kill_key)

    win_cfg = config["window"]
    capture = ScreenCapture(
        window_title=win_cfg["title"],
        process_name=win_cfg.get("process_name"),
        backend=win_cfg.get("capture_backend", "dxcam"),
        target_fps=config["loop"]["target_fps"],
    )
    screen_detector = ScreenDetector(root / "assets" / "templates")
    hud_reader = HudReader(config["hud_rois"])
    object_detector = ObjectDetector(root / "models" / "best.pt")
    controller = InputController(config["controls"])
    macro_fsm = MacroFSM(config, screen_detector, hud_reader, object_detector, controller)

    frame_interval = 1.0 / max(1, config["loop"]["target_fps"])
    logger.info("Bot iniciado. Pressione %s para parar imediatamente.", kill_key.upper())

    try:
        while not stop_event.is_set():
            tick_start = time.monotonic()
            frame = capture.grab()
            if frame is not None and capture.region is not None:
                macro_fsm.step(frame, capture.region)
            else:
                logger.debug("Aguardando janela '%s'...", config["window"]["title"])
                time.sleep(0.5)

            elapsed = time.monotonic() - tick_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    finally:
        controller.release_all()
        capture.close()
        listener.stop()
        logger.info("Bot encerrado com segurança.")


if __name__ == "__main__":
    main()
