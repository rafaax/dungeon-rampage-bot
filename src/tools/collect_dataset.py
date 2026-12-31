"""Coletor automático de screenshots de gameplay para treino do modelo YOLO.

Captura frames apenas quando DungeonRampage.exe está em foco e dentro de uma fase
(GameScreen.IN_DUNGEON), ignorando frames quase idênticos.

Uso:
    python -m src.tools.collect_dataset --interval 1.5 --max-frames 200
"""

import argparse
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from pynput import keyboard

from src.capture.chooser import WindowSelectionCancelled
from src.capture.screen import ScreenCapture
from src.config import load_config
from src.vision.screens import GameScreen, ScreenDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("collector")


def _start_kill_switch(stop_event: threading.Event, key_name: str) -> keyboard.Listener:
    target_key = getattr(keyboard.Key, key_name.lower(), None)

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key == target_key:
            logger.warning("Kill switch (%s) acionado. Encerrando coleta...", key_name.upper())
            stop_event.set()

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()
    return listener


def _is_similar(prev_small: np.ndarray | None, curr_small: np.ndarray, min_diff: float) -> bool:
    if prev_small is None:
        return False
    return float(np.mean(cv2.absdiff(prev_small, curr_small))) < min_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Coleta screenshots IN_DUNGEON para dataset YOLO.")
    parser.add_argument("--interval", type=float, default=1.5, help="Segundos entre capturas (padrão: 1.5).")
    parser.add_argument("--max-frames", type=int, default=200, help="Limite de imagens salvas (padrão: 200).")
    parser.add_argument("--min-diff", type=float, default=2.5, help="Diferença mínima entre frames para evitar duplicatas.")
    parser.add_argument("--output", type=Path, default=None, help="Pasta de destino (padrão: dataset/raw).")
    parser.add_argument(
        "--choose-window",
        action="store_true",
        help="Lista todas as janelas abertas para escolher a do jogo, sem depender do nome do .exe.",
    )
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = args.output or (root / "dataset" / "raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()
    kill_key = config["loop"]["kill_switch_key"]
    listener = _start_kill_switch(stop_event, kill_key)

    capture = ScreenCapture.from_config(
        config["window"],
        target_fps=15,
        choose_from_all=args.choose_window,
        stop_event=stop_event,
    )
    screen_detector = ScreenDetector(root / "assets" / "templates")

    session_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved = 0
    last_save_at = 0.0
    prev_small: np.ndarray | None = None

    logger.info(
        "Coletor iniciado (destino: %s | meta: %d frames | intervalo: %.1fs). Pressione %s para parar.",
        out_dir,
        args.max_frames,
        args.interval,
        kill_key.upper(),
    )

    try:
        while not stop_event.is_set() and saved < args.max_frames:
            frame = capture.grab()
            if frame is None or not capture.is_window_focused():
                time.sleep(0.2)
                continue

            now = time.monotonic()
            if (now - last_save_at) < args.interval:
                time.sleep(0.05)
                continue

            if screen_detector.detect_screen(frame) != GameScreen.IN_DUNGEON:
                time.sleep(0.2)
                continue

            resized = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA) if frame.shape[:2] != (720, 1280) else frame
            curr_small = cv2.resize(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), (160, 90))
            if _is_similar(prev_small, curr_small, args.min_diff):
                time.sleep(0.1)
                continue

            saved += 1
            out_path = out_dir / f"dr_{session_tag}_{saved:04d}.jpg"
            cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            prev_small = curr_small
            last_save_at = now
            logger.info("Salvo [%d/%d]: %s", saved, args.max_frames, out_path.name)
    except WindowSelectionCancelled as exc:
        logger.warning("%s", exc)
    finally:
        capture.close()
        listener.stop()
        logger.info("Coleta finalizada. Total de imagens salvas: %d", saved)


if __name__ == "__main__":
    main()
