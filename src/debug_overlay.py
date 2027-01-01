"""Ferramenta de debug visual (somente leitura) para validar telas e HUD em tempo real.

Uso ao vivo (com o jogo aberto):
    python -m src.debug_overlay

Uso offline em uma imagem ou pasta de prints:
    python -m src.debug_overlay --image caminho/para/print.jpg
"""

import argparse
import math
import time
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from src.capture.chooser import WindowSelectionCancelled
from src.capture.screen import ScreenCapture
from src.config import load_config
from src.fsm.micro import SWITCH_CLEAR_RADIUS
from src.vision.detector import Detection, ObjectDetector
from src.vision.floor import FloorReader, load_segmenter
from src.vision.hud import HudReader
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory, VisualOdometry
from src.vision.overlay import (
    draw_detections, draw_direction, draw_grid, draw_path, draw_rays, draw_roi, draw_status,
)
from src.vision.spikes import SpikeTracker
from src.vision.passages import PassageTracker
from src.vision.screens import GameScreen, ScreenDetector

# Telas fora da fase, onde a Macro-FSM também zera a memória de exploração
RUN_BOUNDARY_SCREENS = (
    GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM, GameScreen.KNOCKED_OUT, GameScreen.VICTORY,
)


def _pick_target(
    detections: list[Detection],
    switch: tuple[int, int, float] | None,
    config: dict[str, Any],
    frame_size: tuple[int, int],
) -> tuple[str, tuple[int, int]] | None:
    """Alvo que a Micro-FSM buscaria neste frame: inimigo, botão de chão ou loot, nessa ordem."""
    w, h = frame_size
    combat = config["combat"]

    def distance(d: Detection) -> float:
        return math.hypot(d.center[0] - w // 2, d.center[1] - h // 2)

    enemies = [
        d for d in detections
        if d.label == "enemy" and d.confidence >= combat.get("enemy_min_confidence", 0.55) and (d.x2 - d.x1) < w * 0.35
    ]
    if enemies:
        return "enemy", min(enemies, key=distance).center
    if switch is not None:
        return "switch", (switch[0], switch[1])
    loots = [
        d for d in detections
        if d.label == "loot" and d.confidence >= combat.get("loot_min_confidence", 0.62) and distance(d) > w * 0.04
    ]
    if loots:
        return "loot", min(loots, key=distance).center
    return None


def annotate_frame(
    frame: np.ndarray,
    config: dict[str, Any],
    screen_detector: ScreenDetector,
    hud_reader: HudReader,
    object_detector: ObjectDetector | None = None,
    navigator: VisualNavigator | None = None,
    fps: float = 0.0,
    odometry: VisualOdometry | None = None,
    floor: FloorReader | None = None,
) -> np.ndarray:
    canvas = frame.copy()
    screen = screen_detector.detect_screen(frame)

    # Painel de status no topo central
    status_lines = [f"SCREEN: {screen.name} | FPS: {fps:.1f}"]

    memory = None
    if odometry is not None:
        if screen == GameScreen.IN_DUNGEON:
            odometry.update(frame)
            memory = odometry.memory
            status_lines.append(f"MUNDO: ({memory.world_x:+.0f}, {memory.world_y:+.0f})")
        elif screen in RUN_BOUNDARY_SCREENS:
            odometry.reset()

    if screen in (GameScreen.IN_DUNGEON, GameScreen.KNOCKED_OUT):
        hud = hud_reader.read(frame)
        status_lines.append(
            f"HP: {hud.hp_ratio:.0%} | MANA: {hud.mana_ratio:.0%} | RAMPAGE: {hud.rampage_ratio:.0%}"
        )
        rois = config["hud_rois"]
        draw_roi(canvas, rois["hp_bar"], f"HP {hud.hp_ratio:.0%}", (0, 60, 255))
        draw_roi(canvas, rois["mana_bar"], f"MP {hud.mana_ratio:.0%}", (255, 80, 200))
        draw_roi(canvas, rois["rampage_bar"], f"RAMP {hud.rampage_ratio:.0%}", (0, 180, 255))

    detections = []
    if screen == GameScreen.IN_DUNGEON and object_detector is not None:
        detections = object_detector.detect(frame)
        if detections:
            draw_detections(canvas, detections)
            enemies = sum(1 for d in detections if d.label == "enemy")
            loots = sum(1 for d in detections if d.label == "loot")
            status_lines.append(f"YOLO: {enemies} enemy | {loots} loot")

    switch = None
    if screen == GameScreen.IN_DUNGEON:
        switch = screen_detector.find_template(frame, "floor_switch", threshold=0.72)

    if screen == GameScreen.IN_DUNGEON and navigator is not None:
        wall_memory = odometry.walls if odometry is not None else None
        # Sem estado entre frames: mostra passagens e espinhos só enquanto são reconhecidos na tela
        position = memory or ExplorationMemory()
        spikes = SpikeTracker(screen_detector)
        spikes.update(frame, position, now=0.0)
        passages = PassageTracker(screen_detector).update(frame, position, search_all=True)
        traps = spikes.boxes(frame, position)
        classes = floor.read(frame) if floor is not None else None
        if classes is None:
            passages += spikes.boxes(frame, position, spikes=True)
        mask, grid = navigator.grid_for(frame, detections, passages, traps, classes, wall_memory)
        rays = navigator.scan(mask)
        status_lines.append(f"CHAO: {'contornos' if classes is None else 'modelo'}")
        h, w = canvas.shape[:2]
        draw_grid(canvas, grid, memory)
        draw_rays(canvas, rays)
        for x1, y1, x2, y2 in traps:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cx, cy = w // 2, h // 2

        target = _pick_target(detections, switch, config, (w, h))
        if target is None:
            name, path = "explore", navigator.plan_explore(grid, memory=memory)
        else:
            name, (tx, ty) = target
            clear = SWITCH_CLEAR_RADIUS if name == "switch" else 0
            path = navigator.plan_to(grid, (tx / w, ty / h), clear_radius=clear)
        if path is not None:
            draw_path(canvas, grid, path)
            bx, by = path.direction
            status_lines.append(f"A*: {name} | {len(path.cells) - 1} celulas")
        else:
            # Mesma reserva da Micro-FSM: direção pelos raios
            if target is None:
                bx, by = navigator.best_open_direction(rays)
            else:
                bx, by = navigator.steer((tx - cx, ty - cy), rays)
            status_lines.append(f"A*: {name} | SEM CAMINHO (raios)")
        draw_direction(canvas, (bx, by))

    if switch is not None:
        cv2.circle(canvas, (switch[0], switch[1]), 18, (255, 0, 255), 3)
        cv2.putText(canvas, f"SWITCH {switch[2]:.2f}", (switch[0] - 40, max(15, switch[1] - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)

    if screen == GameScreen.DUNGEON_CONFIRM:
        chk = screen_detector.find_template(
            frame, "friends_only_unchecked", threshold=0.75, anchor=(0.93, 0.5)
        )
        if chk:
            h, w = frame.shape[:2]
            r = max(4, int(0.008 * h))
            patch = frame[max(0, chk[1] - r):min(h, chk[1] + r), max(0, chk[0] - r):min(w, chk[0] + r)]
            checked = patch.size > 0 and float((cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 2] > 150).mean()) > 0.05
            color = (0, 255, 0) if checked else (0, 255, 255)
            cv2.circle(canvas, (chk[0], chk[1]), 12, color, 3)
            status_lines.append("SOLO CHECKBOX: MARCADO" if checked else "SOLO CHECKBOX: DESMARCADO (bot vai marcar)")

    if screen == GameScreen.KNOCKED_OUT:
        btn = screen_detector.find_template(frame, "exit_to_town_btn", threshold=0.92)
        if btn:
            cv2.circle(canvas, (btn[0], btn[1]), 12, (0, 255, 0), 3)
            status_lines.append("EXIT TO TOWN: PRONTO")
        else:
            status_lines.append("EXIT TO TOWN: AGUARDANDO")

    draw_status(canvas, status_lines)
    return canvas


def run_live(
    config: dict[str, Any],
    screen_detector: ScreenDetector,
    hud_reader: HudReader,
    object_detector: ObjectDetector | None = None,
    navigator: VisualNavigator | None = None,
    choose_from_all: bool = False,
    floor: FloorReader | None = None,
) -> None:
    win_cfg = config["window"]
    capture = ScreenCapture.from_config(win_cfg, target_fps=60, choose_from_all=choose_from_all)
    win_name = "Dungeon Rampage Bot - Debug Overlay (Q ou ESC para sair)"
    print(f"Aguardando processo '{win_cfg.get('process_name')}'... Pressione Q ou ESC na janela de debug para sair.")

    odometry = VisualOdometry()
    last_t = time.monotonic()
    fps_smooth = 0.0
    try:
        while True:
            frame = capture.grab()
            if frame is None:
                time.sleep(0.1)
                continue

            now = time.monotonic()
            inst_fps = 1.0 / max(1e-4, now - last_t)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (fps_smooth * 0.85 + inst_fps * 0.15)
            last_t = now

            preview = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR) if frame.shape[:2] != (720, 1280) else frame
            vis = annotate_frame(
                preview, config, screen_detector, hud_reader,
                object_detector=object_detector, navigator=navigator, fps=fps_smooth, odometry=odometry, floor=floor,
            )
            cv2.imshow(win_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except WindowSelectionCancelled as exc:
        print(exc)
    finally:
        capture.close()
        cv2.destroyAllWindows()


def run_offline(
    image_path: Path,
    config: dict[str, Any],
    screen_detector: ScreenDetector,
    hud_reader: HudReader,
    object_detector: ObjectDetector | None = None,
    navigator: VisualNavigator | None = None,
    floor: FloorReader | None = None,
) -> None:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Não foi possível abrir a imagem: {image_path}")

    vis = annotate_frame(
        frame, config, screen_detector, hud_reader,
        object_detector=object_detector, navigator=navigator, fps=0.0, floor=floor,
    )
    preview = cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imshow(f"Debug Offline - {image_path.name}", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug visual de visão computacional (somente leitura).")
    parser.add_argument("--image", type=Path, help="Testa uma imagem estática em vez de capturar o jogo ao vivo.")
    parser.add_argument(
        "--choose-window",
        action="store_true",
        help="Lista todas as janelas abertas para escolher a do jogo, sem depender do nome do .exe.",
    )
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent
    screen_detector = ScreenDetector(root / "assets" / "templates")
    hud_reader = HudReader(config["hud_rois"])
    object_detector = ObjectDetector(root / "models" / "best.pt")
    navigator = VisualNavigator()
    floor = FloorReader(load_segmenter(config, root))

    if args.image:
        run_offline(args.image, config, screen_detector, hud_reader, object_detector, navigator, floor)
    else:
        run_live(
            config, screen_detector, hud_reader,
            object_detector=object_detector, navigator=navigator, choose_from_all=args.choose_window, floor=floor,
        )


if __name__ == "__main__":
    main()
