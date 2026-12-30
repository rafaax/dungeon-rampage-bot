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

from src.capture.screen import ScreenCapture
from src.config import load_config
from src.fsm.micro import SWITCH_CLEAR_RADIUS
from src.vision.detector import Detection, ObjectDetector
from src.vision.hud import HudReader
from src.vision.navigator import NavGrid, NavPath, VisualNavigator
from src.vision.odometry import ExplorationMemory, VisualOdometry
from src.vision.screens import GameScreen, ScreenDetector

DETECTION_COLORS: dict[str, tuple[int, int, int]] = {
    "enemy": (0, 50, 255),
    "loot": (0, 215, 255),
    "gate": (255, 220, 0),
}

BLOCKED_COLOR = (0, 0, 200)
VISITED_COLOR = (200, 60, 0)
FRONTIER_COLOR = (0, 220, 0)

# Telas fora da fase, onde a Macro-FSM também zera a memória de exploração
RUN_BOUNDARY_SCREENS = (
    GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM, GameScreen.KNOCKED_OUT, GameScreen.VICTORY,
)


def _draw_roi(frame: np.ndarray, roi: list[float], label: str, color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _draw_grid(canvas: np.ndarray, grid: NavGrid, memory: ExplorationMemory | None = None) -> None:
    """Tinge de leve as células: bloqueadas em vermelho, visitadas em azul e fronteira em verde."""
    h, w = canvas.shape[:2]
    # As cores são montadas na grade e ampliadas juntas, para custar uma única mistura por frame
    colors = np.zeros((grid.rows, grid.cols, 3), dtype=np.uint8)
    colors[grid.blocked] = BLOCKED_COLOR
    if memory is not None:
        visited, frontier = VisualNavigator.exploration_layers(grid, memory)
        colors[visited] = VISITED_COLOR
        colors[frontier] = FRONTIER_COLOR
    tinted = colors.any(axis=2).astype(np.uint8)
    tint = cv2.resize(colors, (w, h), interpolation=cv2.INTER_NEAREST)
    blended = cv2.addWeighted(canvas, 0.82, tint, 0.18, 0)
    cv2.copyTo(blended, cv2.resize(tinted, (w, h), interpolation=cv2.INTER_NEAREST), canvas)


def _draw_path(canvas: np.ndarray, grid: NavGrid, path: NavPath, color: tuple[int, int, int]) -> None:
    h, w = canvas.shape[:2]

    def to_px(cell: tuple[int, int]) -> tuple[int, int]:
        return int((cell[0] + 0.5) * w / grid.cols), int((cell[1] + 0.5) * h / grid.rows)

    points = np.array([to_px(c) for c in path.cells], dtype=np.int32)
    cv2.polylines(canvas, [points], False, color, 3, cv2.LINE_AA)
    cv2.circle(canvas, to_px(path.waypoint), 7, (255, 255, 255), -1)
    cv2.circle(canvas, to_px(path.goal), 10, color, 3)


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
        _draw_roi(canvas, rois["hp_bar"], f"HP {hud.hp_ratio:.0%}", (0, 60, 255))
        _draw_roi(canvas, rois["mana_bar"], f"MP {hud.mana_ratio:.0%}", (255, 80, 200))
        _draw_roi(canvas, rois["rampage_bar"], f"RAMP {hud.rampage_ratio:.0%}", (0, 180, 255))

    detections = []
    if screen == GameScreen.IN_DUNGEON and object_detector is not None:
        detections = object_detector.detect(frame)
        if detections:
            for det in detections:
                color = DETECTION_COLORS.get(det.label, (0, 255, 100))
                cv2.rectangle(canvas, (det.x1, det.y1), (det.x2, det.y2), color, 2)
                cv2.putText(
                    canvas,
                    f"{det.label} {det.confidence:.2f}",
                    (det.x1, max(15, det.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )
            enemies = sum(1 for d in detections if d.label == "enemy")
            loots = sum(1 for d in detections if d.label == "loot")
            status_lines.append(f"YOLO: {enemies} enemy | {loots} loot")

    switch = None
    if screen == GameScreen.IN_DUNGEON:
        switch = screen_detector.find_template(frame, "floor_switch", threshold=0.72)

    if screen == GameScreen.IN_DUNGEON and navigator is not None:
        mask = navigator.build_obstacle_mask(frame, detections)
        rays = navigator.scan(mask)
        grid = navigator.build_grid(mask)
        h, w = canvas.shape[:2]
        _draw_grid(canvas, grid, memory)
        cx, cy = w // 2, h // 2
        max_len = int(w * 0.16)
        for ray in rays:
            length = max(18, int(ray.clearance * max_len))
            ex = int(cx + ray.dx * length)
            ey = int(cy + ray.dy * length)
            color = (0, 230, 80) if ray.clearance >= 0.5 else ((0, 210, 255) if ray.clearance >= 0.28 else (0, 40, 255))
            cv2.line(canvas, (cx, cy), (ex, ey), color, 2)

        target = _pick_target(detections, switch, config, (w, h))
        if target is None:
            name, path = "explore", navigator.plan_explore(grid, memory=memory)
        else:
            name, (tx, ty) = target
            clear = SWITCH_CLEAR_RADIUS if name == "switch" else 0
            path = navigator.plan_to(grid, (tx / w, ty / h), clear_radius=clear)
        if path is not None:
            _draw_path(canvas, grid, path, (255, 255, 0))
            bx, by = path.direction
            status_lines.append(f"A*: {name} | {len(path.cells) - 1} celulas")
        else:
            # Mesma reserva da Micro-FSM: direção pelos raios
            if target is None:
                bx, by = navigator.best_open_direction(rays)
            else:
                bx, by = navigator.steer((tx - cx, ty - cy), rays)
            status_lines.append(f"A*: {name} | SEM CAMINHO (raios)")
        cv2.arrowedLine(canvas, (cx, cy), (int(cx + bx * 95), int(cy + by * 95)), (0, 140, 255), 3, tipLength=0.25)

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

    # Fundo escuro para leitura clara do status
    box_h = 28 * len(status_lines) + 16
    cv2.rectangle(canvas, (10, canvas.shape[0] - box_h - 10), (540, canvas.shape[0] - 10), (20, 20, 20), -1)
    for idx, line in enumerate(status_lines):
        y = canvas.shape[0] - box_h + 22 + idx * 26
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)

    return canvas


def run_live(
    config: dict[str, Any],
    screen_detector: ScreenDetector,
    hud_reader: HudReader,
    object_detector: ObjectDetector | None = None,
    navigator: VisualNavigator | None = None,
) -> None:
    win_cfg = config["window"]
    capture = ScreenCapture(
        window_title=win_cfg["title"],
        process_name=win_cfg.get("process_name"),
        backend=win_cfg.get("capture_backend", "dxcam"),
        target_fps=60,
    )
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
                object_detector=object_detector, navigator=navigator, fps=fps_smooth, odometry=odometry,
            )
            cv2.imshow(win_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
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
) -> None:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Não foi possível abrir a imagem: {image_path}")

    vis = annotate_frame(
        frame, config, screen_detector, hud_reader,
        object_detector=object_detector, navigator=navigator, fps=0.0,
    )
    preview = cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imshow(f"Debug Offline - {image_path.name}", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug visual de visão computacional (somente leitura).")
    parser.add_argument("--image", type=Path, help="Testa uma imagem estática em vez de capturar o jogo ao vivo.")
    args = parser.parse_args()

    config = load_config()
    root = Path(__file__).resolve().parent.parent
    screen_detector = ScreenDetector(root / "assets" / "templates")
    hud_reader = HudReader(config["hud_rois"])
    object_detector = ObjectDetector(root / "models" / "best.pt")
    navigator = VisualNavigator()

    if args.image:
        run_offline(args.image, config, screen_detector, hud_reader, object_detector=object_detector, navigator=navigator)
    else:
        run_live(config, screen_detector, hud_reader, object_detector=object_detector, navigator=navigator)


if __name__ == "__main__":
    main()
