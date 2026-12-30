from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision import stuck
from src.vision.detector import Detection
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.screens import ScreenDetector
from src.vision.spikes import SpikeTracker, SpikeTrap
from tests.scenes import camera_view, draw_player, make_floor, make_frame, make_world

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"
HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
UP, DOWN = (cv2.imread(str(TEMPLATES_DIR / f"spike_trap_{state}.png")) for state in ("up", "down"))
FRAME = make_frame([])


class NoDetections:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(TEMPLATES_DIR)


@pytest.fixture(scope="module")
def floor() -> np.ndarray:
    return make_floor(make_world())


def draw_trap(frame: np.ndarray, x: int, y: int, down: bool) -> None:
    """Desenha a placa com o centro em (x, y) do frame, se couber inteira nele."""
    sprite = DOWN if down else UP
    h, w = sprite.shape[:2]
    top, left = y + 20 - h, x - w // 2
    if top >= 0 and left >= 0 and top + h <= frame.shape[0] and left + w <= frame.shape[1]:
        frame[top : top + h, left : left + w] = sprite


@pytest.mark.parametrize("height", [720, 1080])
def test_le_o_estado_de_cada_placa(screens: ScreenDetector, floor: np.ndarray, height: int) -> None:
    frame = camera_view(floor, 0, 0)
    draw_trap(frame, 500, 300, down=True)
    draw_trap(frame, 560, 300, down=False)
    tracker = SpikeTracker(screens)
    tracker.update(cv2.resize(frame, (height * 16 // 9, height)), ExplorationMemory(), now=10.0)
    state = {(round((t.x + 640) / 10) * 10, round((t.y + 360) / 10) * 10): t.down_at == 10.0 for t in tracker.traps}
    assert state == {(500, 300): True, (560, 300): False}


def test_cenario_sem_placas_nao_gera_armadilha(screens: ScreenDetector) -> None:
    tracker = SpikeTracker(screens)
    tracker.update(camera_view(make_world(), 0, 0), ExplorationMemory(), now=0.0)
    assert tracker.traps == []


def test_so_bloqueia_quem_vai_pisar_em_placa_perigosa() -> None:
    tracker, memory = SpikeTracker(None), ExplorationMemory()
    trap = SpikeTrap(-100, SpikeTracker.FEET_Y)
    tracker.traps = [trap]
    left, right = (-1.0, 0.0), (1.0, 0.0)
    assert tracker.blocks(left, memory, now=5.0) is not None  # nunca vista recolhida
    assert tracker.blocks(right, memory, now=5.0) is None

    trap.down_at = trap.down_since = 5.0
    assert tracker.blocks(left, memory, now=5.5) is not None  # leitura velha: algo encobre a placa
    assert tracker.blocks(left, memory, now=5.2) is None
    assert tracker.blocks(left, memory, now=6.0) is None  # travessia já começou
    assert tracker.blocks(left, memory, now=7.0) is not None

    # Placa que alterna: recolhida há um tempo, pode subir a qualquer momento
    trap.seen_up, trap.down_since, trap.down_at = True, 10.0, 12.0
    assert tracker.blocks(left, memory, now=12.0) is not None
    trap.down_since = 12.0
    assert tracker.blocks(left, memory, now=12.0) is None

    memory.move(-100, 0)
    assert tracker.blocks(left, memory, now=20.0) is None  # em cima dela, o certo é sair logo


def test_caminho_prefere_desviar_das_placas() -> None:
    nav = VisualNavigator()
    grid = nav.build_grid(nav.build_obstacle_mask(FRAME))
    nav.mark_hazards(grid, [(800, 300, 850, 420)], (1280, 720))
    detour = nav.plan_to(grid, (1000 / 1280, 370 / 720))
    assert detour is not None and grid.hazard is not None
    assert not any(grid.hazard[y, x] for x, y in detour.cells)

    nav.mark_hazards(grid, [(800, 0, 850, 720)], (1280, 720))
    crossing = nav.plan_to(grid, (1000 / 1280, 370 / 720))
    assert crossing is not None  # sem outro caminho, cruza


def run_corridor(
    screens: ScreenDetector,
    floor: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    up_seconds: float,
    down_seconds: float = 2.0,
    frames: int = 300,
) -> tuple[bool, bool, set[MicroState]]:
    """Corredor sem saída, a não ser por uma fileira de placas. Devolve (atravessou, se feriu, estados)."""
    clock = [100.0]
    for module in (micro, stuck):
        monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    config = load_config()
    config["stuck_recorder"] = {"enabled": False}
    controller = InputController(config["controls"], dry_run=True)
    fsm = MicroFSM(config, NoDetections(), controller, screens)  # type: ignore[arg-type]

    solid, scene = make_world(), floor.copy()
    middle = scene.shape[0] // 2
    if side == "acima":
        walls = np.s_[:, : middle - 125], np.s_[:, middle + 125 :], np.s_[middle + 150 :]
        traps = [(x, -220) for x in range(-100, 101, 50)]
        limits = (-95, 95), (-900, 110)
    else:
        walls = np.s_[: middle - 100], np.s_[middle + 140 :], np.s_[:, middle + 150 :]
        traps = [(-220, y) for y in range(-60, 121, 40)]
        limits = (-900, 110), (-90, 95)
    for wall in walls:
        scene[wall] = solid[wall]

    x = y = 0.0
    hurt = False
    states = set()
    for _ in range(frames):
        down = (clock[0] - 100.0) % (up_seconds + down_seconds) >= up_seconds
        frame = camera_view(scene, round(x), round(y))
        for trap_x, trap_y in traps:
            draw_trap(frame, 640 + trap_x - round(x), 360 + trap_y - round(y), down)
        draw_player(frame)
        fsm.step(frame, HUD)
        states.add(fsm.state)
        dx, dy = controller.direction
        x = float(np.clip(x + 12 * dx, *limits[0]))
        y = float(np.clip(y + 12 * dy, *limits[1]))
        feet = y + SpikeTracker.FEET_Y
        hurt |= not down and any(
            abs(x - tx) <= SpikeTracker.HALF_W and abs(feet - ty) <= SpikeTracker.HALF_H for tx, ty in traps
        )
        clock[0] += 0.05
        if min(x, y) < -340:
            return True, hurt, states
    return False, hurt, states


@pytest.mark.parametrize("side", ["acima", "esquerda"])
@pytest.mark.parametrize(("up_seconds", "down_seconds"), [(3.0, 2.0), (1.0, 1.5)])
def test_atravessa_so_com_espinhos_recolhidos(
    screens: ScreenDetector,
    floor: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    up_seconds: float,
    down_seconds: float,
) -> None:
    crossed, hurt, states = run_corridor(screens, floor, monkeypatch, side, up_seconds, down_seconds)
    assert crossed
    assert not hurt
    assert MicroState.WAIT_SPIKES in states


@pytest.mark.parametrize("side", ["acima", "esquerda"])
def test_nao_pisa_se_os_espinhos_nunca_recolhem(
    screens: ScreenDetector, floor: np.ndarray, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    crossed, hurt, states = run_corridor(screens, floor, monkeypatch, side, up_seconds=1000.0, frames=350)
    assert not crossed
    assert not hurt
    assert MicroState.WAIT_SPIKES in states
    assert MicroState.EXPLORE in states
