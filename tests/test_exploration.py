"""Memória de exploração integrada ao navegador, às FSMs e ao overlay."""

import cv2
import numpy as np
import pytest

from src.capture.screen import WindowRegion
from src.config import load_config
from src.debug_overlay import annotate_frame
from src.fsm import micro
from src.fsm.macro import MacroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudReader, HudState
from src.vision.navigator import NavGrid, NavPath, VisualNavigator
from src.vision.odometry import ExplorationMemory, VisualOdometry
from src.vision.screens import GameScreen
from tests.scenes import Rect, camera_view, make_frame, make_world

UP, DOWN, LEFT, RIGHT = (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)
# Corredores com o personagem no centro da tela
VERTICAL: list[Rect] = [(400, 80, 440, 640), (840, 80, 880, 640)]
HORIZONTAL: list[Rect] = [(0, 160, 1280, 200), (0, 520, 1280, 560)]
HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
REGION = WindowRegion(left=0, top=0, width=1280, height=720)


class NoDetections:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


class FakeScreens:
    def __init__(self, screen: GameScreen = GameScreen.IN_DUNGEON) -> None:
        self.screen = screen
        self.templates: dict[str, tuple[int, int, float]] = {}

    def detect_screen(self, frame: np.ndarray) -> GameScreen:
        return self.screen

    def find_all(self, *args: object, **kwargs: object) -> list:
        return []

    def score_near(self, *args: object, **kwargs: object) -> float:
        return -1.0

    def find_template(self, frame: np.ndarray, name: str, *args: object, **kwargs: object) -> tuple | None:
        return self.templates.get(name)


def grid_for(walls: list[Rect]) -> NavGrid:
    nav = VisualNavigator()
    return nav.build_grid(nav.build_obstacle_mask(make_frame(walls)))


def leads(grid: NavGrid, path: NavPath | None, side: tuple[float, float]) -> bool:
    """O destino fica para este lado do personagem?"""
    assert path is not None
    return (path.goal[0] - grid.start[0]) * side[0] + (path.goal[1] - grid.start[1]) * side[1] > 5


def memory_after(*moves: tuple[float, float]) -> ExplorationMemory:
    """Memória de quem andou cada trecho em passos curtos e parou no fim do último."""
    memory = ExplorationMemory()
    memory.move(0, 0)
    for dx, dy in moves:
        for _ in range(40):
            memory.move(dx / 40, dy / 40)
    return memory


@pytest.mark.parametrize(
    ("walls", "walked", "back", "ahead"),
    [
        (VERTICAL, (0, -900), DOWN, UP),
        (VERTICAL, (0, 900), UP, DOWN),
        (HORIZONTAL, (900, 0), LEFT, RIGHT),
        (HORIZONTAL, (-900, 0), RIGHT, LEFT),
    ],
)
def test_prefere_lado_inexplorado_a_sala_visitada(
    walls: list[Rect], walked: tuple[int, int], back: tuple[float, float], ahead: tuple[float, float]
) -> None:
    grid, nav = grid_for(walls), VisualNavigator()
    # Rumo e preferência apontam para trás, como acontece depois de lutar com um inimigo
    forgetful = nav.plan_explore(grid, preferred=back, current_heading=back)
    aware = nav.plan_explore(grid, preferred=back, current_heading=back, memory=memory_after(walked))
    assert leads(grid, forgetful, back)
    assert leads(grid, aware, ahead)


def test_excesso_de_passagens_vence_a_inercia() -> None:
    # Tudo visitado: direita percorrida duas vezes (ida e volta) e esquerda, seis
    memory = memory_after((900, 0), (-900, 0), *[(-900, 0), (900, 0)] * 3)
    grid = grid_for(HORIZONTAL)
    path = VisualNavigator().plan_explore(grid, preferred=UP, current_heading=LEFT, memory=memory)
    assert leads(grid, path, RIGHT)


def test_mantem_o_destino_inexplorado_ate_visita_lo() -> None:
    # Personagem em uma porta, com área nova dos dois lados
    grid, nav, memory = grid_for(HORIZONTAL), VisualNavigator(), memory_after((0, 0))
    assert leads(grid, nav.plan_explore(grid, preferred=UP, current_heading=LEFT, memory=memory), LEFT)
    goal = memory.goal
    assert goal is not None
    # O rumo se inverte no meio do caminho, mas o destino continua o mesmo
    memory.move(-60, 0)
    assert leads(grid, nav.plan_explore(grid, preferred=UP, current_heading=RIGHT, memory=memory), LEFT)

    while memory.world_x > goal[0]:
        memory.move(-20, 0)
    nav.plan_explore(grid, preferred=UP, current_heading=LEFT, memory=memory)
    assert memory.goal != goal  # já visitado: escolhe outro


def test_desiste_do_destino_quando_a_exploracao_nao_progride(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(micro.time, "monotonic", lambda: now[0])
    fsm = make_macro(FakeScreens()).micro
    monkeypatch.setattr(fsm.stuck_detector, "update", lambda shift, moving: False)
    frame = make_frame(HORIZONTAL)
    fsm.step(frame, HUD)
    first = fsm.odometry.memory.goal
    assert first is not None
    for _ in range(int(micro.EXPLORE_STALL_SECONDS / 0.05) - 5):
        now[0] += 0.05
        fsm.step(frame, HUD)
    assert fsm.odometry.memory.goal == pytest.approx(first, abs=80)
    for _ in range(10):
        now[0] += 0.05
        fsm.step(frame, HUD)
    goal = fsm.odometry.memory.goal
    assert goal is not None and np.hypot(goal[0] - first[0], goal[1] - first[1]) > 80


def test_memoria_vazia_nao_altera_a_escolha() -> None:
    grid, nav = grid_for([]), VisualNavigator()
    plain = nav.plan_explore(grid)
    aware = nav.plan_explore(grid, memory=ExplorationMemory())
    assert plain is not None and aware is not None
    assert aware.goal == plain.goal


def test_fronteira_separa_visitado_de_inexplorado() -> None:
    grid = grid_for(HORIZONTAL)
    visited, frontier = VisualNavigator.exploration_layers(grid, memory_after((900, 0)))
    cx, cy = grid.start
    assert visited[cy, 0] and visited[cy, cx]
    assert not visited[cy, grid.cols - 1]
    assert frontier.any() and not (visited & frontier).any() and not (grid.blocked & frontier).any()
    assert np.nonzero(frontier)[1].min() > cx  # só há fronteira à frente


def make_macro(screens: FakeScreens) -> MacroFSM:
    config = load_config()
    controller = InputController(config["controls"], dry_run=True)
    return MacroFSM(config, screens, HudReader(config["hud_rois"]), NoDetections(), controller)  # type: ignore[arg-type]


def walk_right(macro: MacroFSM, world: np.ndarray) -> None:
    for i in range(11):
        macro.step(camera_view(world, 30 * i, 0), REGION)


@pytest.mark.parametrize(
    "screen",
    [GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM, GameScreen.KNOCKED_OUT, GameScreen.VICTORY],
)
def test_memoria_zera_entre_fases(screen: GameScreen) -> None:
    world, screens = make_world(), FakeScreens()
    macro = make_macro(screens)
    walk_right(macro, world)
    memory = macro.micro.odometry.memory
    assert memory.world_x == pytest.approx(300, abs=20)

    screens.screen = screen
    screens.templates = {"dungeon_confirm_battle": (640, 500, 0.9)}
    macro.step(np.zeros((720, 1280, 3), dtype=np.uint8), REGION)
    assert (memory.world_x, memory.world_y) == (0.0, 0.0)
    assert not memory.visits_at(np.zeros(1), np.zeros(1)).any()


def test_tela_desconhecida_preserva_a_memoria() -> None:
    world, screens = make_world(), FakeScreens()
    macro = make_macro(screens)
    walk_right(macro, world)
    screens.screen = GameScreen.UNKNOWN
    macro.step(np.zeros((720, 1280, 3), dtype=np.uint8), REGION)
    assert macro.micro.odometry.memory.world_x == pytest.approx(300, abs=20)


def test_um_unico_phase_correlate_por_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = cv2.phaseCorrelate
    monkeypatch.setattr(cv2, "phaseCorrelate", lambda *args: calls.append(1) or original(*args))
    macro = make_macro(FakeScreens())
    for _ in range(6):
        macro.micro.step(make_frame([]), HUD)
    assert macro.micro.state == MicroState.EXPLORE
    assert len(calls) == 5  # o primeiro frame não tem anterior


def test_overlay_mostra_visitados_e_fronteira() -> None:
    config, frame = load_config(), make_frame(HORIZONTAL)
    odometry = VisualOdometry()
    odometry.memory = memory_after((900, 0))

    def draw(screens: FakeScreens) -> np.ndarray:
        return annotate_frame(
            frame, config, screens, HudReader(config["hud_rois"]),  # type: ignore[arg-type]
            navigator=VisualNavigator(), odometry=odometry,
        )

    canvas = draw(FakeScreens())
    blue, green, red = (int(c) for c in canvas[270, 150])  # atrás do personagem, fora do caminho e dos raios
    assert blue > green > red
    _, frontier = VisualNavigator.exploration_layers(grid_for(HORIZONTAL), odometry.memory)
    greenish = (canvas[:, :, 1].astype(int) - canvas[:, :, 0] > 20) & (canvas[:, :, 1].astype(int) - canvas[:, :, 2] > 20)
    cells = np.argwhere(frontier)
    assert np.mean([greenish[r * 20 + 10, c * 20 + 10] for r, c in cells]) > 0.7
    assert odometry.memory.world_x == pytest.approx(900)

    draw(FakeScreens(GameScreen.TOWN))
    assert odometry.memory.world_x == 0
