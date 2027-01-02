from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm.micro import MicroFSM
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.passages import CROWN_GATE, STONE_ARCH, WOOD_BRIDGE, PassageTracker
from src.vision.screens import ScreenDetector
from tests.scenes import camera_view, draw_player, make_floor, make_masonry, make_world

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "assets" / "templates"
HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
# Ponte sobre um rio à esquerda do personagem, em coordenadas do mapa a partir do início
BRIDGE = (-300, 40)


class FakeFinder:
    def __init__(self) -> None:
        self.found: tuple[int, int, float] | None = None
        self.calls = 0

    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[int, int, float]]:
        self.calls += name == WOOD_BRIDGE.template
        return [self.found] if self.found is not None and name == WOOD_BRIDGE.template else []


class NoDetections:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


@pytest.fixture(scope="module")
def screens() -> ScreenDetector:
    return ScreenDetector(TEMPLATES_DIR)


@pytest.fixture(scope="module")
def world() -> np.ndarray:
    """Sala cortada por um rio de cima a baixo, com muros em volta e a ponte real do jogo como única saída."""
    noise = make_world()  # contornos fortes por toda parte: muro e água
    floor = make_floor(noise)
    center = floor.shape[0] // 2
    x, y = center + BRIDGE[0], center + BRIDGE[1]
    for solid in (
        np.s_[: center - 230], np.s_[center + 230 :], np.s_[:, center + 300 :], np.s_[:, x - 70 : x + 70]
    ):
        floor[solid] = noise[solid]
    template = cv2.imread(str(TEMPLATES_DIR / "wood_bridge.png"))
    h, w = template.shape[:2]
    floor[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = template
    return floor


FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def test_ponte_encoberta_acompanha_o_personagem() -> None:
    finder, memory = FakeFinder(), ExplorationMemory()
    tracker = PassageTracker(finder)
    finder.found = (300, 400, 0.9)
    assert tracker.update(FRAME, memory) == [(190, 350, 410, 428)]
    finder.found = None
    memory.move(-200, 10)
    for _ in range(20):
        boxes = tracker.update(FRAME, memory)
    assert boxes == [(390, 340, 610, 418)]
    assert finder.calls == 2  # a busca não roda em todo frame

    tracker.reset()
    assert tracker.update(FRAME, memory) == []


def test_mesma_ponte_so_corrige_a_posicao() -> None:
    finder, memory = FakeFinder(), ExplorationMemory()
    tracker = PassageTracker(finder)
    for x in (300, 310, 320):
        finder.found = (x, 400, 0.9)
        for _ in range(PassageTracker.SEARCH_INTERVAL_FRAMES):
            boxes = tracker.update(FRAME, memory)
    assert boxes == [(210, 350, 430, 428)]


def test_todos_os_tipos_cabem_no_intervalo_de_busca() -> None:
    """Um tipo que ficasse fora do intervalo nunca seria procurado durante a partida."""
    assert (len(PassageTracker.KINDS) - 1) * PassageTracker.SEARCH_SPACING < PassageTracker.SEARCH_INTERVAL_FRAMES


def test_sem_detector_de_telas_nao_ha_pontes() -> None:
    assert PassageTracker(None).update(FRAME, ExplorationMemory()) == []


@pytest.mark.parametrize("height", [720, 1080])
def test_reconhece_a_ponte_do_jogo(screens: ScreenDetector, world: np.ndarray, height: int) -> None:
    frame = cv2.resize(camera_view(world, 0, 0), (height * 16 // 9, height))
    boxes = PassageTracker(screens).update(frame, ExplorationMemory())
    assert len(boxes) == 1
    scale = height / 720
    assert (boxes[0][0] + boxes[0][2]) / 2 / scale == pytest.approx(640 + BRIDGE[0], abs=6)
    assert PassageTracker(screens).update(camera_view(world, 600, 0), ExplorationMemory()) == []


@pytest.mark.parametrize("recognized", [True, False])
def test_atravessa_a_ponte_para_explorar(
    screens: ScreenDetector, world: np.ndarray, monkeypatch: pytest.MonkeyPatch, recognized: bool
) -> None:
    if not recognized:
        monkeypatch.setattr(PassageTracker, "KINDS", ())
    config = load_config()
    controller = InputController(config["controls"], dry_run=True)
    fsm = MicroFSM(config, NoDetections(), controller, screens)  # type: ignore[arg-type]
    x = y = 0.0
    for _ in range(150):
        frame = camera_view(world, round(x), round(y))
        draw_player(frame)
        fsm.step(frame, HUD)
        dx, dy = controller.direction
        x, y = min(x + 12 * dx, 230), float(np.clip(y + 12 * dy, -170, 170))
        if x < BRIDGE[0] - 120:
            break
    assert (x < BRIDGE[0] - 120) == recognized


def test_arco_leva_para_tras_do_muro(screens: ScreenDetector) -> None:
    # Muro com o arco à esquerda de um pilar. O alvo fica à direita, do outro lado dos dois.
    noise = make_world()
    frame = camera_view(make_floor(noise), 0, 0)
    masonry = camera_view(make_masonry(), 0, 0)
    for solid in (np.s_[130:250, :897], np.s_[80:, 806:897], np.s_[330:, 897:]):
        frame[solid] = masonry[solid]
    arch = cv2.imread(str(TEMPLATES_DIR / "stone_arch.png"))
    frame[168:200, 700:794] = arch
    frame[200:250, 730:794] = 230

    nav, target = VisualNavigator(), (1000 / 1280, 200 / 720)
    assert nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame)), target) is None

    boxes = PassageTracker(screens).update(frame, ExplorationMemory(), search_all=True)
    assert len(boxes) == len(STONE_ARCH.areas)
    grid = nav.build_grid(nav.build_obstacle_mask(frame, passages=boxes))
    path = nav.plan_to(grid, target)
    assert path is not None
    # Entra pelo vão, e não por cima do pilar
    assert {x for x, y in path.cells if y == 12} <= {36, 37, 38, 39}


def test_portao_da_coroa_e_atravessavel_com_o_martelo_no_vao(screens: ScreenDetector) -> None:
    noise = make_world()
    frame = camera_view(make_floor(noise), 0, 0)
    walls = camera_view(make_masonry(), 0, 0)
    crown = cv2.imread(str(TEMPLATES_DIR / "crown_gate.png"))
    h, w = crown.shape[:2]
    gates = [(700, 200), (700, 480)]  # dois na mesma tela, como no jogo
    for x, y in gates:
        for solid in (np.s_[y - 40 : y + 40], np.s_[y - 40 : y + 110, : x - 90], np.s_[y - 40 : y + 110, x + 90 :]):
            frame[solid] = walls[solid]
        cv2.rectangle(frame, (-10, y - 35), (1290, y + 35), (40, 40, 40), 8)  # viga de lado a lado
        frame[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = crown
        cv2.ellipse(frame, (x + 20, y + 80), (50, 25), 20, 0, 360, (40, 40, 40), 8)  # lâmina do martelo

    nav = VisualNavigator()
    targets = [(700 / 1280, 100 / 720), (700 / 1280, 630 / 720)]
    closed = nav.build_grid(nav.build_obstacle_mask(frame))
    assert all(nav.plan_to(closed, target) is None for target in targets)

    boxes = PassageTracker(screens).update(frame, ExplorationMemory(), search_all=True)
    assert len(boxes) == len(gates) * len(CROWN_GATE.areas)
    grid = nav.build_grid(nav.build_obstacle_mask(frame, passages=boxes))
    assert all(nav.plan_to(grid, target) is not None for target in targets)


def test_arco_grande_tem_saida_reta(screens: ScreenDetector) -> None:
    noise = make_world()
    frame = camera_view(make_floor(noise), 0, 0)
    walls = camera_view(make_masonry(), 0, 0)
    for solid in (np.s_[135:275], np.s_[135:275, :580], np.s_[135:275, 690:]):
        frame[solid] = walls[solid]
    cv2.rectangle(frame, (-10, 140), (1290, 270), (40, 40, 40), 8)
    frame[215:275, 590:682] = 230
    frame[168:215, 585:687] = cv2.imread(str(TEMPLATES_DIR / "stone_arch_large.png"))
    nav, target = VisualNavigator(), (636 / 1280, 95 / 720)
    assert nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame)), target) is None
    boxes = PassageTracker(screens).update(frame, ExplorationMemory(), search_all=True)
    assert nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame, passages=boxes)), target) is not None


def test_arco_duplo_passa_pelos_vaos_e_nao_pelo_pilar(screens: ScreenDetector) -> None:
    frame = camera_view(make_floor(make_world()), 0, 0)
    walls = camera_view(make_masonry(), 0, 0)
    for solid in (np.s_[195:270], np.s_[195:315, :505], np.s_[195:315, 585:630], np.s_[195:315, 710:]):
        frame[solid] = walls[solid]
    frame[214:252, 567:649] = cv2.imread(str(TEMPLATES_DIR / "double_arch.png"))
    nav, target = VisualNavigator(), (608 / 1280, 110 / 720)
    assert nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame)), target) is None
    boxes = PassageTracker(screens).update(frame, ExplorationMemory(), search_all=True)
    path = nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame, passages=boxes)), target)
    assert path is not None
    crossing = {x for x, y in path.cells if y == 14}
    assert crossing and not crossing & {29, 30, 31}
