import math
import time

import cv2
import numpy as np
import pytest

from src.vision.detector import Detection
from src.vision.navigator import RAY_DIRECTIONS, NavGrid, NavPath, VisualNavigator
from src.vision.odometry import VisualOdometry
from tests.scenes import (
    CLOSED_ROOM, L_WALL, WIDTH, Rect, camera_view, draw_player, make_floor, make_frame, make_world, normalized,
)

MAX_MS_PER_FRAME = 3.0


@pytest.fixture
def nav() -> VisualNavigator:
    return VisualNavigator()


def grid_for(nav: VisualNavigator, walls: list[Rect]) -> NavGrid:
    return nav.build_grid(nav.build_obstacle_mask(make_frame(walls)))


def assert_walkable(grid: NavGrid, path: NavPath) -> None:
    """Caminho contínuo, sem atravessar parede nem cortar quina."""
    assert path.cells[0] == grid.start
    for (ax, ay), (bx, by) in zip(path.cells, path.cells[1:]):
        assert max(abs(bx - ax), abs(by - ay)) == 1
        assert not grid.walls[by, bx]
        assert not grid.walls[ay, bx] and not grid.walls[by, ax]


def test_grade_compacta_com_margem_nas_paredes(nav: VisualNavigator) -> None:
    mask = np.zeros((180, 320), dtype=np.uint8)
    mask[100:105, 50:55] = 255  # exatamente a célula (10, 20)
    grid = nav.build_grid(mask)

    assert grid.blocked.shape == (36, 64)
    assert np.argwhere(grid.walls[4:32]).tolist() == [[16, 10]]
    assert grid.blocked[19:22, 9:12].all()
    assert grid.blocked[4:32].sum() == 9


def test_hud_bloqueada_sem_margem(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [])
    assert grid.blocked[:4].all() and grid.blocked[32:].all()
    assert not grid.blocked[4:32].any()


def test_corredor_aberto_segue_reto(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [(0, 240, 1280, 270), (0, 450, 1280, 480)])
    path = nav.plan_to(grid, normalized(1150, 360))

    assert path is not None
    assert_walkable(grid, path)
    assert path.direction == pytest.approx((1.0, 0.0))
    assert {row for _, row in path.cells} == {grid.start[1]}


def test_contorna_muro_em_l(nav: VisualNavigator) -> None:
    grid = grid_for(nav, L_WALL)
    path = nav.plan_to(grid, normalized(1000, 440))

    assert path is not None
    assert_walkable(grid, path)
    # O alvo está à direita e abaixo, mas a saída é por cima do muro ou pela ponta esquerda
    straight_steps = max(abs(path.goal[0] - grid.start[0]), abs(path.goal[1] - grid.start[1]))
    assert len(path.cells) - 1 > straight_steps
    assert min(y for _, y in path.cells) < 8 or min(x for x, _ in path.cells) < 25


def test_atravessa_porta_deslocada(nav: VisualNavigator) -> None:
    # Muro horizontal acima do personagem com porta só entre x=900 e x=1040
    grid = grid_for(nav, [(0, 220, 900, 250), (1040, 220, 1280, 250)])
    path = nav.plan_to(grid, normalized(640, 120))

    assert path is not None
    assert_walkable(grid, path)
    crossing = [x for x, y in path.cells if y == 11]
    assert crossing and all(900 / 20 < x < 1040 / 20 for x in crossing)


def test_contorna_pilar(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [(760, 310, 840, 410)])
    path = nav.plan_to(grid, normalized(1000, 360))
    assert path is not None
    assert_walkable(grid, path)
    assert len({y for _, y in path.cells}) > 1


def test_alvo_isolado_retorna_none(nav: VisualNavigator) -> None:
    grid = grid_for(nav, CLOSED_ROOM)
    assert nav.plan_to(grid, normalized(1100, 360)) is None
    assert nav.plan_to(grid, normalized(780, 360)) is not None


def test_alvo_sob_a_hud_usa_celula_visivel_mais_proxima(nav: VisualNavigator) -> None:
    path = nav.plan_to(grid_for(nav, []), normalized(640, 10))
    assert path is not None
    assert path.goal == (32, 4)


def test_loot_encostado_na_parede_e_alcancavel(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [(900, 100, 940, 640)])
    free_next_to_wall = min(x for x in range(32, 64) if grid.walls[18, x]) - 1
    assert grid.blocked[18, free_next_to_wall]  # dentro da margem
    path = nav.plan_to(grid, ((free_next_to_wall + 0.5) / 64, 18.5 / 36))
    assert path is not None
    assert_walkable(grid, path)


def test_contornos_do_botao_de_chao_nao_o_isolam() -> None:
    nav = VisualNavigator(min_obstacle_area=0)
    grid = grid_for(nav, [(880, 340, 920, 380)])
    assert grid.walls[16:20, 43:47].any()
    assert nav.plan_to(grid, normalized(900, 360), clear_radius=2) is not None


def test_direcao_sempre_executavel_pelo_wasd(nav: VisualNavigator) -> None:
    grid = grid_for(nav, L_WALL)
    checked = 0
    for x in range(40, WIDTH, 80):
        for y in range(100, 640, 60):
            path = nav.plan_to(grid, normalized(x, y))
            if path is None or len(path.cells) == 1:
                continue
            checked += 1
            assert any(math.dist(path.direction, ray) < 1e-3 for ray in RAY_DIRECTIONS)
            sx, sy = grid.start
            assert not grid.blocked[sy + round(path.direction[1]), sx + round(path.direction[0])]
    assert checked > 50


def test_exploracao_vai_ate_a_borda_preferida(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [])
    up = nav.plan_explore(grid, preferred=(0.0, -1.0), current_heading=(0.0, -1.0))
    right = nav.plan_explore(grid, preferred=(1.0, 0.0), current_heading=(1.0, 0.0))
    assert up is not None and up.goal[1] == 4
    assert right is not None and right.goal[0] == 63


def test_exploracao_sai_pela_unica_porta(nav: VisualNavigator) -> None:
    # Sala fechada com abertura só no lado direito, longe da direção preferida
    walls = CLOSED_ROOM[:3] + [(850, 160, 880, 300), (850, 440, 880, 560)]
    grid = grid_for(nav, walls)
    path = nav.plan_explore(grid, preferred=(0.3, -0.95))
    assert path is not None
    assert_walkable(grid, path)
    # O destino fica fora da sala, então o caminho cruza a parede direita pela abertura
    exit_row = next(y for x, y in path.cells if x == 43)
    assert 300 / 20 <= exit_row < 440 / 20


def test_exploracao_sem_espaco_retorna_none(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [(530, 230, 750, 250), (530, 450, 750, 470), (530, 230, 550, 470), (730, 230, 750, 470)])
    assert nav.plan_explore(grid) is None


def _serpentine() -> list[Rect]:
    """Muros alternados que obrigam o A* a percorrer quase a grade inteira."""
    walls: list[Rect] = []
    for i, x in enumerate(range(100, 1200, 140)):
        if abs(x - 640) < 100:
            continue
        walls.append((x, 80, x + 20, 540) if i % 2 else (x, 180, x + 20, 640))
    return walls


@pytest.mark.parametrize(
    ("walls", "target"),
    [
        pytest.param([], (1270, 100), id="aberto"),
        pytest.param(L_WALL, (1000, 440), id="muro_em_l"),
        pytest.param(_serpentine(), (1270, 600), id="labirinto"),
        pytest.param(CLOSED_ROOM, (1100, 360), id="inalcancavel"),
    ],
)
def test_planejamento_abaixo_de_3ms(nav: VisualNavigator, walls: list[Rect], target: tuple[int, int]) -> None:
    mask = nav.build_obstacle_mask(make_frame(walls))
    if walls is not CLOSED_ROOM:
        assert nav.plan_to(nav.build_grid(mask), normalized(*target)) is not None

    def median_ms(plan) -> float:
        samples = []
        for _ in range(60):
            begin = time.perf_counter()
            plan(nav.build_grid(mask))
            samples.append((time.perf_counter() - begin) * 1000)
        return float(np.median(samples))

    # Grade + busca de um frame. A mediana evita falso negativo por pausa do sistema operacional.
    assert median_ms(lambda g: nav.plan_to(g, normalized(*target))) < MAX_MS_PER_FRAME
    assert median_ms(nav.plan_explore) < MAX_MS_PER_FRAME


def test_deteccoes_nao_viram_obstaculo(nav: VisualNavigator) -> None:
    frame = make_frame([(800, 260, 1000, 460)])
    enemy = Detection("enemy", 0.9, 795, 255, 1005, 465)
    assert nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame)), normalized(900, 360)) is None
    grid = nav.build_grid(nav.build_obstacle_mask(frame, [enemy]))
    assert nav.plan_to(grid, normalized(900, 360)) is not None


# Lado da parede em relação ao personagem -> (direção, alvo do outro lado)
SIDES = {
    "abaixo": ((0, 1), (640, 560)),
    "acima": ((0, -1), (640, 120)),
    "direita": ((1, 0), (1000, 360)),
    "esquerda": ((-1, 0), (280, 360)),
}
THIN, SOLID = 15, 400  # o bloco maciço só tem um contorno visível: o da face encostada no personagem


@pytest.fixture(scope="module")
def floor() -> np.ndarray:
    return make_floor(make_world())


def wall_on(side: str, distance: int, thickness: int) -> Rect:
    """Parede que cruza a tela inteira, com a face a distance pixels do personagem."""
    (dx, dy), _ = SIDES[side]
    near, far = sorted((distance * (dx + dy), (distance + thickness) * (dx + dy)))
    return (640 + near, -2000, 640 + far, 3000) if dx else (-2000, 360 + near, 3000, 360 + far)


def walk_to_wall(
    nav: VisualNavigator, floor: np.ndarray, side: str, distance: int, thickness: int
) -> tuple[np.ndarray, VisualOdometry]:
    """Anda 160 px até a parede e para. Devolve o último frame e a odometria com a memória."""
    odometry = VisualOdometry()
    (dx, dy), _ = SIDES[side]
    frame = floor
    for remaining in [*range(160, 0, -8), *[0] * 10]:
        frame = camera_view(floor, -dx * remaining, -dy * remaining)
        x1, y1, x2, y2 = wall_on(side, distance + remaining, thickness)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 40), -1)
        draw_player(frame)
        odometry.update(frame)
        nav.build_obstacle_mask(frame, wall_memory=odometry.walls)
    return frame, odometry


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance", [35, 40])
def test_muro_fino_ao_lado_do_personagem_bloqueia_sem_memoria(nav: VisualNavigator, side: str, distance: int) -> None:
    # Cenário da issue #10 (muro de 15 px em y=395 e y=400), nos quatro lados
    grid = grid_for(nav, [wall_on(side, distance, THIN)])
    assert nav.plan_to(grid, normalized(*SIDES[side][1])) is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(("distance", "thickness"), [(20, THIN), (24, SOLID), (35, SOLID), (40, SOLID)])
def test_parede_colada_no_personagem_continua_bloqueando(
    nav: VisualNavigator, floor: np.ndarray, side: str, distance: int, thickness: int
) -> None:
    target = normalized(*SIDES[side][1])
    # Olhando só o frame atual, a parede some no buraco do personagem
    assert nav.plan_to(grid_for(nav, [wall_on(side, distance, thickness)]), target) is not None

    frame, odometry = walk_to_wall(nav, floor, side, distance, thickness)
    grid = nav.build_grid(nav.build_obstacle_mask(frame, wall_memory=odometry.walls))
    assert nav.plan_to(grid, target) is None


def test_corpo_e_nome_do_personagem_nao_viram_parede(nav: VisualNavigator, floor: np.ndarray) -> None:
    odometry = VisualOdometry()
    for step in range(60):
        # Sobe, desce e anda para os lados: o nome e a arma varrem todo o entorno
        offset = 8 * (step % 15)
        x, y = [(0, -offset), (0, offset), (offset, 0), (-offset, 0)][step // 15]
        frame = camera_view(floor, x, y)
        draw_player(frame)
        odometry.update(frame)
        mask = nav.build_obstacle_mask(frame, wall_memory=odometry.walls)
        assert not mask[64:106, 140:180].any()


def test_deteccao_colada_no_personagem_abre_a_parede_lembrada(nav: VisualNavigator, floor: np.ndarray) -> None:
    frame, odometry = walk_to_wall(nav, floor, "abaixo", 20, THIN)
    loot = Detection("loot", 0.9, 610, 370, 670, 410)
    assert nav.build_obstacle_mask(frame, wall_memory=odometry.walls)[96:100, 154:166].any()
    assert not nav.build_obstacle_mask(frame, [loot], wall_memory=odometry.walls)[96:100, 154:166].any()


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance", [4, 8, 12, 16, 20, 24])
def test_caminho_nao_sai_da_celula_do_personagem_pela_parede(
    nav: VisualNavigator, floor: np.ndarray, side: str, distance: int
) -> None:
    # Bloco maciço com o único contorno na célula do personagem ou na vizinha
    frame, odometry = walk_to_wall(nav, floor, side, distance, SOLID)
    grid = nav.build_grid(nav.build_obstacle_mask(frame, wall_memory=odometry.walls))
    assert nav.plan_to(grid, normalized(*SIDES[side][1])) is None
    # O outro lado continua livre: o personagem não ficou preso
    (dx, dy), _ = SIDES[side]
    away = nav.plan_to(grid, normalized(640 - 400 * dx, 360 - 220 * dy))
    assert away is not None
    assert_walkable(grid, away)


def test_celula_inicial_e_a_padrao_quando_ela_esta_livre_ou_sem_opcao(nav: VisualNavigator) -> None:
    mask = np.zeros((180, 320), dtype=np.uint8)
    assert nav.build_grid(mask).start == (32, 18)
    mask[90:95] = 255  # parede logo abaixo: começa na célula de cima
    assert nav.build_grid(mask).start == (32, 17)
    mask[80:100, 150:170] = 255  # cercado de parede
    grid = nav.build_grid(mask)
    assert grid.start == (32, 18)
    assert not grid.blocked[18, 32]


def test_nome_do_personagem_nao_fecha_corredor_estreito(nav: VisualNavigator, floor: np.ndarray) -> None:
    # O nome emenda com as paredes dos dois lados e anda junto com o personagem
    odometry = VisualOdometry()
    for step in range(15):
        frame = camera_view(floor, 0, -8 * step)
        for x1, x2 in ((300, 545), (735, 980)):
            cv2.rectangle(frame, (x1, 0), (x2, 720), (40, 40, 40), -1)
        draw_player(frame)
        odometry.update(frame)
        grid = nav.build_grid(nav.build_obstacle_mask(frame, wall_memory=odometry.walls))
        path = nav.plan_explore(grid, preferred=(0.0, -1.0), current_heading=(0.0, -1.0))
        assert path is not None
        assert path.goal[1] == 4
        assert path.direction == pytest.approx((0.0, -1.0))


def test_chao_a_vista_desmente_a_parede_lembrada(nav: VisualNavigator, floor: np.ndarray) -> None:
    # O dragão passou ao lado do personagem e a memória guardou os contornos dele
    odometry = VisualOdometry()
    ghost = np.zeros((180, 320), dtype=np.uint8)
    ghost[95:103, 142:148] = 255
    for _ in range(5):
        odometry.walls.observe(ghost, np.zeros(ghost.shape, dtype=bool))
    frame = camera_view(floor, 0, 0)
    draw_player(frame)
    for _ in range(6):
        mask = nav.build_obstacle_mask(frame, wall_memory=odometry.walls)
    assert not mask[95:103, 142:148].any()


def test_passagem_e_chao_mesmo_com_contornos(nav: VisualNavigator) -> None:
    river_with_bridge = [(300, 80, 420, 640)]
    target = normalized(150, 360)
    frame = make_frame(river_with_bridge)
    assert nav.plan_to(nav.build_grid(nav.build_obstacle_mask(frame)), target) is None
    grid = nav.build_grid(nav.build_obstacle_mask(frame, passages=[(280, 300, 440, 420)]))
    path = nav.plan_to(grid, target)
    assert path is not None
    assert_walkable(grid, path)


def test_enfeite_no_chao_nao_fecha_o_corredor(nav: VisualNavigator) -> None:
    # Rachadura solta que ocupa o vão inteiro entre os muros, com a margem
    walls: list[Rect] = [(0, 240, 1280, 280), (0, 440, 1280, 480)]
    frame = make_frame(walls)
    for y in range(310, 401, 20):
        cv2.line(frame, (860, y), (940, y + 10), (60, 60, 60), 6)
    cv2.line(frame, (900, 310), (890, 405), (60, 60, 60), 6)
    grid = nav.build_grid(nav.build_obstacle_mask(frame))
    assert grid.loose is not None and grid.loose[15:21, 43:47].any()
    path = nav.plan_to(grid, normalized(1200, 360))
    assert path is not None
    solid = nav.build_grid(nav.build_obstacle_mask(make_frame([*walls, (880, 240, 920, 480)])))
    assert nav.plan_to(solid, normalized(1200, 360)) is None  # um muro de verdade continua fechando


def test_dragao_nao_vira_parede_com_o_dorso_marrom(nav: VisualNavigator) -> None:
    frame = make_frame([])
    cv2.ellipse(frame, (860, 360), (90, 35), 15, 0, 360, (0, 220, 0), -1)
    cv2.ellipse(frame, (860, 355), (50, 14), 15, 0, 360, (20, 40, 80), -1)
    cv2.ellipse(frame, (860, 360), (90, 35), 15, 0, 360, (20, 20, 20), 4)
    assert not nav.build_grid(nav.build_obstacle_mask(frame)).walls[4:32].any()


def test_floresta_verde_nao_e_apagada_como_dragao(nav: VisualNavigator) -> None:
    frame = make_frame([])
    for x in range(700, 1280, 60):
        cv2.ellipse(frame, (x, 360), (40, 250), 0, 0, 360, (0, 220, 0), -1)
        cv2.ellipse(frame, (x, 360), (40, 250), 0, 0, 360, (20, 20, 20), 8)
    hsv = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2HSV)
    assert not nav._pet_area(hsv).any()


def test_ate_o_inimigo_passa_pelo_ponto_mais_fraco_e_aprende_com_a_batida(nav: VisualNavigator) -> None:
    # Muro grosso de tijolos com um trecho em que só há um contorno fino
    walls: list[Rect] = [(800, y, 960, y + 14) for y in range(0, 720, 22)]
    frame = make_frame(walls)
    frame[300:420, 790:970] = 210
    cv2.line(frame, (880, 280), (880, 440), (40, 40, 40), 5)
    grid = nav.build_grid(nav.build_obstacle_mask(frame))
    target = normalized(1100, 360)
    assert nav.plan_to(grid, target) is None

    path = nav.plan_through(grid, target)
    assert path is not None
    assert all(300 / 20 <= y < 420 / 20 for x, y in path.cells if 800 / 20 <= x < 960 / 20)

    # Bateu ali e não passou: o resto do muro é grosso demais para tentar
    nav.mark_bumps(grid, [(240.0, y) for y in range(-60, 61, 30)])
    assert nav.plan_through(grid, target) is None
