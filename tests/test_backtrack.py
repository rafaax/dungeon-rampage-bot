"""Exploração quando não há mais área nova na tela: porta estreita, volta pelo rastro e espinhos."""

import time

import numpy as np
import pytest

from src.vision.detector import Detection
from src.vision.navigator import NavGrid, VisualNavigator
from src.vision.odometry import ExplorationMemory, VisualOdometry
from src.vision.trail import Trail
from tests.scenes import Rect, make_frame

UP = (0.0, -1.0)
# Sala fechada com o personagem no centro, toda dentro do raio que conta como visitado
ROOM: list[Rect] = [(480, 200, 800, 230), (480, 490, 800, 520), (480, 200, 510, 520), (770, 200, 800, 520)]


@pytest.fixture
def nav() -> VisualNavigator:
    return VisualNavigator()


def grid_for(nav: VisualNavigator, walls: list[Rect]) -> NavGrid:
    return nav.build_grid(nav.build_obstacle_mask(make_frame(walls)))


def walk(memory: ExplorationMemory, dx: float, dy: float, steps: int = 40) -> None:
    for _ in range(steps):
        memory.move(dx / steps, dy / steps)


def see(memory: ExplorationMemory, x: float, y: float, behind_hazard: bool = False) -> None:
    """Área nova vista em (x, y) por frames suficientes para valer a volta."""
    for _ in range(Trail.MIN_SIGHTINGS):
        memory.move(0, 0)
        memory.note_frontiers(np.array([x]), np.array([y]), behind_hazard)


def test_porta_estreita_leva_a_area_nova(nav: VisualNavigator) -> None:
    # Vão de 60 px na parede esquerda, que a margem de inflação fecha
    walls = ROOM[:2] + [ROOM[3], (480, 200, 510, 330), (480, 390, 510, 520)]
    grid, memory = grid_for(nav, walls), ExplorationMemory()
    for _ in range(Trail.MIN_SIGHTINGS):
        memory.move(0, 0)
        path = nav.plan_explore(grid, preferred=UP, memory=memory)
    assert path is not None
    assert any(x == 480 // 20 and 330 / 20 <= y < 390 / 20 for x, y in path.cells)  # cruza pelo vão
    assert memory.goal is not None


def test_sem_area_nova_volta_pelo_rastro(nav: VisualNavigator) -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    see(memory, 0, -400)
    walk(memory, 600, 0)
    # Corredor fechado à direita, já todo visitado até onde a tela alcança
    grid = grid_for(nav, [(0, 200, 800, 230), (0, 490, 800, 520), (770, 200, 800, 520)])
    memory._visits[:] = 1
    memory._visits[memory.TILES // 2 - 6 : memory.TILES // 2 - 4, memory.TILES // 2 - 1 : memory.TILES // 2 + 1] = 0
    path = nav.plan_explore(grid, preferred=UP, current_heading=(1.0, 0.0), memory=memory)
    assert path is not None
    assert path.goal[0] < grid.start[0]  # volta para a esquerda, contra o rumo atual
    assert memory.trail.target is not None


def test_rastro_segue_o_caminho_andado_e_nao_a_linha_reta() -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    see(memory, -500, 0)
    walk(memory, 0, 600)
    walk(memory, 600, 0)
    walk(memory, 0, -600)
    found = memory.route_back()
    assert found is not None
    route, behind_hazard = found
    assert not behind_hazard
    assert route[-1] == pytest.approx((-600, 0), abs=70)
    assert max(y for _, y in route) > 500  # desce e contorna, em vez de cortar pela parede
    assert memory.trail.remaining == pytest.approx(1800, rel=0.15)


def test_area_ja_visitada_ou_descartada_nao_e_alvo() -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    see(memory, 500, 0)
    assert memory.route_back() is not None
    walk(memory, 500, 0)
    assert memory.route_back() is None  # passou por lá

    see(memory, 0, 500)
    assert memory.route_back() is not None
    memory.trail.forget_target()
    assert memory.route_back() is None


def test_falha_de_poucos_frames_da_mascara_nao_vira_alvo() -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    for _ in range(4 * Trail.MIN_SIGHTINGS):
        memory.note_frontiers(np.array([500.0]), np.array([0.0]))
        for _ in range(Trail.MAX_SIGHTING_GAP + 1):  # some antes de aparecer de novo
            memory.move(0, 0)
    assert memory.route_back() is None


def test_prefere_voltar_um_pouco_a_cruzar_espinhos() -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    see(memory, 0, -500)
    walk(memory, 450, 0)
    see(memory, 500, 0, behind_hazard=True)
    found = memory.route_back()
    assert found is not None and not found[1]
    memory.trail.forget_target()
    found = memory.route_back()
    assert found is not None and found[1]  # sem outra opção, os espinhos


@pytest.mark.parametrize("closed", [True, False])
def test_so_cruza_espinhos_que_levam_a_algum_lugar(nav: VisualNavigator, closed: bool) -> None:
    # Sala com espinhos embaixo. Atrás deles há um canto só com loot, fechado, ou uma saída.
    walls: list[Rect] = [(480, 200, 800, 230), (480, 200, 510, 640), (770, 200, 800, 640)]
    if closed:
        walls.append((480, 600, 800, 630))
    grid, memory = grid_for(nav, walls), ExplorationMemory()
    memory.move(0, 0)
    memory._visits[: memory.TILES // 2 + 2] = 1  # só falta o que está atrás dos espinhos
    memory._visits[memory.TILES // 2 + 2 :] = 0
    nav.mark_hazards(grid, [(510, 440, 770, 480)], (1280, 720))
    for _ in range(Trail.MIN_SIGHTINGS + 1):
        memory.move(0, 0)
        path = nav.plan_explore(grid, preferred=(0.0, 1.0), memory=memory)
    assert path is not None and grid.hazard is not None
    assert any(grid.hazard[y, x] for x, y in path.cells) != closed


def test_nao_alterna_entre_rotas_parecidas(nav: VisualNavigator) -> None:
    # Pilar à direita e alvo atrás dele. Um passo para cima ou para baixo muda qual é a rota mais curta.
    target = (1000 / 1280, 370 / 720)
    first = nav.plan_to(grid_for(nav, [(760, 300, 840, 440)]), target)
    assert first is not None
    side = np.sign(min((y for _, y in first.cells), key=lambda y: -abs(y - 18)) - 18)
    # O pilar visto um pouco deslocado favorece o outro lado
    moved = (760, 300 + int(side) * 20, 840, 440 + int(side) * 20)
    grid = grid_for(nav, [moved])
    cells = np.array(first.cells)
    nav.mark_route(grid, np.stack(nav.cell_offset(grid, cells[:, 0], cells[:, 1]), axis=1))
    second = nav.plan_to(grid, target)
    assert second is not None
    assert np.sign(min((y for _, y in second.cells), key=lambda y: -abs(y - 18)) - 18) == side


def test_planejamento_com_rastro_longo_cabe_no_frame(nav: VisualNavigator) -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    see(memory, 0, -500)
    for _ in range(6):
        walk(memory, 2400, 0, steps=80)
        walk(memory, 0, 200)
        walk(memory, -2400, 0, steps=80)
        walk(memory, 0, 200)
    grid = grid_for(nav, ROOM)
    samples = []
    for _ in range(30):
        begin = time.perf_counter()
        nav.plan_explore(grid, preferred=UP, memory=memory)
        samples.append((time.perf_counter() - begin) * 1000)
    assert float(np.median(samples)) < 15.0


def test_corredor_que_continua_abaixo_da_tela_e_area_nova(nav: VisualNavigator) -> None:
    # Cruzamento já percorrido na horizontal. O ramal de baixo está todo dentro do raio de visita, mas
    # ninguém viu aonde ele leva depois da borda da tela.
    memory = ExplorationMemory()
    memory.move(0, 0)
    walk(memory, 700, 0)
    walk(memory, -1400, 0, steps=80)
    walk(memory, 700, 0)
    walls: list[Rect] = [(0, 200, 1280, 230), (0, 470, 560, 720), (720, 470, 1280, 720)]
    path = nav.plan_explore(grid_for(nav, walls), preferred=UP, current_heading=(1.0, 0.0), memory=memory)
    assert path is not None
    assert path.goal[1] == 31 and 560 / 20 <= path.goal[0] < 720 / 20
    assert memory.goal is not None and memory.goal[1] > 300


def test_borda_que_de_perto_acaba_em_muro_e_descartada(nav: VisualNavigator) -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    memory._visits[:] = 1
    half = memory.TILES // 2
    memory._visits[half + 2, half] = 0  # um único bloco novo, logo abaixo
    see(memory, 40, 200)
    closed = grid_for(nav, ROOM[:1] + [(0, 480, 1280, 510)] + ROOM[2:])
    for _ in range(Trail.MIN_MISSES + 1):
        memory.move(0, 0)
        nav.plan_explore(closed, preferred=UP, memory=memory)
    assert memory.visits_at(np.array([40.0]), np.array([200.0]))[0] > 0


def test_loot_encostado_no_muro_nao_abre_passagem(nav: VisualNavigator) -> None:
    frame = make_frame([(480, 200, 800, 230), (480, 490, 800, 520), (480, 200, 510, 520), (770, 200, 800, 520)])
    loot = [Detection("loot", 0.9, 470, 330, 520, 380)]
    odometry = VisualOdometry()
    memory = odometry.memory
    for _ in range(Trail.MIN_SIGHTINGS + 2):
        odometry.update(frame)
        grid = nav.build_grid(nav.build_obstacle_mask(frame, loot, wall_memory=odometry.walls))
        nav.mark_doubtful(grid, odometry.walls, loot, (1280, 720))
        path = nav.plan_explore(grid, preferred=(-1.0, 0.0), memory=memory)
    assert path is None or all(480 / 20 <= x < 800 / 20 for x, _ in path.cells)


def test_area_que_passa_a_ficar_atras_de_espinhos_e_reclassificada() -> None:
    # Com os espinhos para cima, só parte das placas é reconhecida e a área parece ter acesso livre
    memory = ExplorationMemory()
    memory.move(0, 0)
    see(memory, 0, -500)
    see(memory, 0, -500, behind_hazard=True)
    found = memory.route_back()
    assert found is not None and found[1]
