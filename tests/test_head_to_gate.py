"""Ir até a frente do portão final depois de vê-lo, com as posições da partida em que o bot foi embora."""

import math
from typing import Any

import numpy as np
import pytest

from src.fsm import micro
from src.fsm.states import MicroState
from src.vision.detector import Detection
from src.vision.exit_gate import ExitGate
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from tests.gate_rooms import (
    FAR_WAY, FRONT, GATE_WALK, NEAR_WAY, NO_WAY, NOSE, Fight, simulate_gate, through_gate,
)
from tests.scenes import make_frame

FRONT_OF_GATE = (2325, -1060)
BEHIND_GATE = (2300, -1480)


def farthest_north(result: Any) -> float:
    return min(y for _, y in result.path)


# Caminho até a frente


def test_portao_visto_por_tras_leva_a_entrada_e_nao_a_sala_do_norte(monkeypatch: pytest.MonkeyPatch) -> None:
    """Na partida, ele subiu para a sala do norte, em y = -2000, e morreu nela."""
    result = simulate_gate(NEAR_WAY, monkeypatch, 30, walk=GATE_WALK, until=through_gate)
    assert through_gate(result)
    assert farthest_north(result) > -1700
    assert result.seconds < 15


def test_continua_indo_com_o_portao_fora_da_tela(monkeypatch: pytest.MonkeyPatch) -> None:
    unseen = []

    def each(world: Any, fsm: Any) -> None:
        if not world.find_all(None, ExitGate.TEMPLATE, 0.8):
            unseen.append(fsm.odometry.memory.attractor)

    result = simulate_gate(FAR_WAY, monkeypatch, 60, walk=GATE_WALK, until=through_gate, each=each)
    assert through_gate(result)
    assert len(unseen) > 5 * 18 and None not in unseen


def test_caminho_fechado_libera_as_outras_salas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Procura primeiro ao lado do portão. Sem passagem ali, segue para a sala do norte e dá a volta."""
    result = simulate_gate(FAR_WAY, monkeypatch, 60, walk=GATE_WALK, until=through_gate)
    assert through_gate(result)
    north = next(i for i, (_, y) in enumerate(result.path) if y < -1900)
    assert max(y for _, y in result.path[:north]) > -1050  # antes, olhou a parte de baixo da sala ao lado


def test_sem_nenhum_caminho_nao_fica_preso(monkeypatch: pytest.MonkeyPatch) -> None:
    result = simulate_gate(NO_WAY, monkeypatch, 60, walk=GATE_WALK, until=lambda world: world.x > 3300)
    assert result.x > 3300


def test_distancia_de_tras_conta_a_volta_pelo_muro() -> None:
    memory = ExplorationMemory()
    memory.attractor, memory.attractor_wall = FRONT, (NOSE[0] - 250, NOSE[0] + 250, NOSE[1])
    behind, beside = memory.remaining(NOSE[0], NOSE[1] - 100), memory.remaining(NOSE[0] - 400, NOSE[1] + 100)
    assert math.dist((NOSE[0], NOSE[1] - 100), FRONT) < 320 < beside < behind
    assert memory.remaining(FRONT[0], FRONT[1] + 200) == pytest.approx(200)


def test_laco_no_rastro_nao_o_faz_ir_e_voltar() -> None:
    nav = VisualNavigator()
    grid = nav.build_grid(nav.build_obstacle_mask(make_frame([])))
    loop = [(-45, 0), (-45, 60), (-45, 120), (0, 160), (30, 100), (20, 60), (5, 5), (10, -60), (10, -120)]
    path = nav.follow_route(grid, loop)
    assert path is not None and path.direction[1] < 0


# Inimigos


def chased(result: Any) -> bool:
    return MicroState.CHASE in result.states


def test_nao_persegue_inimigo_que_leva_para_longe(monkeypatch: pytest.MonkeyPatch) -> None:
    far = [(2130, -2100), (2400, -1900)]
    result = simulate_gate(NEAR_WAY, monkeypatch, 30, walk=[BEHIND_GATE], enemies=far, until=through_gate)
    assert not chased(result)
    assert through_gate(result)


def enemy_at(dx: int, dy: int) -> Detection:
    return Detection("enemy", 0.9, 640 + dx - 25, 360 + dy - 30, 640 + dx + 25, 360 + dy + 30)


@pytest.mark.parametrize(
    ("offset", "hurt", "fights"),
    [
        ((0, -400), False, False),  # longe e para o lado oposto
        ((0, -180), False, True),  # perto: ameaça
        ((0, -320), False, False),
        ((0, -320), True, True),  # acabou de ser atingido, talvez de longe
        ((350, 50), False, True),  # na direção do portão
    ],
)
def test_que_inimigos_valem_a_luta(
    monkeypatch: pytest.MonkeyPatch, offset: tuple[int, int], hurt: bool, fights: bool
) -> None:
    fsm = simulate_gate(NEAR_WAY, monkeypatch, 0.1, walk=[(1700, -1100)] * 2).fsm
    memory = fsm.odometry.memory
    memory.attractor, memory.attractor_wall = FRONT, None
    fsm._hurt_at = 200.0 if hurt else -math.inf
    enemies = [enemy_at(*offset)]
    assert fsm._worth_fighting(enemies, 1280, 200.5) == (enemies if fights else [])
    memory.attractor = None  # sem ter visto o portão, nada muda
    assert fsm._worth_fighting(enemies, 1280, 200.5) == enemies


# Grade fechada


def test_grade_fechada_luta_com_o_chefe_e_passa_depois(monkeypatch: pytest.MonkeyPatch) -> None:
    boss = Fight(hits=40)
    result = simulate_gate(
        NEAR_WAY, monkeypatch, 90, closed=True, walk=GATE_WALK, enemies=[(2330, -1010)], each=boss, until=through_gate
    )
    assert boss.hits == 0 and through_gate(result)
    assert farthest_north(result) > -1700


def test_grade_fechada_espera_o_chefe_que_demora(monkeypatch: pytest.MonkeyPatch) -> None:
    """O chefe só aparece 20 s depois de ele dar com a grade. Antes, ele ia embora na hora e só voltava em 60 s."""
    boss = Fight(hits=20)
    far = []

    def each(world: Any, fsm: Any) -> None:
        if world.now > 101 + 20 and not world.enemies and boss.hits == 20:
            world.enemies.append((2200, -960))
        boss(world, fsm)
        far.append(math.dist((world.x, world.y), FRONT))

    result = simulate_gate(
        NEAR_WAY, monkeypatch, 60, closed=True, walk=[FRONT_OF_GATE], each=each, until=through_gate
    )
    assert boss.hits == 0 and through_gate(result)
    assert max(far) < micro.GATE_ROOM_RADIUS


def test_grade_fechada_sem_ninguem_acaba_procurando_em_outro_lugar(monkeypatch: pytest.MonkeyPatch) -> None:
    result = simulate_gate(
        NEAR_WAY, monkeypatch, 100, closed=True, walk=[FRONT_OF_GATE], until=lambda world: world.y < -1400
    )
    assert result.y < -1400
    assert result.seconds > micro.GATE_GUARD_SECONDS


def test_depois_de_procurar_longe_volta_ao_portao(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grade abre enquanto ele está em outra sala, sem área nova perto do portão que o traga de volta."""

    def each(world: Any, fsm: Any) -> None:
        if world.y < -1400:
            world.closed = False

    result = simulate_gate(
        NEAR_WAY, monkeypatch, 170, closed=True, walk=[FRONT_OF_GATE], each=each, until=through_gate
    )
    assert farthest_north(result) < -1400
    assert through_gate(result)


def test_chefe_na_frente_da_caveira_nao_apaga_o_portao() -> None:
    class Finder:
        found = [(640.0, 200.0, 0.9)]

        def find_all(self, *_: Any) -> list[tuple[float, float, float]]:
            return self.found

    finder, memory, frame = Finder(), ExplorationMemory(), np.zeros((720, 1280, 3), np.uint8)
    gate = ExitGate(finder)  # type: ignore[arg-type]
    searches = ExitGate.SEARCH_INTERVAL_FRAMES * (ExitGate.MAX_MISSES + 1)
    for _ in range(10):
        gate.update(frame, memory)
    finder.found = []
    for _ in range(searches):
        gate.update(frame, memory, [enemy_at(0, -140)])
    assert gate.front() is not None
    for _ in range(searches):
        gate.update(frame, memory, [enemy_at(300, 100)])
    assert gate.front() is None
