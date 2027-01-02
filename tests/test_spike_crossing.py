"""Chegar aos espinhos que alternam, esperar e atravessar, com as posições de duas partidas em que o bot desistiu."""

from dataclasses import replace
import math

import numpy as np
import pytest

from src.fsm.states import MicroState
from src.vision.odometry import ExplorationMemory
from src.vision.spikes import SpikeTracker, SpikeTrap
from src.vision.trail import Trail
from tests.spike_rooms import (
    FIXED_COLUMNS, LONG_STRIP, LONG_STRIP_WALK, SINGLE_ROW, TWO_ROWS, TWO_ROWS_WALK, Result, Room, SpikeWorld, row,
    simulate,
)

UP = (0.0, -1.0)


def assert_safe(result: Result) -> None:
    assert result.hurt_seconds == 0.0
    assert result.still_seconds == 0.0  # nunca espera em cima das placas


@pytest.mark.parametrize("phase", [0.0, 1.5])
def test_segunda_partida_cruza_as_duas_fileiras(monkeypatch: pytest.MonkeyPatch, phase: float) -> None:
    """Levado pelas posições gravadas até ir embora, ele tem de voltar e passar, e não rodar em área conhecida."""
    room = replace(TWO_ROWS, phase=phase)
    result = simulate(room, monkeypatch, 20, lambda world: world.y < -1300, walk=TWO_ROWS_WALK)
    assert result.y < -1300
    assert_safe(result)


@pytest.mark.parametrize("phase", [0.0, 2.9])
def test_primeira_partida_cruza_a_faixa_comprida(monkeypatch: pytest.MonkeyPatch, phase: float) -> None:
    room = replace(LONG_STRIP, phase=phase)
    result = simulate(room, monkeypatch, 20, lambda world: world.y < -1400, walk=LONG_STRIP_WALK)
    assert result.y < -1400
    assert_safe(result)


def test_faixa_depois_de_uma_porta_estreita_nao_e_descartada(monkeypatch: pytest.MonkeyPatch) -> None:
    """A margem fecha a porta, e a saída atrás das placas era dada por fechada ao chegar perto."""
    result = simulate(LONG_STRIP, monkeypatch, 35, lambda world: world.y < -1400)
    assert result.y < -1400
    assert_safe(result)


@pytest.mark.parametrize(("up_seconds", "down_seconds"), [(1.7, 1.3), (3.3, 2.8)])
def test_fileira_unica_nos_dois_ciclos_medidos(
    monkeypatch: pytest.MonkeyPatch, up_seconds: float, down_seconds: float
) -> None:
    room = replace(SINGLE_ROW, up_seconds=up_seconds, down_seconds=down_seconds, phase=up_seconds + 0.6)
    result = simulate(room, monkeypatch, 20, lambda world: world.y < -500)
    assert result.y < -500
    assert MicroState.WAIT_SPIKES in result.states  # já estavam abaixados: espera o ciclo seguinte
    assert_safe(result)


def test_ver_o_outro_lado_dos_espinhos_nao_e_visitar(monkeypatch: pytest.MonkeyPatch) -> None:
    result = simulate(TWO_ROWS, monkeypatch, 0, walk=TWO_ROWS_WALK)
    memory = result.fsm.odometry.memory
    beyond = np.array([-140.0, -140.0]) - memory.world_x, np.array([-1160.0, -1180.0]) - memory.world_y
    assert min(math.dist(point, (-140, -1160)) for point in TWO_ROWS_WALK) < ExplorationMemory.VISIT_RADIUS
    assert (memory.visits_at(*beyond) == 0).all()
    assert memory.was_seen(*beyond).all()  # para a quebra de barreiras, continua sendo área já vista
    assert memory.discovered == np.count_nonzero(memory._visits)
    found = memory.route_back()
    assert found is not None and found[1]  # a única saída pendente é pelos espinhos


def test_prefere_a_area_livre_e_depois_volta_aos_espinhos(monkeypatch: pytest.MonkeyPatch) -> None:
    # Os espinhos ficam logo acima do começo, e o corredor livre, sem saída, é longo
    room = Room(
        floors=[(-120, -200, 120, 120), (-75, -800, 75, -200), (120, -60, 1100, 60), (980, -500, 1100, 60)],
        plates=row(-75, 75, -260), up_seconds=1.7, down_seconds=1.3,
    )
    result = simulate(room, monkeypatch, 45, lambda world: world.y < -500 and world.x < 200)
    assert result.y < -500 and result.x < 200
    crossed = next(i for i, (x, y) in enumerate(result.path) if x < 100 and y < -300)
    assert max(x for x, _ in result.path[:crossed]) > 850
    assert_safe(result)


def test_inimigo_do_outro_lado_adia_a_travessia_mas_nao_para_sempre(monkeypatch: pytest.MonkeyPatch) -> None:
    room = replace(SINGLE_ROW, phase=1.0)

    def stepped(world: SpikeWorld) -> bool:
        return world.on_plate()

    alone = simulate(room, monkeypatch, 20, stepped)
    watched = simulate(room, monkeypatch, 20, stepped, enemies=[(0, -520)])
    assert alone.seconds < 8
    assert alone.seconds + 2 < watched.seconds < 15


def test_contorna_as_placas_que_nunca_recolhem(monkeypatch: pytest.MonkeyPatch) -> None:
    result = simulate(FIXED_COLUMNS, monkeypatch, 30, lambda world: world.x > 1560)
    assert result.x > 1560
    assert_safe(result)


# Terceira partida: fileira abaixada o tempo todo. Intervalos, em segundos, em que alguma placa dela foi lida; no resto,
# o dragão, o nome e o corpo encobriam todas.
THIRD_RUN_READ = [
    (3.90, 5.72), (6.77, 7.68), (8.46, 8.80), (17.97, 18.05), (19.43, 20.27), (20.74, 20.82), (21.59, 22.34),
    (23.13, 23.62), (26.52, 26.61), (30.88, 31.62),
]
THIRD_RUN_WALK = [(0, -98), (-6, -169), (-28, -233), (-28, -262), (-28, -307), (19, -362), (0, -363), (-35, -367), (-34, -330)]  # de 3.5 a 7.5 s


def test_terceira_partida_cruza_a_fileira_que_ja_estava_abaixada(monkeypatch: pytest.MonkeyPatch) -> None:
    def hidden(seconds: float, distance: float) -> bool:
        return not any(begin <= seconds + 3.5 <= end for begin, end in THIRD_RUN_READ)

    room = Room(
        floors=[(-110, -900, 110, 60)], plates=row(-100, 100, -441), up_seconds=0.0, down_seconds=1000.0, hidden=hidden,
    )
    result = simulate(room, monkeypatch, 10, lambda world: world.y < -500, walk=THIRD_RUN_WALK)
    assert result.y < -500
    assert result.seconds < 4  # na partida, ele ainda esperou mais de 10 s a partir daqui


@pytest.mark.parametrize(("up_seconds", "down_seconds"), [(0.0, 1000.0), (1.7, 1.3)])
def test_sai_do_lugar_quando_algo_encobre_as_placas(
    monkeypatch: pytest.MonkeyPatch, up_seconds: float, down_seconds: float
) -> None:
    """Do ponto de espera não se lê nada, mas um pouco mais longe sim."""
    room = replace(
        SINGLE_ROW, up_seconds=up_seconds, down_seconds=down_seconds,
        hidden=lambda seconds, distance: seconds < 9 and distance < 125,
    )
    nearest: list[float] = []
    result = simulate(
        room, monkeypatch, 25, lambda world: world.y < -500,
        each=lambda world, fsm: nearest.append(world.y) if fsm.state == MicroState.WAIT_SPIKES else None,
    )
    assert result.y < -500
    assert max(nearest) - min(nearest) > 25  # recuou para ler
    assert_safe(result)


# Regras da travessia, sem simulação


class Reader:
    """Lê todas as placas no estado shown, ou nenhuma se ele for None."""

    shown: str | None = SpikeTracker.UP

    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list:
        return []

    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float:
        return 0.9 if name == self.shown else 0.2


def first_release(readings: list[tuple[float, float, str]], until: float, trap_y: float = -110) -> float | None:
    """Instante em que a travessia é liberada, com as leituras (de, até, estado) e nada no resto do tempo."""
    tracker, reader, memory = tracker_with(SpikeTrap(0, trap_y + SpikeTracker.FEET_Y)), Reader(), ExplorationMemory()
    tracker._matcher = reader
    for step in range(round(until * 20)):
        at = step / 20
        tracker._frames_to_search = 2
        reader.shown = next((state for begin, end, state in readings if begin <= at <= end), None)
        tracker.update(np.zeros((720, 1280, 3), dtype=np.uint8), memory, 100 + at)
        if tracker.blocks(UP, memory, 100 + at) is None:
            return at
    return None


DOWN_READ, UP_READ = SpikeTracker.DOWN, SpikeTracker.UP


def test_falha_curta_de_leitura_nao_zera_a_contagem() -> None:
    read = [(begin, end, DOWN_READ) for begin, end in THIRD_RUN_READ]
    released = first_release(read, 33)
    assert released is not None and released < 8


def test_falha_em_que_cabe_um_ciclo_nao_conta_como_abaixada() -> None:
    # 1.65 s é o menor tempo medido entre duas leituras abaixadas com os espinhos levantados no meio
    assert first_release([(i * 2.9, i * 2.9 + 1.2, DOWN_READ) for i in range(8)], 22) is None


def test_placa_que_nao_alterna_so_precisa_de_uma_leitura_nova() -> None:
    far = -250  # longe demais para o blocks agir
    tracker, reader, memory = tracker_with(SpikeTrap(0, far)), Reader(), ExplorationMemory()
    tracker._matcher, frame = reader, np.zeros((720, 1280, 3), dtype=np.uint8)

    def watch(state: str | None, begin: float, end: float) -> None:
        reader.shown = state
        for step in range(round(begin * 20), round(end * 20)):
            tracker._frames_to_search = 2
            tracker.update(frame, memory, 100 + step / 20)

    watch(DOWN_READ, 0, 4)
    memory.move(0, -150)
    watch(None, 4, 10)
    assert tracker.blocks(UP, memory, 110.0) is not None  # encoberta há 6 s: não se sabe
    watch(DOWN_READ, 10, 10.1)
    assert tracker.blocks(UP, memory, 110.1) is None
    tracker.finish_crossing()
    watch(UP_READ, 11, 11.1)  # alterna, afinal
    watch(None, 11.1, 13)
    watch(DOWN_READ, 13, 13.1)
    assert tracker.blocks(UP, memory, 113.1) is not None


def test_avisa_uma_vez_por_grupo_que_os_espinhos_nao_recolhem(caplog: pytest.LogCaptureFixture) -> None:
    tracker, memory = tracker_with(SpikeTrap(0, -150)), ExplorationMemory()
    tracker._matcher = Reader()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    with caplog.at_level("INFO"):
        for step in range(600):
            tracker._frames_to_search = 2
            if step % 100 == 99:  # a busca reconhece outra placa da mesma sala ou perde a que conhecia
                tracker.traps = [*tracker.traps[-1:], SpikeTrap(40 * (step // 100), -150)]
            tracker.update(frame, memory, 100 + step / 20)
    assert sum("não recolhem" in message for message in caplog.messages) == 1


def tracker_with(*traps: SpikeTrap) -> SpikeTracker:
    tracker = SpikeTracker(None)
    tracker.traps = list(traps)
    return tracker


def lowered(y: float, at: float, length: float | None = None) -> SpikeTrap:
    return SpikeTrap(0, y + SpikeTracker.FEET_Y, down_at=at, down_since=at, saw_it_lower=True, down_length=length)


def test_so_comeca_se_der_tempo_de_chegar_ao_outro_lado() -> None:
    memory = ExplorationMemory()
    strip = [lowered(-110 - 40 * i, 10.0, length=2.7) for i in range(5)]  # 200 px de placas: uns 2 s
    assert tracker_with(*strip).blocks(UP, memory, 10.1) is None
    for trap in strip:
        trap.down_at = 11.0
    assert tracker_with(*strip).blocks(UP, memory, 11.0) is not None  # o que resta não basta
    single = lowered(-110, 10.0, length=2.7)
    single.down_at = 11.0
    assert tracker_with(single).blocks(UP, memory, 11.0) is None  # para uma fileira, sobra


def test_sem_ter_medido_o_periodo_supoe_o_menor() -> None:
    memory = ExplorationMemory()
    strip = [lowered(-110 - 40 * i, 10.0) for i in range(5)]
    assert tracker_with(*strip).blocks(UP, memory, 10.1) is not None
    assert tracker_with(lowered(-110, 10.0)).blocks(UP, memory, 10.1) is None


def test_a_fileira_depois_do_vao_precisa_da_propria_liberacao() -> None:
    memory = ExplorationMemory()
    near, far = lowered(-110, 10.0), lowered(-260, 10.0)
    tracker = tracker_with(near, far)
    assert tracker.blocks(UP, memory, 10.0) is None
    memory.move(0, -175)  # no vão, com a travessia da primeira ainda valendo
    far.down_at = 10.9
    assert tracker.blocks(UP, memory, 10.9) is not None


def test_mede_o_periodo_e_reconhece_a_placa_que_nunca_recolhe() -> None:
    class Reader:
        shown = SpikeTracker.UP

        def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list:
            return []

        def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float:
            return 0.9 if name == self.shown else 0.2

    frame, memory = np.zeros((720, 1280, 3), dtype=np.uint8), ExplorationMemory()

    def watch(cycle: tuple[float, float] | None, seconds: float) -> SpikeTracker:
        tracker, reader = tracker_with(SpikeTrap(0, -150)), Reader()
        tracker._matcher = reader
        for step in range(round(seconds * 20)):
            tracker._frames_to_search = 2
            at = step / 20
            up = cycle is None or at % sum(cycle) < cycle[0]
            reader.shown = SpikeTracker.UP if up else SpikeTracker.DOWN
            tracker.update(frame, memory, 100 + at)
        return tracker

    moving = watch((3.3, 2.8), 30)
    assert not moving.traps[0].fixed
    assert moving.traps[0].down_length == pytest.approx(2.8, abs=0.1)
    assert moving.solid_boxes(frame, memory) == []
    assert not watch(None, SpikeTracker.FIXED_SECONDS - 1).traps[0].fixed
    still = watch(None, SpikeTracker.FIXED_SECONDS + 1)
    assert still.traps[0].fixed
    assert still.boxes(frame, memory) == [] and len(still.solid_boxes(frame, memory)) == 1
    memory.move(0, -145)  # os pés a 10 px dela
    assert still.blocks(UP, memory, 120.0) is None  # nada a esperar
    assert still.keep_off(UP, memory) == (0.0, 0.0)
    assert still.keep_off((1.0, 0.0), memory) == (1.0, 0.0)


def test_area_atras_de_espinhos_volta_a_valer_quando_nao_resta_mais_nada() -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    for _ in range(Trail.MIN_SIGHTINGS):
        memory.move(0, 0)
        memory.note_frontiers(np.array([0.0]), np.array([-500.0]), behind_hazard=True)
    for _ in range(Trail.MAX_RETRIES + 1):
        found = memory.route_back()
        assert found is not None and found[1]
        memory.give_up_route()
    assert memory.route_back() is None  # mas não insiste para sempre
