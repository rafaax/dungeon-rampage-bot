"""Botões de chão: o par que exige dois jogadores é ignorado, e o botão sozinho continua valendo."""

import logging

import pytest

from src.vision.odometry import ExplorationMemory
from src.vision.spikes import SpikeTracker, SpikeTrap
from src.vision.switches import SwitchTracker

STEP = 0.05
Point = tuple[float, float]

# Partida de 1:53 na Knight Fortress 1-2: instante, personagem e botões reconhecidos em cada imagem gravada, com a
# deriva da odometria. Aos 96 s ele já explorava outra área e voltou por causa do botão.
RECORDED: list[tuple[float, Point, list[Point]]] = [
    (6.1, (73, -404), [(282, -702)]),
    (6.9, (90, -496), [(-45, -686), (275, -686)]),
    (7.7, (47, -519), [(274, -667), (-46, -667)]),
    (9.3, (-60, -640), [(283, -654)]),
    (13.2, (47, -583), [(290, -679)]),
    (14.7, (-7, -568), [(-32, -678), (288, -678)]),
    (18.7, (270, -545), [(-45, -677), (275, -677)]),
    (24.2, (-25, -600), [(296, -668)]),
    (32.1, (28, -550), [(295, -658), (-25, -658)]),
    (39.1, (-41, -618), [(294, -652)]),
    (47.0, (-29, -597), [(306, -659)]),
    (57.9, (-47, -616), [(308, -658)]),
    (60.3, (94, -876), [(-25, -604), (295, -604)]),
    (61.8, (196, -847), [(283, -579), (-37, -579)]),
    (64.9, (125, -800), [(-4, -612), (316, -612)]),
    (67.3, (5, -708), [(326, -586), (6, -586)]),
    (69.7, (10, -719), [(23, -631), (343, -631)]),
    (72.9, (182, -543), [(337, -661), (17, -661)]),
    (74.5, (313, -587), [(6, -661)]),
    (80.7, (306, -617), [(-5, -685)]),
    (86.3, (60, -578), [(17, -692)]),
    (91.0, (20, -886), [(7, -640)]),
    (96.4, (202, -847), [(11, -607)]),
    (101.2, (9, -762), [(18, -658)]),
    (107.5, (9, -739), [(16, -661)]),
    (112.9, (75, -840), [(10, -628)]),
]


def at(x: float, y: float) -> ExplorationMemory:
    memory = ExplorationMemory()
    memory.move(x, y)
    return memory


def tracker_with(*searches: list[Point]) -> SwitchTracker:
    tracker = SwitchTracker(None)
    for found in searches:
        tracker.observe(found)
    return tracker


def ring(x: float, y: float) -> list[SpikeTrap]:
    """Cercado de 5x5 placas, como o da gravação."""
    return [
        SpikeTrap(x + 40 * col, y + 40 * row)
        for col in range(-2, 3) for row in range(-2, 3) if max(abs(col), abs(row)) == 2
    ]


def test_par_visto_no_mesmo_frame(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    both = [(-160.0, -100.0), (160.0, -100.0)]
    tracker = tracker_with(both)
    assert tracker.target(at(0, 0)) is None  # ainda não confirmado: não vai a nenhum dos dois
    for _ in range(20):
        tracker.observe(both)
        assert tracker.target(at(0, 0)) is None
    assert all(switch.paired for switch in tracker.switches)
    assert sum("dois botões" in record.message for record in caplog.records) == 1


def test_par_visto_em_frames_diferentes() -> None:
    left, right = (-160.0, -100.0), (160.0, -100.0)
    tracker = tracker_with([left], [left])
    assert tracker.target(at(-100, 0)) is not None  # até aqui é um botão sozinho
    for _ in range(10):
        tracker.observe([])  # encoberto
    tracker.observe([(right[0] + 30, right[1] + 20)])  # com a deriva do caminho
    tracker.observe([(right[0] + 30, right[1] + 20)])
    assert [switch.paired for switch in tracker.switches] == [True, True]
    assert tracker.target(at(100, 0)) is None


def test_par_vertical_de_outra_sala() -> None:
    """Em prints de outra partida, os dois ficam um acima do outro, a 120 px."""
    both = [(281.0, 66.0), (281.0, 186.0)]
    tracker = tracker_with(both, both)
    assert len(tracker.switches) == 2
    assert tracker.target(at(0, 0)) is None


def test_a_deriva_nao_cria_um_segundo_botao() -> None:
    tracker = tracker_with([(0.0, 0.0)], [(0.0, 0.0)])
    for drift in range(0, 400, 50):
        tracker.observe([(drift, drift / 2)])
    assert len(tracker.switches) == 1
    assert tracker.target(at(300, 150)) is not None


def test_botoes_de_salas_diferentes_nao_formam_par() -> None:
    far = [(0.0, 0.0), (600.0, 0.0)]
    tracker = tracker_with(far, far)
    assert not any(switch.paired for switch in tracker.switches)


def test_falso_positivo_isolado_nao_vira_segundo_botao() -> None:
    real, noise = (200.0, 0.0), (-100.0, 0.0)
    tracker = tracker_with([real], [real, noise], *[[real]] * SwitchTracker.MAX_MISSES)
    assert len(tracker.switches) == 1
    assert tracker.target(at(0, 0)) is tracker.switches[0]
    # Outro engano no mesmo lugar, muito depois, também não soma com o primeiro
    tracker.observe([real, noise])
    assert tracker.target(at(0, 0)) is not None


def test_botao_sozinho_conta_como_pisado_uma_vez_so() -> None:
    tracker = tracker_with([(200.0, 0.0)], [(200.0, 0.0)])
    switch = tracker.target(at(0, 0))
    assert switch is not None
    assert tracker.pursue(switch, at(0, 0), now=10.0)
    assert not tracker.pursue(switch, at(195, -25), now=12.0)  # os pés ficam 25 px abaixo do centro
    tracker.observe([(200.0, 0.0)])
    assert tracker.target(at(0, 0)) is None


@pytest.mark.parametrize(("walking", "pause"), [(1.0, 0.0), (0.5, 3.0), (0.0, 30.0)])
def test_o_limite_de_tempo_sobrevive_a_interrupcoes(walking: float, pause: float) -> None:
    """walking segundos seguidos indo até ele, pause segundos em outra coisa, e assim por diante."""
    tracker = tracker_with([(200.0, 0.0)], [(200.0, 0.0)])
    now, pursued = 10.0, 0.0
    for _ in range(100):
        for _ in range(round(walking / STEP) + 1):
            switch = tracker.target(at(0, 0))
            if switch is None or not tracker.pursue(switch, at(0, 0), now):
                assert pursued <= SwitchTracker.MAX_PURSUIT_SECONDS + 1
                assert tracker.target(at(0, 0)) is None
                return
            now += STEP
            pursued += STEP
        now += pause
        tracker.observe([(200.0, 0.0)])
    pytest.fail("nunca desistiu do botão")


def test_cercado_so_com_placas_que_nunca_recolheram() -> None:
    both = [(-160.0, 0.0), (160.0, 0.0)]
    tracker = tracker_with(both, both)
    spikes = SpikeTracker(None)
    spikes.traps = ring(0, 0)
    spikes.traps[3].down_since = 5.0
    tracker.find_cages(spikes)
    assert tracker.cages() == []
    spikes.traps = [SpikeTrap(x, 0.0) for x in (-40.0, 0.0, 40.0)]  # uma fileira não cerca nada
    tracker.find_cages(spikes)
    assert tracker.cages() == []
    spikes.traps = ring(0, 0)
    tracker.find_cages(spikes)
    assert tracker.cages() == [(-104, -100, 104, 100)]


def test_uma_placa_fora_do_lugar_nao_aumenta_o_cercado() -> None:
    both = [(-160.0, 0.0), (160.0, 0.0)]
    tracker = tracker_with(both, both)
    spikes = SpikeTracker(None)
    for extra in ([], [], [SpikeTrap(0.0, 110.0)], []):
        spikes.traps = ring(0, 0) + extra
        tracker.find_cages(spikes)
    assert tracker.cages() == [(-104, -100, 104, 100)]


def test_cercado_vira_parede_e_acompanha_a_deriva() -> None:
    both = [(-160.0, 0.0), (160.0, 0.0)]
    tracker = tracker_with(both, both)
    spikes = SpikeTracker(None)
    spikes.seal(tracker.in_cage)
    spikes.traps = ring(0, 0)
    memory = at(0, 180)  # logo abaixo dele
    assert spikes.blocks((0.0, -1.0), memory, 10.0) is not None
    tracker.find_cages(spikes)
    assert spikes.blocks((0.0, -1.0), memory, 10.0) is None  # nada a esperar
    tracker.observe([(-130.0, 20.0), (190.0, 20.0)])
    assert tracker.cages() == [(-74, -80, 134, 120)]
    near = at(30, 105)
    assert tracker.keep_out((0.0, -1.0), near) == (0.0, 0.0)
    assert tracker.keep_out((0.7, -0.7), near) == (0.7, 0.0)  # desliza rente a ele
    assert tracker.keep_out((0.0, 1.0), near) == (0.0, 1.0)


def test_ignora_os_botoes_com_as_posicoes_da_partida_gravada() -> None:
    tracker = SwitchTracker(None)
    aimed = []
    for t, (x, y), found in RECORDED:
        tracker.observe([(float(a), float(b)) for a, b in found])
        if tracker.target(at(x, y)) is not None:
            aimed.append(t)
    assert len(tracker.switches) == 2
    assert all(switch.paired for switch in tracker.switches)
    assert [t for t in aimed if t > 7.7] == []
