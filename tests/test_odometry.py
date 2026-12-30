import cv2
import numpy as np
import pytest

from src.vision import stuck
from src.vision.odometry import CameraShift, ExplorationMemory, VisualOdometry
from src.vision.stuck import StuckDetector
from tests.scenes import camera_view, make_world


@pytest.fixture(scope="module")
def world() -> np.ndarray:
    return make_world()


def position(odometry: VisualOdometry) -> tuple[float, float]:
    return odometry.memory.world_x, odometry.memory.world_y


def visits(memory: ExplorationMemory, x: float, y: float) -> int:
    """Visitas em um ponto do mapa, em coordenadas globais."""
    return int(memory.visits_at(np.array([x - memory.world_x]), np.array([y - memory.world_y]))[0])


@pytest.mark.parametrize("step", [(24, 0), (-24, 0), (0, 24), (0, -24), (18, -18)])
def test_acumula_deslocamento_do_personagem(world: np.ndarray, step: tuple[int, int]) -> None:
    odometry = VisualOdometry()
    for i in range(21):
        odometry.update(camera_view(world, step[0] * i, step[1] * i))
    assert position(odometry) == pytest.approx((step[0] * 20, step[1] * 20), abs=25)


def test_personagem_fixo_no_centro_nao_encolhe_o_deslocamento(world: np.ndarray) -> None:
    # Chão de baixo contraste, onde o personagem é o detalhe mais forte da tela
    floor = (200 + world.astype(np.float32) * 0.15).astype(np.uint8)
    odometry = VisualOdometry()
    for i in range(41):
        frame = camera_view(floor, 12 * i, 0)
        cv2.circle(frame, (640, 360), 30, (30, 30, 160), -1)
        odometry.update(frame)
    assert position(odometry) == pytest.approx((480, 0), abs=72)  # sem o buraco: metade


def test_ida_e_volta_retorna_a_origem(world: np.ndarray) -> None:
    odometry = VisualOdometry()
    for x in [*range(0, 401, 20), *range(400, -1, -20)]:
        odometry.update(camera_view(world, x, 0))
    assert position(odometry) == pytest.approx((0, 0), abs=10)


def test_posicao_independe_da_resolucao_capturada(world: np.ndarray) -> None:
    odometry = VisualOdometry()
    for i in range(11):
        odometry.update(cv2.resize(camera_view(world, 30 * i, 0), (1920, 1080)))
    assert position(odometry) == pytest.approx((300, 0), abs=20)


def test_animacao_local_com_camera_parada_nao_acumula(world: np.ndarray) -> None:
    odometry = VisualOdometry()
    rng = np.random.default_rng(1)
    noises = [rng.integers(-6, 7, (720, 1280, 3), dtype=np.int16) for _ in range(3)]
    for i in range(40):
        frame = camera_view(world, 0, 0)
        # Pet voando em volta do personagem e ruído de captura
        x, y = int(640 + 120 * np.cos(i / 3)), int(360 + 90 * np.sin(i / 3))
        cv2.circle(frame, (x, y), 45, (40, 200, 60), -1)
        noisy = frame.astype(np.int16) + noises[i % 3]
        odometry.update(np.clip(noisy, 0, 255).astype(np.uint8))
    assert position(odometry) == pytest.approx((0, 0), abs=3)


def test_troca_de_cena_nao_move(world: np.ndarray) -> None:
    odometry = VisualOdometry()
    odometry.update(camera_view(world, 0, 0))
    odometry.update(cv2.flip(camera_view(world, 700, 700), -1))  # cena sem relação com a anterior
    odometry.update(np.zeros((720, 1280, 3), dtype=np.uint8))  # tela de carregamento
    odometry.update(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert position(odometry) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("shift", "accepted"),
    [
        (CameraShift(2.0, 0.0, 0.9), True),
        (CameraShift(0.1, 0.1, 0.99), False),  # ruído de câmera parada
        (CameraShift(2.0, 0.0, 0.24), False),  # correlação fraca
        (CameraShift(40.0, 0.0, 0.9), False),  # salto absurdo
        (CameraShift(float("nan"), 0.0, float("nan")), False),
        (None, False),
    ],
)
def test_filtro_de_medidas(monkeypatch: pytest.MonkeyPatch, shift: CameraShift | None, accepted: bool) -> None:
    odometry = VisualOdometry()
    monkeypatch.setattr(odometry.tracker, "update", lambda frame: shift)
    assert odometry.update(np.zeros((720, 1280, 3), dtype=np.uint8)) is shift
    # O cenário foi para a direita, então o personagem andou para a esquerda
    assert (odometry.memory.world_x < 0) == accepted
    assert odometry.memory.world_y == 0


def test_visitas_contam_passagens_e_nao_frames() -> None:
    memory = ExplorationMemory()
    for _ in range(200):
        memory.move(0, 0)  # parado em combate
    assert visits(memory, 0, 0) == 1

    for _ in range(80):
        memory.move(10, 0)
    assert visits(memory, 0, 0) == 1
    assert visits(memory, 400, 0) == 1
    assert visits(memory, 400, 500) == 0  # fora do raio ao redor do trajeto

    for _ in range(80):
        memory.move(-10, 0)
    assert visits(memory, 0, 0) == 2


def test_fora_do_mapa_conta_como_inexplorado() -> None:
    memory = ExplorationMemory()
    memory.move(1e6, -1e6)
    assert visits(memory, 1e6, -1e6) == 0


def test_destino_que_trava_repetidamente_vale_como_visitado() -> None:
    memory = ExplorationMemory()
    memory.move(0, 0)
    memory.report_failure(600, 0)
    assert visits(memory, 600, 0) == 0
    memory.report_failure(600, 0)
    assert visits(memory, 600, 0) == 1


def test_reset_limpa_posicao_visitas_e_frame_anterior(world: np.ndarray) -> None:
    odometry = VisualOdometry()
    for i in range(11):
        odometry.update(camera_view(world, 30 * i, 0))
    odometry.memory.report_failure(600, 0)
    odometry.memory.report_failure(600, 0)
    odometry.reset()

    assert position(odometry) == (0.0, 0.0)
    offsets = np.arange(-1200.0, 1200.0, 40.0)
    assert not odometry.memory.visits_at(offsets, np.zeros_like(offsets)).any()
    assert odometry.update(camera_view(world, 0, 0)) is None


def test_travamento_usa_o_deslocamento_da_odometria(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(stuck.time, "monotonic", lambda: now[0])
    detector = StuckDetector(timeout_seconds=0.5, min_camera_shift=0.35)
    still, walking = CameraShift(0.05, 0.0, 0.99), CameraShift(1.5, 0.0, 0.9)

    assert not detector.update(None, True)
    assert not detector.update(still, True)
    now[0] += 0.6
    assert detector.update(still, True)
    assert not detector.update(walking, True)  # voltou a andar
    assert not detector.update(still, True)
    now[0] += 0.6
    assert not detector.update(still, False)  # parado de propósito
    assert not detector.update(still, True)
