"""Gatilhos, limites e conteúdo do gravador de travamentos."""

from pathlib import Path
import cv2
import numpy as np
import pytest

from src.fsm.states import MicroState
from src.tools.stuck_recorder import StuckRecorder, StuckSnapshot, render_snapshot
from src.vision.detector import Detection
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.overlay import DETECTION_COLORS, DIRECTION_COLOR, PATH_COLOR
from tests.scenes import L_WALL, make_frame

HUD = HudState(hp_ratio=0.8, mana_ratio=0.5, rampage_ratio=0.2, rampage_ready=False)
DT = 0.05


def make_snapshot(state: MicroState = MicroState.EXPLORE) -> StuckSnapshot:
    nav, frame = VisualNavigator(), make_frame(L_WALL)
    mask = nav.build_obstacle_mask(frame)
    grid, memory = nav.build_grid(mask), ExplorationMemory()
    memory.move(0, 0)
    return StuckSnapshot(
        frame=frame,
        state=state,
        hud=HUD,
        detections=[Detection("enemy", 0.9, 1080, 340, 1120, 380)],
        rays=nav.scan(mask),
        grid=grid,
        path=nav.plan_to(grid, (1100 / 1280, 0.5)),
        memory=memory,
        direction=(0.0, -1.0),
    )


class Run:
    """Alimenta o gravador frame a frame com relógio próprio."""

    def __init__(self, recorder: StuckRecorder) -> None:
        self.recorder = recorder
        self.now = 100.0
        self.saved: list[Path] = []

    def frame(self, snapshot: StuckSnapshot, unstuck: bool = False, dt: float = DT) -> Path | None:
        self.now += dt
        if unstuck:
            self.recorder.note_unstuck(self.now)
        path = self.recorder.observe(snapshot, self.now)
        if path is not None:
            self.saved.append(path)
        return path

    def hold(self, snapshot: StuckSnapshot, seconds: float, step: tuple[float, float] = (0.0, 0.0)) -> None:
        for _ in range(round(seconds / DT)):
            snapshot.memory.move(*step)
            self.frame(snapshot)


@pytest.fixture
def run() -> Run:
    return Run(StuckRecorder())


@pytest.mark.parametrize(
    "state", [MicroState.CHASE, MicroState.EXPLORE, MicroState.STEP_ON_SWITCH, MicroState.UNSTUCK]
)
def test_grava_apos_quatro_segundos_sem_progresso(run: Run, stuck_dir: Path, state: MicroState) -> None:
    snapshot = make_snapshot(state)
    run.hold(snapshot, 3.9)
    assert not run.saved
    run.hold(snapshot, 0.3)
    assert len(run.saved) == 1
    assert run.saved[0].parent == stuck_dir
    assert run.saved[0].name.startswith("stuck_") and run.saved[0].name.endswith(f"_{state.name}.jpg")


@pytest.mark.parametrize("state", [MicroState.COMBAT, MicroState.RETREAT_AND_HEAL, MicroState.COLLECT_LOOT])
def test_parado_em_outros_estados_nao_e_travamento(run: Run, state: MicroState) -> None:
    run.hold(make_snapshot(state), 8.0)
    assert not run.saved


def test_combate_reinicia_a_contagem(run: Run) -> None:
    snapshot = make_snapshot()
    run.hold(snapshot, 3.0)
    run.hold(make_snapshot(MicroState.COMBAT), 1.0)
    run.hold(snapshot, 3.0)
    assert not run.saved


def test_andar_de_verdade_nao_grava(run: Run) -> None:
    run.hold(make_snapshot(), 12.0, step=(5.0, 0.0))
    assert not run.saved


def test_ir_e_voltar_no_mesmo_lugar_grava(run: Run) -> None:
    snapshot = make_snapshot()
    for i in range(10):
        run.hold(snapshot, 0.5, step=(5.0 if i % 2 else -5.0, 0.0))
    assert len(run.saved) == 1


def test_pausa_entre_frames_nao_conta(run: Run) -> None:
    snapshot = make_snapshot()
    run.hold(snapshot, 2.0)
    assert run.frame(snapshot, dt=30.0) is None  # jogo sem foco
    run.hold(snapshot, 3.0)
    assert not run.saved


def test_grava_no_segundo_unstuck_em_oito_segundos(run: Run) -> None:
    combat = make_snapshot(MicroState.COMBAT)  # isola este gatilho do tempo sem progresso
    assert run.frame(combat, unstuck=True) is None
    run.hold(combat, 7.0)
    assert run.frame(combat, unstuck=True) is not None


def test_unstuck_espacado_nao_grava(run: Run) -> None:
    combat = make_snapshot(MicroState.COMBAT)
    for _ in range(4):
        assert run.frame(combat, unstuck=True) is None
        run.hold(combat, 8.5)
    assert not run.saved


def test_intervalo_minimo_entre_snapshots(run: Run) -> None:
    snapshot = make_snapshot()
    run.hold(snapshot, 4.2)
    assert len(run.saved) == 1
    # Os dois gatilhos disputam o mesmo intervalo
    run.frame(snapshot, unstuck=True)
    run.frame(snapshot, unstuck=True)
    run.hold(snapshot, 9.0)
    assert len(run.saved) == 1
    run.hold(snapshot, 1.5)
    assert len(run.saved) == 2


def test_mantem_so_os_arquivos_mais_recentes(stuck_dir: Path) -> None:
    stuck_dir.mkdir()
    old = [stuck_dir / f"stuck_20200101_0000{i:02d}_000000_CHASE.jpg" for i in range(6)]
    other = stuck_dir / "anotacoes.txt"
    for path in [*old, other]:
        path.touch()
    run = Run(StuckRecorder(max_files=3))
    run.hold(make_snapshot(), 4.2)
    assert sorted(stuck_dir.glob("*.jpg")) == [*old[-2:], run.saved[0]]
    assert other.exists()


def test_reset_descarta_o_historico_da_fase(run: Run) -> None:
    snapshot, combat = make_snapshot(), make_snapshot(MicroState.COMBAT)
    run.hold(snapshot, 3.5)
    run.frame(snapshot, unstuck=True)
    run.recorder.reset()
    run.hold(snapshot, 3.5)
    assert run.frame(combat, unstuck=True) is None
    assert not run.saved


def test_reset_preserva_o_intervalo_minimo(run: Run) -> None:
    snapshot = make_snapshot()
    run.hold(snapshot, 4.2)
    run.recorder.reset()
    run.hold(snapshot, 5.0)
    assert len(run.saved) == 1


def test_desligado_nao_grava(stuck_dir: Path) -> None:
    run = Run(StuckRecorder(enabled=False))
    run.hold(make_snapshot(), 6.0)
    run.frame(make_snapshot(), unstuck=True)
    run.frame(make_snapshot(), unstuck=True)
    assert not stuck_dir.exists()


def test_falha_de_gravacao_nao_interrompe_o_bot(tmp_path: Path) -> None:
    blocked = tmp_path / "arquivo"
    blocked.touch()  # um arquivo no lugar da pasta impede o mkdir
    run = Run(StuckRecorder(directory=blocked))
    run.hold(make_snapshot(), 6.0)
    assert not run.saved


def test_snapshot_mostra_caminho_direcao_e_deteccoes(run: Run) -> None:
    snapshot = make_snapshot()
    original = snapshot.frame.copy()
    canvas = render_snapshot(snapshot, "teste")
    for color in (PATH_COLOR, DIRECTION_COLOR, DETECTION_COLORS["enemy"]):
        assert (canvas == color).all(axis=2).any()
    blue, green, red = (int(c) for c in canvas[250, 600])  # chão ao redor do personagem, já visitado
    assert blue > green > red
    assert np.array_equal(snapshot.frame, original)

    run.hold(snapshot, 4.2)
    image = cv2.imdecode(np.frombuffer(run.saved[0].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape == original.shape


def test_grava_quem_explora_em_circulos_sem_area_nova(run: Run) -> None:
    snapshot = make_snapshot()
    lap = [(12.0, 0.0), (0.0, 12.0), (-12.0, 0.0), (0.0, -12.0)]
    # As primeiras voltas descobrem a área; as seguintes passam só pelo que já foi visitado
    for _ in range(4):
        for step in lap:
            run.hold(snapshot, 1.0, step)
    assert not run.saved
    for _ in range(5):
        for step in lap:
            run.hold(snapshot, 1.0, step)
    assert run.saved
