import math

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.floor import EXIT_GATE, FLOOR, SPIKES, WALL, FloorReader, load_segmenter
from src.vision.hud import HudState
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from src.vision.spikes import SpikeTracker, SpikeTrap

SIZE = (1280, 720)


class FakeSegmenter:
    def __init__(self, classes: np.ndarray) -> None:
        self.classes = classes
        self.calls = 0

    def predict(self, frame: np.ndarray) -> np.ndarray:
        self.calls += 1
        return self.classes


class BrokenSegmenter(FakeSegmenter):
    def predict(self, frame: np.ndarray) -> np.ndarray:
        self.calls += 1
        raise RuntimeError("sem memória na GPU")


class NoDetections:
    def detect(self, frame: np.ndarray) -> list:
        return []


def _classes(*areas: tuple[tuple[int, int, int, int], int], base: int = FLOOR) -> np.ndarray:
    """Classes da faixa jogável, com áreas em pixels da tela 1280x720."""
    screen = np.full((720, 1280), base, np.uint8)
    for (x1, y1, x2, y2), value in areas:
        screen[y1:y2, x1:x2] = value
    return cv2.resize(screen[80:640], (320, 144), interpolation=cv2.INTER_NEAREST)


def _grid(classes: np.ndarray, passages=()):
    navigator = VisualNavigator()
    return navigator, navigator.build_grid(navigator.build_floor_mask(classes, SIZE, passages))


def _fsm(segmenter: FakeSegmenter | None) -> MicroFSM:
    config = load_config()
    config["stuck_recorder"]["enabled"] = config["frame_collector"]["enabled"] = False
    controller = InputController(config["controls"], dry_run=True)
    return MicroFSM(config, NoDetections(), controller, floor_segmenter=segmenter)  # type: ignore[arg-type]


HUD = HudState(1.0, 1.0, 0.0, False)
BUSY_FRAME = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)


def test_wall_from_the_model_blocks_the_path() -> None:
    navigator, grid = _grid(_classes(((800, 80, 860, 640), WALL)))
    assert navigator.plan_to(grid, (0.9, 0.5)) is None
    assert navigator.plan_to(grid, (0.1, 0.5)) is not None


def test_grid_is_raised_from_the_feet_to_the_torso() -> None:
    """Um muro que começa logo abaixo dos pés não pode subir até o personagem nem se afastar dele."""
    _, grid = _grid(_classes(((0, 465, 1280, 640), WALL)))
    rows = np.nonzero(grid.walls[4:32, 10])[0] + 4
    assert rows[0] == (465 - 25) // 20


def test_specks_are_ignored_and_pillars_are_not() -> None:
    _, grid = _grid(_classes(((300, 300, 312, 308), WALL), ((900, 300, 960, 400), WALL)))
    assert not grid.walls[:, 14:17][5:30].any()
    assert grid.walls[15, 46]


def test_exit_gate_is_a_wall_for_exploration() -> None:
    _, grid = _grid(_classes(((800, 200, 1000, 300), EXIT_GATE)))
    assert grid.walls[11, 45]


def test_passages_stay_open_over_the_model() -> None:
    wall = ((800, 80, 860, 640), WALL)
    navigator, grid = _grid(_classes(wall), passages=[(780, 300, 880, 420)])
    assert navigator.plan_to(grid, (0.9, 0.5)) is not None


def test_spikes_seen_only_by_the_model_are_hazards() -> None:
    navigator, grid = _grid(_classes(((800, 300, 900, 400), SPIKES)))
    navigator.mark_spike_cells(grid, _classes(((800, 300, 900, 400), SPIKES)))
    assert grid.hazard[15, 42] and not grid.walls[15, 42]
    assert not grid.hazard[15, 30]


def test_known_plates_are_raised_with_the_floor() -> None:
    navigator = VisualNavigator()
    frame = np.zeros((720, 1280, 3), np.uint8)
    _, grid = navigator.grid_for(frame, [], [], [(800, 300, 848, 340)], _classes())
    rows = np.nonzero(grid.hazard[:, 41])[0]
    assert rows[0] == (300 - 25) // 20 and rows[-1] < 340 // 20


def test_reader_rejects_a_frame_without_floor_at_the_feet() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert FloorReader(FakeSegmenter(_classes(base=WALL))).read(frame) is None
    assert FloorReader(FakeSegmenter(_classes())).read(frame) is not None
    assert FloorReader(None).read(frame) is None


def test_reader_moves_the_last_reading_between_model_frames() -> None:
    segmenter = FakeSegmenter(_classes(((800, 80, 860, 640), WALL)))
    reader = FloorReader(segmenter)
    first = reader.read(BUSY_FRAME, (0.0, 0.0))
    second = reader.read(BUSY_FRAME, (40.0, 0.0))  # andou para a direita: o muro chega mais perto
    assert segmenter.calls == 1
    assert np.nonzero(first[70] == WALL)[0][0] - np.nonzero(second[70] == WALL)[0][0] == 10
    reader.read(BUSY_FRAME, (40.0, 0.0))
    assert segmenter.calls == 2


def test_reader_does_not_reuse_a_reading_after_reset() -> None:
    segmenter = FakeSegmenter(_classes())
    reader = FloorReader(segmenter)
    reader.read(BUSY_FRAME, (0.0, 0.0))
    reader.reset()
    reader.read(BUSY_FRAME, (0.0, 0.0))
    assert segmenter.calls == 2


def test_feet_hidden_by_the_wall_below_still_reach_the_floor() -> None:
    classes = _classes(((0, 340, 1280, 640), WALL))
    assert FloorReader(FakeSegmenter(classes)).read(BUSY_FRAME) is not None
    navigator, grid = _grid(classes)
    assert navigator.plan_to(grid, (0.5, 0.2)) is not None
    assert navigator.plan_to(grid, (0.5, 0.8)) is None


def test_reader_gives_up_after_an_error() -> None:
    segmenter = BrokenSegmenter(_classes())
    reader = FloorReader(segmenter)
    assert reader.read(BUSY_FRAME) is None and reader.read(BUSY_FRAME) is None
    assert segmenter.calls == 1


@pytest.mark.parametrize("settings", [None, {"enabled": False}, {"enabled": True, "path": "nao_existe.pt"}])
def test_bot_runs_without_the_model(settings, tmp_path) -> None:
    assert load_segmenter({"floor_model": settings}, tmp_path) is None


def test_corrupted_model_does_not_stop_the_bot(tmp_path) -> None:
    (tmp_path / "floor.pt").write_bytes(b"lixo")
    assert load_segmenter({"floor_model": {"enabled": True, "path": "floor.pt"}}, tmp_path) is None


def test_fsm_follows_the_model_instead_of_the_drawing() -> None:
    """O desenho é só ruído, que os contornos leem como parede. O modelo diz que há chão até a direita."""
    corridor = _classes(((560, 330, 1280, 460), FLOOR), base=WALL)
    fsm = _fsm(FakeSegmenter(corridor))
    fsm.step(BUSY_FRAME, HUD)
    assert fsm.controller.direction[0] > 0.9 and math.isclose(fsm.controller.direction[1], 0.0, abs_tol=0.1)


def test_fsm_uses_the_contours_when_the_model_is_lost() -> None:
    lost = _fsm(FakeSegmenter(_classes(base=WALL)))
    plain = _fsm(None)
    for fsm in (lost, plain):
        for _ in range(3):
            fsm.step(BUSY_FRAME, HUD)
    assert lost.controller.direction == plain.controller.direction


def _plates_on_screen(*centers: int) -> np.ndarray:
    return _classes(*(((x - 20, 180, x + 20, 220), SPIKES) for x in centers))


def _tracker(*centers: int) -> SpikeTracker:
    tracker = SpikeTracker(None)
    tracker.traps = [SpikeTrap(x - 640, 200 - 360) for x in centers]
    return tracker


def test_plate_seen_only_by_the_model_joins_the_row() -> None:
    """No teste ao vivo, a placa encostada no pilar não era reconhecida, e o bot tentava passar por ela."""
    memory, tracker = ExplorationMemory(), _tracker(800, 840)
    tracker.complete_rows(_plates_on_screen(800, 840, 880, 920), memory)
    assert sorted(round(t.x + 640) for t in tracker.traps) == [800, 840, 880, 920]
    assert tracker.blocks((0.0, -1.0), ExplorationMemory(), 0.0) is None  # fora do caminho de quem sobe no centro


class RowReader:
    """Lê só as placas que o teste diz, pela posição na tela."""

    def __init__(self, states: dict[int, str]) -> None:
        self.states = states

    def find_all(self, frame, name, threshold) -> list:
        return []

    def score_near(self, frame, name, center, radius) -> float:
        return 0.7 if self.states.get(round(center[0])) == name else 0.3


def test_covered_plate_follows_the_ones_touching_it() -> None:
    """De perto, o nome do personagem cobre as placas da frente e só a da ponta continua legível."""
    memory, tracker = ExplorationMemory(), _tracker(800, 840, 880, 1100)
    tracker._matcher = RowReader({880: SpikeTracker.DOWN})
    tracker._frames_to_search = 100
    for step in range(33):
        tracker.update(BUSY_FRAME, memory, now=step * 0.1)
    by_x = {round(t.x + 640): t for t in tracker.traps}
    assert tracker._can_cross(by_x[800], now=3.2)
    tracker._crossing_until = -math.inf
    assert not tracker._can_cross(by_x[1100], now=3.2)  # de outra fileira


def test_one_raised_plate_stops_the_whole_row() -> None:
    memory, tracker = ExplorationMemory(), _tracker(800, 840)
    tracker._matcher = RowReader({800: SpikeTracker.UP, 840: SpikeTracker.DOWN})
    tracker._frames_to_search = 100
    for step in range(40):
        tracker.update(BUSY_FRAME, memory, now=step * 0.1)
    assert not any(tracker._can_cross(trap, now=3.9) for trap in tracker.traps)


def test_deduced_plate_disappears_when_the_model_stops_seeing_it() -> None:
    memory, tracker = ExplorationMemory(), _tracker(800)
    tracker.complete_rows(_plates_on_screen(800, 840), memory)
    for _ in range(tracker.MAX_MISSES):
        tracker.complete_rows(_plates_on_screen(800), memory)
    assert len(tracker.traps) == 1


def test_plates_just_beyond_the_border_are_still_a_hazard() -> None:
    _, grid = _grid(_classes())
    VisualNavigator.mark_hazards(grid, [(800, 30, 848, 70)], SIZE)
    assert grid.hazard[4, 41] and not grid.hazard[4, 30] and not grid.hazard[5, 41]


def test_waiting_for_spikes_does_not_flood_the_log(caplog) -> None:
    fsm = _fsm(None)
    trail = fsm.odometry.memory.trail
    fsm._explored_at = 100.0
    caplog.set_level("INFO")
    trail.target, trail.remaining = (0, True), 62.0
    fsm._check_backtrack(100.0)
    fsm._walk = lambda direction, now: setattr(fsm, "state", MicroState.WAIT_SPIKES) or False
    fsm.navigator.plan_explore = lambda *args, **kwargs: None
    for _ in range(20):
        fsm.step(BUSY_FRAME, HUD)
    assert sum("Voltando" in record.message for record in caplog.records) <= 2


def test_crossing_survives_a_short_loss_of_the_path() -> None:
    navigator, grid = _grid(_classes(((0, 80, 1280, 300), WALL)))
    memory = ExplorationMemory()
    memory.trail.crossing = (0.0, -250.0)
    for _ in range(navigator.MAX_CROSSING_LOST):
        assert navigator._keep_crossing(grid, memory) is None
    assert memory.trail.crossing is not None
    navigator._keep_crossing(grid, memory)
    assert memory.trail.crossing is None


def test_crossing_never_ends_on_top_of_the_plates() -> None:
    """O destino, escolhido de longe, caía na própria fileira, e ele parava em cima dos espinhos."""
    navigator, grid = _grid(_classes())
    VisualNavigator.mark_hazards(grid, [(560, 340, 720, 380)], SIZE)
    memory = ExplorationMemory()
    memory.trail.crossing, memory.trail.crossing_from = (0.0, 0.0), (0.0, 150.0)
    path = navigator._keep_crossing(grid, memory)
    assert path is not None and path.direction != (0.0, 0.0)
    assert not grid.hazard[path.goal[1], path.goal[0]]
