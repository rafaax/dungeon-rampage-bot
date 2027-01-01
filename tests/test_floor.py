import cv2
import numpy as np
import pytest

from src.vision.floor import FLOOR, WALL, FloorReader, load_segmenter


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


def _classes(*areas: tuple[tuple[int, int, int, int], int], base: int = FLOOR) -> np.ndarray:
    """Classes da faixa jogável, com áreas em pixels da tela 1280x720."""
    screen = np.full((720, 1280), base, np.uint8)
    for (x1, y1, x2, y2), value in areas:
        screen[y1:y2, x1:x2] = value
    return cv2.resize(screen[80:640], (320, 144), interpolation=cv2.INTER_NEAREST)

BUSY_FRAME = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)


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
