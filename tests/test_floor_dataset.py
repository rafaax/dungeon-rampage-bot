import json

import cv2
import numpy as np
import pytest

from src.tools.floor_annotator import Annotator, MaskEditor, ordered_names
from src.tools.floor_dataset import (
    FLOOR, IGNORE, KNIGHT, TOP, WALL, FloorColors, Sample, draft_floor, fill_from_nearest, load_samples,
    pick_varied, similarity, trail_seeds, write_png,
)

CREAM, BROWN, ORANGE = (215, 245, 255), (20, 60, 90), (70, 150, 230)


def _room() -> np.ndarray:
    """Sala creme contornada de marrom, com um fundo laranja em volta."""
    image = np.full((720, 1280, 3), ORANGE, np.uint8)
    cv2.rectangle(image, (340, 160), (940, 560), CREAM, -1)
    cv2.rectangle(image, (340, 160), (940, 560), BROWN, 6)
    return image


def _colors(image: np.ndarray) -> FloorColors:
    colors = FloorColors()
    colors.learn(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), np.ones(image.shape[:2], bool))
    colors.finish()
    return colors


def _texture(seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(0, 255, (30, 60), np.uint8)
    return cv2.resize(noise, (320, 160), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def test_draft_covers_the_room_and_nothing_outside() -> None:
    image = _room()
    floor = draft_floor(image, _colors(image), np.zeros(image.shape[:2], bool), [(640, 385)])
    assert floor[300, 500] and floor[200, 900]
    assert not floor[300, 200] and not floor[620, 640]


def test_draft_fills_small_marks_but_not_a_pillar() -> None:
    image = _room()
    colors = _colors(image)  # a cor do chão vem de várias imagens do bioma, não da que tem o pilar
    cv2.circle(image, (500, 300), 10, BROWN, -1)
    cv2.rectangle(image, (740, 260), (830, 400), BROWN, -1)
    floor = draft_floor(image, colors, np.zeros(image.shape[:2], bool), [(640, 385)])
    assert floor[300, 500]
    assert not floor[330, 785]


def test_hidden_area_takes_the_nearest_visible_class() -> None:
    labels = np.zeros((20, 40), np.uint8)
    labels[:, :20] = 1
    hidden = np.zeros_like(labels, bool)
    hidden[5:15, 10:30] = True
    labels[hidden] = 7
    filled = fill_from_nearest(labels, hidden)
    assert filled[10, 12] == 1 and filled[10, 28] == 0


def test_similarity_ignores_what_never_leaves_the_screen() -> None:
    a, b = _texture(1)[45:115, 80:240].copy(), _texture(2)[45:115, 80:240].copy()
    a[25:45, 70:90] = b[25:45, 70:90] = 255  # o personagem, sempre no centro
    assert similarity(a, b) == 0.0
    assert similarity(a, a) == pytest.approx(1.0, abs=0.02)


def test_similarity_follows_the_camera() -> None:
    world = _texture(3)
    assert similarity(world[45:115, 80:240], world[45:115, 96:256]) == pytest.approx(0.9, abs=0.03)


def test_pick_varied_skips_repeated_scenes() -> None:
    a, b = _texture(1)[45:115, 80:240], _texture(2)[45:115, 80:240]
    assert pick_varied([a, a.copy(), b], limit=3, max_similarity=0.87) == [0, 2]


def test_trail_seeds_use_only_the_same_run(tmp_path) -> None:
    here = Sample(tmp_path / "a.jpg", "r1", KNIGHT, (0.0, 0.0))
    near = Sample(tmp_path / "b.jpg", "r1", KNIGHT, (200.0, -100.0))
    other = Sample(tmp_path / "c.jpg", "r2", KNIGHT, (50.0, 0.0))
    assert trail_seeds(here, [here, near, other]) == [(640, 385), (840, 285)]


def test_load_samples_skips_an_image_without_data(tmp_path) -> None:
    folder = tmp_path / "raw_auto"
    folder.mkdir()
    (folder / "auto_1.jpg").write_bytes(b"")
    (folder / "auto_2.jpg").write_bytes(b"")
    data = {"run": "r1", "position": [1, 2], "detections": [{"label": "loot", "box": [1, 2, 3, 4]}]}
    (folder / "auto_2.json").write_text(json.dumps(data), encoding="utf-8")
    samples = load_samples(tmp_path)
    assert [(s.path.name, s.run) for s in samples] == [("auto_2.jpg", "r1")]


def _editor() -> MaskEditor:
    mask = np.zeros((720, 1280), np.uint8)
    mask[:TOP] = IGNORE
    return MaskEditor(_room(), mask)


def test_fill_stops_at_the_outline_and_undo_restores() -> None:
    editor = _editor()
    editor.checkpoint()
    editor.fill((640, 360), FLOOR)
    assert editor.mask[200, 400] == FLOOR and editor.mask[360, 200] == WALL
    editor.undo()
    assert not (editor.mask == FLOOR).any()


def test_brush_never_paints_over_the_hud() -> None:
    editor = _editor()
    editor.stroke((600, TOP), (700, TOP), 20, FLOOR)
    assert editor.mask[TOP + 5, 650] == FLOOR and editor.mask[TOP - 5, 650] == IGNORE


def test_space_saves_the_mask_and_reopening_continues_from_the_next(tmp_path) -> None:
    for name in ("images", "drafts"):
        (tmp_path / name).mkdir()
    for stem in ("a", "b"):
        write_png(tmp_path / "images" / f"{stem}.png", _room())
        write_png(tmp_path / "drafts" / f"{stem}.png", np.zeros((720, 1280), np.uint8))
    names = ["a.png", "b.png"]
    annotator = Annotator(tmp_path, names)
    annotator.on_mouse(cv2.EVENT_LBUTTONDOWN, 640, 360, cv2.EVENT_FLAG_CTRLKEY, None)
    assert annotator.on_key(ord(" "))
    saved = cv2.imread(str(tmp_path / "masks" / "a.png"), cv2.IMREAD_GRAYSCALE)
    assert saved[360, 640] == FLOOR
    assert Annotator(tmp_path, names).index == 1
    assert annotator.render().shape == (720, 1280, 3)


def test_annotator_alternates_runs_and_starts_with_the_knight_fortress(tmp_path) -> None:
    rows = [f"a{i}.jpg,r1,{KNIGHT},0.9" for i in range(3)] + [f"b{i}.jpg,r2,{KNIGHT},0.1" for i in range(3)]
    lines = ["image,run,biome,grid_disagreement", "g.jpg,r3,gelo,1.0", *rows]
    (tmp_path / "index.csv").write_text("\n".join(lines), encoding="utf-8")
    names = ordered_names(tmp_path)
    assert names[-1] == "g.jpg"
    assert all({names[i][0], names[i + 1][0]} == {"a", "b"} for i in (0, 2, 4))
