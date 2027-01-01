import numpy as np
import pytest

pytest.importorskip("torch")

from src.tools.floor_dataset import FLOOR, IGNORE, WALL
from src.tools.train_floor import Item, augment, compare, load_items, split_runs, to_screen
from src.vision.floor_segmenter import OUTPUT_H, OUTPUT_W, STRIP_BOTTOM, STRIP_TOP

START = (32, 18)


def _item(run: str) -> Item:
    return Item("x.jpg", run, np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.uint8), True)


def _truth() -> np.ndarray:
    """Chão na tela toda, com um muro vertical fechando a direita."""
    mask = np.full((720, 1280), FLOOR, np.uint8)
    mask[:, 900:960] = WALL
    mask[:80] = mask[640:] = IGNORE
    return mask


def _walls() -> np.ndarray:
    walls = np.zeros((36, 64), bool)
    walls[:, 45:48] = True
    walls[:4] = walls[32:] = True
    return walls


def test_folds_never_split_a_run() -> None:
    items = [_item(run) for run, count in (("a", 5), ("b", 3), ("c", 2), ("d", 1)) for _ in range(count)]
    groups = split_runs(items, 2)
    assert sorted(run for group in groups for run in group) == ["a", "b", "c", "d"]
    assert all(groups)


def test_compare_is_zero_when_the_walls_match() -> None:
    assert compare(_truth(), _walls(), START).rate == 0


def test_compare_counts_closed_floor() -> None:
    walls = _walls()
    walls[:, 20] = True  # um enfeite que parece muro isola a esquerda
    errors = compare(_truth(), walls, START)
    assert errors.closed > 0 and errors.opened == 0


def test_compare_counts_a_missing_wall() -> None:
    walls = _walls()
    walls[4:32, 45:48] = False
    errors = compare(_truth(), walls, START)
    assert errors.opened > 0 and errors.closed == 0


def test_model_strip_matches_the_dataset_strip() -> None:
    screen = to_screen(np.full((OUTPUT_H, OUTPUT_W), FLOOR, np.uint8))
    top, bottom = round(720 * STRIP_TOP), round(720 * STRIP_BOTTOM)
    assert (screen[top:bottom] == FLOOR).all()
    assert (screen[:top] == IGNORE).all() and (screen[bottom:] == IGNORE).all()


def test_augment_keeps_image_and_mask_aligned() -> None:
    mask = np.zeros((288, 640), np.uint8)
    mask[100:200, 50:300] = FLOOR
    image = np.where(mask[..., None] == FLOOR, 200, 0).astype(np.uint8).repeat(3, axis=2)
    for seed in range(5):
        new_image, new_mask = augment(image, mask, np.random.default_rng(seed))
        assert ((new_image[..., 0] > 50) == (new_mask == FLOOR)).all()


def test_corrected_mask_replaces_the_draft(tmp_path) -> None:
    from src.tools.floor_dataset import write_png

    for name in ("images", "drafts", "masks"):
        (tmp_path / name).mkdir()
    (tmp_path / "index.csv").write_text("image,run,biome\na.png,r1,kf\nb.png,r2,kf\n", encoding="utf-8")
    for stem in ("a", "b"):
        write_png(tmp_path / "images" / f"{stem}.png", np.zeros((720, 1280, 3), np.uint8))
        write_png(tmp_path / "drafts" / f"{stem}.png", np.zeros((720, 1280), np.uint8))
    write_png(tmp_path / "masks" / "a.png", _truth())
    items = load_items(tmp_path, "kf")
    assert [i.corrected for i in items] == [True, False]
    assert (items[0].mask == FLOOR).any() and not (items[1].mask == FLOOR).any()
