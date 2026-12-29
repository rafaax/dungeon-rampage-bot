import numpy as np
import pytest

from src.vision.navigator import NavGrid, VisualNavigator
from tests.scenes import Rect, make_frame


@pytest.fixture
def nav() -> VisualNavigator:
    return VisualNavigator()


def grid_for(nav: VisualNavigator, walls: list[Rect]) -> NavGrid:
    return nav.build_grid(nav.build_obstacle_mask(make_frame(walls)))


def test_grade_compacta_com_margem_nas_paredes(nav: VisualNavigator) -> None:
    mask = np.zeros((180, 320), dtype=np.uint8)
    mask[100:105, 50:55] = 255  # exatamente a célula (10, 20)
    grid = nav.build_grid(mask)

    assert grid.blocked.shape == (36, 64)
    assert np.argwhere(grid.walls[4:32]).tolist() == [[16, 10]]
    assert grid.blocked[19:22, 9:12].all()
    assert grid.blocked[4:32].sum() == 9


def test_hud_bloqueada_sem_margem(nav: VisualNavigator) -> None:
    grid = grid_for(nav, [])
    assert grid.blocked[:4].all() and grid.blocked[32:].all()
    assert not grid.blocked[4:32].any()
