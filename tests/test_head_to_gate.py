"""Ir até a frente do portão final depois de vê-lo, com as posições da partida em que o bot foi embora."""

from src.vision.navigator import VisualNavigator
from tests.scenes import make_frame


# Caminho até a frente


def test_laco_no_rastro_nao_o_faz_ir_e_voltar() -> None:
    nav = VisualNavigator()
    grid = nav.build_grid(nav.build_obstacle_mask(make_frame([])))
    loop = [(-45, 0), (-45, 60), (-45, 120), (0, 160), (30, 100), (20, 60), (5, 5), (10, -60), (10, -120)]
    path = nav.follow_route(grid, loop)
    assert path is not None and path.direction[1] < 0
