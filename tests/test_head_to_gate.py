"""Ir até a frente do portão final depois de vê-lo, com as posições da partida em que o bot foi embora."""

from typing import Any

import numpy as np

from src.vision.detector import Detection
from src.vision.exit_gate import ExitGate
from src.vision.navigator import VisualNavigator
from src.vision.odometry import ExplorationMemory
from tests.scenes import make_frame


# Caminho até a frente


def test_laco_no_rastro_nao_o_faz_ir_e_voltar() -> None:
    nav = VisualNavigator()
    grid = nav.build_grid(nav.build_obstacle_mask(make_frame([])))
    loop = [(-45, 0), (-45, 60), (-45, 120), (0, 160), (30, 100), (20, 60), (5, 5), (10, -60), (10, -120)]
    path = nav.follow_route(grid, loop)
    assert path is not None and path.direction[1] < 0


def enemy_at(dx: int, dy: int) -> Detection:
    return Detection("enemy", 0.9, 640 + dx - 25, 360 + dy - 30, 640 + dx + 25, 360 + dy + 30)


def test_chefe_na_frente_da_caveira_nao_apaga_o_portao() -> None:
    class Finder:
        found = [(640.0, 200.0, 0.9)]

        def find_all(self, *_: Any) -> list[tuple[float, float, float]]:
            return self.found

    finder, memory, frame = Finder(), ExplorationMemory(), np.zeros((720, 1280, 3), np.uint8)
    gate = ExitGate(finder)  # type: ignore[arg-type]
    searches = ExitGate.SEARCH_INTERVAL_FRAMES * (ExitGate.MAX_MISSES + 1)
    for _ in range(10):
        gate.update(frame, memory)
    finder.found = []
    for _ in range(searches):
        gate.update(frame, memory, [enemy_at(0, -140)])
    assert gate.front() is not None
    for _ in range(searches):
        gate.update(frame, memory, [enemy_at(300, 100)])
    assert gate.front() is None
