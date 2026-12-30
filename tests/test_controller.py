import pytest

from src.config import load_config
from src.input.controller import InputController


@pytest.mark.parametrize(
    ("command", "expected"),
    [((0.0, 0.0), (0.0, 0.0)), ((1.0, 0.0), (1.0, 0.0)), ((0.1, -1.0), (0.0, -1.0)), ((-0.7, 0.7), (-0.7071, 0.7071))],
)
def test_direcao_segue_as_teclas_seguradas(command: tuple[float, float], expected: tuple[float, float]) -> None:
    controller = InputController(load_config()["controls"], dry_run=True)
    controller.set_movement(*command)
    assert controller.direction == pytest.approx(expected, abs=1e-3)
    controller.release_all()
    assert controller.direction == (0.0, 0.0)
