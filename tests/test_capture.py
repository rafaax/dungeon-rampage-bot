import pytest

from src.capture.screen import WindowRegion, fit_game_area


@pytest.mark.parametrize(
    ("window", "game"),
    [
        (WindowRegion(0, 0, 1920, 1080), WindowRegion(0, 0, 1920, 1080)),
        (WindowRegion(100, 50, 1280, 720), WindowRegion(100, 50, 1280, 720)),
        (WindowRegion(100, 50, 1554, 865), WindowRegion(108, 50, 1538, 865)),  # faixas nas laterais
        (WindowRegion(0, 0, 1280, 800), WindowRegion(0, 40, 1280, 720)),  # faixas em cima e embaixo
    ],
)
def test_recorta_as_faixas_fora_de_16_por_9(window: WindowRegion, game: WindowRegion) -> None:
    assert fit_game_area(window) == game
