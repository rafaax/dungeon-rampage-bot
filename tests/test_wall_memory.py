import time

import numpy as np
import pytest

from src.vision.wall_memory import WallMemory

SHAPE = (180, 320)  # 1 pixel da máscara = 4 pixels do espaço global
VISIBLE = np.zeros(SHAPE, dtype=bool)
HIDDEN = np.ones(SHAPE, dtype=bool)
EMPTY = np.zeros(SHAPE, dtype=np.uint8)


def wall_at(row: int) -> np.ndarray:
    mask = EMPTY.copy()
    mask[row : row + 3] = 255
    return mask


def rows(memory: WallMemory) -> list[int]:
    return np.flatnonzero(memory.walls().all(axis=1)).tolist()


@pytest.fixture
def memory() -> WallMemory:
    """Memória que acabou de ver uma parede nas linhas 120 a 122."""
    memory = WallMemory((1280, 720))
    for _ in range(10):
        memory.observe(wall_at(120), VISIBLE)
    return memory


def test_contorno_de_um_frame_nao_vira_parede() -> None:
    memory = WallMemory((1280, 720))
    memory.observe(wall_at(120), VISIBLE)
    assert rows(memory) == []
    memory.observe(wall_at(120), VISIBLE)
    assert rows(memory) == [120, 121, 122]


def test_parede_visivel_que_sumiu_e_esquecida(memory: WallMemory) -> None:
    memory.observe(EMPTY, VISIBLE)
    assert rows(memory) == [120, 121, 122]  # tolera a falha de um frame
    memory.observe(EMPTY, VISIBLE)
    assert rows(memory) == []


def test_parede_escondida_acompanha_a_camera(memory: WallMemory) -> None:
    for _ in range(50):
        memory.observe(EMPTY, HIDDEN)
    assert rows(memory) == [120, 121, 122]
    # Passos menores que um pixel da máscara se somam sem borrar nem perder a sobra
    for _ in range(40):
        memory.move(0, 1.5)
        memory.observe(EMPTY, HIDDEN)
    assert rows(memory) == [105, 106, 107]


def test_parede_visivel_corrige_o_erro_da_odometria(memory: WallMemory) -> None:
    hidden = VISIBLE.copy()
    hidden[:, 100:220] = True  # personagem no meio, com a parede à vista dos dois lados
    for step in range(1, 21):
        memory.move(0, 4 * 1.2)  # a odometria mede 20% a mais que o passo real de 1 pixel
        memory.observe(wall_at(120 - step), hidden)
    assert rows(memory) == [100, 101, 102]


def test_area_pisada_fica_livre(memory: WallMemory) -> None:
    memory.clear((slice(118, 125), slice(100, 110)))
    walls = memory.walls()
    assert not walls[:, 100:110].any()
    assert walls[120, :100].all() and walls[120, 110:].all()


def test_custo_por_frame_abaixo_de_1ms(memory: WallMemory) -> None:
    samples = []
    for _ in range(60):
        begin = time.perf_counter()
        memory.move(8, 8)
        memory.observe(wall_at(120), VISIBLE)
        memory.walls()
        samples.append((time.perf_counter() - begin) * 1000)
    assert float(np.median(samples)) < 1.0
