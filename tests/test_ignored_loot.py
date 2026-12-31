"""Loot que não some ao ser tocado, como poção com a barra cheia, deixa de ser perseguido."""

import numpy as np
import pytest

from src.config import load_config
from src.fsm import micro
from src.fsm.micro import MicroFSM
from src.fsm.states import MicroState
from src.input.controller import InputController
from src.vision.detector import Detection
from src.vision.hud import HudState

HUD = HudState(hp_ratio=1.0, mana_ratio=1.0, rampage_ratio=0.0, rampage_ready=False)
DT = 0.05


class Scene:
    """Mapa com itens em posições globais. O teste decide onde o personagem está a cada frame."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int] = (1280, 720)) -> None:
        self.now = 100.0
        self.items: list[tuple[str, float, float]] = []
        self.width, self.height = size
        self.frame = np.full((self.height, self.width, 3), 210, dtype=np.uint8)
        monkeypatch.setattr(micro.time, "monotonic", lambda: self.now)
        config = load_config()
        config["combat"]["collect_loot"] = True
        self.fsm = MicroFSM(config, self, InputController(config["controls"], dry_run=True))  # type: ignore[arg-type]
        # O frame é estático: a posição vem do teste, não da câmera
        monkeypatch.setattr(self.fsm.odometry, "update", lambda frame: None)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]  # o bot pode ter reduzido a tela antes de detectar
        memory, scale = self.fsm.odometry.memory, width / 1280
        found = []
        for label, x, y in self.items:
            cx = int(width / 2 + (x - memory.world_x) * scale)
            cy = int(height / 2 + (y - memory.world_y) * scale)
            if 0 <= cx < width and 0 <= cy < height:
                found.append(Detection(label, 0.9, cx - 20, cy - 20, cx + 20, cy + 20))
        return found

    def step(self, x: float, y: float = 0.0) -> MicroState:
        memory = self.fsm.odometry.memory
        memory.move(x - memory.world_x, y - memory.world_y)
        self.now += DT
        self.fsm.step(self.frame, HUD)
        return self.fsm.state

    def stay(self, x: float, seconds: float) -> MicroState:
        for _ in range(round(seconds / DT)):
            self.step(x)
        return self.fsm.state


@pytest.fixture
def scene(monkeypatch: pytest.MonkeyPatch) -> Scene:
    return Scene(monkeypatch)


def test_loot_que_some_nao_e_ignorado(scene: Scene) -> None:
    scene.items = [("loot", 300, 0)]
    for x in range(0, 291, 10):
        assert scene.step(x) == MicroState.COLLECT_LOOT  # segue até pisar no item
    scene.items = []
    assert scene.stay(300, 1.0) == MicroState.EXPLORE
    assert scene.fsm._ignored_loots == []


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_loot_que_persiste_apos_contato_e_ignorado(monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]) -> None:
    scene = Scene(monkeypatch, size)
    scene.items = [("loot", 300, 0)]
    for x in range(0, 301, 10):
        scene.step(x)
    assert scene.stay(300, 0.6) == MicroState.EXPLORE
    assert scene.fsm._ignored_loots == [pytest.approx((300, 0), abs=2)]
    # Afastar-se não faz o bot voltar, vindo de qualquer lado
    for x in (380, 500, 700, 100, -100):
        assert scene.step(x) == MicroState.EXPLORE


def test_loot_encoberto_pelo_personagem_e_ignorado_ao_reaparecer(scene: Scene) -> None:
    potion = ("loot", 300, 0)
    scene.items = [potion]
    for x in range(0, 261, 10):
        scene.step(x)
    scene.items = []
    scene.stay(300, 0.6)
    scene.items = [potion]
    assert scene.step(400) == MicroState.EXPLORE
    assert len(scene.fsm._ignored_loots) == 1


def test_loot_sem_aproximacao_e_ignorado_apos_o_tempo_limite(scene: Scene) -> None:
    scene.items = [("loot", 300, 0)]
    assert scene.stay(0, 2.4) == MicroState.COLLECT_LOOT
    assert scene.stay(0, 0.3) == MicroState.EXPLORE
    assert len(scene.fsm._ignored_loots) == 1


def test_pausa_entre_frames_nao_conta_como_tentativa(scene: Scene) -> None:
    scene.items = [("loot", 300, 0)]
    scene.step(0)
    scene.now += 10.0
    scene.step(0)
    assert scene.step(0) == MicroState.COLLECT_LOOT


def test_loot_distante_nao_expira_enquanto_se_aproxima(scene: Scene) -> None:
    scene.items = [("loot", 600, 0)]
    for x in range(0, 541, 8):  # 3.4s de caminhada
        assert scene.step(x) == MicroState.COLLECT_LOOT


def test_ignorado_nao_afeta_loot_de_outra_regiao(scene: Scene) -> None:
    scene.fsm._ignored_loots = [(200.0, 0.0)]
    scene.items = [("loot", 280, 0)]
    assert scene.step(0) == MicroState.EXPLORE
    scene.items.append(("loot", 300, 0))
    assert scene.step(0) == MicroState.COLLECT_LOOT


def test_moeda_vizinha_da_coletada_continua_valendo(scene: Scene) -> None:
    scene.items = [("loot", 300, 0), ("loot", 370, 0)]
    for x in range(0, 301, 10):
        scene.step(x)
    scene.items = [("loot", 370, 0)]
    scene.stay(300, 0.6)
    assert scene.fsm.state == MicroState.COLLECT_LOOT
    assert scene.fsm._ignored_loots == []


def test_combate_nao_conta_como_contato_com_o_loot(scene: Scene) -> None:
    scene.items = [("loot", 300, 0)]
    for x in range(0, 251, 10):
        scene.step(x)
    scene.items.append(("enemy", 200, 0))
    assert scene.stay(200, 3.0) == MicroState.COMBAT
    scene.items.pop()
    assert scene.step(200) == MicroState.COLLECT_LOOT


def test_reset_run_limpa_os_ignorados(scene: Scene) -> None:
    scene.items = [("loot", 300, 0)]
    scene.stay(0, 2.7)
    assert scene.fsm._ignored_loots
    scene.fsm.reset_run()
    assert scene.fsm._ignored_loots == []
    assert scene.fsm._loot_tracks == []
    assert scene.step(0) == MicroState.COLLECT_LOOT


def test_ignora_loot_por_padrao_no_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config()
    assert config["combat"]["collect_loot"] is False
    scene = Scene(monkeypatch)
    scene.fsm.collect_loot = config["combat"]["collect_loot"]
    scene.items = [("loot", 300, 0)]
    assert scene.step(0) == MicroState.EXPLORE
