import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.fsm.micro import MicroFSM
from src.input.controller import InputController
from src.tools.frame_collector import FrameCollector
from src.vision.detector import Detection
from src.vision.hud import HudState
from tests.scenes import L_WALL, make_frame
from tests.test_stuck_recorder import make_snapshot


@pytest.fixture
def collector(frames_dir: Path) -> FrameCollector:
    return FrameCollector()


def test_guarda_a_imagem_sem_nada_desenhado(collector: FrameCollector) -> None:
    snapshot = make_snapshot()
    path = collector.observe(snapshot, now=100.0)
    assert path is not None
    saved = cv2.imread(str(path)).astype(int)
    assert np.abs(saved - snapshot.frame.astype(int)).max() < 40  # só a perda do JPEG
    assert np.abs(saved - snapshot.frame.astype(int)).mean() < 1


def test_dados_do_momento_na_escala_da_imagem_salva(collector: FrameCollector) -> None:
    snapshot = make_snapshot()
    snapshot.frame.setflags(write=False)
    big = type(snapshot)(**{
        **snapshot.__dict__,
        "frame": cv2.resize(snapshot.frame, (1920, 1080)),
        "detections": [Detection("enemy", 0.9, 150, 300, 300, 450)],
    })
    path = collector.observe(big, now=100.0, stuck=True)
    assert path is not None and path.stem.endswith("_stuck")
    assert cv2.imread(str(path)).shape == (720, 1280, 3)
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["stuck"] and data["state"] == "EXPLORE"
    assert data["detections"] == [{"label": "enemy", "confidence": 0.9, "box": [100, 200, 200, 300]}]


def test_so_guarda_outra_depois_do_tempo_e_da_distancia(collector: FrameCollector) -> None:
    snapshot = make_snapshot()
    assert collector.observe(snapshot, now=100.0) is not None
    assert collector.observe(snapshot, now=110.0) is None  # parado no mesmo lugar
    snapshot.memory.move(300, 0)
    assert collector.observe(snapshot, now=102.0) is None  # cedo demais
    assert collector.observe(snapshot, now=111.0) is not None
    assert collector.observe(snapshot, now=111.1, stuck=True) is not None  # travamento sempre interessa


def test_no_limite_para_sem_apagar(frames_dir: Path) -> None:
    frames_dir.mkdir(parents=True)
    old = [frames_dir / f"auto_{i}.jpg" for i in range(3)]
    for file in old:
        file.write_bytes(b"x")
    collector = FrameCollector(max_files=4)
    snapshot = make_snapshot()
    assert collector.observe(snapshot, now=100.0, stuck=True) is not None
    assert collector.observe(snapshot, now=101.0, stuck=True) is None
    assert all(file.exists() for file in old)
    assert len(list(frames_dir.glob("*.jpg"))) == 4


def test_falha_no_disco_nao_derruba_o_bot(collector: FrameCollector, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disco cheio")

    monkeypatch.setattr(Path, "write_bytes", fail)
    assert collector.observe(make_snapshot(), now=100.0) is None


def test_desligado_nao_grava(frames_dir: Path) -> None:
    assert FrameCollector(enabled=False).observe(make_snapshot(), now=100.0, stuck=True) is None
    assert not frames_dir.exists()


def test_bot_coleta_durante_a_partida(frames_dir: Path) -> None:
    class NoDetections:
        def detect(self, frame: np.ndarray) -> list[Detection]:
            return []

    config = load_config()
    fsm = MicroFSM(config, NoDetections(), InputController(config["controls"], dry_run=True))  # type: ignore[arg-type]
    fsm.step(make_frame(L_WALL), HudState(1.0, 1.0, 0.0, False))
    assert len(list(frames_dir.glob("*.jpg"))) == len(list(frames_dir.glob("*.json"))) == 1
