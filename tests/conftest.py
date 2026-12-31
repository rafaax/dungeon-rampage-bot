from pathlib import Path
import pytest

from src.tools import frame_collector, stuck_recorder


@pytest.fixture(autouse=True)
def stuck_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """O gravador vem ligado por padrão: sem isto, os testes escreveriam no logs/stuck/ real."""
    directory = tmp_path / "stuck"
    monkeypatch.setattr(stuck_recorder, "STUCK_DIR", directory)
    return directory


@pytest.fixture(autouse=True)
def frames_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pelo mesmo motivo, para as imagens de treino em dataset/raw_auto/."""
    directory = tmp_path / "frames"
    monkeypatch.setattr(frame_collector, "FRAMES_DIR", directory)
    return directory
