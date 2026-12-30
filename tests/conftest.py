from pathlib import Path
import pytest

from src.tools import stuck_recorder


@pytest.fixture(autouse=True)
def stuck_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """O gravador vem ligado por padrão: sem isto, os testes escreveriam no logs/stuck/ real."""
    directory = tmp_path / "stuck"
    monkeypatch.setattr(stuck_recorder, "STUCK_DIR", directory)
    return directory
