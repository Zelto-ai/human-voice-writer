import shutil
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def raw_fixtures() -> Path:
    return FIX / "raw"


@pytest.fixture
def voice_home(tmp_path, monkeypatch):
    """Isolated ~/.voice with the synthetic raw files, fake backend, forced 16 GB Mac tier."""
    home = tmp_path / "voice"
    shutil.copytree(FIX / "raw", home / "raw")
    monkeypatch.setenv("VOICE_HOME", str(home))
    monkeypatch.setenv("VOICE_BACKEND", "fake")
    monkeypatch.setenv("VOICE_HARDWARE", "mac16")
    monkeypatch.setenv("VOICE_DETECTOR", "heuristic")  # tests never download detector weights
    from voice.backends import get_backend
    get_backend.cache_clear()
    return home
