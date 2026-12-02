import shutil
import sqlite3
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
    from voice.backends import get_backend
    get_backend.cache_clear()
    return home


def make_chatstorage(path: Path) -> Path:
    """Tiny synthetic WhatsApp Desktop ChatStorage.sqlite with the real table/column names."""
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE ZWACHATSESSION (Z_PK INTEGER PRIMARY KEY, ZPARTNERNAME VARCHAR, ZCONTACTJID VARCHAR, ZSESSIONTYPE INTEGER);
        CREATE TABLE ZWAMESSAGE (Z_PK INTEGER PRIMARY KEY, ZCHATSESSION INTEGER, ZISFROMME INTEGER, ZTEXT VARCHAR,
                                 ZMESSAGEDATE TIMESTAMP, ZMESSAGETYPE INTEGER, ZFROMJID VARCHAR);
        INSERT INTO ZWACHATSESSION VALUES (1, 'Lucía Gómez', '5491100000000@s.whatsapp.net', 0);
        INSERT INTO ZWACHATSESSION VALUES (2, NULL, 'status@broadcast', 3);
        INSERT INTO ZWAMESSAGE VALUES (1, 1, 0, 'Hola! cómo va?', 726000000, 0, '5491100000000@s.whatsapp.net');
        INSERT INTO ZWAMESSAGE VALUES (2, 1, 1, 'todo bien', 726000060, 0, NULL);
        INSERT INTO ZWAMESSAGE VALUES (3, 1, 1, 'vos?', 726000090, 0, NULL);
        INSERT INTO ZWAMESSAGE VALUES (4, 1, 1, NULL, 726000100, 1, NULL);
        INSERT INTO ZWAMESSAGE VALUES (5, 1, 0, 'bien!', 726000400, 0, '5491100000000@s.whatsapp.net');
        INSERT INTO ZWAMESSAGE VALUES (6, 1, 1, 'te paso el deck mañana', 726009000, 0, NULL);
        INSERT INTO ZWAMESSAGE VALUES (7, 2, 0, 'status update', 726009100, 0, NULL);
        """
    )
    con.commit()
    con.close()
    return path
