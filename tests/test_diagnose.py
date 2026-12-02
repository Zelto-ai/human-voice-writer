from pathlib import Path

from voice import tools
from voice.diagnose import scan_local_sources


def test_scan_finds_exports_databases_and_vaults(tmp_path):
    home = tmp_path
    (home / "Downloads").mkdir()
    (home / "Downloads" / "Basic_LinkedInDataExport_01-01-2026.zip").write_bytes(b"x" * 10)
    (home / "Downloads" / "WhatsApp Chat - Someone.txt").write_text("not read")
    (home / "Downloads" / "unrelated.pdf").write_text("no")
    db = home / "Library" / "Group Containers" / "group.net.whatsapp.WhatsApp.shared"
    db.mkdir(parents=True)
    (db / "ChatStorage.sqlite").write_bytes(b"\0")
    vault = home / "Documents" / "Brain"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / "a.md").write_text("# hi")
    found = {s["kind"]: s for s in scan_local_sources(home)}
    assert {"linkedin_export", "whatsapp_export", "whatsapp_desktop", "notes_folder"} <= set(found)
    assert found["notes_folder"]["markdown_files"] == 1 and found["notes_folder"]["default"] == "off"
    assert all("unrelated" not in s["path"] for s in found.values())


def test_setup_is_a_diagnostic_and_applies_model_choice(voice_home, monkeypatch):
    monkeypatch.setenv("HOME", str(voice_home))
    res = tools.voice_setup(install=False, register_mcp=False)
    assert res["model"]["id"] == "small" and res["model"]["is_default"]
    ids = [m["id"] for m in res["models"]]
    assert ids[0] == "small" and "large" in ids and "medium-alt" not in ids  # not trainable yet
    assert isinstance(res["local_sources"], list)
    picked = tools.voice_setup(install=False, register_mcp=False, model="tiny", scan=False)
    assert picked["model"]["id"] == "tiny" and not picked["model"]["is_default"]
    from voice import hardware
    from voice.train import _pick_model
    assert _pick_model(None, hardware.detect())[0] == "tiny"  # training uses the user's choice
    bad = tools.voice_setup(install=False, register_mcp=False, model="nope")
    assert not bad["ok"] and bad["models"]
