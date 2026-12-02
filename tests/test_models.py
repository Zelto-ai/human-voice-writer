import pytest

from voice import hardware


@pytest.mark.parametrize("backend,mem,tier", [
    ("mlx", 8, "mac8"), ("mlx", 16, "mac16"), ("mlx", 18, "mac16"), ("mlx", 24, "mac16"), ("mlx", 36, "mac32"),
    ("mlx", 64, "mac32"), ("cuda", 8, "nvidia8"), ("cuda", 12, "nvidia8"), ("cuda", 16, "nvidia16"),
    ("cuda", 24, "nvidia16"), ("mlx", 4, None), ("cuda", 4, None), (None, 0, None),
])
def test_tier_for(backend, mem, tier):
    assert hardware.tier_for(backend, mem)[0] == tier


def test_defaults_match_spec():
    assert {t: hardware.default_model(t) for t in ("mac8", "mac16", "mac32", "nvidia8", "nvidia16")} == {
        "mac8": "tiny", "mac16": "small", "mac32": "medium", "nvidia8": "small", "nvidia16": "medium"}
    assert hardware.default_model(None) is None


def test_refuses_not_practical_models():
    ok, why = hardware.check_model("large", "mac8")
    assert not ok and "not practical" in why
    assert not hardware.check_model("large", "nvidia8")[0]
    assert hardware.check_model("large", "mac16")[0]  # ⚠️ allowed (4-bit, slow)
    assert hardware.check_model("tiny", "mac8")[0]
    assert not hardware.check_model("tiny", None)[0]
    assert not hardware.check_model("nope", "mac16")[0]


def test_blocked_model_is_refused_with_the_reason():
    ok, why = hardware.check_model("medium-alt", "mac32")
    assert not ok and "can't be trained yet" in why


def test_next_model_up_skips_slow_and_unavailable():
    assert hardware.next_model_up("small", "mac32") == "small-alt"
    assert hardware.next_model_up("small-alt", "mac32") == "medium"  # medium-alt is blocked
    assert hardware.next_model_up("small-alt", "mac8") is None  # medium is ⚠️ ~2 h, large is ❌
    assert hardware.next_model_up("medium", "mac16") is None  # large on 16 GB is ⚠️ 2 h+


def test_resolve_repo_uses_4bit_where_required():
    assert hardware.resolve_repo("large", "mac16", "mlx") == ("mlx-community/Qwen3-8B-4bit", False)
    assert hardware.resolve_repo("medium", "nvidia8", "cuda") == ("Qwen/Qwen3-4B", True)
    assert hardware.resolve_repo("small", "mac16", "mlx") == ("Qwen/Qwen3-1.7B", False)


def test_forced_hardware(monkeypatch):
    monkeypatch.setenv("VOICE_HARDWARE", "nvidia16")
    m = hardware.detect()
    assert m.tier == "nvidia16" and m.backend == "cuda"
