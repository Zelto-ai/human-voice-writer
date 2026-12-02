"""MCP stdio server exposing the 7 voice tools. Run: `voice mcp`."""
from __future__ import annotations

from typing import Any

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

from . import tools

mcp = FastMCP(
    "voice",
    instructions=(
        "Train a small LLM on the user's writing, locally, then rewrite drafts in their voice. "
        "Setup order: voice_setup (diagnostic) → show the user the plan and ask once: go, customize or add a "
        "source → collect canonical records into ~/.voice/raw → voice_prepare → voice_add_pairs → voice_train → "
        "voice_eval. Use voice_humanize before sending any outreach. Never quote raw "
        "personal messages back to the user or into logs."
    ),
)


@mcp.tool()
def voice_setup(install: bool = True, register_mcp: bool = True, model: str | None = None) -> dict[str, Any]:
    """Diagnostic + setup. Detects hardware, lists the models that can train here (default first), scans the
    usual places for local sources (exports, app databases, note folders; paths only, never contents),
    installs local deps and registers this MCP. Show the user the plan before collecting anything.
    Call again with model=<id> to apply the user's model choice."""
    return tools.voice_setup(install=install, register_mcp=register_mcp, model=model)


@mcp.tool()
def voice_prepare(user_name: str | None = None, user_emails: list[str] | None = None, company: str | None = None,
                  keep: list[str] | None = None, extra_redact: list[str] | None = None,
                  keep_raw: bool = False, max_messages: int = 2000, pairs_target: int = 600) -> dict[str, Any]:
    """Import the canonical records the agent wrote to ~/.voice/raw/*.jsonl ({text, is_me, from, to, thread,
    channel, ts}), group chat bursts,
    de-identify (user's own name/company kept), drop sensitive messages, dedupe, hold out a test set.
    Re-run with extra_redact=["Nickname", "Acme=COMPANY"] to redact leftovers the detector missed.
    Returns stats, a sample + leak candidates to check, and the messages that need AI-style rewrites."""
    return tools.voice_prepare(user_name, user_emails, company, keep, extra_redact, keep_raw, max_messages, pairs_target)


@mcp.tool()
def voice_add_pairs(pairs: list[dict] | None = None, path: str | None = None) -> dict[str, Any]:
    """Save AI-style versions you wrote: pairs=[{"id": "...", "ai": "..."}] or path to a JSONL file of the same.
    Placeholders, numbers and links must match the real message exactly. Returns progress and the next batch."""
    return tools.voice_add_pairs(pairs=pairs, path=path)


@mcp.tool()
def voice_train(base_model: str | None = None, epochs: int = 3, learning_rate: float = 1e-4, rank: int = 16,
                wait: bool = True) -> dict[str, Any]:
    """LoRA fine-tune on this machine only (MLX or local NVIDIA). base_model is a catalog id
    (tiny, tiny-q3, small, small-alt, medium, medium-alt, large); default comes from the hardware.
    Refuses models that are not practical here. wait=false returns a job id (poll voice_status)."""
    return tools.voice_train(base_model, epochs, learning_rate, rank, wait)


@mcp.tool()
def voice_eval(model: str | None = None, limit: int = 30, judge_answers: dict | None = None,
               baseline_outputs: dict | None = None) -> dict[str, Any]:
    """Automatic eval on held-out messages: style distance, local AI-detector, fact lock, local style-prompt
    baseline. First call returns judge pairs + baseline tasks; second call with judge_answers={pair_id: 'a'|'b'}
    and baseline_outputs={id: text} returns pass/fail and a suggested fix."""
    return tools.voice_eval(model, limit, judge_answers, baseline_outputs)


@mcp.tool()
def voice_humanize(message: str, channel: str = "message", model: str | None = None, n: int = 1,
                   context: list[str] | None = None) -> dict[str, Any]:
    """Rewrite a draft in the user's voice. channel: any channel the model learned (voice_status lists them, e.g.
    whatsapp, linkedin, imessage) or the generic message / post / email. Message channels (DMs, chats) can come
    back as a list of short messages; posts and email are one block. Names, numbers, links and the ask are
    locked; regenerates if a fact changes."""
    return tools.voice_humanize(message, channel, model, n, context)


@mcp.tool()
def voice_status() -> dict[str, Any]:
    """Models, active default, last eval scores, dataset stats and running training jobs."""
    return tools.voice_status()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
