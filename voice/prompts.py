"""Prompt format shared by training, eval and humanize (they must match exactly)."""
from __future__ import annotations

SPLIT = "<split>"  # separates messages in a WhatsApp/Slack burst

CHANNELS = {"email", "linkedin", "linkedin_post", "slack", "whatsapp", "x", "x_dm", "notes"}
CHANNEL_ALIASES = {"gmail": "email", "outlook": "email", "mail": "email", "li": "linkedin",
                   "twitter": "x", "wa": "whatsapp", "sms": "whatsapp", "imessage": "whatsapp", "dm": "linkedin"}

SYSTEM = (
    "You rewrite drafts so they read exactly like the user wrote them: their length, tone, punctuation, "
    "greetings and sign-offs. Keep every fact, name, number, link and the ask. Never add new facts. "
    "Keep placeholders like <PERSON_1> unchanged. Output only the rewritten message."
)


def norm_channel(channel: str | None) -> str:
    c = (channel or "email").strip().lower()
    c = CHANNEL_ALIASES.get(c, c)
    return c if c in CHANNELS else "email"


def user_prompt(draft: str, channel: str, context: list[str] | None = None) -> str:
    lines = [f"Channel: {channel}"]
    if context:
        lines.append("Conversation so far (them):")
        lines += [f"- {c[:400]}" for c in context[-3:]]
    if channel in ("whatsapp", "slack"):
        lines.append(f"Split into separate messages with a line containing only {SPLIT} if you would.")
    lines.append("Draft:")
    lines.append(draft)
    return "\n".join(lines)


def messages(draft: str, channel: str, context: list[str] | None = None, target: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(draft, channel, context)}]
    if target is not None:
        msgs.append({"role": "assistant", "content": target})
    return msgs


def join_parts(parts: list[str]) -> str:
    return f"\n{SPLIT}\n".join(p.strip() for p in parts if p.strip())


def split_parts(text: str) -> list[str]:
    return [p.strip() for p in text.split(SPLIT) if p.strip()]


def style_prompt(examples: list[str], draft: str, channel: str) -> list[dict]:
    """Baseline: no fine-tune, just a style prompt with real examples (few-shot)."""
    ex = "\n\n".join(f"Example {i + 1}:\n{e}" for i, e in enumerate(examples))
    sys = (SYSTEM + "\n\nHere are real messages the user wrote. Match their voice exactly.\n\n" + ex)
    return [{"role": "system", "content": sys}, {"role": "user", "content": user_prompt(draft, channel)}]
