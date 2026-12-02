# human-voice-writer

**Your agent trains a small LLM on your writing, on your machine, then rewrites any draft so it sounds like you.**

Built for sales and GTM outreach: cold emails, LinkedIn DMs and follow-ups, where an AI tone costs you replies. You write a draft (or let an AI write it), run it through `voice humanize`, and get the same message back in your voice: same names, numbers, links and ask.

- **One prompt.** Your agent (Claude Code, Cursor, Codex) does the whole setup: collect, de-identify, build the dataset, train, evaluate, fix.
- **Local and private.** Training and inference run on your Mac (MLX) or your NVIDIA GPU. Your messages never leave the machine. No cloud GPUs, no API key after setup.
- **Fact lock.** Names, numbers, links and the ask can't change. If the model changes one, it regenerates; if it keeps failing, you get your original draft back.
- **Measured, not vibes.** An automatic eval compares the fine-tune with a "big model + style prompt" baseline on your own held-out messages, and says so if the fine-tune loses.

## Quickstart

Tell your agent:

```
install gtm.zelto.ai/set-up-human-voice-writer.md
```

That's it. The agent follows [`set-up-human-voice-writer.md`](set-up-human-voice-writer.md) and finishes with one message: your score and how to use it. The only other things you may see are the permission prompts your agent or OS shows anyway (connector login, macOS Full Disk Access for WhatsApp).

Then:

```bash
voice humanize "Hi Priya, I hope this finds you well. Could we move the demo to 4pm Thursday?"
cat draft.txt | voice humanize -c linkedin
voice humanize -c whatsapp "..."      # prints several short messages, the way you text
```

Or ask your agent: *"humanize this before sending"*. It calls the `voice_humanize` MCP tool.

## Requirements

- An **Apple Silicon Mac** (8 GB+) or a PC with an **NVIDIA GPU** (6 GB+ VRAM). Other machines are not supported in v0; setup says so and stops.
- Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/).
- The agent's own connectors and browser for collection (Gmail/Slack MCPs, a browser tool). Without them it uses whatever is on disk: Takeout, LinkedIn/X exports, WhatsApp chats, notes.

## How it works

| Step | Command (CLI / MCP) | What happens |
|---|---|---|
| Setup | `voice setup` / `voice_setup` | Detects hardware, picks a base model from [`models.yaml`](models.yaml), installs local deps, registers the MCP server |
| Collect | the agent's own tools | Sent email, LinkedIn, WhatsApp, Slack, X, notes → `~/.voice/raw/<source>/` |
| Prepare | `voice prepare` / `voice_prepare` | Parses every source, merges WhatsApp bursts (~2 min), strips quotes and signatures, de-identifies, drops sensitive messages, dedupes, holds out ~12%, deletes raw files |
| Pairs | `voice add-pairs` / `voice_add_pairs` | The agent writes an "AI-style" version of each message; pairs whose facts don't match are rejected |
| Train | `voice train` / `voice_train` | LoRA fine-tune on this machine (MLX or Unsloth/TRL) |
| Eval | `voice eval` / `voice_eval` | Style similarity, local AI-detector, fact lock, local baseline, "is it me?" judge pairs + agent baseline → pass/fail + suggested fix |
| Use | `voice humanize` / `voice_humanize` | Channel-aware rewrite with the fact lock |
| Status | `voice status` / `voice_status` | Models, default, last eval, running jobs |

Everything lives in `~/.voice/` (set `VOICE_HOME` to move it).

### Sources

| Source | Formats |
|---|---|
| Gmail / Outlook | `.mbox` (Google Takeout), JSON/JSONL dumps from an agent's email connector |
| LinkedIn | data export `messages.csv` and `Shares.csv`, JSON from a browser tool |
| WhatsApp | iOS and Android `.txt` exports (any date locale, AM/PM, multi-line, system lines dropped), macOS WhatsApp Desktop `ChatStorage.sqlite` (uses the "from me" flag) |
| Slack | workspace export (channel folders of daily JSON), connector dumps |
| X | archive `tweets.js` (+ DMs with `account.js`), JSON from a browser tool |
| Notes | `.md` / `.txt` folders such as an Obsidian vault (front matter and code blocks stripped) |

### De-identification

Local only: regex (emails, phones, URLs, cards with a Luhn check, IBANs, IDs, handles, street addresses), every third-party name found in message metadata (senders, recipients, chat partners), a greeting heuristic ("Hola Martina"), and spaCy NER when installed (`[ner]` extra; `voice setup` downloads `xx_ent_wiki_sm`). Placeholders are consistent across the dataset (`<PERSON_1>` is always the same person; "Ana" and "Ana Pérez" share one). The user's own name, company and email domain are kept. The agent then checks a sample and the `leak_candidates`, and re-runs with `--extra-redact "Nickname" --extra-redact "Acme=COMPANY"`.

### Models

Picked from the hardware by default; see [`models.yaml`](models.yaml) for the full fit matrix. New models are added there, with no code changes.

| Machine | Default |
|---|---|
| Mac 8 GB | `tiny` Qwen2.5-0.5B-Instruct |
| Mac 16 GB | `small` Qwen3-1.7B |
| Mac 32 GB+ | `medium` Qwen3-4B |
| NVIDIA 8 GB | `small` Qwen3-1.7B |
| NVIDIA 16–24 GB | `medium` Qwen3-4B |

`voice train` refuses models marked ❌ for the machine. On a failed eval, the suggested fix walks up the catalog to the next model that fits.

## Status of v0

**Verified on this repo's dev machine (Apple M5 Pro, 64 GB, macOS):**

- All importers, de-identification, fact lock and model selection, covered by tests with synthetic fixtures (`uv run pytest`).
- The full pipeline with real MLX training: `voice prepare` → `add-pairs` → `train` → `eval` → `humanize` on a synthetic WhatsApp dataset. `tiny` trained in ~10 s and `small` (Qwen3-1.7B) in ~1 min for ~120 short messages. On that synthetic set the `small` fine-tune scored 0.995 style similarity against 0.30 for the base-model + style-prompt baseline.
- The MCP stdio server lists and serves all 7 tools.

**Not verified / stubbed:**

- **NVIDIA training and inference** (`voice/train_cuda.py`, `CudaBackend`) are written against the documented Unsloth/TRL/PEFT APIs but have not run on an NVIDIA GPU yet.
- **Quality on real data** has not been measured. A narrow synthetic dataset makes the model overfit to one template; on drafts unlike its training data it produced garbage, which the fact lock caught every time (it returned the original draft). Real numbers come from the end-to-end test on real data (SPEC §9).
- **`medium-alt` (Inkling-2-Mini)** is in the catalog without a Hugging Face repo id, so it is skipped until someone fills it in.
- **AI detector:** the default is a transparent local heuristic (AI-tell phrases, em dashes, sentence uniformity). Set `detector.hf` in `models.yaml` to plug in a local classifier (needs `transformers`).
- **Serving:** humanize runs the LoRA adapter directly with MLX or PEFT. Merging and exporting to GGUF for Ollama/llama.cpp is not in v0.
- **Training times** in `models.yaml` are the spec's estimates, not measurements.
- MCP registration (`voice setup`) runs `claude mcp add` / `codex mcp add` and edits `~/.cursor/mcp.json`. Only the Claude Code path was exercised.

## Development

```bash
uv venv && uv pip install -e ".[mlx,ner,dev]"
.venv/bin/python -m pytest         # synthetic fixtures only, no model downloads
VOICE_BACKEND=fake voice ...       # run any command without a GPU (deterministic fake model)
VOICE_HARDWARE=mac8 voice setup    # pretend to be another machine tier
```

```
models.yaml                     base model catalog + hardware fit matrix
set-up-human-voice-writer.md    the agent playbook (the product)
voice/
  importers/                    gmail, linkedin, whatsapp, slack, x, folder
  deid.py                       de-identification
  prepare.py                    voice_prepare + voice_add_pairs (dataset builder)
  train.py, train_cuda.py       voice_train (MLX / Unsloth)
  eval.py, detector.py          voice_eval
  humanize.py, factlock.py      voice_humanize + fact lock
  hardware.py, setup_tool.py    hardware detection, model selection, voice_setup
  server.py                     MCP stdio server (7 tools)
  cli.py                        CLI mirror
examples/                       synthetic sample dataset
tests/                          tests + synthetic fixtures
```

The MCP server lives at `voice/server.py` rather than the spec's `mcp/server.py`, because a top-level `mcp/` package would shadow the MCP SDK it imports.

---

Built by [Zelto](https://zelto.ai). Zelto evaluates and monitors AI outputs, including your voice model's.
