---
type: spec
status: draft
created: 2026-12-02
---

# Spec: Write-in-my-voice model (MCP + GitHub repo)



## 0. Design principle: agent-first, human-last
- **We ship tools + instructions, and the user's agent does the work.** The product is a setup file (`set-up-human-voice-writer.md`) plus a CLI/MCP toolkit. The agent collects, cleans, de-identifies, builds the dataset, trains, evaluates and fixes problems.
- **Fewest agent steps:** each tool does as much as possible in one call (e.g. `voice_prepare` = import + parse + de-identify check + dataset). The agent shouldn't have to chain 10 tools.
- **Least human interaction:** the human types one prompt. The only other touches are the permission prompts their agent/OS shows anyway (connector login, Full Disk Access). There are no human review steps, sample approvals or blind tests; quality is judged automatically.
- **When something fails, the agent recovers on its own** (retry, different model, more data) and only asks the human as a last resort.

## 1. One-liner
An open-source MCP server + setup file that lets any agent (Claude Code, Cursor, etc.) **train a small LLM on its user's writing, locally**. The user then **sends it the message they want to send, and it rewrites it to sound like them**, so it reads as human rather than AI. It's built for GTM/sales outreach.

**Core flow:** draft (written by you or an AI) → `voice_humanize` → same content, your voice.

## 2. Why
- People on X are fine-tuning small models on their own texts to sound human, not "AI-ish". It's manual today (scripts, notebooks, GPU setup).
- Sales/GTM outreach is the highest-value use: cold emails, LinkedIn DMs, follow-ups where AI tone kills reply rates.
- Launch angle for Zelto: open-source repo → attention → funnel to Zelto (evaluate/monitor the voice model's outputs).

## 3. Users
- **Primary:** founders and SDRs who already use an agent and send lots of outreach.
- **Secondary:** devs who want a clean "fine-tune on my data" pipeline.

## 4. Pipeline (v0). Every step is run by the agent.

1. **Collect.** The setup file tells the agent to gather the user's writing with the tools it already has, and save it into `~/.voice/raw/`.

   | Source | How the agent gets it (in order of preference) |
   |---|---|
   | Gmail / Outlook | The agent's email connector/MCP (search `in:sent`, last 12 months) → else Google Takeout via the browser |
   | LinkedIn | The agent's browser tool (Aside, Chrome) reads sent messages and posts → else requests the LinkedIn data export and downloads it |
   | WhatsApp | Reads the local WhatsApp Desktop database (Mac: `ChatStorage.sqlite`) → else uses any chat exports already on disk |
   | Slack | The agent's Slack connector: messages sent by the user |
   | X | Browser tool or the X archive download |
   | Notes/docs | Local folders the agent finds (e.g. an Obsidian vault) |

   - **No questions:** the agent uses every source it can reach and skips the rest silently.
   - **Volume target:** it stops at ~1,000–2,000 messages from the user, favoring recent and outbound/sales messages.
   - **WhatsApp parsing:**
     - Handles the iOS and Android export formats and any locale's date format.
     - Identifies the user from the database's "from me" flag (or the most frequent sender across chats).
     - Uses only the user's messages as training targets; the other person's messages are context.
     - Drops system lines (media, deleted messages, calls) and handles multi-line messages.
   - **Burst grouping:** consecutive messages from the user within ~2 min are merged into one turn. The model learns how the user splits messages, so `voice_humanize` with `channel=whatsapp` can return several short messages.

2. **De-identify (done by the agent, with our helper):**
   - `voice_prepare` runs a local detector (regex + local NER such as Presidio/spaCy) and replaces third-party names, phones, emails, addresses, URLs, companies, card/bank numbers and IDs with consistent placeholders (`<PERSON_1>`, `<COMPANY_1>`). The user's own name and company are kept, detected from their account.
   - **The agent then checks the output itself:** it reviews a sample for anything the detector missed (names in Spanish, nicknames, informal text) and adds terms to redact with `extra_redact`. It repeats until clean. No human review.
   - **Sensitive messages are dropped:** health, money/passwords, anything personal-not-work.
   - Only the de-identified dataset is kept; raw files are deleted after processing.

3. **Build dataset:** dedupe and strip signatures and quoted replies. The agent writes the **rewrite pairs** itself: it rewrites each de-identified message in generic "AI style", which gives `AI-ish version → your real message`. 10–15% of messages are held out for evaluation. Output `dataset.jsonl` + stats.

4. **Train:** LoRA fine-tune of a small open model, **on the user's machine only** (Apple Silicon via MLX, or a local NVIDIA GPU). No cloud GPUs. One call.

5. **Evaluate (fully automatic, no human):** on the held-out messages, each AI-style version is humanized and compared with the user's real message.
   - **"Is it me?" judge:** the agent is shown a few real examples of the user's writing, then pairs of (real held-out message, humanized version) in random order, and guesses which is real. **Target: ~50% accuracy**, meaning it can't tell them apart.
   - **Style distance:** length, punctuation, emoji, greetings/sign-offs, vocabulary overlap with the user's real messages.
   - **AI-detector score:** a local, open AI-text detector on the humanized output.
   - **Fact lock:** names, numbers, links and the ask are unchanged from the input draft.
   - **Baseline:** the same metrics for "big model + style prompt with examples". If the fine-tune doesn't beat it, the agent says so.
   - **Auto-fix:** if targets are missed, the agent retries on its own: more epochs, the next model up the catalog that fits the machine, or more data.

6. **Humanize:** `voice_humanize(message)` returns the same message rewritten in the user's voice, with the fact lock enforced. If a fact changed, it regenerates.

### Out (later)
- Hosted SaaS / UI, multi-user teams, auto-sending messages, voice/audio cloning.

## 5. MCP tools (designed for the fewest agent calls)

| Tool | What it does in one call | Output |
|---|---|---|
| `voice_setup` | Detects hardware, picks a model from §6a, installs dependencies, registers the MCP | machine profile, chosen model, next step |
| `voice_prepare` | Imports everything in `~/.voice/raw/` (all sources), parses, groups WhatsApp bursts, de-identifies, dedupes, holds out a test set. Takes optional `extra_redact` terms | dataset stats + a sample for the agent to check for leftover PII + a list of messages that still need AI-style rewrites |
| `voice_add_pairs` | Saves the AI-style versions the agent wrote | dataset ready |
| `voice_train` | Trains locally; `base_model` is optional (default from hardware). Blocks until done or returns a job id | model id, loss, time |
| `voice_eval` | Runs all automatic metrics, plus the prompt pairs for the agent's "is it me?" judging | scorecard + pass/fail + a suggested fix |
| `voice_humanize` | message, channel (email / LinkedIn / Slack / WhatsApp), optional `model` | rewritten message (n variants) + fact-lock check |
| `voice_status` | – | models, active default, last eval scores |

Typical setup: about 6 tool calls: `voice_setup` → collect (agent's own tools) → `voice_prepare` (±1 re-run with `extra_redact`) → `voice_add_pairs` → `voice_train` → `voice_eval`.

## 6. Technical approach
- **Base models:** picked automatically from the hardware (§6a). The agent moves up or down the catalog based on eval results; the user never has to choose.
- **Training:** LoRA/QLoRA. **Local GPU only:** MLX on Apple Silicon, Unsloth/TRL on a local NVIDIA GPU. No cloud training, so personal messages never leave the machine. With no usable GPU, setup stops and the agent explains why.

### 6a. Model catalog

| ID | Model | Size | Best for |
|---|---|---|---|
| `tiny` | Qwen2.5-0.5B-Instruct | 0.5B | fastest, OK quality for short DMs |
| `tiny-q3` | Qwen3-0.6B | 0.6B | same, slightly better multilingual |
| `small` | Qwen3-1.7B | 1.7B | best balance for emails |
| `small-alt` | SmolLM2-1.7B-Instruct | 1.7B | English-only alternative |
| `medium` | Qwen3-4B | 4B | higher quality, longer emails |
| `medium-alt` | Inkling-2-Mini | 3.4B | strongest "sounds human" result found on X |
| `large` | Qwen3-8B | 8B | best quality |

**Which computer can train (T) and run (R) each model.** Each cell shows the estimated training time for ~1,000 messages.

| Model | Mac 8 GB (M1/M2) | Mac 16 GB (M1–M4) | Mac 32 GB+ (Pro/Max) | PC NVIDIA 8 GB (RTX 3060/4060) | PC NVIDIA 16–24 GB (RTX 4080/4090/5060 Ti 16G) |
|---|---|---|---|---|---|
| `tiny` 0.5B | ✅ T+R · ~10 min | ✅ · ~6 min | ✅ · ~4 min | ✅ · ~4 min | ✅ · ~2 min |
| `tiny-q3` 0.6B | ✅ · ~12 min | ✅ · ~7 min | ✅ · ~5 min | ✅ · ~5 min | ✅ · ~2 min |
| `small` 1.7B | ✅ · ~35 min | ✅ · ~20 min | ✅ · ~12 min | ✅ · ~12 min | ✅ · ~6 min |
| `small-alt` 1.7B | ✅ · ~35 min | ✅ · ~20 min | ✅ · ~12 min | ✅ · ~12 min | ✅ · ~6 min |
| `medium` 4B | ⚠️ T slow (1–3 h), R ok | ✅ · ~50 min | ✅ · ~30 min | ⚠️ 4-bit only · ~35 min | ✅ · ~15 min |
| `medium-alt` 3.4B | ⚠️ T slow, R ok | ✅ · ~45 min | ✅ · ~25 min | ⚠️ 4-bit only · ~30 min | ✅ · ~12 min |
| `large` 8B | ❌ T, ⚠️ R tight | ⚠️ T 4-bit, slow (2 h+), R ok | ✅ · ~1 h | ❌ T, ⚠️ R 4-bit | ✅ 4-bit · ~30 min |

✅ trains + runs · ⚠️ works with limits · ❌ not practical. All times are rough estimates for LoRA/QLoRA, 3 epochs, ~300 tokens per message. They are not yet measured, so the test task (§9) should replace them with real numbers.

**Default per computer:**
- Mac 8 GB: `tiny`
- Mac 16 GB: `small`
- Mac 32 GB+: `medium`
- NVIDIA 8 GB: `small`
- NVIDIA 16–24 GB: `medium`
- No GPU (Intel Mac, laptop without NVIDIA): not supported in v0. Setup explains this and stops; CPU training may come later.

**Selection rules:**
- `voice_setup` picks the default for the machine. `voice_train` refuses ❌ models for the machine.
- If eval fails, the agent may try the next model that fits (⚠️ models only if the time cost is acceptable, e.g. < 1 h), then keeps the best one as the default.
- The catalog lives in `models.yaml`, so new models can be added without code changes.

**Other details:**
- **Serving:** merge adapter → run locally with Ollama/llama.cpp (GGUF) or MLX.
- **Stack:** Python package + MCP server (stdio), CLI mirror of every tool (`voice train ...`).
- **Data stays local:** raw messages, the dataset, training and the model all stay on the user's machine. The only outside LLM involved is the user's own agent, which does the de-identification check and writes the AI-style pairs.

## 7. Repo structure
```
voice-model/
  README.md          # for humans: what it is, demo GIF, before/after examples
  set-up-human-voice-writer.md  # for agents: the full playbook, served at gtm.zelto.ai/set-up-human-voice-writer.md
  models.yaml        # base model catalog
  mcp/server.py
  voice/importers/   # gmail, linkedin, whatsapp, slack, x, folder
  voice/prepare.py   # parse + de-identify + dataset
  voice/train.py
  voice/eval.py
  voice/humanize.py
  examples/          # sample anonymized dataset
```

**The setup file** is the core of the product. It tells the agent:
- the goal and the "least human interaction" rule
- how to collect from each source with the tools it might have
- the de-identification standard and how to self-check it
- how to write AI-style pairs
- the eval targets and the auto-fix loop
- how to report the result to the user (one short message with scores and how to use it)

## 8. Success criteria

**The north star: one prompt, nothing else.**

> User → their agent: `install gtm.zelto.ai/set-up-human-voice-writer.md`

The agent then does everything: setup → collect → de-identify → dataset → train → eval → fix. It finishes with one message to the user: "Done. Your humanizer scored X. Use it like this: …"

**Callable two ways:**
- **CLI:** `voice humanize "message"`, or piped as `cat draft.txt | voice humanize`
- **Agent:** "humanize this before sending", which calls `voice_humanize` through the MCP

**Targets:**
- **Human interaction:** **1 prompt**. The only other touches are the agent's/OS's own permission prompts (connector login, Full Disk Access). **0 review or decision steps.**
- **Time:** from prompt to working humanizer in **≤ 30 min** on a 16 GB Mac, and **≤ 20 min** on an 8 GB Mac with `tiny`. Clock time measured end to end in §9's test.
- **Agent effort:** setup done in **≤ ~10 tool calls** of ours.
- **Works with:** Claude Code, Cursor and Codex at launch.
- **Quality (automatic):** the "is it me?" judge can't tell the humanized text from real held-out messages (**≤ 60% accuracy**), and it beats the style-prompt baseline.
- **Accuracy:** names, numbers, links and the ask are kept unchanged **100%** of the time.
- **Runs locally:** after setup, humanizing works offline, with no API key needed.
- **Launch:** repo + X thread same day; track stars, clones, signups to Zelto.

## 9. Tasks (from the idea)
- [x] **Research:** check which models / tools people on X are using (base model, Unsloth vs. TRL, dataset size, GPU provider).
- [ ] **Test:** have my own agent run the setup file end to end on my data; record time, tool calls, human touches, scores and before/after samples.
- [ ] **Repo:** create it inside the Zelto org on GitHub + docs.
- [ ] **T3 thread:** write the launch thread (problem → demo before/after → repo link → Zelto CTA).

## 9b. Research: what people on X use (2026-12-02, ~27 posts, Sep–Dec 2026)
- **Base models:** mostly the Qwen family (0.5B, 3.x, Qwen3-14B-base), Gemma 4 31B, and Inkling-2-Mini 3.4B. Guides say start small: Qwen3-0.6B, Qwen2.5-1.5B or SmolLM2-1.7B.
- **Tools:** Tinker (free/cheap LoRA), Unsloth 4-bit QLoRA, MLX on a Mac, TRL + PEFT. Advanced: GRPO (a reinforcement-learning method) trained against AI detectors such as Pangram.
- **Data:** tweets, WhatsApp chats, blog posts, notes. 200–500 good examples is the usual advice; 600–1,800 in the strongest runs.
- **Compute:** $0 on Tinker. Google Colab is popular but GPUs there are now hard to get. One run used a single 16 GB GPU for a couple hundred dollars. A 31B run took about 16 minutes on one large GPU.
- **Claims:** @jacob_posel's 3.4B LoRA beat Opus 5.5 10/10 on sounding human. Several models now pass Pangram.
- **Caveat:** @fedepardog's control test showed most of the improvement came from learning the channel's register (WhatsApp style), not the person. Fine-tunes also hallucinate facts, so use them as a final rewrite layer.
- **Competition:** ChatGPT Work now learns your writing style from Gmail, Slack and Drive. There's also a strong "just use a STYLE.md file" camp.
- **Key posts:**
  - [Posel: Inkling LoRA on Tinker](https://x.com/jacob_posel/status/2127470258923712881)
  - [Fede: Qwen 0.5B on WhatsApp](https://x.com/fedepardog/status/2116221531214827645)
  - [Kitze: virtual-kitze](https://x.com/thekitze/status/2126647045268328730)
  - [Qwen3-14B GRPO humaniser](https://x.com/marquislaplace9/status/2123466989699998050)
  - [Rahul's fine-tuning guide](https://x.com/sairahul1/status/2100882424343265527)

**Implications for v0:**
- Default to Qwen3 (small) + LoRA, trained locally: MLX on Macs, Unsloth on NVIDIA (decided 2026-12-02: no cloud training).
- Make "rewrite a draft into my voice" the core feature, rather than writing from scratch.
- Make the eval include a control test (channel style vs. personal style) and an AI-detector score. That's the Zelto angle.
- Position against ChatGPT Work: you own the model, it's open, and it works with any agent.

## 9c. Competition (checked 2026-12-02)
**Nobody ships the full thing:** one prompt to install → local training → humanize in your voice → CLI + MCP.

**Closest:**
- **[Voiceprint](https://github.com/samzliu/voice-writer):** trains a LoRA on your writing and has a `rewrite` CLI, MCP and a SKILL.md. But it trains on Modal (cloud), not locally. 2★.
- **[Writekin](https://github.com/scouttyg/writekin):** local MLX training on Mail/Messages. It's a Mac GUI app with no CLI/MCP and a non-commercial license. 22★.
- **[grapeot/voice-lora](https://github.com/grapeot/voice-lora):** rewrites AI text into your voice. Chinese only, needs a CUDA GPU. 13★.
- **[Write Like Me](https://github.com/Bennyoooo/write-like-me):** one-command agent install, but only a style profile; fine-tuning is "on the roadmap". 2★.
- **Hosted voice over MCP:** Ownhand, Idiolect, Timbre (prompt/profile-based, no local model).

**Adjacent:**
- **Generic humanizers (no personal voice):** [blader/humanizer](https://github.com/blader/humanizer) skill (76k★), jialinyyzz/humanizer 12B (~500k downloads/mo), Smaug-Humanizer.
- **GTM tools that learn your voice (all cloud):** Unify, Twain (MCP), Depost (MCP, LinkedIn), Lavender.
- **Big players:** ChatGPT Work writing style, Emulate (API), Fulcrum Echo.
- **Install pattern:** [mintlify/install-md](https://github.com/mintlify/install-md) (`curl .../install.md | claude`). None of the voice tools use it yet.

**Our wedge (gaps nobody fills):**
1. Local + private training, with the whole setup done by the agent from one prompt.
2. GTM data sources collected by the agent: sent emails that got replies, LinkedIn, X, WhatsApp.
3. Personal voice **and** passing AI detectors, measured automatically (Zelto angle).
4. Fact lock: names, numbers, links and the ask never change. One benchmark found that 85% of invented claims in drafts survived blader/humanizer.
5. Automatic "sounds like me" eval with a self-fix loop. No human A/B needed.

## 10. Risks / open questions
- **Privacy:** the user's agent sees raw messages while collecting and checking de-identification. That's the same agent that already has access to their email/Slack, but the setup file should tell it not to quote or log raw content.
- **Small data:** many users have <1k good messages; may need few-shot/RAG fallback instead of fine-tuning.
- **Fine-tune vs. prompt:** is a fine-tuned small model actually better than a big model + style prompt + examples? The automatic baseline must answer this honestly.
- **LLM judge reliability:** an agent judging "is it me?" might be biased or easy to fool. Combine it with the style metrics and the detector, and calibrate once on the test task against my own judgment.
- **Hardware:** local-only rules out users without an Apple Silicon Mac or NVIDIA GPU. Is that acceptable for v0? (CPU training of `tiny` might work, but slowly.)
- **Connectors:** agent-driven collection depends on which connectors the user's agent has. Claude Code with Gmail/Slack MCPs + a browser tool covers most sources, but a bare Cursor setup may only reach local files. Reading the WhatsApp desktop database needs macOS Full Disk Access, and its format can change.
- **De-identification quality:** local NER misses some names, especially in Spanish and informal WhatsApp text. The agent's self-check should catch most, but not all.
