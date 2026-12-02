# Sample dataset (synthetic)

`sample_dataset.jsonl` shows what `voice prepare` + `voice add-pairs` produce, merged into one file for
reading: de-identified real messages (`parts`; WhatsApp/Slack bursts are several parts), the other
side's messages as `context`, the held-out `split`, and the AI-style version (`ai`) the agent wrote.

Every line is made up. No real personal data is in this repo.

Training pairs are `ai` → `parts` (joined with a `<split>` line for bursts), using the prompt in
`voice/prompts.py`.
