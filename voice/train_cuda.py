"""NVIDIA training worker (Unsloth + TRL). Run as: python -m voice.train_cuda <config.json>

Written against the documented Unsloth/TRL APIs. NOT verified on real NVIDIA hardware in v0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(cfg_path: str) -> None:
    cfg = json.loads(Path(cfg_path).read_text())
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg["repo"], max_seq_length=cfg["max_seq_length"], load_in_4bit=cfg["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["rank"], lora_alpha=cfg["rank"] * 2, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
    )
    data = Path(cfg["data"])
    ds = load_dataset("json", data_files={"train": str(data / "train.jsonl"), "validation": str(data / "valid.jsonl")})
    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["validation"],
        args=SFTConfig(
            output_dir=cfg["out"], num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
            per_device_train_batch_size=4, gradient_accumulation_steps=1, logging_steps=10,
            eval_strategy="epoch", save_strategy="no", max_seq_length=cfg["max_seq_length"],
            assistant_only_loss=True, report_to="none", bf16=True,
        ),
    )
    res = trainer.train()
    ev = trainer.evaluate()
    model.save_pretrained(cfg["out"])
    tok.save_pretrained(cfg["out"])
    Path(cfg["out"], "losses.json").write_text(json.dumps({"train": res.training_loss, "val": ev.get("eval_loss")}))


if __name__ == "__main__":
    main(sys.argv[1])
