"""CLI mirror of every MCP tool.

  voice setup | prepare | add-pairs | train | eval | humanize | status | mcp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import tools


def _json_arg(v: str | None):
    """Accept inline JSON or a path to a JSON file."""
    if not v:
        return None
    p = Path(v).expanduser()
    return json.loads(p.read_text() if p.exists() else v)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voice", description="Train a small LLM on your writing, locally. Humanize drafts in your voice.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="diagnostic: machine, models that fit, local sources; installs deps, registers MCP")
    s.add_argument("--no-install", action="store_true")
    s.add_argument("--no-register", action="store_true")
    s.add_argument("--clients", nargs="*", help="claude codex cursor (default: auto-detect)")
    s.add_argument("--model", help="use this catalog model instead of the default for the machine")
    s.add_argument("--no-scan", action="store_true", help="skip the local source scan")

    p = sub.add_parser("prepare", help="import ~/.voice/raw, de-identify, build dataset")
    p.add_argument("--user-name")
    p.add_argument("--user-email", action="append", dest="user_emails")
    p.add_argument("--company")
    p.add_argument("--keep", action="append", help="term to never redact (repeatable)")
    p.add_argument("--extra-redact", action="append", help="term to redact; 'Term=COMPANY' sets the type")
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--max-messages", type=int, default=2000)
    p.add_argument("--pairs-target", type=int, default=600, help="how many training messages get AI-style pairs")

    a = sub.add_parser("add-pairs", help="save AI-style versions from a JSON/JSONL file of {id, ai}")
    a.add_argument("path")

    t = sub.add_parser("train", help="local LoRA fine-tune")
    t.add_argument("--model", dest="base_model", help="catalog id (tiny, small, medium, ...)")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--learning-rate", type=float, default=1e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--background", action="store_true", help="return a job id instead of blocking")

    e = sub.add_parser("eval", help="automatic eval on held-out messages")
    e.add_argument("--model")
    e.add_argument("--limit", type=int, default=30)
    e.add_argument("--judge-answers", help="JSON or file: {pair_id: 'a'|'b'}")
    e.add_argument("--baseline-outputs", help="JSON or file: {id: text}")

    h = sub.add_parser("humanize", help="rewrite a draft in your voice (arg or stdin)")
    h.add_argument("message", nargs="?")
    h.add_argument("--channel", "-c", default="message",
                   help="a channel from `voice status` (e.g. whatsapp, linkedin) or message / post / email")
    h.add_argument("--model")
    h.add_argument("-n", type=int, default=1)
    h.add_argument("--json", action="store_true", help="print the full JSON result")

    x = sub.add_parser("export", help="merge the adapter and export GGUF (+ Ollama Modelfile) or HF safetensors")
    x.add_argument("--model")
    x.add_argument("--format", dest="fmt", default="gguf", choices=["gguf", "hf"])
    x.add_argument("--quant", default="Q4_K_M", help="Q4_K_M (default), Q5_K_M, Q8_0 or F16")
    x.add_argument("--ollama-name", help="also run `ollama create <name>` if Ollama is installed")
    x.add_argument("--print-system", action="store_true", help="print the system prompt the model was trained with")

    b = sub.add_parser("bench", help="measure training time for the catalog models on this Mac")
    b.add_argument("--models", nargs="*", help="catalog ids (default: every model that fits)")
    b.add_argument("--iters", type=int, default=30)

    sub.add_parser("status", help="models, default, last eval")
    sub.add_parser("mcp", help="run the MCP stdio server")

    args = ap.parse_args(argv)
    if args.cmd == "setup":
        _print(tools.voice_setup(install=not args.no_install, register_mcp=not args.no_register, clients=args.clients,
                                 model=args.model, scan=not args.no_scan))
    elif args.cmd == "prepare":
        _print(tools.voice_prepare(args.user_name, args.user_emails, args.company, args.keep, args.extra_redact,
                                   args.keep_raw, args.max_messages, args.pairs_target))
    elif args.cmd == "add-pairs":
        _print(tools.voice_add_pairs(path=args.path))
    elif args.cmd == "train":
        _print(tools.voice_train(args.base_model, args.epochs, args.learning_rate, args.rank, wait=not args.background))
    elif args.cmd == "eval":
        _print(tools.voice_eval(args.model, args.limit, _json_arg(args.judge_answers), _json_arg(args.baseline_outputs)))
    elif args.cmd == "humanize":
        msg = args.message if args.message is not None else sys.stdin.read()
        res = tools.voice_humanize(msg, args.channel, args.model, args.n)
        if args.json:
            _print(res)
        elif res.get("ok"):
            for i, v in enumerate(res["variants"]):
                if i:
                    print("\n---\n")
                print("\n".join(v["messages"]) if v.get("messages") else v["text"])
        else:
            print(res.get("error", "failed"), file=sys.stderr)
            print(res.get("original", msg))
            return 1
    elif args.cmd == "export":
        if args.print_system:
            from .prompts import SYSTEM
            print(SYSTEM)
        else:
            _print(tools.voice_export(args.model, args.fmt, args.quant, args.ollama_name))
    elif args.cmd == "bench":
        from .bench import bench
        _print(bench(args.models, args.iters))
    elif args.cmd == "status":
        _print(tools.voice_status())
    elif args.cmd == "mcp":
        from .server import main as serve
        serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
