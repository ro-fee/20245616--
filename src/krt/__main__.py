"""KRT command line: `python -m krt run --agent kagent --prompt "<task>"`.

Drop-in replacement for `opencode run` in orchestrator/run_batch.py:
    --runner '["python", "-m", "krt", "run", "--agent", "{agent}", "--prompt", "{prompt}"]'
`--llm-factory module:function` swaps the model client (offline dry runs, replay).
Prints `DONE <submitted>/<total>` like the agent prompt asks, exit code 0 when
every expected sample has a result, 3 otherwise (the orchestrator then retries).
"""
import argparse
import importlib
import json
import sys

from .llm import ChatModel
from .session import Session


def main():
    ap = argparse.ArgumentParser(prog="krt", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--agent", required=True)
    group = r.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompt-file")
    r.add_argument("--model")
    r.add_argument("--keep-images", type=int, default=3)
    r.add_argument("--llm-factory", help="module:function returning an object with "
                                         ".complete(messages, tools) and .usage")
    args = ap.parse_args()

    prompt = args.prompt if args.prompt else open(args.prompt_file, encoding="utf-8").read()
    if args.llm_factory:
        module, fn = args.llm_factory.split(":")
        model = getattr(importlib.import_module(module), fn)(args.agent, prompt)
    else:
        model = ChatModel(model=args.model)
    session = Session(args.agent, prompt, model, keep_images=args.keep_images)
    summary = session.run()
    total = len(session.expected)
    print(f"DONE {total - len(summary['remaining'])}/{total}")
    print(json.dumps(summary["usage"]), file=sys.stderr)
    sys.exit(0 if not summary["remaining"] else 3)


if __name__ == "__main__":
    main()
