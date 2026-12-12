"""Commit one pairwise verdict (MRQC round 3, agent kagent-judge).

The judge only chooses between two existing boxes; it never writes coordinates.
`pair_id` is set by the orchestrator, which sends every pair twice with A/B swapped.
"""
import argparse
import json
import os
import time
from pathlib import Path
from _shared import emit, require

VERDICTS = ("A", "B", "NEITHER")
REASONS = ("wrong_object", "loose_edges", "partial_object", "sibling_object", "equal")


def submit(verdicts, pair_id, verdict, reason, note=""):
    require(verdict in VERDICTS, f"verdict must be one of {VERDICTS}")
    require(reason in REASONS, f"reason must be one of {REASONS}")
    path = Path(verdicts).resolve()
    done = set()
    if path.exists():
        done = {json.loads(l)["pair_id"] for l in path.read_text(encoding="utf-8").splitlines() if l}
    require(pair_id not in done, "Verdict already submitted for this pair")
    record = {"pair_id": pair_id, "verdict": verdict, "reason": reason, "note": note[:200],
              "time": time.time()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"ok": True, **record}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdicts", required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--verdict", required=True, choices=VERDICTS)
    parser.add_argument("--reason", required=True, choices=REASONS)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    emit(submit(args.verdicts, args.pair_id, args.verdict, args.reason, args.note))
