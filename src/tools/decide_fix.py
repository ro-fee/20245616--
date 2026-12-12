"""Record the verifier's decision on one proposed fix (agent kagent-verifier).

    accept   apply the proposed box
    modify   apply a corrected box read off the grid of the review render
    reject   keep the current answer (false positive, ambiguous query, scoped ordinal ...)
    revert   restore the backup answer for an entry changed in an earlier round
accept/modify are gated by the runtime: the exact box must have been rendered with
review_render.py --box and that render viewed. The verifier never edits the
submission; orchestrator/fix_ledger.py apply does, after validation.
"""
import argparse
import json
import os
import time
from pathlib import Path
from _shared import emit, load_queries, normalize, pixel_box, require, source_path
from PIL import Image

DECISIONS = ("accept", "modify", "reject", "revert")
REASONS = ("wrong_object", "missed_count", "left_right_swapped", "empty_region", "placeholder",
           "bad_size", "false_positive", "ambiguous_query", "scoped_ordinal", "object_centric_lr",
           "same_object", "suggested_equals_old", "occluded_not_counted")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--decisions", required=True, help="RUN/decisions.jsonl")
    ap.add_argument("--sample-id", required=True, help="entry id, e.g. sample_id")
    ap.add_argument("--decision", required=True, choices=DECISIONS)
    ap.add_argument("--box", type=int, nargs=4, help="pixel box for accept/modify (as rendered)")
    ap.add_argument("--reason", required=True, choices=REASONS)
    ap.add_argument("--note", default="")
    ap.add_argument("--worker", default=os.environ.get("KAGENT_WORKER", "verifier"))
    args = ap.parse_args()
    root, _, queries = load_queries(args.dataset)
    require(args.sample_id in queries, "Unknown entry id")
    rec = {"sample_id": args.sample_id, "decision": args.decision, "reason": args.reason,
           "note": args.note[:300], "worker": args.worker, "time": time.time()}
    if args.decision in ("accept", "modify"):
        require(args.box, f"{args.decision} needs --box")
        with Image.open(source_path(root, queries[args.sample_id])) as im:
            w, h = im.size
        pixel_box(args.box, w, h)
        rec.update({"bbox_px": args.box, "new": normalize(args.box, w, h)})
    path = Path(args.decisions).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    emit({"ok": True, **rec})


if __name__ == "__main__":
    main()
