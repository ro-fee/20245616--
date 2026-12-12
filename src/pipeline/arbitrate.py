"""Two-path arbitration: agent answers (path A) + local student predictions (path B).

Per query, in order:
  1. legality     drop boxes that are out of range, inverted or degenerate
  2. placeholder  path A still holds the fallback box (no usable record) -> take path B
  3. agreement    IoU(A, B) >= thr                    -> keep A (both paths point at the same object)
  4. disagreement IoU(A, B) <  thr                    -> keep A, unless the entry is in the
                  agent's unresolved/fallback list, in which case take B
Path A is preferred on disagreement because every changed A box was checked on a
zoomed side-by-side render; path B decides only where A has no confirmed answer.
Writes queries.json with the original fields untouched, a stats report, and the zip.

Usage (from src/):
    python -m pipeline.arbitrate --data-root DR \
        --agent ../work/agent/submission/queries.json \
        --fallback-ids ../work/agent/submission/fallback_ids.json \
        --student ../work/student_mb.jsonl --thr 0.6 --out ../result/best_result.zip
"""
import argparse
import collections
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import geometry as mz   # noqa: E402
from utils import metrics as ms    # noqa: E402

PLACEHOLDER = [0.25, 0.25, 0.75, 0.75]
FIELDS = ("visible", "infrared", "depth", "query")


def legal(box):
    return (isinstance(box, list) and len(box) == 4 and mz.sanity_ok(box)
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def is_placeholder(box):
    return box is not None and [round(v, 4) for v in box] == PLACEHOLDER


def arbitrate(queries, agent, student, fallback, thr):
    out, stats = {}, collections.Counter()
    for qid in queries:
        a = agent.get(qid, {}).get("bbox")
        b = student.get(qid, {}).get("bbox")
        a = a if legal(a) else None
        b = b if legal(b) else None
        if a is None or is_placeholder(a):
            pick, why = (b, "A缺失，取B") if b else (PLACEHOLDER, "两路均缺失")
        elif b is None:
            pick, why = a, "B缺失，取A"
        elif mz.iou(a, b) >= thr:
            pick, why = a, "两路一致"
        elif qid in fallback:
            pick, why = b, "两路不一致且A未确认，取B"
        else:
            pick, why = a, "两路不一致，取A"
        stats[why] += 1
        out[qid] = [round(float(c), 6) for c in pick]
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--agent", required=True, help="path A queries.json (fix_ledger output)")
    ap.add_argument("--fallback-ids", help="ids path A could not confirm (fix_ledger init)")
    ap.add_argument("--student", required=True, help="path B predictions JSONL (qid, bbox)")
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--out", required=True, help="zip path; queries.json is written next to it")
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json"), encoding="utf-8"))
    agent = json.load(open(args.agent, encoding="utf-8"))
    student = ms.load_jsonl(args.student)
    fallback = set(json.load(open(args.fallback_ids, encoding="utf-8"))) if args.fallback_ids else set()

    pred, stats = arbitrate(queries, agent, student, fallback, args.thr)
    submission = {qid: {**{f: rec[f] for f in FIELDS}, "bbox": pred[qid]} for qid, rec in queries.items()}
    bad = [q for q, r in submission.items() if not legal(r["bbox"])]
    if bad:
        raise SystemExit(f"[arbitrate] illegal boxes: {bad[:5]}")
    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    os.makedirs(out_dir, exist_ok=True)
    qpath = os.path.join(out_dir, "queries.json")
    with open(qpath, "w", encoding="utf-8") as fh:
        json.dump(submission, fh, ensure_ascii=False)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(qpath, "queries.json")
    with open(os.path.join(out_dir, "arbitration_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(stats), fh, ensure_ascii=False, indent=1)
    print(f"[arbitrate] {len(submission)} entries: {dict(stats)}")
    print(f"[arbitrate] -> {args.out}")


if __name__ == "__main__":
    main()
