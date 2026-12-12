"""Spend the Kimi verification budget where the local models disagree (active selection).

Inputs: the grounding view (authored queries with their boxes) and the outputs of
local predictors on it (base model + current students; JSONL with qid and a
normalised bbox, e.g. src/infer/student_infer.py). Local inference costs only GPU
time; Kimi blind grounding costs API tokens.

Per authored query with author box b0 and predictor boxes C = {b_1..b_K}:
    u    = 1 - |S*| / K          S* = largest subset with pairwise IoU >= tau
    agree = #{k : IoU(b_k, b0) >= 0.5}
Buckets:
    corroborated  agree >= min_agree and u == 0   -> accepted without Kimi (grade B,
                  why=student_corroborated); only a fraction keep_easy goes to training,
                  since the students already handle these
    informative   everything else                 -> Kimi blind grounding, ranked by
                  u (ties: harder kinds first), capped at --budget queries
    audit         a random audit_rate of corroborated also goes to Kimi, to measure how
                  often students and author agree on a wrong box (correlated error)
The tau and consensus rule are the same as the test-time arbitration (DPA).
"""
import argparse
import collections
import itertools
import json
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
from _shared import iou  # noqa: E402

HARD_KINDS = {"part": 0.1, "partial": 0.1, "group": 0.05, "entity": 0.0}


def load_pred(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("bbox"):
                out[rec.get("qid") or rec.get("sample_id")] = rec["bbox"]
    return out


def consensus_size(boxes, tau):
    for size in range(len(boxes), 1, -1):
        for combo in itertools.combinations(boxes, size):
            if all(iou(a, b) >= tau for a, b in itertools.combinations(combo, 2)):
                return size
    return 1 if boxes else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gview", required=True, help="grounding view from author_cycle.py build")
    ap.add_argument("--pred", nargs="+", required=True, help="predictor JSONL files")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--keep-easy", type=float, default=0.3)
    ap.add_argument("--audit-rate", type=float, default=0.05)
    ap.add_argument("--budget", type=int, default=0, help="max queries sent to Kimi (0 = no cap)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    gview = Path(args.gview).resolve()
    authored = json.loads((gview / "authored_boxes.json").read_text(encoding="utf-8"))
    queries = json.loads((gview / "queries.json").read_text(encoding="utf-8"))
    preds = [load_pred(p) for p in args.pred]
    rng = random.Random(args.seed)
    rows, corroborated, audit = [], {}, []
    for qid, rec in authored.items():
        boxes = [p[qid] for p in preds if qid in p]
        k = len(preds)
        u = 1.0 - consensus_size(boxes, args.tau) / k
        agree = sum(1 for b in boxes if iou(b, rec["bbox"]) >= 0.5)
        if agree >= args.min_agree and u == 0.0:
            if rng.random() < args.audit_rate:
                audit.append(qid)
            if rng.random() < args.keep_easy:
                corroborated[qid] = {**rec, **queries[qid], "grade": "B", "why": "student_corroborated",
                                     "cycle_iou": None}
            continue
        rows.append((u + HARD_KINDS.get(rec["kind"], 0.0), qid, u, agree))
    rows.sort(reverse=True)
    chosen = rows[:args.budget] if args.budget else rows
    deferred = [qid for _, qid, _, _ in rows[len(chosen):]]
    to_kimi = sorted({qid for _, qid, _, _ in chosen} | set(audit))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "kimi_ids.json").write_text(json.dumps(to_kimi), encoding="utf-8")
    (out / "audit_ids.json").write_text(json.dumps(sorted(audit)), encoding="utf-8")
    (out / "deferred_ids.json").write_text(json.dumps(deferred), encoding="utf-8")
    (out / "corroborated.json").write_text(json.dumps(corroborated, ensure_ascii=False), encoding="utf-8")
    hist = collections.Counter(round(u, 2) for _, _, u, _ in rows)
    n = len(authored)
    print(f"[active] {n} queries: corroborated {n - len(rows)} (kept {len(corroborated)}), "
          f"informative {len(rows)} -> Kimi {len(chosen)} + audit {len(audit)}, deferred {len(deferred)}")
    print(f"[active] uncertainty histogram {dict(sorted(hist.items()))}")


if __name__ == "__main__":
    main()
