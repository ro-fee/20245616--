"""Id lists and hints for the stages between the first pass and the screening loop.

  missing  entries with no boxed or explicit-unresolved record at all (the tail the first pass never reached)
  hard     entries whose latest record is unresolved / deferred / withheld, or carries a claim_mismatch;
           writes hard_ids.json and hard_hints.json (the reason text from the record goes into the hint)
  sample   a reproducible random fraction of entries for the independent quality re-annotation
"""
import argparse
import glob
import json
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools" / "core"))
from common import load_queries  # noqa: E402
from _views import read_jsonl  # noqa: E402

NO_BOX = ("unresolved", "deferred", "withheld", "withdrawn")


def latest(patterns):
    out = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            for rec in read_jsonl(path):
                if rec.get("sample_id"):
                    out[rec["sample_id"]] = rec
    return out


def mismatch(rec):
    return [m for m, r in (rec.get("modality_roles") or {}).items() if isinstance(r, dict) and r.get("claim_mismatch")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("missing")
    p.add_argument("--dataset", required=True); p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("hard")
    p.add_argument("--dataset", required=True); p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--dataset", required=True); p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--seed", type=int, default=7); p.add_argument("--out", required=True)
    a = ap.parse_args()
    _, _, queries = load_queries(a.dataset)

    if a.cmd == "sample":
        ids = sorted(queries)
        pick = sorted(random.Random(a.seed).sample(ids, max(1, round(len(ids) * a.fraction))))
        Path(a.out).write_text(json.dumps(pick), encoding="utf-8")
        print(f"[sample] {len(pick)} of {len(ids)} entries -> {a.out}")
        return

    # glob patterns may arrive unexpanded when the shell found no match for an optional stage
    latest_rec = latest(a.records)
    if a.cmd == "missing":
        todo = sorted(k for k in queries if k not in latest_rec)
        Path(a.out).write_text(json.dumps(todo), encoding="utf-8")
        print(f"[missing] {len(todo)} entries without any record -> {a.out}")
        return

    ids, hints = [], {}
    for sid in sorted(queries):
        rec = latest_rec.get(sid)
        if not rec:
            continue
        reasons = []
        if rec.get("status") in NO_BOX:
            facts = "；".join(rec.get("facts") or [])
            reasons.append(f"上一轮状态 {rec['status']}：{facts[:200]}")
        bad = mismatch(rec)
        if bad:
            reasons.append(f"记录声称看过 {','.join(bad)}，但运行时没有展示过；请只写实际做过的观察")
        if reasons:
            ids.append(sid)
            hints[sid] = " | ".join(reasons)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hard_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    (out / "hard_hints.json").write_text(json.dumps(hints, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[hard] {len(ids)} entries -> {out}")


if __name__ == "__main__":
    main()
