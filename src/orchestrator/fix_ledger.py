"""Submission ledger: build, propose fixes, apply verified fixes, validate, pack.

  init     latest boxed worker record per entry -> submission queries.json
           (reviewed beats candidate; missing entries get the fallback box) + backup
  propose  screening findings with a suggested box + rule_scan copy proposals
           -> verify tasks (hints) for kagent-verifier, one per entry
  apply    accepted / modified / reverted decisions -> submission; validates against
           the backup (same ids, original fields untouched, legal boxes) and writes
           the zip with queries.json at its root
The submission file is only ever written here, never by an agent.
"""
import argparse
import collections
import json
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
sys.path.insert(0, str(PROJECT / "tools" / "core"))
from _shared import boxed  # noqa: E402
from _views import read_jsonl  # noqa: E402
from common import load_queries  # noqa: E402

PLACEHOLDER = [0.25, 0.25, 0.75, 0.75]
FIELDS = ("visible", "infrared", "depth", "query")
RANK = {"reviewed": 3, "pending_review": 2, "candidate": 1}


def init(args):
    _, _, queries = load_queries(args.dataset)
    best = {}
    for path in args.records:
        for rec in read_jsonl(path):
            sid = rec.get("sample_id")
            if sid in queries and boxed(rec) and rec.get("status") != "withheld":
                r = RANK.get(rec.get("status"), 3)
                if sid not in best or r >= best[sid][0]:
                    best[sid] = (r, rec["bbox"])
    sub = {k: {**{f: v[f] for f in FIELDS}, "bbox": [round(c, 6) for c in best.get(k, (0, PLACEHOLDER))[1]]}
           for k, v in queries.items()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "queries.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(out / "queries.json", out / "queries.backup.json")
    # entries that only carry the placeholder: path-B predictions should replace them at arbitration
    fallback = sorted(k for k in sub if k not in best)
    (out / "fallback_ids.json").write_text(json.dumps(fallback), encoding="utf-8")
    print(f"[init] {len(sub)} entries, boxed {len(best)}, fallback {len(fallback)} -> {out} (fallback_ids.json)")


def propose(args):
    sub = json.loads(Path(args.submission).read_text(encoding="utf-8"))
    tasks = {}
    for path in args.findings or []:
        for f in read_jsonl(path):
            if f.get("entry_id") in sub:
                t = tasks.setdefault(f["entry_id"], {"old": sub[f["entry_id"]]["bbox"], "notes": []})
                t["notes"].append(f"{f['worker']}: {f['verdict']} 现在={f['current']} 应为={f['correct']} "
                                  f"置信度={f['confidence']}" + (f" 建议={f['new']}" if f.get("new") else ""))
                if f.get("new"):
                    t.setdefault("new", f["new"])
    if args.scan:
        for s in json.loads(Path(args.scan).read_text(encoding="utf-8")):
            p = s.get("proposal")
            target = p["id"] if p else (s["ids"][0] if s["scan"] in ("ordinal_overlap", "placeholder") else None)
            if target in sub:
                t = tasks.setdefault(target, {"old": sub[target]["bbox"], "notes": []})
                t["notes"].append(f"rule_scan {s['scan']}: {s['reason']}" + (f" 可复制 {p['from']} 的框" if p else ""))
                if p:
                    t.setdefault("new", p["new"])
    hints = {k: (f"OLD={v['old']} PROPOSED={v.get('new')} | " + " | ".join(v["notes"])) for k, v in tasks.items()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verify_hints.json").write_text(json.dumps(hints, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "verify_ids.json").write_text(json.dumps(sorted(hints)), encoding="utf-8")
    print(f"[propose] {len(hints)} entries to verify ({sum(1 for v in tasks.values() if v.get('new'))} with a box)")


def validate(sub, backup):
    errs = []
    if set(sub) != set(backup):
        errs.append(f"id set differs: {len(sub)} vs {len(backup)}")
    for k, v in sub.items():
        if any(v.get(f) != backup.get(k, {}).get(f) for f in FIELDS):
            errs.append(f"{k}: original field changed")
        x1, y1, x2, y2 = v["bbox"]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            errs.append(f"{k}: illegal bbox {v['bbox']}")
    return errs


def apply(args):
    path = Path(args.submission)
    sub = json.loads(path.read_text(encoding="utf-8"))
    backup = json.loads(path.with_name("queries.backup.json").read_text(encoding="utf-8"))
    last = {}
    for p in args.decisions:
        for d in read_jsonl(p):
            last[d["sample_id"]] = d
    changed, stats = [], collections.Counter()
    for sid, d in last.items():
        stats[d["decision"]] += 1
        if d["decision"] in ("accept", "modify"):
            sub[sid]["bbox"] = [round(c, 6) for c in d["new"]]
        elif d["decision"] == "revert":
            sub[sid]["bbox"] = backup[sid]["bbox"]
    errs = validate(sub, backup)
    if errs:
        raise SystemExit("[apply] validation failed:\n  " + "\n  ".join(errs[:20]))
    for sid in sub:
        if sub[sid]["bbox"] != backup[sid]["bbox"]:
            changed.append({"id": sid, "query": sub[sid]["query"], "old": backup[sid]["bbox"],
                            "new": sub[sid]["bbox"], "reason": last.get(sid, {}).get("reason")})
    path.write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
    (path.parent / "changes.json").write_text(json.dumps(changed, ensure_ascii=False, indent=1), encoding="utf-8")
    zip_path = Path(args.zip or path.parent.with_suffix(".zip"))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(path, "queries.json")
    print(f"[apply] decisions {dict(stats)}; changed vs backup {len(changed)} "
          f"({len(changed) / len(sub):.2%}); validation passed; {zip_path} {zip_path.stat().st_size} bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--dataset", required=True)
    p.add_argument("--records", nargs="+", required=True, help="answers.jsonl / results.jsonl files, oldest first")
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("propose"); p.add_argument("--submission", required=True)
    p.add_argument("--findings", nargs="*"); p.add_argument("--scan"); p.add_argument("--out-dir", required=True)
    p = sub.add_parser("apply"); p.add_argument("--submission", required=True)
    p.add_argument("--decisions", nargs="+", required=True); p.add_argument("--zip")
    a = ap.parse_args()
    {"init": init, "propose": propose, "apply": apply}[a.cmd](a)
