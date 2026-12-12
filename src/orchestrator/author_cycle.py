"""Describe-then-ground cycle for building the external training set.

  init    collected images -> authoring view (one task per image)
  build   authored queries (+ rewrites) -> grounding view (one task per query, no boxes)
  check   authored box vs blind grounding box:
            IoU >= 0.7 and grounding self-check passed -> grade A
            IoU >= 0.5                                 -> grade B
            otherwise                                  -> ambiguous: rewrite once, then drop
  export  accepted rows of all rounds -> train.json in the format of 半决赛训练集 (list of records)
          Paths in train.json are relative to the authoring view, which holds every image.

A description is kept only if a session that never saw the box finds the same
object again, which checks the box and the uniqueness of the description at once.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

from _views import latest_by, make_view, read_jsonl
from run_batch import image_key

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
from _shared import boxed, iou  # noqa: E402

TASK = "(authoring task) Write referring expressions for this image."


def init(args):
    root = Path(args.images_root).resolve()
    records = {}
    for vis in sorted(root.glob("Images/*/visible/*")):
        source, stem = vis.parts[-3], vis.stem
        rec = {"visible": vis.relative_to(root).as_posix(), "query": TASK}
        for modal in ("infrared", "depth"):
            hits = list(vis.parent.parent.joinpath(modal).glob(stem + ".*"))
            if hits:
                rec[modal] = hits[0].relative_to(root).as_posix()
        records[f"{source}_{stem}"] = rec
    make_view(args.out, records, root)
    print(f"[init] {len(records)} image tasks -> {args.out}")


def live_queries(stage_dirs):
    rows = [r for d in stage_dirs for f in sorted(Path(d).glob("*/authored.jsonl"))
            for r in read_jsonl(f) if r.get("query_id")]
    live = {r["query_id"]: r for r in rows}
    for r in rows:
        if r.get("rewrite_of"):
            live.pop(r["rewrite_of"], None)
    return live


def build(args):
    view = Path(args.view).resolve()
    tasks = json.loads((view / "queries.json").read_text(encoding="utf-8"))
    live = live_queries(args.stages)
    if args.only_rewrites:
        live = {k: v for k, v in live.items() if v.get("rewrite_of")}
    records = {qid: {**{k: v for k, v in tasks[r["image_id"]].items() if k != "query"},
                     "query": r["query"]} for qid, r in live.items()}
    out = make_view(args.out, records, view)
    (out / "authored_boxes.json").write_text(json.dumps(live, ensure_ascii=False), encoding="utf-8")
    kinds = collections.Counter(r["kind"] for r in live.values())
    print(f"[build] {len(live)} queries from {len({r['image_id'] for r in live.values()})} images, {dict(kinds)}")


def check(args):
    gview = Path(args.gview).resolve()
    authored = json.loads((gview / "authored_boxes.json").read_text(encoding="utf-8"))
    gq = json.loads((gview / "queries.json").read_text(encoding="utf-8"))
    priors = {}
    ground = latest_by(read_jsonl(args.grounding))
    accepted, rewrite, stats = {}, collections.defaultdict(list), collections.Counter()
    scope = set(json.load(open(args.ids, encoding="utf-8"))) if args.ids else set(authored)
    for qid, rec in authored.items():
        if qid not in scope:
            continue
        g = ground.get(qid, {})
        gbox = boxed(g)
        score = iou(rec["bbox_px"], gbox) if gbox else 0.0
        if score >= 0.7 and g.get("status") == "reviewed" and g.get("self_check_passed"):
            grade = "A"
        elif score >= 0.5:
            grade = "B"
        else:
            grade = None
        stats[grade or ("rewrite" if not rec.get("rewrite_of") else "drop")] += 1
        if grade:
            accepted[qid] = {**rec, **gq[qid], "grade": grade, "cycle_iou": round(score, 4)}
        elif not rec.get("rewrite_of"):
            if args.prior_stage:
                priors[rec["image_id"]] = (Path(args.prior_stage).resolve() /
                                           image_key(gq[qid]["visible"]) / "authored.jsonl")
            rewrite[rec["image_id"]].append(
                f"REWRITE query_id={qid} 原描述=\"{rec['query']}\" 原框={rec['bbox_px']} "
                f"盲定位框={gbox} IoU={score:.2f}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "accepted.json").write_text(json.dumps(accepted, ensure_ascii=False), encoding="utf-8")
    hints = {img: " | ".join(items) + (f" | PRIOR={priors[img]}" if img in priors else "")
             for img, items in rewrite.items()}
    (out / "rewrite_hints.json").write_text(json.dumps(hints, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rewrite_ids.json").write_text(json.dumps(sorted(hints)), encoding="utf-8")
    print(f"[check] {dict(stats)}; images needing rewrite: {len(hints)}")


def export(args):
    rows = []
    for path in args.accepted:
        for qid, rec in json.loads(Path(path).read_text(encoding="utf-8")).items():
            rows.append({**{f: rec[f] for f in ("visible", "infrared", "depth", "query") if f in rec},
                         "bbox": rec["bbox"], "id": qid, "grade": rec["grade"],
                         "kind": rec["kind"], "style": rec["style"], "why": rec.get("why", "cycle")})
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[export] {len(rows)} rows, grades {dict(collections.Counter(r['grade'] for r in rows))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--images-root", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("build"); p.add_argument("--view", required=True)
    p.add_argument("--stages", nargs="+", required=True, help="authoring stage dirs, rewrite round last")
    p.add_argument("--only-rewrites", action="store_true", help="ground only rewritten queries")
    p.add_argument("--out", required=True)
    p = sub.add_parser("check"); p.add_argument("--gview", required=True)
    p.add_argument("--grounding", required=True, help="results.jsonl of the blind grounding stage")
    p.add_argument("--ids", help="only these queries were sent to blind grounding (select_active.py)")
    p.add_argument("--prior-stage", help="authoring stage dir whose authored.jsonl files the rewrite round extends")
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("export")
    p.add_argument("--accepted", nargs="+", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"init": init, "build": build, "check": check, "export": export}[a.cmd](a)
