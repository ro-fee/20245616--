"""MRQC final grading, depth-direction calibration and training-set export.

Grade rules (label-free, applied to every sample):
  A  boxed (candidate/reviewed), rho1 >= 0.5, rho_f >= 0.6 (or no flip run), no sibling clash
  B  hard sample resolved in R2/R3:
       - R2 agrees with main (IoU >= 0.5)                       -> main box
       - R3 verdicts in both orders agree on one box, and the
         corroboration gate passes                              -> that box
  C  everything else (kept as arbitration evidence, never trained on)

Corroboration gate (same rule as src/ensemble/corroborate.py): a box that replaces
the main answer must be backed by an independent view (blind or flip pass, IoU >=
0.5); the main answer is never overturned while an independent view still endorses it.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
sys.path.insert(0, str(PROJECT / "tools" / "core"))
from _shared import iou, normalize  # noqa: E402
from common import load_queries  # noqa: E402
from depth_order import box_depth, load_depth  # noqa: E402
from qc_probes import box, load_stage  # noqa: E402
from validate_annotations import validate  # noqa: E402

WEIGHT = {"A": 1.0, "B": 0.7}


def verdict_pick(vab, vba):
    """Return 'main' / 'r2' when both orders agree, else None. ab: A=main, ba: A=r2."""
    if not vab or not vba:
        return None
    map_ab = {"A": "main", "B": "r2"}.get(vab["verdict"])
    map_ba = {"A": "r2", "B": "main"}.get(vba["verdict"])
    return map_ab if map_ab and map_ab == map_ba else None


def grade(args):
    root, _, queries = load_queries(args.dataset)
    probes = json.load(open(args.probes, encoding="utf-8"))
    main, blind, flip, r2 = (load_stage(p) for p in (args.main, args.blind, args.flip, args.r2))
    vab, vba = load_stage(args.verdicts_ab), load_stage(args.verdicts_ba)
    hard = set(json.load(open(args.hard_ids, encoding="utf-8")))
    labels, stats = {}, collections.Counter()
    for sid in queries:
        m, pr = box(main.get(sid)), probes.get(sid, {})
        views = [v for v in (box(blind.get(sid)), box(flip.get(sid))) if v]
        g, chosen, why = "C", None, "unresolved"
        if sid not in hard and m:
            g, chosen, why = "A", m, "consistent"
        elif sid in hard:
            b2 = box(r2.get(sid))
            if m and b2 and iou(m, b2) >= 0.5:
                g, chosen, why = "B", m, "r2_confirms_main"
            elif m and b2:
                pick = verdict_pick(vab.get(sid), vba.get(sid))
                endorsed = any(iou(m, v) >= 0.5 for v in views)
                backed = any(iou(b2, v) >= 0.5 for v in views)
                if pick == "main":
                    g, chosen, why = "B", m, "judge_keeps_main"
                elif pick == "r2" and backed and not endorsed:
                    g, chosen, why = "B", b2, "judge_adopts_r2_corroborated"
                elif pick == "r2":
                    why = "judge_adopts_r2_uncorroborated"
            elif b2 and not m:
                backed = any(iou(b2, v) >= 0.5 for v in views)
                g, chosen, why = ("B", b2, "r2_recovers_unresolved") if backed else ("C", b2, why)
        stats[f"{g}:{why}"] += 1
        if chosen:
            size = next(r["image_size"] for r in (main.get(sid), r2.get(sid)) if r and "image_size" in r)
            labels[sid] = {**queries[sid], "bbox_px": chosen, "bbox": normalize(chosen, *size),
                           "grade": g, "weight": WEIGHT.get(g, 0.0), "why": why,
                           "categories": pr.get("categories")}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "graded.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    train = {k: {f: v[f] for f in ("visible", "infrared", "depth", "query", "bbox")} | {"weight": v["weight"]}
             for k, v in labels.items() if v["grade"] in WEIGHT}
    check = {k: {"bbox_px": v["bbox_px"]} for k, v in labels.items() if v["grade"] in WEIGHT}
    (out / "r0_input.json").write_text(json.dumps(check), encoding="utf-8")
    report, _, _ = validate(args.dataset, out / "r0_input.json", "pixels", allow_partial=True)
    (out / "teacher_labels.json").write_text(json.dumps(train, ensure_ascii=False), encoding="utf-8")
    print(f"[grade] {dict(sorted(stats.items()))}")
    print(f"[grade] R0 {report['status']} invalid={len(report['invalid'])}; "
          f"train A+B = {len(train)} -> {out / 'teacher_labels.json'}")


def calibrate_depth(args):
    """Vote the depth value direction per data source from grade-A boxes on the same image:
    of two boxes, the one whose bottom edge is lower in the frame is usually nearer."""
    root, _, queries = load_queries(args.dataset)
    graded = json.load(open(args.graded, encoding="utf-8"))
    by_image = collections.defaultdict(list)
    for sid, rec in graded.items():
        if rec["grade"] == "A":
            by_image[rec["depth"]].append(rec["bbox"])
    votes = collections.defaultdict(collections.Counter)
    for depth_rel, boxes in by_image.items():
        depth = load_depth(root / depth_rel)
        dh, dw = depth.shape
        boxes = [[round(b[0] * dw), round(b[1] * dh), max(round(b[0] * dw) + 1, round(b[2] * dw)),
                  max(round(b[1] * dh) + 1, round(b[3] * dh))] for b in boxes]
        meds = [(b, box_depth(depth, b)[0]) for b in boxes]
        meds = [(b, d) for b, d in meds if d is not None]
        source = Path(depth_rel).parent.as_posix()
        for i, (b1, d1) in enumerate(meds):
            for b2, d2 in meds[i + 1:]:
                if abs(b1[3] - b2[3]) > 0.1 * depth.shape[0] and d1 != d2:
                    lower_is_smaller = (d1 < d2) == (b1[3] > b2[3])
                    votes[source]["near_small" if lower_is_smaller else "near_large"] += 1
    result = {}
    for source, c in votes.items():
        top, n = c.most_common(1)[0], sum(c.values())
        clear = n >= 20 and top[1] / n >= 0.65          # otherwise leave the prior in charge
        result[source] = {"direction": top[0] if clear else "uncertain", "votes": dict(c)}
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"[depth] {result}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade")
    for name in ("dataset", "probes", "main", "blind", "flip", "r2", "verdicts-ab", "verdicts-ba",
                 "hard-ids", "out-dir"):
        g.add_argument(f"--{name}", required=name not in ("flip", "r2", "verdicts-ab", "verdicts-ba"))
    c = sub.add_parser("calibrate-depth")
    c.add_argument("--dataset", required=True)
    c.add_argument("--graded", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    grade(a) if a.cmd == "grade" else calibrate_depth(a)
