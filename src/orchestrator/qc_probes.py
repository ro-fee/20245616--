"""MRQC rounds 1-3 bookkeeping: agreement and risk probes, hard-sample routing, judge pairs.

R0 (structure) is enforced at write time by tools/submit_answer.py and re-run on
export by qc_grade.py through core/validate_annotations.py.

Subcommands
  probes  R1 agreement (main vs blind) + label-free risk probes:
          rho1  = IoU(main, blind)                       independent re-annotation
          rho_f = IoU(main, unmirror(flip))              mirror consistency
          kappa = same-image boxes coincide (IoU >= 0.7) unless part-whole containment
          area  = box area fraction
          Writes probes.json and hard.json ({id: hint}) for the R2 run.
  pairs   For hard IDs whose R2 answer differs from the main answer, emit judge tasks
          in both A/B orders with hidden sources (R3 input). The two orders go to two
          separate stages (r3_ab, r3_ba) so the judge never sees both in one session.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
sys.path.insert(0, str(PROJECT / "tools" / "core"))
from _shared import area, boxed, containment, iou  # noqa: E402
from classify_query import classify  # noqa: E402
from common import load_queries  # noqa: E402

AREA_SMALL = 0.003


def load_stage(path):
    out = {}
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["sample_id"]] = rec       # later lines win (reruns append)
    return out


def box(rec):
    return boxed(rec)


def hint_for(reasons, cats):
    tips = {"blind_disagree": "盲复核与首轮答案不一致，请换一种解法从头判断",
            "flip_unstable": "镜像复核不稳定，警惕凭画面位置猜测",
            "sibling_clash": "与同图其他查询的框重合，加载 s-sibling 排除兄弟目标",
            "tiny": "目标极小，加载 s-small 逐级放大",
            "unresolved": "首轮未能确定（unresolved/deferred），按记录里的原因针对性处理",
            "self_check_failed": "首轮自检未通过",
            "claim_mismatch": "记录里写了看过某个模态，但运行时没有展示过；请重新实际观察后再写，不要写没做过的事"}
    route = {"Q2": "s-part", "Q3": "s-anchor", "Q4": "s-rank", "Q5": "s-group", "Q6": "s-partial",
             "Q7": "s-modal"}
    skills = sorted({route[c] for c in cats if c in route})
    return "；".join(tips[r] for r in reasons) + (f"。建议 Skill：{', '.join(skills)}" if skills else "")


def probes(args):
    _, _, queries = load_queries(args.dataset)
    main, blind, flip = load_stage(args.main), load_stage(args.blind), load_stage(args.flip)
    by_image = collections.defaultdict(list)
    for sid, rec in main.items():
        by_image[queries[sid]["visible"]].append(sid)
    report, hard = {}, {}
    for sid, rec in main.items():
        b, reasons = box(rec), []
        cats = classify(queries[sid]["query"])["categories"]
        if b is None:
            reasons.append("unresolved")
            report[sid] = {"reasons": reasons, "categories": cats}
            hard[sid] = hint_for(reasons, cats)
            continue
        bb, fb = box(blind.get(sid)), box(flip.get(sid))
        rho1 = iou(b, bb) if bb else None
        rho_f = iou(b, fb) if fb else None
        clash = []
        for other in by_image[queries[sid]["visible"]]:
            ob = box(main.get(other))
            if other == sid or ob is None:
                continue
            part_whole = containment(b, ob) >= 0.9 or containment(ob, b) >= 0.9
            if iou(b, ob) >= 0.7 and not (part_whole and iou(b, ob) < 0.9):
                clash.append(other)
        w, h = rec.get("image_size") or (1920, 1080)
        frac = area(b) / float(w * h)
        if rho1 is None or rho1 < 0.5:
            reasons.append("blind_disagree")
        if rho_f is not None and rho_f < 0.6:
            reasons.append("flip_unstable")
        if clash:
            reasons.append("sibling_clash")
        if frac < AREA_SMALL:
            reasons.append("tiny")
        if not rec.get("self_check_passed", True):
            reasons.append("self_check_failed")
        if any(isinstance(r, dict) and r.get("claim_mismatch") for r in (rec.get("modality_roles") or {}).values()):
            reasons.append("claim_mismatch")
        report[sid] = {"rho1": rho1, "rho_f": rho_f, "kappa": clash, "area_frac": frac,
                       "categories": cats, "reasons": reasons}
        if any(r in reasons for r in ("blind_disagree", "flip_unstable", "sibling_clash",
                                      "self_check_failed", "claim_mismatch")):
            hard[sid] = hint_for(reasons, cats)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probes.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "hard.json").write_text(json.dumps(hard, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "hard_ids.json").write_text(json.dumps(sorted(hard)), encoding="utf-8")
    counts = collections.Counter(r for v in report.values() for r in v["reasons"])
    print(f"[probes] {len(report)} samples, hard {len(hard)}; reasons {dict(counts)}")


def pairs(args):
    _, _, queries = load_queries(args.dataset)
    main, r2 = load_stage(args.main), load_stage(args.r2)
    hard = json.load(open(args.hard_ids, encoding="utf-8"))
    by_image = collections.defaultdict(list)
    for sid in queries:
        by_image[queries[sid]["visible"]].append(sid)
    tasks = {"ab": {}, "ba": {}}
    for sid in hard:
        a, b = box(main.get(sid)), box(r2.get(sid))
        if not (a and b and iou(a, b) < 0.5):
            continue
        others = "; ".join(queries[o]["query"] for o in by_image[queries[sid]["visible"]] if o != sid)
        for order, (x, y) in (("ab", (a, b)), ("ba", (b, a))):
            tasks[order][sid] = f"PAIR_ID={sid}__{order} A={x} B={y} 同图其他查询: {others}"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for order, hints in tasks.items():
        (out / f"judge_{order}.json").write_text(json.dumps(hints, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "judge_ids.json").write_text(json.dumps(sorted(tasks["ab"])), encoding="utf-8")
    print(f"[pairs] {len(tasks['ab'])} conflicting samples -> judge_ab.json / judge_ba.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probes")
    p.add_argument("--dataset", required=True)
    p.add_argument("--main", required=True)
    p.add_argument("--blind", required=True)
    p.add_argument("--flip")
    p.add_argument("--out-dir", required=True)
    q = sub.add_parser("pairs")
    q.add_argument("--dataset", required=True)
    q.add_argument("--main", required=True)
    q.add_argument("--r2", required=True)
    q.add_argument("--hard-ids", required=True)
    q.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    probes(a) if a.cmd == "probes" else pairs(a)
