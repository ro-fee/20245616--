"""诊断工具：重复框簇、面积分档准确率。

用于定位错误集中的人群，不直接参与提交生成。
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from . import metrics as ms
from . import geometry as mz


def res_of(rec):
    return (640, 360) if rec["visible"].endswith(".jpg") else (1920, 1080)


def dup_clusters(pred, queries, thr=0.85):
    """Group queries on the same image whose predicted boxes coincide.

    Premise (6.4): different queries on one image almost always mean different
    objects, so a duplicate box implies at least one is wrong.
    """
    by_img = defaultdict(list)
    for qid, box in pred.items():
        if box is None or qid not in queries:
            continue
        by_img[queries[qid]["visible"]].append((qid, box))

    clusters = []
    for members in by_img.values():
        used = set()
        for i, (qa, ba) in enumerate(members):
            if qa in used:
                continue
            group = [qa]
            for qb, bb in members[i + 1:]:
                if qb in used:
                    continue
                if mz.iou(ba, bb) >= thr:
                    group.append(qb)
                    used.add(qb)
            if len(group) > 1:
                used.add(qa)
                clusters.append(group)
    return clusters


def area_bands(pred, labels, bands=((0, 0.01), (0.01, 0.03), (0.03, 0.05),
                                    (0.05, 0.10), (0.10, 1.01))):
    """Accuracy vs predicted-box area. 6.4 found accuracy REVERSES on big boxes."""
    rows = []
    for lo, hi in bands:
        sel = [q for q in labels
               if pred.get(q) and lo <= mz.box_area_frac(pred[q]) < hi]
        if not sel:
            rows.append((lo, hi, 0, 0.0))
            continue
        hits = sum(1 for q in sel
                   if mz.iou(pred[q], labels[q]["bbox"]) >= ms.IOU_THR)
        rows.append((lo, hi, len(sel), hits / len(sel)))
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pred", required=True, help="JSONL with qid/bbox")
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json")))
    labels = json.load(open(args.labels))
    recs = ms.load_jsonl(args.pred)
    pred = {q: r.get("bbox") for q, r in recs.items() if r.get("bbox")}

    acc, n, hits = ms.accuracy(pred, labels)
    print(f"labelled accuracy: {acc:.4f} ({len(hits)}/{n})")

    print("\n--- area bands (predicted area vs accuracy) ---")
    for lo, hi, cnt, a in area_bands(pred, labels):
        print(f"  [{lo:.2f},{hi:.2f})  n={cnt:<5} acc={a:.4f}")

    print("\n--- duplicate-box clusters ---")
    cl = dup_clusters(pred, queries)
    members = [q for g in cl for q in g]
    lab_members = [q for q in members if q in labels]
    print(f"  clusters={len(cl)} members={len(members)} labelled={len(lab_members)}")
    if lab_members:
        inside = sum(1 for q in lab_members
                     if mz.iou(pred[q], labels[q]["bbox"]) >= ms.IOU_THR)
        outside = [q for q in labels if q in pred and q not in set(members)]
        out_hits = sum(1 for q in outside
                       if mz.iou(pred[q], labels[q]["bbox"]) >= ms.IOU_THR)
        print(f"  in-cluster  acc={inside/len(lab_members):.4f} (n={len(lab_members)})")
        print(f"  out-cluster acc={out_hits/len(outside):.4f} (n={len(outside)})")
        # exclusivity premise: is the GT box outside every sibling box?
        excl = 0
        wrong = [q for q in lab_members
                 if mz.iou(pred[q], labels[q]["bbox"]) < ms.IOU_THR]
        for q in wrong:
            sibs = [g for g in cl if q in g][0]
            gt = labels[q]["bbox"]
            if all(mz.iou(gt, pred[s]) < ms.IOU_THR for s in sibs if s in pred):
                excl += 1
        if wrong:
            print(f"  exclusivity: GT outside all sibling boxes for "
                  f"{excl}/{len(wrong)} = {excl/len(wrong):.3f} of in-cluster errors")

    print("\n--- collisions (diagnostic only) ---")
    print(f"  pairs={len(ms.collisions(pred, queries))}")


if __name__ == "__main__":
    main()
