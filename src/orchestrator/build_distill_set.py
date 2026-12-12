"""Assemble the distillation set from several labelling batches.

Each batch is a train.json from author_cycle.py export (cycle-verified authored
queries, plus student-corroborated rows) or a graded.json from qc_grade.py.
Steps:
  1. merge batches in time order; a later batch overrides an earlier one per id
  2. weights: A = 1.0, B = 0.7, student-corroborated B = 0.5
  3. split by image: val images first, then one training shard per batch group
     (--shard-of BATCH=SHARD). Students trained on different supervision batches
     make errors that are less correlated than students that only differ in seed.
  4. write a dataset view (queries.json + hard-linked images) and the label/split
     files that src/train/distill_lora.py reads (--labels, --train-qids)
"""
import argparse
import collections
import json
import random
from pathlib import Path

from _views import make_view

WEIGHT = {"A": 1.0, "B": 0.7}
CORROBORATED_WEIGHT = 0.5


def load_batch(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else [{**v, "id": k} for k, v in data.items()]
    return {r["id"]: r for r in rows if r.get("grade") in WEIGHT}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", nargs="+", required=True, metavar="NAME=PATH", help="in time order")
    ap.add_argument("--image-root", required=True, help="root the batch image paths are relative to")
    ap.add_argument("--shard-of", nargs="+", required=True, metavar="NAME=SHARD")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    shard_of = dict(s.split("=", 1) for s in args.shard_of)
    merged, origin = {}, {}
    for item in args.batch:
        name, path = item.split("=", 1)
        for rid, row in load_batch(path).items():
            merged[rid], origin[rid] = row, name
    by_image = collections.defaultdict(list)
    for rid, row in merged.items():
        by_image[row["visible"]].append(rid)
    images = sorted(by_image)
    random.Random(args.seed).shuffle(images)
    val_imgs = set(images[:int(len(images) * args.val_ratio)])

    labels, splits = {}, collections.defaultdict(list)
    for img, rids in by_image.items():
        # an image belongs to the shard of its latest batch, so no image is split across shards
        shard = "val" if img in val_imgs else shard_of[max((origin[r] for r in rids),
                                                           key=[b.split("=")[0] for b in args.batch].index)]
        for rid in rids:
            row = merged[rid]
            w = CORROBORATED_WEIGHT if row.get("why") == "student_corroborated" else WEIGHT[row["grade"]]
            labels[rid] = {"query": row["query"], "bbox": row["bbox"], "weight": w, "grade": row["grade"],
                           "batch": origin[rid]}
            splits[shard].append(rid)
    out = Path(args.out)
    make_view(out / "dataset", {rid: merged[rid] for rid in merged}, args.image_root)
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    for shard, rids in splits.items():
        (out / f"split_{shard}.json").write_text(json.dumps(sorted(rids)), encoding="utf-8")
    shard_imgs = {s: {merged[r]["visible"] for r in rids} for s, rids in splits.items()}
    names = list(shard_imgs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (shard_imgs[a] & shard_imgs[b]), f"image overlap between {a} and {b}"
    print(f"[distill] {len(labels)} rows from {len(by_image)} images; "
          + ", ".join(f"{s}: {len(r)} rows / {len(shard_imgs[s])} images" for s, r in sorted(splits.items())))
    print(f"[distill] grades {dict(collections.Counter(l['grade'] for l in labels.values()))}; "
          f"image-disjoint check passed -> {out}")


if __name__ == "__main__":
    main()
