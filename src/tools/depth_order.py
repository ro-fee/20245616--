"""Order candidate boxes from near to far using the depth image (skill s-modal, s-rank key `depth`).

The value direction of the depth file is unverified (core/modality_stats.py reports
`value_direction: unverified`), so it is estimated with a ground-plane prior: the
bottom of a street-level frame is usually closer than the top.
    sigma = sign(median(top band) - median(bottom band))
    nearness key = sigma * median_nonzero(depth in box)     (smaller = nearer)
If |top - bottom| is small relative to the spread (margin < 0.15), the direction
is reported as uncertain and the agent must not rely on depth alone. Sparse 16-bit
depth (many zero pixels, values clipped near a round maximum) is common; when the
direction of a data source has been calibrated once from agent-confirmed near/far
pairs, pass it with --direction to skip the prior.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from _shared import boxes_arg, emit, load_boxes, require, to_modality


def load_depth(path):
    with Image.open(path) as image:
        array = np.asarray(image).astype(float)
    if array.ndim == 3:
        array = array[..., 0]
    return array


def direction(depth, band=0.15):
    h = depth.shape[0]
    valid = np.isfinite(depth) & (depth > 0)
    top, bottom = depth[: int(h * band)], depth[int(h * (1 - band)):]
    tv, bv = top[valid[: int(h * band)]], bottom[valid[int(h * (1 - band)):]]
    if tv.size == 0 or bv.size == 0:
        return 1.0, 0.0
    t, b = float(np.median(tv)), float(np.median(bv))
    spread = float(np.percentile(depth[valid], 95) - np.percentile(depth[valid], 5)) or 1.0
    return (1.0 if t > b else -1.0), abs(t - b) / spread


def box_depth(depth, box):
    x1, y1, x2, y2 = box
    patch = depth[y1:y2, x1:x2]
    good = patch[np.isfinite(patch) & (patch > 0)]
    return (float(np.median(good)) if good.size else None), float(good.size / max(1, patch.size))


def order(depth_path, boxes, rgb_size, direction_override=None):
    depth = load_depth(depth_path)
    dsize = (depth.shape[1], depth.shape[0])
    sigma, margin = direction(depth)
    source = "ground_prior"
    if direction_override:
        sigma, margin, source = (1.0 if direction_override == "near_small" else -1.0), 1.0, "calibrated"
    rows = []
    for cid, box in boxes.items():
        mapped = to_modality(box, rgb_size, dsize)
        med, coverage = box_depth(depth, mapped)
        key = None if med is None else sigma * med
        rows.append({"id": cid, "bbox_px": box, "depth_median": med, "valid_fraction": coverage,
                     "near_key": key})
    ranked = sorted([r for r in rows if r["near_key"] is not None], key=lambda r: r["near_key"])
    for rank, row in enumerate(ranked, 1):
        row["near_rank"] = rank
    keys = [r["near_key"] for r in ranked]
    gaps = [b - a for a, b in zip(keys, keys[1:])]
    spread = (max(keys) - min(keys)) if len(keys) > 1 else 0.0
    return {"source": str(Path(depth_path)), "direction_sigma": sigma,
            "direction_margin": round(margin, 4), "direction_source": source, "direction_confident": margin >= 0.15,
            "nearest_to_farthest": [r["id"] for r in ranked], "candidates": rows,
            "min_gap_ratio": (min(gaps) / spread) if gaps and spread else None,
            "registration": "unverified", "use_for": "ranking_and_verification_only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", required=True, help="depth image path")
    parser.add_argument("--rgb-size", type=int, nargs=2, required=True, metavar=("W", "H"))
    parser.add_argument("--boxes", help="JSON file {id: [x1,y1,x2,y2]}")
    parser.add_argument("--box", type=int, nargs=4, action="append")
    parser.add_argument("--direction", choices=["near_small", "near_large"],
                        help="calibrated value direction of this data source")
    args = parser.parse_args()
    cands = load_boxes(args.boxes) if args.boxes else {}
    cands.update({f"c{i + 1}": b for i, b in enumerate(boxes_arg(args.box))})
    require(cands, "At least one box required")
    emit(order(args.depth, cands, tuple(args.rgb_size), args.direction))
