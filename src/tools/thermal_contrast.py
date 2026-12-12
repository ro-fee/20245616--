"""Score candidate boxes by infrared contrast against a surrounding ring (skill s-modal).

    delta_j = mean(box_j) - mean(ring_j),   z_j = delta_j / (std(ring_j) + eps)
Contrast against the local ring is more stable than absolute brightness: a whole
sunlit wall is bright but has no contrast with its surroundings.
"""
import argparse
import numpy as np
from PIL import Image
from _shared import boxes_arg, clip_box, emit, load_boxes, require, to_modality


def gray(path):
    with Image.open(path) as image:
        array = np.asarray(image).astype(float)
    return array.mean(axis=2) if array.ndim == 3 else array


def contrast(ir, box, ring=0.5):
    h, w = ir.shape
    x1, y1, x2, y2 = box
    mx, my = max(2, round((x2 - x1) * ring)), max(2, round((y2 - y1) * ring))
    ox1, oy1, ox2, oy2 = clip_box([x1 - mx, y1 - my, x2 + mx, y2 + my], w, h)
    outer = ir[oy1:oy2, ox1:ox2]
    mask = np.ones(outer.shape, bool)
    mask[y1 - oy1:y2 - oy1, x1 - ox1:x2 - ox1] = False
    inner, ring_vals = ir[y1:y2, x1:x2], outer[mask]
    if inner.size == 0 or ring_vals.size == 0:
        return None
    delta = float(inner.mean() - ring_vals.mean())
    return {"box_mean": float(inner.mean()), "ring_mean": float(ring_vals.mean()),
            "delta": delta, "z": delta / (float(ring_vals.std()) + 1e-6)}


def score(ir_path, boxes, rgb_size, ring=0.5):
    ir = gray(ir_path)
    isize = (ir.shape[1], ir.shape[0])
    rows = []
    for cid, box in boxes.items():
        stats = contrast(ir, to_modality(box, rgb_size, isize), ring)
        rows.append({"id": cid, "bbox_px": box, **(stats or {"z": None})})
    ranked = sorted([r for r in rows if r["z"] is not None], key=lambda r: -r["z"])
    return {"source": ir_path, "hottest_first": [r["id"] for r in ranked], "candidates": rows,
            "note": "z > 2 is a clear warm target; |z| < 1 means no thermal evidence",
            "registration": "unverified", "use_for": "ranking_and_verification_only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infrared", required=True)
    parser.add_argument("--rgb-size", type=int, nargs=2, required=True, metavar=("W", "H"))
    parser.add_argument("--boxes")
    parser.add_argument("--box", type=int, nargs=4, action="append")
    parser.add_argument("--ring", type=float, default=0.5)
    args = parser.parse_args()
    cands = load_boxes(args.boxes) if args.boxes else {}
    cands.update({f"c{i + 1}": b for i, b in enumerate(boxes_arg(args.box))})
    require(cands, "At least one box required")
    emit(score(args.infrared, cands, tuple(args.rgb_size), args.ring))
