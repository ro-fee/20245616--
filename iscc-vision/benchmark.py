"""Evaluate held-out full scenes with class-agnostic one-to-one IoU matching."""

import argparse
import csv
import json
from pathlib import Path

import cv2

from synthetic import board
from vision import Vision, annotate


def iou(a, b):
    x, y, u, v = a
    l, t, r, d = b
    inter = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
    return inter / ((u - x) * (v - y) + (r - l) * (d - t) - inter)


def assess(pred, gt):
    objs = pred["objects"]
    expected = gt["objects"]
    edges = sorted(
        (
            (iou(o["box"], e["box"]), i, j)
            for i, o in enumerate(objs)
            for j, e in enumerate(expected)
        ),
        reverse=True,
    )
    used = set()
    matched = set()
    correct = colors = 0
    for overlap, i, j in edges:
        if overlap < 0.5 or i in used or j in matched:
            continue
        used.add(i)
        matched.add(j)
        colors += int(objs[i]["color"] == expected[j]["color"])
        correct += int(objs[i]["label"] == expected[j]["label"])
    task = gt["task"]
    target = pred["target"]
    card_ok = pred["task"] == task and len(pred["cards"]) == 1
    hit = (
        target is not None
        and target["label"] == task
        and any(
            e["label"] == task
            and (not gt["color"] or target["color"] == e["color"] == gt["color"])
            and iou(e["box"], target["box"]) >= 0.5
            for e in expected
        )
    )
    return {
        "card": int(card_ok),
        "boxes": len(objs),
        "matched": len(matched),
        "classified": correct,
        "colors": colors,
        "success": int(card_ok and hit),
        "wrong": int(target is not None and not hit),
        "abstain": int(target is None),
        "state": pred["state"],
    }


def evaluate(start, n, out):
    if n < 1:
        raise ValueError("n must be positive")
    detector = Vision()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for split, hard in [("regular", False), ("stress", True), ("rgb", False)]:
        rows = []
        saved = set()
        for i in range(start, start + n):
            im, gt = board(i, hard, rgb_test=split == "rgb")
            pred = detector.process(im, color=gt["color"])
            row = assess(pred, gt)
            rows.append(
                dict(seed=i, task=gt["task"], color=gt["color"], tilt=gt["tilt"], **row)
            )
            kind = "ok" if row["success"] else "miss" if row["abstain"] else "error"
            if kind not in saved:
                saved.add(kind)
                stem = split + "_" + kind
                cv2.imwrite(str(out / (stem + ".png")), annotate(im, pred))
                (out / (stem + ".json")).write_text(
                    json.dumps({"seed": i, "truth": gt, "prediction": pred}, indent=2),
                    encoding="utf8",
                )
        with open(out / (split + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        sums = {
            k: sum(r[k] for r in rows)
            for k in [
                "card",
                "boxes",
                "matched",
                "classified",
                "colors",
                "success",
                "wrong",
                "abstain",
            ]
        }
        assert sums["success"] + sums["wrong"] + sums["abstain"] == n
        results[split] = dict(start=start, n=n, **sums)
        print(split, results[split], flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=90000)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    evaluate(a.start, a.n, a.out)
