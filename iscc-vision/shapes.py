"""Three shape classes. Run python shapes.py train or python shapes.py check."""

import csv
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from experiment import ROOT, init, load, predict

NAMES = ["正方体", "长方体", "圆柱体"]


def render(group, label, elevation=None):
    # Orthographic projection. Each group uses the same camera, light and noise for all classes.
    rng = np.random.default_rng(45000 + group)
    rand = rng.uniform
    a = rand(0, 2 * np.pi)
    angle = rand(18, 70)
    e = np.deg2rad(angle if elevation is None else elevation)
    scale = rand(43, 57)
    cx, cy = rand(70, 90, 2)
    ca, sa = np.cos(a), np.sin(a)
    ce, se = np.cos(e), np.sin(e)

    def xy(x, y, z):
        return (
            cx + scale * (ca * x - sa * y),
            cy - scale * (se * (sa * x + ca * y) + ce * z),
        )

    bg = int(rand(167, 238))
    base = rand(85, 155)
    im = Image.new("L", (160, 160), bg)
    draw = ImageDraw.Draw(im)
    if label == 2:
        theta = np.linspace(0, 2 * np.pi, 65)[:-1]
        ring = [(0.5 * np.cos(t), 0.5 * np.sin(t)) for t in theta]
    else:
        u = 1.0 if label == 1 else 0.5
        ring = [(-u, -0.5), (u, -0.5), (u, 0.5), (-u, 0.5)]
    high = [xy(x, y, 0.5) for x, y in ring]
    low = [xy(x, y, -0.5) for x, y in ring]
    for j, (x, y) in enumerate(ring):
        dx, dy = x - ring[j - 1][0], y - ring[j - 1][1]
        norm = np.hypot(dx, dy)
        mx, my = (ca * dy + sa * dx) / norm, (sa * dy - ca * dx) / norm
        if my < 0:
            intensity = int(base * (0.73 - 0.3 * mx - 0.09 * my))
            draw.polygon([low[j - 1], low[j], high[j], high[j - 1]], intensity)
    draw.polygon(high, int(base * 1.25))
    grey = np.asarray(im.resize((32, 32), Image.Resampling.LANCZOS))
    return np.clip(grey + rng.normal(0, 4, grey.shape), 0, 255).astype("uint8")


def dataset(start, stop, angle=None):
    return np.stack([render(i, c, angle) for i in range(start, stop) for c in range(3)])


def run():
    if sys.argv[1:] == ["train"]:
        x = dataset(0, 500)
        y = np.arange(len(x)) % 3
        weights = fit(x, y, 18)
        np.savez(ROOT / "shapes.npz", *weights)
    weights = load("shapes")
    if len(sys.argv) > 1 and sys.argv[1] not in ("train", "check"):
        with Image.open(sys.argv[1]) as im:
            x = np.array(
                ImageOps.exif_transpose(im)
                .convert("L")
                .resize((32, 32), Image.Resampling.LANCZOS)
            )
        print(dict(zip(NAMES, predict(x[None], weights)[0].tolist())))
        return
    y = np.arange(300) % 3
    guesses = []
    with open(ROOT / "shapes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["组号", "俯角", "真实类别", "预测类别", *NAMES])
        for angle in [15, 45, 75]:
            x = dataset(500, 600, angle)
            scores = predict(x, weights)
            pred = scores.argmax(1)
            guesses.append(pred)
            print(
                angle,
                int((pred == y).sum()),
                np.bincount(3 * y + pred, minlength=9).reshape(3, 3),
            )
            for j, row in enumerate(scores):
                w.writerow([500 + j // 3, angle, NAMES[y[j]], NAMES[pred[j]], *row])
    ok = np.array(guesses) == y
    print(
        "all three correct",
        ok.all(0).sum(),
        "per class",
        ok.all(0).reshape(-1, 3).sum(0),
    )
    print(
        "15 to 45 corrections, regressions",
        ((~ok[0]) & ok[1]).sum(),
        (ok[0] & (~ok[1])).sum(),
    )


def fit(x, y, epochs):
    batches = len(x) // 60
    rng = np.random.default_rng(95)
    weights = init()
    weights[-2:] = [
        (rng.normal(size=(24, 3)) * np.sqrt(2 / 24)).astype("f"),
        np.zeros(3, "f"),
    ]
    m = [np.zeros_like(p) for p in weights]
    v = [np.zeros_like(p) for p in weights]
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        total = 0
        for idx in np.array_split(order, batches):
            loss, grad = predict(x[idx], weights, y[idx])
            total += loss
            step += 1
            for w, g, b, s in zip(weights, grad, m, v):
                b *= 0.9
                b += 0.1 * g
                s *= 0.999
                s += 0.001 * g * g
                w -= (
                    0.002
                    * (b / (1 - 0.9**step))
                    / (np.sqrt(s / (1 - 0.999**step)) + 1e-8)
                )
        print(epoch + 1, round(total / batches, 5), flush=True)
    return weights


if __name__ == "__main__":
    run()
