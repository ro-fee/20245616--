"""Synthetic image-patch experiment. Run with Python 3.12, NumPy and Pillow."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
LABELS = ["cube", "cuboid"]
cards = [
    Image.open(ROOT / f"card{k}.png")
    .convert("L")
    .resize((96, 96), Image.Resampling.NEAREST)
    for k in (1, 2)
]


def scene(i):
    # Two cards per scene share pose, illumination and noise.
    r = np.random.default_rng(2026 + i // 2)
    im = Image.new("L", (128, 128), int(r.integers(110, 241)))
    x, y = r.integers(7, 26, 2)
    im.paste(cards[i % 2], (int(x), int(y)))
    im = im.rotate(
        float(r.uniform(-12, 12)),
        resample=Image.Resampling.BILINEAR,
        fillcolor=im.getpixel((0, 0)),
    )
    grey = np.asarray(im.resize((32, 32), Image.Resampling.LANCZOS)).astype("f")
    return np.clip(
        grey * r.uniform(0.62, 1) + r.uniform(0, 40) + r.normal(0, 7, grey.shape),
        0,
        255,
    ).astype("uint8")


def cover(x, k):
    a = x.copy()
    a[:, :, :k] = 128
    return a


def conv(x, w, b, k):
    # Valid convolutions, stride 2, NHWC.
    n, h, _, _c = x.shape
    side = (h - k) // 2 + 1
    blocks = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[
        :, ::2, ::2
    ]
    col = blocks.transpose(0, 1, 2, 4, 5, 3).reshape(n * side * side, -1)
    out = np.maximum(0, col @ w + b)
    return out.reshape(n, side, side, -1), col


def init():
    rng = np.random.default_rng(73)
    weights = []
    for a, b in [(25, 8), (72, 12), (432, 24), (24, 2)]:
        weights.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    return weights


def predict(x, p, labels=None):
    x = (x.astype("f")[..., None] - 128) / 64
    w1, b1, w2, b2, w3, b3, w4, b4 = p
    a, m = conv(x, w1, b1, 5)
    b, n = conv(a, w2, b2, 3)
    flat = b.reshape(len(x), -1)
    c = np.maximum(0, flat @ w3 + b3)
    z = c @ w4 + b4
    q = np.exp(z - z.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    if labels is None:
        return q
    rows = np.arange(len(x))
    loss = -np.log(q[rows, labels] + 1e-12).mean()
    q[rows, labels] -= 1
    q /= len(x)
    dc = (q @ w4.T) * (c > 0)
    db = ((dc @ w3.T) * (flat > 0)).reshape(-1, 12)
    patches = (db @ w2.T).reshape(len(x), 6, 6, 3, 3, 8)
    da = np.zeros_like(a)
    for i in range(3):
        for j in range(3):
            da[:, i : i + 12 : 2, j : j + 12 : 2] += patches[:, :, :, i, j, :]
    da = (da * (a > 0)).reshape(-1, 8)
    return loss, [
        m.T @ da,
        da.sum(0),
        n.T @ db,
        db.sum(0),
        flat.T @ dc,
        dc.sum(0),
        c.T @ q,
        q.sum(0),
    ]


def train(images, y, aug):
    p = init()
    rng = np.random.default_rng(74)
    variants = [cover(images, k) for k in [0, 8, 16]]
    v = [np.zeros_like(w) for w in p]
    s = [np.zeros_like(w) for w in p]
    step = 0
    losses = []
    for e in range(9):
        order = rng.permutation(len(y))
        # Same base scenes and minibatches for both arms. Cycle through the three views.
        xx = variants[0].copy()
        if aug:
            for j in [1, 2]:
                mask = (np.arange(len(y)) // 2 + e) % 3 == j
                xx[mask] = variants[j][mask]
        total = 0
        for start in range(0, len(order), 60):
            ids = order[start : start + 60]
            loss, grads = predict(xx[ids], p, y[ids])
            total += len(ids) * loss
            step += 1
            for w, g, m, r in zip(p, grads, v, s):
                m *= 0.9
                m += 0.1 * g
                r *= 0.999
                r += 0.001 * g * g
                w -= (
                    0.002
                    * (m / (1 - 0.9**step))
                    / (np.sqrt(r / (1 - 0.999**step)) + 1e-8)
                )
        losses.append(total / len(y))
        print(aug, e + 1, round(losses[-1], 4), flush=True)
    return p, losses


def load(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as f:
        return [f[f"arr_{j}"] for j in range(8)]


def evaluate(x, y, models):
    rows = []
    for k in [0, 8, 12, 16, 20]:
        xx = cover(x, k)
        probs = [
            np.concatenate([predict(t, p) for t in np.array_split(xx, 5)])
            for p in models
        ]
        a, b = [q.argmax(1) for q in probs]
        print(
            k,
            (a == y).sum(),
            (b == y).sum(),
            ((a != y) & (b == y)).sum(),
            ((a == y) & (b != y)).sum(),
        )
        print([np.bincount(y * 2 + pred, minlength=4).reshape(2, 2) for pred in [a, b]])
        for j in range(len(x)):
            rows.append(
                [
                    600 + j,
                    k,
                    LABELS[y[j]],
                    LABELS[a[j]],
                    LABELS[b[j]],
                    *probs[0][j],
                    *probs[1][j],
                ]
            )
    with open(ROOT / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["scene_id", "width", "truth", "clean", "aug"]
            + [name + "_" + label for name in ("clean", "aug") for label in LABELS]
        )
        w.writerows(rows)


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in ("train", "check"):
        with Image.open(sys.argv[1]) as source:
            x = np.asarray(
                ImageOps.exif_transpose(source)
                .convert("L")
                .resize((32, 32), Image.Resampling.LANCZOS)
            )
        print(dict(zip(LABELS, predict(x[None], load("aug"))[0].tolist())))
        return
    if sys.argv[1:] != ["check"]:
        x = np.stack([scene(i) for i in range(600)])
        losses = []
        for name in ("clean", "aug"):
            p, l = train(x, np.arange(600) % 2, name == "aug")
            np.savez(ROOT / (name + ".npz"), *p)
            losses.append(l)
        np.savetxt(
            ROOT / "loss.csv",
            np.array(losses).T,
            delimiter=",",
            header="clean,aug",
            comments="",
        )
    test = np.stack([scene(i) for i in range(600, 800)])
    evaluate(test, np.arange(200) % 2, [load(n) for n in ("clean", "aug")])


if __name__ == "__main__":
    main()
