"""Reproducible camera projection of small tabletop solids. No real camera needed."""

import cv2
import numpy as np

from experiment import cards

cv2.setNumThreads(1)
LABELS = ("cube", "cuboid", "cylinder")
PALETTE = np.array([(27, 28, 218), (27, 185, 41), (195, 65, 24)], np.float32)


def solid(rng, label, scale, tilt, azimuth, color):
    """Generate a tight BGR patch and binary object mask by perspective projection."""
    n = 64 if label == 2 else 4
    if label == 2:
        t = np.linspace(0, np.pi * 2, n, endpoint=False)
        ring = np.column_stack((np.cos(t), np.sin(t))) * 0.5
    else:
        ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [
            1 if label == 1 else 0.5,
            0.5,
        ]
    a = np.deg2rad(azimuth)
    e = np.deg2rad(tilt)
    x, y = (ring @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])).T
    distance = rng.uniform(5, 15)

    def project(z):
        mag = scale * distance / (distance + y * np.cos(e) - z * np.sin(e))
        return np.column_stack((mag * x, -mag * (y * np.sin(e) + z * np.cos(e))))

    top, base = project(0.5), project(-0.5)
    pts = np.vstack([top, base])
    pts = np.round(pts - pts.min(axis=0)).astype(np.int32)
    w, h = pts.max(axis=0) + 1
    hi, lo = pts[:n], pts[n:]
    light = rng.uniform(-0.85, 0.85)
    brightness = rng.uniform(0.68, 1.12)
    patch = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)

    def paint(vertices, value):
        rgb = np.clip(color * brightness * value, 0, 255).astype(int).tolist()
        cv2.fillConvexPoly(patch, vertices, rgb)
        cv2.fillConvexPoly(mask, vertices, 255)

    for i in np.argsort(-(y + np.roll(y, 1))):
        dx, dy = x[i] - x[i - 1], y[i] - y[i - 1]
        side = 0.64 + 0.29 * (light * dy + 0.35 * dx) / np.hypot(dx, dy)
        paint(np.array([lo[i - 1], lo[i], hi[i], hi[i - 1]]), side)
    paint(hi, 1.0)
    return patch, mask


def board(seed, hard=False, task=None, rgb_test=False):
    """Produce one full frame. Only benchmark.py reads the returned ground truth."""
    r = np.random.default_rng(seed)
    image = np.full((400, 640, 3), int(r.integers(177, 244)), np.uint8)
    for _ in range(8):
        p = tuple(r.integers([0, 0], [640, 400]).tolist())
        cv2.line(image, p, (int(r.integers(640)), 380), (168, 168, 168), 1)
    cv2.rectangle(image, (8, 193), (631, 392), (32, 163, 232), -1)
    card = seed % 2 if task is None else task
    if card >= 0:
        side = int(r.integers(80, 139))
        center = np.array([r.integers(110, 530), 94])
        unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        a = r.uniform(-0.23, 0.23)
        dst = (
            center
            + (unit @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]))
            * (side / 2)
            + r.uniform(-0.07, 0.07, (4, 2)) * side
        ).astype("f")
        src = np.float32([[0, 0], [95, 0], [95, 95], [0, 95]])
        warp = cv2.getPerspectiveTransform(src, dst)
        texture = np.rot90(np.array(cards[card]), int(r.integers(4)))
        block = cv2.warpPerspective(texture, warp, (640, 400))
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, dst.astype("i"), 1)
        image[mask > 0] = block[mask > 0, None]
    truth = []
    tilt = (
        r.uniform(30, 60)
        if not hard
        else r.choice([r.uniform(6, 17), r.uniform(76, 87)])
    )
    key = int(r.integers(3))
    names = ("red", "green", "blue")
    indices = [(k, key) for k in range(3)]
    if rgb_test:
        if card < 0:
            raise ValueError("RGB test requires a known card")
        indices = [
            (card, key),
            (card, (key + 1 + seed % 2) % 3),
            ((card + 1 + seed // 2 % 2) % 3, key),
        ]
    for j, idx in enumerate(r.permutation(3)):
        k, ci = indices[idx]
        color = PALETTE[ci] * r.uniform(0.83, 1.14, 3)
        cx = int(110 + j * 210 + r.integers(-17, 18))
        cy = int(290 + r.integers(-9, 10))
        patch, m = solid(r, k, r.uniform(38, 64), tilt, r.uniform(0, 360), color)
        h, w = m.shape
        x, y = cx - w // 2, cy - h // 2
        image[y : y + h, x : x + w][m > 0] = patch[m > 0]
        truth.append(
            {"label": LABELS[k], "color": names[ci], "box": [x, y, x + w, y + h]}
        )
    sigma = r.uniform(0.35, 1.25) if not hard else r.uniform(1.4, 2.8)
    image = cv2.GaussianBlur(image, (0, 0), sigma)
    noise = r.normal(0, 3 if not hard else 8, (400, 640, 1)).astype("f")
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image, {
        "task": LABELS[card] if card >= 0 else None,
        "color": names[key] if rgb_test else None,
        "objects": truth,
        "tilt": round(float(tilt), 2),
    }
