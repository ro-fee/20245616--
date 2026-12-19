"""Offline RGB and registered depth processing. All pixel boxes are half-open."""

import cv2
import numpy as np

from experiment import cards, load, predict
from objects import COLORS, candidates, read_rgb
from synthetic import LABELS

TEMPLATES = np.stack([np.array(c.resize((12, 12))) > 128 for c in cards])
cv2.setNumThreads(1)


def find_cards(bgr, model):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = []
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        if cv2.contourArea(c) < 1200:
            continue
        quad = cv2.approxPolyDP(c, 0.035 * cv2.arcLength(c, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        pts = quad[:, 0, :].astype("f")
        if cv2.contourArea(pts, oriented=True) < 0:
            pts = pts[::-1].copy()
        dst = np.float32([[0, 0], [95, 0], [95, 95], [0, 95]])
        aligned = cv2.warpPerspective(
            gray, cv2.getPerspectiveTransform(pts, dst), (96, 96)
        )
        blocks = aligned.reshape(12, 8, 12, 8)[:, 2:6, :, 2:6].mean((1, 3))
        lo, hi = np.percentile(blocks, [10, 90])
        if hi - lo < 55:
            continue
        grid = blocks > (hi + lo) / 2
        errors = np.stack(
            [
                np.count_nonzero(np.rot90(grid, t) != TEMPLATES, axis=(1, 2))
                for t in range(4)
            ]
        )
        best, second = np.sort(errors.ravel())[:2]
        if best > 4 or second - best < 3:
            continue
        turns, index = np.unravel_index(errors.argmin(), errors.shape)
        img = np.full((128, 128), 205, np.uint8)
        img[16:112, 16:112] = np.rot90(aligned, turns)
        x = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        scores = predict(x[None], model)[0]
        if scores.argmax() != index or scores[index] < 0.7:
            continue
        out.append(
            {
                "label": LABELS[index],
                "corners": pts.astype(int).tolist(),
                "errors": int(best),
                "score": round(float(scores[index]), 5),
            }
        )
    return out


def xyz_mm(depth, seg, box, intrinsics):
    """Robust median and pinhole back-projection of an interior point, in camera frame."""
    x, y, u, v = box
    fx, fy, cx, cy = intrinsics
    if fx <= 0 or fy <= 0 or not np.isfinite(intrinsics).all():
        raise ValueError("invalid intrinsics")
    dist = cv2.distanceTransform(np.pad(seg, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    py, px = np.unravel_index(dist.argmax(), dist.shape)
    inner = dist > 0.72 * dist.max()
    z = depth[y:v, x:u][inner]
    valid = z[np.isfinite(z) & (z > 0) & (z < 65535)]
    if len(valid) < max(5, 0.5 * len(z)):
        return None
    z = float(np.median(valid))
    if np.percentile(abs(valid - z), 80) > max(15.0, 0.06 * z):
        return None
    return [
        round(float(k), 2) for k in ((x + px - cx) * z / fx, (y + py - cy) * z / fy, z)
    ]


class Vision:
    def __init__(self):
        self.reader = load("aug")
        self.classifier = load("scene")

    def process(
        self, bgr, task=None, roi=None, depth=None, intrinsics=None, color=None
    ):
        if color is not None and color not in COLORS:
            raise ValueError("unknown color")
        if task is not None and task not in LABELS:
            raise ValueError("unknown task")
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("expected uint8 BGR")
        if depth is not None and (depth.shape != bgr.shape[:2] or intrinsics is None):
            raise ValueError("supply aligned depth in mm and fx fy cx cy")
        codes = find_cards(bgr, self.reader)
        seen = {q["label"] for q in codes}
        conflict = len(seen) > 1 or bool(task and seen and task not in seen)
        request = None if conflict else task or next(iter(seen), None)
        parts = sorted(candidates(bgr, roi), key=lambda p: p[0][0])
        objects = []
        if parts:
            out = predict(np.stack([p[2] for p in parts]), self.classifier)
            for (box, seg, _), scores in zip(parts, out):
                xx, yy, ww, hh = box
                center = [(xx + ww - 1) / 2, (yy + hh - 1) / 2]
                pos = xyz_mm(depth, seg, box, intrinsics) if depth is not None else None
                objects.append(
                    dict(
                        label=LABELS[scores.argmax()],
                        score=round(float(scores.max()), 5),
                        box=list(box),
                        center=center,
                        xyz_mm=pos,
                        **read_rgb(bgr[yy:hh, xx:ww], seg),
                    )
                )
        matches = [
            o
            for o in objects
            if o["label"] == request and (not color or o["color"] == color)
        ]
        selected = None
        if conflict:
            state = "conflicting_cards"
        elif request is None:
            state = "need_card"
        elif not matches:
            state = "missing"
        elif len(matches) > 1:
            state = "ambiguous"
        elif matches[0]["score"] < 0.75:
            state = "uncertain"
        elif depth is not None and matches[0]["xyz_mm"] is None:
            state = "bad_depth"
        else:
            state = "selected"
            selected = matches[0]
        return {
            "state": state,
            "task": request,
            "requested_color": color,
            "cards": codes,
            "objects": objects,
            "target": selected,
        }


class Sequence:
    """Require repeated evidence. Hold a task across a short gap between camera views."""

    def __init__(self, vision, frames=3, ttl=150):
        if frames < 1 or ttl < frames:
            raise ValueError("invalid frames or ttl")
        self.vision = vision
        self.frames = frames
        self.ttl = ttl
        self.reset()

    def reset(self):
        self.task = self.last_code = self.last_center = None
        self.life = self.count = self.hits = 0

    def step(self, image, **kwargs):
        explicit = kwargs.get("task")
        if self.task and not explicit:
            kwargs["task"] = self.task
        out = self.vision.process(image, **kwargs)
        seen = {c["label"] for c in out["cards"]}
        if out["state"] == "conflicting_cards":
            self.reset()
            return out
        if seen:
            code = next(iter(seen))
            self.hits = self.hits + 1 if code == self.last_code else 1
            self.last_code = code
            if self.hits >= self.frames:
                self.task = code
                self.life = self.ttl
        else:
            self.hits, self.last_code = 0, None
        if not explicit and self.task and self.life <= 0:
            self.reset()
            out.update(task=None, state="need_card", target=None)
        if self.task:
            self.life -= 1
        target = out["target"]
        if target is None:
            self.count, self.last_center = 0, None
        else:
            center = np.array(target["center"])
            close = (
                self.last_center is not None
                and np.linalg.norm(center - self.last_center) <= 0.04 * image.shape[1]
            )
            self.count = (
                self.count + 1
                if close and self.prev_label == (target["label"], target["color"])
                else 1
            )
            self.last_center = center
            self.prev_label = (target["label"], target["color"])
            if self.count < self.frames or not (explicit or self.task):
                out.update(state="confirming", target=None)
        return out


def annotate(frame, result):
    im = frame.copy()
    for q in result["cards"]:
        pts = np.array(q["corners"], dtype="i")
        cv2.polylines(im, [pts], True, (167, 79, 15), 2)
        x, y = pts.min(0)
        cv2.putText(
            im,
            "Card: " + q["label"],
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (104, 51, 12),
            2,
            cv2.LINE_AA,
        )
    for obj in result["objects"]:
        x, y, u, v = obj["box"]
        active = obj == result["target"]
        color = (65, 144, 20) if active else (87, 51, 24)
        cv2.rectangle(im, (x, y), (u - 1, v - 1), color, 3 if active else 2)
        caption = (
            ("* " if active else "")
            + obj["color"]
            + " "
            + obj["label"]
            + " {:.2f}".format(obj["score"])
        )
        left = max(3, min(x - 15, im.shape[1] - 184))
        cv2.putText(
            im,
            caption,
            (left, max(15, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 24, 23),
            1,
            cv2.LINE_AA,
        )
        rgb_text = "RGB " + ",".join(map(str, obj["rgb"]))
        cv2.putText(
            im,
            rgb_text,
            (left, min(im.shape[0] - 4, v + 17)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (20, 24, 23),
            1,
            cv2.LINE_AA,
        )
        if active:
            cv2.drawMarker(
                im,
                tuple(map(int, obj["center"])),
                (255, 255, 255),
                cv2.MARKER_CROSS,
                15,
                2,
            )
    return im
