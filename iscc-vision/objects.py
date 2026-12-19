"""Candidate extraction and size-preserving grayscale encoding for classification."""

import cv2
import numpy as np


def candidates(bgr, roi=None):
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, W, H)
    if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
        raise ValueError("ROI must be inside the image (x0,y0,x1,y1)")
    view = bgr[y0:y1, x0:x1]
    hue, sat, val = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2HSV))
    colored = (
        (hue <= 10)
        | (hue >= 169)
        | ((hue >= 40) & (hue <= 85))
        | ((hue >= 96) & (hue <= 130))
    )
    mask = (colored & (sat >= 85) & (val >= 35)).astype("uint8") * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        -2
    ]:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (
            min(w, h) < 14
            or max(w / h, h / w) > 2.7
            or area < 0.42 * w * h
            or area > 0.45 * W * H
        ):
            continue
        if x <= 0 or y <= 0 or x + w >= view.shape[1] or y + h >= view.shape[0]:
            continue
        seg = np.zeros((h, w), np.uint8)
        cv2.drawContours(seg, [contour - np.array([x, y], dtype=np.int32)], -1, 255, -1)
        local = val[y : y + h, x : x + w]
        yield (x0 + x, y0 + y, x0 + x + w, y0 + y + h), seg, encode(local, seg)


def encode(value, mask):
    h, w = mask.shape
    side = int(np.ceil(max(h, w) * 1.20))
    normalized = np.zeros((side, side), np.uint8)
    x, y = (side - w) // 2, (side - h) // 2
    fg = mask > 0
    gain = 132 / max(1.0, np.percentile(value[fg], 93))
    normalized[y : y + h, x : x + w][fg] = np.clip(85 + value[fg] * gain, 85, 255)
    return cv2.resize(normalized, (32, 32), interpolation=cv2.INTER_AREA)


COLORS = ("red", "green", "blue")


def read_rgb(patch, seg):
    # Exclude the soft edge and highlights. Report actual sRGB values without gain correction.
    inner = (
        cv2.erode(
            seg,
            np.ones((5, 5), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    if not inner.any():
        inner = seg > 0
    pixels = patch[inner][:, ::-1].astype(np.float32)
    rgb = np.round(np.median(pixels, axis=0)).astype(int)
    order = np.argsort(rgb)
    peak = rgb[order[-1]]
    margin = float((peak - rgb[order[-2]]) / max(peak, 1))
    votes = float(np.mean(pixels.argmax(1) == order[-1]))
    color = (
        COLORS[order[-1]]
        if peak >= 35 and margin >= 0.23 and votes >= 0.80
        else "unknown"
    )
    return {
        "rgb": rgb.tolist(),
        "color": color,
        "color_margin": round(margin, 4),
        "color_agreement": round(votes, 4),
    }
