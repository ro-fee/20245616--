"""Train the scene model with independently sampled object patches."""

import cv2
import numpy as np

from experiment import ROOT
from objects import candidates
from shapes import fit
from synthetic import PALETTE, solid


def samples():
    rng = np.random.default_rng(820)
    for j in range(5400):
        color = PALETTE[rng.integers(3)]
        patch, mask = solid(
            rng,
            j % 3,
            rng.uniform(31, 69),
            rng.uniform(6, 87),
            rng.uniform(0, 360.0),
            color,
        )
        bg = [32, 163, 232] if rng.integers(2) else [180, 180, 180]
        scene = np.full((200, 200, 3), bg, np.uint8)
        h, w = mask.shape
        scene[8 : 8 + h, 8 : 8 + w][mask > 0] = patch[mask > 0]
        scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.25, 2.8))
        patches = list(candidates(scene))
        if len(patches) == 1:
            yield patches[0][-1], j % 3


if __name__ == "__main__":
    images, labels = zip(*samples())
    print("training samples", np.bincount(labels), flush=True)
    weights = fit(np.stack(images), np.array(labels), 18)
    np.savez(ROOT / "scene.npz", *weights)
