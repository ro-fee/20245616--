"""Run the visual pipeline on a demo, image, local video, or explicitly selected webcam."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from objects import COLORS
from synthetic import LABELS, board
from vision import Sequence, Vision, annotate


def read_image(path, flag=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def write_image(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    data.tofile(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int, help="explicit local device index")
    p.add_argument("--card", type=Path, help="separate image containing one known card")
    p.add_argument("--task", choices=LABELS, help="supply shape without a card")
    p.add_argument("--color", choices=COLORS)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--depth", type=Path, help="aligned 16-bit depth PNG in millimeters")
    p.add_argument(
        "--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY")
    )
    p.add_argument(
        "--frames", type=int, default=3, help="consecutive confirmations for streams"
    )
    p.add_argument(
        "--limit", type=int, default=300, help="maximum frames for a video or webcam"
    )
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--seed", type=int, default=15000)
    a = p.parse_args()
    stream = a.video is not None or a.camera is not None
    if a.limit < 1:
        p.error("limit must be positive")
    if bool(a.depth) != bool(a.intrinsics) or (a.depth and not a.image):
        p.error("depth and intrinsics require --image and each other")
    if a.video and not a.video.is_file():
        p.error("video must be a local file")
    if a.card and a.task:
        p.error("use either --card or --task")
    a.out.mkdir(exist_ok=True, parents=True)
    detector = Vision()
    task = a.task
    if a.card:
        card = detector.process(read_image(a.card))
        if not card["task"] or len(card["cards"]) != 1:
            p.error("expected exactly one readable card")
        task = card["task"]
    opts = {"task": task, "color": a.color, "roi": a.roi}
    if stream:
        cap = cv2.VideoCapture(str(a.video) if a.video else a.camera)
        track = Sequence(detector, a.frames)
        writer = None
        try:
            if not cap.isOpened():
                raise RuntimeError("Cannot open camera or video")
            with (a.out / "frames.jsonl").open("w", encoding="utf8") as f:
                for idx in range(a.limit):
                    ok, im = cap.read()
                    if not ok:
                        if idx == 0:
                            raise RuntimeError("no frames decoded")
                        break
                    if writer is None:
                        h, w = im.shape[:2]
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        writer = cv2.VideoWriter(
                            str(a.out / "annotated.avi"),
                            cv2.VideoWriter_fourcc(*"MJPG"),
                            fps if 1 <= fps <= 120 else 20,
                            (w, h),
                        )
                        if not writer.isOpened():
                            raise RuntimeError("MJPG encoder unavailable")
                    data = track.step(im, **opts)
                    writer.write(annotate(im, data))
                    print(json.dumps(dict(frame=idx, **data)), file=f)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        print(a.out / "frames.jsonl")
        return
    if a.image:
        im = read_image(a.image)
    else:
        im, gt = board(a.seed, rgb_test=True)
        if not a.color:
            opts["color"] = gt["color"]
        write_image(a.out / "input.png", im)
    if a.depth:
        depth = read_image(a.depth, cv2.IMREAD_UNCHANGED)
        if depth.dtype != np.uint16:
            p.error("depth must be a 16-bit image")
        opts.update(depth=depth, intrinsics=a.intrinsics)
    result = detector.process(im, **opts)
    write_image(a.out / "annotated.png", annotate(im, result))
    payload = json.dumps(result, indent=2)
    (a.out / "result.json").write_text(payload, encoding="utf8")
    print(payload)


if __name__ == "__main__":
    main()
