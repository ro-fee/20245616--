"""RGB half-open xyxy conversion and overlap calculation."""
import argparse
import math
from common import emit, finite_box, pixel_box, read_json, require


def normalize(box, width, height):
    pixel_box(box, width, height)
    return [box[0] / width, box[1] / height, box[2] / width, box[3] / height]


def _snap(value):
    nearest = round(value)
    return nearest if abs(value - nearest) < 1e-9 else value


def denormalize(box, width, height):
    finite_box(box)
    require(width > 0 and height > 0 and all(0 <= v <= 1 for v in box),
            "Normalized box must be in [0, 1]; image size must be positive")
    values = [_snap(v * dim) for v, dim in zip(box, (width, height, width, height))]
    result = [math.floor(values[0]), math.floor(values[1]),
              math.ceil(values[2]), math.ceil(values[3])]
    return pixel_box(result, width, height)


def restore(box, transform):
    finite_box(box)
    width, height = transform["source_size"]
    x1, y1, x2, y2 = pixel_box(transform["crop_xyxy"], width, height)
    out_w, out_h = transform["output_size"]
    require(out_w > 0 and out_h > 0, "Invalid crop output size")
    require(0 <= box[0] < box[2] <= out_w and 0 <= box[1] < box[3] <= out_h,
            "Box outside crop view")
    sx, sy = (x2 - x1) / out_w, (y2 - y1) / out_h
    result = [math.floor(_snap(x1 + box[0] * sx)), math.floor(_snap(y1 + box[1] * sy)),
              math.ceil(_snap(x1 + box[2] * sx)), math.ceil(_snap(y1 + box[3] * sy))]
    return pixel_box(result, width, height)


def iou(first, second):
    finite_box(first)
    finite_box(second)
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area(first) + area(second) - intersection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("normalize", "denormalize"):
        child = sub.add_parser(action)
        child.add_argument("--box", type=int if action == "normalize" else float, nargs=4, required=True)
        child.add_argument("--size", type=int, nargs=2, required=True)
    child = sub.add_parser("restore")
    child.add_argument("--box", type=float, nargs=4, required=True)
    child.add_argument("--metadata", required=True)
    child = sub.add_parser("iou")
    child.add_argument("--box", type=float, nargs=4, required=True)
    child.add_argument("--other", type=float, nargs=4, required=True)
    args = parser.parse_args()
    if args.action == "normalize":
        emit({"bbox": normalize(args.box, *args.size)})
    elif args.action == "denormalize":
        emit({"bbox_px": denormalize(args.box, *args.size)})
    elif args.action == "restore":
        emit({"bbox_px": restore(args.box, read_json(args.metadata))})
    else:
        emit({"iou": iou(args.box, args.other)})


if __name__ == "__main__":
    main()
