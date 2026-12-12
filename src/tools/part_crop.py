"""Crop a parent object with padding and upscale it for part-level grounding (skill s-part).

The output metadata uses the same transform schema as core/crop_image.py, so a box
drawn inside the crop is mapped back with `core/geometry.py restore`.
"""
import argparse
from pathlib import Path
from _shared import clip_box, emit, load_queries, pixel_box, require, source_path
from PIL import Image
import crop_image


def part_crop(dataset, sample_id, parent, output, pad=0.15, min_long_side=768, max_scale=6.0):
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    image_path = source_path(root, queries[sample_id])
    with Image.open(image_path) as image:
        width, height = image.size
    pixel_box(parent, width, height)
    pw, ph = parent[2] - parent[0], parent[3] - parent[1]
    margin = max(8, round(max(pw, ph) * pad))
    window = clip_box([parent[0] - margin, parent[1] - margin,
                       parent[2] + margin, parent[3] + margin], width, height)
    long_side = max(window[2] - window[0], window[3] - window[1])
    scale = min(max_scale, max(1.0, min_long_side / long_side))
    result = crop_image.crop_image(image_path, window, output, scale=scale)
    result.update({"parent_px": parent, "window_px": window, "scale": scale,
                   "restore_with": f"python tools/core/geometry.py restore --box X1 Y1 X2 Y2 "
                                   f"--metadata {Path(result['metadata'])}"})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--parent", type=int, nargs=4, required=True)
    parser.add_argument("--output", required=True, help="new PNG path outside the dataset")
    parser.add_argument("--pad", type=float, default=0.15)
    parser.add_argument("--min-long-side", type=int, default=768)
    args = parser.parse_args()
    emit(part_crop(args.dataset, args.sample_id, args.parent, args.output,
                   args.pad, args.min_long_side))
