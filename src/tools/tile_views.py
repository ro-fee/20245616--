"""Split the RGB frame into overlapping, upscaled tiles (skills s-rank recount, s-small search).

Each tile is written through core/crop_image.py, so a box found in tile t is mapped
back with `core/geometry.py restore --metadata tile_t.json`. Overlap prevents an
object on a tile border from being missed or counted twice without notice: after
restoring, boxes from neighbouring tiles with IoU >= 0.5 are the same object.
"""
import argparse
from pathlib import Path
from _shared import clip_box, emit, load_queries, new_directory, require, source_path, write_json
from PIL import Image
import crop_image


def tiles(dataset, sample_id, output, grid=2, overlap=0.12, target_long_side=1280):
    require(1 <= grid <= 4, "grid must be 1..4")
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    path = source_path(root, queries[sample_id])
    with Image.open(path) as image:
        width, height = image.size
    out = new_directory(output, root)
    tw, th = width / grid, height / grid
    ox, oy = tw * overlap, th * overlap
    listing = []
    for row in range(grid):
        for col in range(grid):
            box = clip_box([col * tw - ox, row * th - oy, (col + 1) * tw + ox,
                            (row + 1) * th + oy], width, height)
            scale = max(1.0, target_long_side / max(box[2] - box[0], box[3] - box[1]))
            name = f"tile_r{row}c{col}"
            res = crop_image.crop_image(path, box, out / f"{name}.png", scale=scale)
            listing.append({"tile": name, "crop_xyxy": box, "scale": round(scale, 3),
                            "image": res["image"], "metadata": res["metadata"]})
    write_json(out / "tiles.json", {"sample_id": sample_id, "grid": grid, "overlap": overlap,
                                    "source_size": [width, height], "tiles": listing})
    return {"output": str(out), "tiles": listing,
            "merge_rule": "restore each box, then treat boxes with IoU >= 0.5 across tiles as one object"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--grid", type=int, default=2)
    parser.add_argument("--overlap", type=float, default=0.12)
    args = parser.parse_args()
    emit(tiles(args.dataset, args.sample_id, Path(args.output), args.grid, args.overlap))
