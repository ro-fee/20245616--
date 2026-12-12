"""Render full, detail and raw candidate-box previews for an existing query."""
import argparse
from PIL import Image, ImageDraw
from common import emit, load_queries, new_directory, pixel_box, require, sha256, source_path, write_json
from geometry import normalize


def draw_boxes(dataset, sample_id, box, output):
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    source = source_path(root, queries[sample_id])
    with Image.open(source) as opened:
        original = opened.convert("RGB")
    width, height = original.size
    x1, y1, x2, y2 = pixel_box(box, width, height)
    pad = max(32, round(max(x2 - x1, y2 - y1) * 0.15))
    rect = [max(0, x1 - pad), max(0, y1 - pad), min(width, x2 + pad), min(height, y2 + pad)]
    scale = min(8, max(1, round(160 / max(x2 - x1, y2 - y1)))) if min(x2 - x1, y2 - y1) <= 32 else 1
    marked = original.copy()
    ImageDraw.Draw(marked).rectangle((x1, y1, x2 - 1, y2 - 1), outline="red", width=2)
    full = marked.copy()
    full.thumbnail((960, 960))
    raw, detail = original.crop(rect), marked.crop(rect)
    size = (raw.width * scale, raw.height * scale)
    raw = raw.resize(size, Image.Resampling.NEAREST)
    detail = detail.resize(size, Image.Resampling.NEAREST)
    out = new_directory(output, root)
    full.save(out / "full.jpg", quality=94)
    raw.save(out / "raw.png")
    detail.save(out / "detail.png")
    metadata = {"sample_id": sample_id, "source": queries[sample_id], "bbox_px": box,
        "bbox": normalize(box, width, height), "source_sha256": sha256(source),
        "source_size": [width, height], "crop_xyxy": rect, "output_size": list(size),
        "interpolation": "nearest", "generated_is_not_reviewed": True,
        "outputs": {name: sha256(out / name) for name in ("full.jpg", "raw.png", "detail.png")}}
    write_json(out / "metadata.json", metadata)
    return {"output": str(out), "previews": ["full.jpg", "raw.png", "detail.png"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--box", type=int, nargs=4, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    emit(draw_boxes(args.dataset, args.sample_id, args.box, args.output))
