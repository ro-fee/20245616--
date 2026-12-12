"""Crop an original image, scale the view and save its coordinate transform."""
import argparse
import math
from pathlib import Path
from PIL import Image, ImageEnhance
from common import emit, pixel_box, require, sha256, write_json


def crop_image(image_path, box, output, scale=1.0, brightness=1.0):
    require(math.isfinite(scale) and scale > 0, "Scale must be positive")
    require(math.isfinite(brightness) and brightness > 0, "Brightness must be positive")
    source, target = Path(image_path).resolve(strict=True), Path(output).resolve()
    require(target.suffix.lower() == ".png", "Crop output must be a PNG")
    meta_path = target.with_suffix(".json")
    require(not target.exists() and not meta_path.exists(), "Output already exists")
    with Image.open(source) as original:
        pixel_box(box, *original.size)
        view = original.convert("RGB").crop(box)
        if brightness != 1:
            view = ImageEnhance.Brightness(view).enhance(brightness)
        size = (max(1, round(view.width * scale)), max(1, round(view.height * scale)))
        view = view.resize(size, Image.Resampling.NEAREST)
        metadata = {"source": str(source), "source_sha256": sha256(source),
                    "source_size": list(original.size), "crop_xyxy": list(box),
                    "output_size": list(size), "scale_xy": [size[0] / (box[2] - box[0]), size[1] / (box[3] - box[1])],
                    "brightness": brightness, "interpolation": "nearest", "generated_is_not_viewed": True}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        view.save(stream, format="PNG")
    metadata["output_sha256"] = sha256(target)
    write_json(meta_path, metadata)
    return {"image": str(target), "metadata": str(meta_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--box", type=int, nargs=4, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--brightness", type=float, default=1)
    args = parser.parse_args()
    emit(crop_image(args.image, args.box, args.output, args.scale, args.brightness))
