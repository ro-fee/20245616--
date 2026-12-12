"""Render aligned panels for available RGB, infrared and depth image sources."""
import argparse
import numpy as np
from PIL import Image, ImageDraw
from common import emit, load_queries, new_directory, require, sha256, source_path, write_json


def make_views(dataset, sample_id, output):
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    panels, metadata = [], {}
    for modality in ("visible", "infrared", "depth"):
        path = source_path(root, queries[sample_id], modality)
        if path is None:
            metadata[modality] = {"available": False}
            continue
        with Image.open(path) as original:
            array = np.asarray(original)
            transform = {"kind": "rgb_conversion"}
            if array.ndim == 2 and (modality == "depth" or array.dtype != np.uint8):
                values = array.astype(float)
                valid = np.isfinite(values) & (values > 0)
                good = values[valid]
                low, high = np.percentile(good, [1, 99]) if good.size else (0.0, 1.0)
                display = np.zeros(values.shape, dtype=np.uint8)
                display[valid] = np.clip((values[valid] - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
                image = Image.fromarray(display).convert("RGB")
                transform = {"kind": "nonzero_p1_p99_stretch", "low": float(low), "high": float(high)}
            else:
                image = original.convert("RGB")
            image.thumbnail((960, 960))
            panel = Image.new("RGB", (960, image.height + 28), "#eeeeee")
            panel.paste(image, (0, 28))
            ImageDraw.Draw(panel).text((5, 5), f"{modality} / {original.size}", fill="black")
            panels.append(panel)
            metadata[modality] = {"available": True, "path": path.relative_to(root).as_posix(),
                "sha256": sha256(path), "source_size": list(original.size), "mode": original.mode,
                "display_size": list(image.size), "display_transform": transform}
    canvas = Image.new("RGB", (960, sum(panel.height for panel in panels)))
    offset = 0
    for panel in panels:
        canvas.paste(panel, (0, offset))
        offset += panel.height
    out = new_directory(output, root)
    canvas.save(out / "modalities.jpg", quality=94)
    write_json(out / "metadata.json", {"sample_id": sample_id, "source": queries[sample_id],
        "modalities": metadata, "generated_is_not_viewed": True,
        "cross_modality_registration": "unverified", "physical_units": "unverified",
        "preview_sha256": sha256(out / "modalities.jpg")})
    return {"preview": str(out / "modalities.jpg"), "metadata": str(out / "metadata.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    emit(make_views(args.dataset, args.sample_id, args.output))
