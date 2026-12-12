"""Summarize raw image values for a whole modality or a pixel region."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from common import emit, pixel_box, sha256


def summarize(image_path, box=None):
    path = Path(image_path).resolve(strict=True)
    with Image.open(path) as image:
        size, mode = image.size, image.mode
        if box is not None:
            pixel_box(box, *size)
            image = image.crop(box)
        array = np.asarray(image)
    channels = [array] if array.ndim == 2 else [array[..., k] for k in range(array.shape[2])]
    summaries = []
    for channel in channels:
        values = channel.astype(float)
        valid = values[np.isfinite(values)]
        nonzero = valid[valid != 0]
        summaries.append({"pixel_count": int(values.size), "finite_count": int(valid.size),
            "zero_fraction": float(np.mean(valid == 0)) if valid.size else None,
            "min": float(valid.min()) if valid.size else None, "max": float(valid.max()) if valid.size else None,
            "mean": float(valid.mean()) if valid.size else None,
            "nonzero_percentiles_1_50_99": np.percentile(nonzero, [1, 50, 99]).tolist() if nonzero.size else None})
    return {"source": str(path), "sha256": sha256(path), "size": list(size), "mode": mode,
            "dtype": str(array.dtype), "region_xyxy": box, "channels": summaries,
            "physical_units": "unverified", "value_direction": "unverified"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--box", type=int, nargs=4)
    args = parser.parse_args()
    emit(summarize(args.image, args.box))
