"""Shared JSON, dataset and output helpers for annotation tools."""
from pathlib import Path
import hashlib
import json
import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      object_pairs_hook=_unique_object)


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def records(value):
    if isinstance(value, dict):
        result = value
    elif isinstance(value, list):
        result = {}
        for row in value:
            require(isinstance(row, dict), "Each row must be an object")
            sid = row.get("sample_id", row.get("id"))
            require(isinstance(sid, str) and sid.strip(), "String sample_id required")
            require(sid not in result, f"Duplicate sample_id: {sid}")
            result[sid] = row
    else:
        raise ValueError("Expected an ID-to-record object or a record list")
    for sid, row in result.items():
        require(isinstance(sid, str) and sid.strip(), "Nonempty sample ID required")
        require(isinstance(row, dict), f"Invalid record: {sid}")
        if "sample_id" in row:
            require(row["sample_id"] == sid, f"Conflicting sample_id: {sid}")
    return result


def load_queries(dataset):
    root = Path(dataset).resolve(strict=True)
    require(root.is_dir(), "Dataset must be a directory")
    path = root / "queries" / "queries.json"
    if not path.is_file():
        path = root / "queries.json"
    queries = records(read_json(path))
    require(bool(queries), "Query manifest is empty")
    for sid, row in queries.items():
        require(isinstance(row.get("query"), str) and row["query"].strip(),
                f"Missing original query: {sid}")
    return root, path, queries


def source_path(root, row, modality="visible"):
    aliases = {"visible": ("visible", "rgb", "rgb_path", "image", "image_path"),
               "infrared": ("infrared", "ir", "thermal"), "depth": ("depth",)}
    value = next((row[k] for k in aliases[modality] if row.get(k)), None)
    if value is None and modality != "visible":
        return None
    require(isinstance(value, str) and value, f"Missing {modality} image path")
    path = (root / value).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), "Image must be inside dataset")
    return path


def new_directory(path, dataset=None):
    path = Path(path).resolve()
    if dataset is not None:
        require(not path.is_relative_to(Path(dataset).resolve()),
                "Output directory must be outside source dataset")
    path.mkdir(parents=True, exist_ok=False)
    return path


def finite_box(box):
    require(isinstance(box, (list, tuple)) and len(box) == 4, "Four xyxy coordinates required")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in box),
            "Coordinates must be finite numbers")
    require(box[0] < box[2] and box[1] < box[3], "Box must have positive area")
    return list(box)


def pixel_box(box, width, height):
    finite_box(box)
    require(all(type(v) is int for v in box), "Pixel coordinates must be integers")
    require(0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height,
            f"Box outside image {width}x{height}: {box}")
    return list(box)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))
