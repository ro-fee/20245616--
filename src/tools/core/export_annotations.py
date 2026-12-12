"""Validate and export existing labels in normalized JSON and pixel xyxy text."""
import argparse
from pathlib import Path
from common import emit, new_directory, require, sha256, write_json
from geometry import normalize
from validate_annotations import validate


def export(dataset, annotations, coordinates, output, allow_partial=False):
    report, boxes, queries = validate(dataset, annotations, coordinates, allow_partial)
    require(report["status"] == "PASS", f"Validation failed: {report}")
    ids = [sid for sid in queries if sid in boxes]
    require(all(not any(char.isspace() for char in sid) for sid in ids),
            "Sample IDs cannot contain whitespace in text export")
    labels = {sid: {**queries[sid], "bbox": normalize(boxes[sid]["bbox_px"], *boxes[sid]["size"])} for sid in ids}
    text = "\n".join(" ".join([sid, *(str(v) for v in boxes[sid]["bbox_px"])]) for sid in ids) + "\n"
    out = new_directory(output, dataset)
    write_json(out / "labels.json", labels)
    with (out / "submission.txt").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    write_json(out / "validation.json", report)
    write_json(out / "manifest.json", {"count": len(ids), "input_sha256": sha256(annotations),
        "input_coordinates": coordinates, "normalized_to_pixel_rounding": "floor_min_ceil_max",
        "files": {name: sha256(out / name) for name in ("labels.json", "submission.txt", "validation.json")}})
    return {"output": str(out), "count": len(ids), "status": "PASS"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--coordinates", choices=("pixels", "normalized"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    emit(export(args.dataset, args.annotations, args.coordinates, args.output, args.allow_partial))
