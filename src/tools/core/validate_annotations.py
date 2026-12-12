"""Check annotation IDs, original query consistency and RGB box geometry."""
import argparse
from pathlib import Path
from PIL import Image
from common import emit, load_queries, pixel_box, read_json, records, require, source_path, write_json
from geometry import denormalize, normalize


def validate(dataset, annotation_path, coordinates, allow_partial=False):
    require(coordinates in ("pixels", "normalized"), "Explicit coordinate convention required")
    root, _, queries = load_queries(dataset)
    annotations = records(read_json(annotation_path))
    unknown, missing = sorted(set(annotations) - set(queries)), sorted(set(queries) - set(annotations))
    invalid, boxes = [], {}
    for sid in sorted(set(annotations) & set(queries)):
        row, source = annotations[sid], queries[sid]
        try:
            if "source" in row:
                require(row["source"] == source, "Original source fields differ")
            for key in ("query", "visible", "rgb", "infrared", "depth"):
                if key in row:
                    require(row[key] == source.get(key), f"Original field differs: {key}")
            with Image.open(source_path(root, source)) as image:
                image.load()
                width, height = image.size
            if coordinates == "pixels":
                box = pixel_box(row.get("bbox_px", row.get("bbox")), width, height)
                if "bbox_px" in row and "bbox" in row:
                    normal = row["bbox"]
                    require(isinstance(normal, list) and len(normal) == 4 and
                            all(type(v) in (int, float) and abs(v - expected) <= 1e-9
                                for v, expected in zip(normal, normalize(box, width, height))),
                            "bbox and bbox_px disagree")
            else:
                box = denormalize(row.get("bbox"), width, height)
                if "bbox_px" in row:
                    require(pixel_box(row["bbox_px"], width, height) == box, "bbox and bbox_px disagree")
            boxes[sid] = {"bbox_px": box, "size": [width, height]}
        except (ValueError, OSError, TypeError, KeyError) as error:
            invalid.append({"sample_id": sid, "error": str(error)})
    passed = bool(annotations) and not unknown and not invalid and (allow_partial or not missing)
    report = {"status": "PASS" if passed else "FAIL", "scope": "structure_and_coordinates",
              "semantic_accuracy_evaluated": False, "total_queries": len(queries),
              "submitted": len(annotations), "valid": len(boxes), "missing": missing,
              "unknown": unknown, "invalid": invalid, "allow_partial": allow_partial}
    return report, boxes, queries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--coordinates", choices=("pixels", "normalized"), required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--report")
    args = parser.parse_args()
    report, _, _ = validate(args.dataset, args.annotations, args.coordinates, args.allow_partial)
    if args.report:
        require(not Path(args.report).resolve().is_relative_to(Path(args.dataset).resolve()),
                "Report must be outside source dataset")
        write_json(args.report, report)
    emit(report)
    raise SystemExit(0 if report["status"] == "PASS" else 1)
