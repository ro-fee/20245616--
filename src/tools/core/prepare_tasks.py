"""Create an immutable task manifest from existing queries and image metadata."""
import argparse
from PIL import Image
from common import emit, load_queries, new_directory, require, sha256, source_path, write_json


def prepare(dataset, output, selected=None):
    root, query_path, queries = load_queries(dataset)
    ids = list(queries) if selected is None else selected
    require(ids and len(ids) == len(set(ids)), "Empty or duplicate task IDs")
    require(set(ids) <= set(queries), "Unknown task IDs")
    files, tasks = {}, {}
    for sid in ids:
        row = queries[sid]
        references = {}
        for modality in ("visible", "infrared", "depth"):
            path = source_path(root, row, modality)
            if path is None:
                continue
            relative = path.relative_to(root).as_posix()
            if relative not in files:
                with Image.open(path) as image:
                    image.load()
                    files[relative] = {"sha256": sha256(path), "size": list(image.size),
                                       "mode": image.mode, "size_bytes": path.stat().st_size}
            references[modality] = relative
        tasks[sid] = {"source": row, "images": references}
    out = new_directory(output, root)
    write_json(out / "tasks.json", {"schema_version": 1, "dataset_root": str(root),
        "query_sha256": sha256(query_path), "coordinate_system": "rgb_pixel_half_open_xyxy",
        "task_count": len(tasks), "files": files, "tasks": tasks})
    return {"task_count": len(tasks), "image_files": len(files), "output": str(out / "tasks.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    emit(prepare(args.dataset, args.output, args.ids))
