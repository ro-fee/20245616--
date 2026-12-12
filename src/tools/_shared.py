"""Helpers shared by the specialized tools; builds on the core toolkit in tools/core."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))

from common import (emit, load_queries, new_directory, pixel_box, read_json,  # noqa: E402,F401
                    require, sha256, source_path, write_json)
from geometry import iou, normalize  # noqa: E402,F401


def boxes_arg(values):
    """argparse `--box x1 y1 x2 y2` (append) -> list of int boxes."""
    return [list(map(int, b)) for b in (values or [])]


def load_boxes(path):
    """Read {"<id>": [x1,y1,x2,y2], ...} or [[...], ...] from a JSON file."""
    data = read_json(path)
    if isinstance(data, dict):
        return {str(k): list(v) for k, v in data.items()}
    return {str(i + 1): list(v) for i, v in enumerate(data)}


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def containment(inner, outer):
    """Fraction of `inner` that lies inside `outer`."""
    w = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / max(1, area(inner))


def clip_box(box, width, height):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, min(x1, width - 1)), max(0, min(y1, height - 1))
    x2, y2 = max(x1 + 1, min(x2, width)), max(y1 + 1, min(y2, height))
    return [x1, y1, x2, y2]


def to_modality(box, rgb_size, mod_size):
    """Map an RGB pixel box to another modality by normalized position.

    Registration between modalities is unverified, so results from the mapped
    box are only used for ranking/verification, never as coordinates.
    """
    (rw, rh), (mw, mh) = rgb_size, mod_size
    scaled = [box[0] * mw / rw, box[1] * mh / rh, box[2] * mw / rw, box[3] * mh / rh]
    return clip_box(scaled, mw, mh)


# Record status lifecycle (same names as the worker records in the annotation log):
#   candidate       first box, after looking at the source image
#   reviewed        confirmed on a second look at the rendered box
#   pending_review  box kept but flagged for another look
#   unresolved      no consistent box could be confirmed
#   deferred        postponed after two looks; the worker moved on
#   withheld        box kept in the record but excluded from the submission
#   withdrawn       record retracted
BOXED = ("candidate", "reviewed", "pending_review")
LEGACY_STATUS = {"committed": "reviewed", "suspended": "unresolved", "absent_after_force": "unresolved"}


def boxed(rec):
    """Pixel box of a record whose status carries a usable box, else None."""
    if not rec:
        return None
    status = LEGACY_STATUS.get(rec.get("status"), rec.get("status"))
    return rec.get("bbox_px") if status in BOXED else None


def dumps(value):
    return json.dumps(value, ensure_ascii=False)
