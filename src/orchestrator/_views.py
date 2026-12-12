"""Dataset views: a new root with queries.json and hard-linked images.

The core tools require every image path to sit inside the dataset root next to its
queries.json, and every output to go outside the source. A view satisfies both
without copying gigabytes: images are hard-linked (copied only across volumes),
and each stage gets its own queries.json (written at the root and under queries/,
the two layouts the core tools and the src/ training scripts read).
"""
import json
import os
import shutil
from pathlib import Path


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_view(out, records, source_root):
    """records: {id: {visible, infrared, depth, query, ...}} with paths relative to source_root."""
    out, source_root = Path(out).resolve(), Path(source_root).resolve()
    if (out / "queries.json").exists():
        raise SystemExit(f"view already exists: {out}")
    for rec in records.values():
        for key in ("visible", "infrared", "depth"):
            if rec.get(key):
                link(source_root / rec[key], out / rec[key])
    clean = {k: {f: v[f] for f in ("visible", "infrared", "depth", "query") if f in v}
             for k, v in records.items()}
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean, ensure_ascii=False, indent=1)
    (out / "queries.json").write_text(text, encoding="utf-8")
    # src/ scripts (student_infer, distill_lora) read <root>/queries/queries.json
    (out / "queries").mkdir(exist_ok=True)
    (out / "queries" / "queries.json").write_text(text, encoding="utf-8")
    return out


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def latest_by(rows, key="sample_id"):
    out = {}
    for row in rows:
        if row.get(key):
            out[row[key]] = row
    return out
