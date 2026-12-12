"""Tile several annotated images per sheet, with zoom insets for tiny boxes.

In the log the coordinator reviewed all 97 drone images (640x360, targets ~10 px)
as contact sheets of 4 frames, adding zoom insets because a 1-2 px offset already
breaks IoU 0.5 on such targets. Sheets also speed up screening of large batches.
"""
import argparse
from pathlib import Path
from _shared import emit, load_queries, read_json, require, source_path
from PIL import Image, ImageDraw
from render_overlay import PALETTE, font, image_entries


def tile(root, queries, sub, image_id, cell, inset_px=24):
    entries = image_entries(queries, sub, image_id)
    with Image.open(source_path(root, queries[entries[0][0]])) as opened:
        img = opened.convert("RGB")
    w, h = img.size
    view = img.copy()
    d = ImageDraw.Draw(view)
    insets = []
    for n, (eid, b, _) in enumerate(entries, 1):
        c = PALETTE[(n - 1) % len(PALETTE)]
        box = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
        d.rectangle(box, outline=c, width=max(1, round(w / 640)))
        if min(box[2] - box[0], box[3] - box[1]) < inset_px:
            m = 3 * max(box[2] - box[0], box[3] - box[1], 6)
            region = [max(0, box[0] - m), max(0, box[1] - m), min(w, box[2] + m), min(h, box[3] + m)]
            z = img.crop([round(v) for v in region]).resize((cell[1] // 3, cell[1] // 3), Image.Resampling.NEAREST)
            zd = ImageDraw.Draw(z)
            sx, sy = z.width / (region[2] - region[0]), z.height / (region[3] - region[1])
            zd.rectangle([(box[0] - region[0]) * sx, (box[1] - region[1]) * sy,
                          (box[2] - region[0]) * sx, (box[3] - region[1]) * sy], outline=c, width=2)
            zd.text((3, 3), str(n), fill=c, font=font(14))
            insets.append(z)
    view = view.resize(cell)
    ImageDraw.Draw(view).text((6, 4), image_id, fill=(255, 255, 0), font=font(18))
    x = cell[0]
    for z in insets[:3]:
        view.paste(z, (x - z.width - 4, 4 + (cell[1] // 3 + 4) * insets.index(z)))
    return view, [f"{image_id} {n}. {eid}: {q}" for n, (eid, _, q) in enumerate(entries, 1)]


def sheets(dataset, sub, image_ids, out_dir, per_sheet=4, cell=(960, 540)):
    root, _, queries = load_queries(dataset)
    out = Path(out_dir).resolve()
    require(not out.is_relative_to(root), "Output must be outside the dataset")
    out.mkdir(parents=True, exist_ok=True)
    cols = 2
    rows = (per_sheet + cols - 1) // cols
    made, index = [], []
    for s in range(0, len(image_ids), per_sheet):
        sheet = Image.new("RGB", (cell[0] * cols, cell[1] * rows), (20, 20, 20))
        for j, image_id in enumerate(image_ids[s:s + per_sheet]):
            view, lines = tile(root, queries, sub, image_id, cell)
            sheet.paste(view, ((j % cols) * cell[0], (j // cols) * cell[1]))
            index += [f"sheet{s // per_sheet:02d} {l}" for l in lines]
        path = out / f"sheet{s // per_sheet:02d}.jpg"
        sheet.save(path, quality=88)
        made.append(str(path))
    (out / "index.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    return {"sheets": made, "index": str(out / "index.txt"), "images": len(image_ids)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--image-id", nargs="+", required=True)
    parser.add_argument("--per-sheet", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    emit(sheets(args.dataset, read_json(args.submission), args.image_id, args.output, args.per_sheet))
