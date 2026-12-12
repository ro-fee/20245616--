"""Pick not-yet-screened images by risk, render overlays, and build a screening view.

Risk follows what the log found to matter: ordinal-type queries (counting errors were
the most common real fault), several people/animals of one kind, rule_scan hits, and
many queries on one image. Score per image:
    risk = 3*#ordinal + 2*#scan_hits + 1*#person_or_animal + 0.2*#queries
Images already screened in earlier batches are skipped. Output for batch N:
    <out>/b<N>/<image>.jpg|.txt     overlays (render_overlay.py)
    <out>/batch<N>_list.json        selected image ids
    <out>/b<N>_view/                one task per image for run_batch (kagent-screener)
    <out>/b<N>_hints.json           per-image pointers to the overlay files
Drone frames (width < 800) are routed to contact sheets instead (contact_sheet.py).
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

from _views import make_view, read_jsonl

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
sys.path.insert(0, str(PROJECT / "tools" / "core"))
from contact_sheet import sheets  # noqa: E402
from render_overlay import render  # noqa: E402

ORDINAL = re.compile(r"\b(first|second|third|fourth|fifth|sixth|leftmost|rightmost|nearest|closest|farthest|middle)\b", re.I)
LIVING = re.compile(r"\b(person|man|woman|child|people|boy|girl|bird|duck|goose|swan|pelican|flamingo|monkey|lemur|"
                    r"deer|bear|yak|camel|horse|dog|cat|elephant|peacock)\b", re.I)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--scan", help="suspects.json from rule_scan.py")
    ap.add_argument("--screened", nargs="*", default=[], help="earlier findings.jsonl / batch lists")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from PIL import Image
    sub = json.loads(Path(args.submission).read_text(encoding="utf-8"))
    root = Path(args.dataset).resolve()
    done = set()
    for p in args.screened:
        if p.endswith(".jsonl"):
            done |= {r["sample_id"] for r in read_jsonl(p) if r.get("status") == "screened"}
        else:
            done |= set(json.loads(Path(p).read_text(encoding="utf-8")))
    hits = collections.Counter()
    if args.scan:
        for s in json.loads(Path(args.scan).read_text(encoding="utf-8")):
            hits[s["image"]] += 1
    per = collections.defaultdict(list)
    for k, v in sub.items():
        per[Path(v["visible"]).stem].append(v["query"])
    score, drone, visible = {}, [], {}
    for img, qs in per.items():
        if img in done:
            continue
        visible[img] = next(v["visible"] for v in sub.values() if Path(v["visible"]).stem == img)
        with Image.open(root / visible[img]) as im:
            if im.width < 800:
                drone.append(img)
                continue
        score[img] = (3 * sum(bool(ORDINAL.search(q)) for q in qs) + 2 * hits[img]
                      + sum(bool(LIVING.search(q)) for q in qs) + 0.2 * len(qs))
    picked = sorted(score, key=lambda i: -score[i])[:args.top]
    out = Path(args.out)
    bdir = out / f"b{args.batch}"
    for img in picked:
        render(args.dataset, sub, img, bdir)
    if drone:
        sheets(args.dataset, sub, sorted(drone), out / "drone")
    (out / f"batch{args.batch}_list.json").write_text(json.dumps(picked), encoding="utf-8")
    tasks = {img: {"visible": visible[img], "query": f"(screening task) image {img}"} for img in picked}
    make_view(out / f"b{args.batch}_view", tasks, root)
    hints = {img: f"OVERLAY={bdir / (img + '.jpg')} LIST={bdir / (img + '.txt')} "
                  f"ORIGINAL={root / visible[img]}" for img in picked}
    (out / f"b{args.batch}_hints.json").write_text(json.dumps(hints, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[screen] unscreened {len(score) + len(drone)} images; batch{args.batch}: {len(picked)} rendered "
          f"(risk {score[picked[0]]:.1f}..{score[picked[-1]]:.1f}); drone sheets for {len(drone)}" if picked else
          f"[screen] nothing left to screen; drone {len(drone)}")


if __name__ == "__main__":
    main()
