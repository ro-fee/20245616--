"""Label-free consistency scans over a full submission (the coordinator's script scans in the log).

Each scan only nominates suspects; nothing is changed until a verifier has looked at
the review render. Scans, with the false-positive notes recorded in the log:
  placeholder       box == fallback [0.25,0.25,0.75,0.75]; if a near-identical query on
                    the same image has a real box, propose copying it
  ordinal_overlap   same image, same noun and direction, different ordinal n, IoU > 0.85
                    (a missed count; the most common real error found)
  order_violation   same image/noun/direction: box centres not monotonic in n
                    (scoped ordinals such as "first pelican behind the boat" are marked)
  frame_position    "upper left corner" etc. but the box centre lies in the opposite half
                    (mostly relative positions; low precision)
  antonym_shared    closest/farthest, leftmost/rightmost ... share one box (IoU > 0.8)
                    (normal when the image has only one such object)
  extreme_outside   "leftmost/rightmost person" with another person box further out
  same_text_diff    identical query text, different boxes (ambiguous; report only)
  near_full         area > 0.85 for a non-scene query
  small_big         small-object noun with area > 0.15
  tiny_frame        frame narrower than 800 px (drone 640x360): review on contact sheets
"""
import argparse
import collections
import itertools
import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools"))
from _shared import iou  # noqa: E402

PLACEHOLDER = [0.25, 0.25, 0.75, 0.75]
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
       "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6}
ORD_RE = re.compile(r"\b(" + "|".join(ORD) + r")\s+(?:\w+\s+){0,2}?(\w+?)s?\b.*?\bfrom\s+(?:the\s+)?(left|right)", re.I)
EXTREME_RE = re.compile(r"\b(left|right)most\s+(?:\w+\s+){0,2}?(\w+?)s?(?=\s+(?:of|in|on|at|with|near|from|that|who|wearing|behind|beside)\b|[.,;]|$)", re.I)
SCOPE = re.compile(r"\b(wearing|with|behind|near|next to|beside|on the|in the|holding|that|who|among)\b", re.I)
FRAME = {"upper left": (0, 0), "top left": (0, 0), "upper right": (1, 0), "top right": (1, 0),
         "lower left": (0, 1), "bottom left": (0, 1), "lower right": (1, 1), "bottom right": (1, 1)}
ANTONYMS = [("closest", "farthest"), ("nearest", "farthest"), ("leftmost", "rightmost"), ("largest", "smallest"),
            ("highest", "lowest"), ("left foot", "right foot"), ("left hand", "right hand"), ("tallest", "shortest")]
PERSON = re.compile(r"\b(person|man|woman|boy|girl|child|people|pedestrian|lady|guy)\b", re.I)
SCENE = re.compile(r"\b(sky|ground|field|lake|land|section|stable|wall|building|scene|area|road|water|floor|pond)\b", re.I)
SMALL = re.compile(r"\b(light|lamp|sign|plate|cup|mug|phone|foot|hand|shoe|ball|bottle|logo|button|switch|arrow|ear|eye)\b", re.I)


def cx(b):
    return (b[0] + b[2]) / 2


def words(q):
    return set(re.findall(r"[a-z]+", q.lower()))


def scan(sub, sizes):
    by_img = collections.defaultdict(list)
    for k, v in sub.items():
        by_img[Path(v["visible"]).stem].append(k)
    out = []
    add = lambda scan_name, ids, reason, proposal=None: out.append(
        {"scan": scan_name, "ids": ids, "image": Path(sub[ids[0]]["visible"]).stem, "reason": reason,
         "queries": {i: sub[i]["query"] for i in ids}, "boxes": {i: sub[i]["bbox"] for i in ids},
         **({"proposal": proposal} if proposal else {})})
    for img, ids in by_img.items():
        q = {i: sub[i]["query"] for i in ids}
        b = {i: sub[i]["bbox"] for i in ids}
        for i in ids:
            if [round(v, 4) for v in b[i]] == PLACEHOLDER:
                twins = [j for j in ids if j != i and [round(v, 4) for v in b[j]] != PLACEHOLDER
                         and len(words(q[i]) & words(q[j])) / max(1, len(words(q[i]) | words(q[j]))) >= 0.6]
                add("placeholder", [i] + twins[:1], "fallback box",
                    {"id": i, "new": b[twins[0]], "from": twins[0]} if twins else None)
            area = (b[i][2] - b[i][0]) * (b[i][3] - b[i][1])
            if area > 0.85 and not SCENE.search(q[i]):
                add("near_full", [i], f"area={area:.2f}")
            if area > 0.15 and SMALL.search(q[i].split(",")[0][:40]):
                add("small_big", [i], f"area={area:.2f}")
            for phrase, (hx, vy) in FRAME.items():
                ql = q[i].lower()
                if (phrase in ql and ("of the image" in ql or "of the frame" in ql)) or f"{phrase} corner" in ql:
                    c = (cx(b[i]), (b[i][1] + b[i][3]) / 2)
                    if (hx == 0 and c[0] > 0.6) or (hx == 1 and c[0] < 0.4) or (vy == 0 and c[1] > 0.6) or (vy == 1 and c[1] < 0.4):
                        add("frame_position", [i], f"'{phrase}' but centre=({c[0]:.2f},{c[1]:.2f})")
                    break
        series = collections.defaultdict(list)
        for i in ids:
            m = ORD_RE.search(q[i])
            if m:
                series[(m.group(2).lower(), m.group(3).lower())].append((ORD[m.group(1).lower()], i))
            else:
                # "leftmost X" / "rightmost X" is ordinal 1 from that side; joining the series lets a
                # missed count ("second X from left" sharing the leftmost box) be caught
                e = EXTREME_RE.search(q[i])
                if e:
                    series[(e.group(2).lower(), "left" if e.group(1).lower() == "left" else "right")].append((1, i))
        for (noun, side), items in series.items():
            for (n1, i1), (n2, i2) in itertools.combinations(items, 2):
                if n1 != n2 and iou(b[i1], b[i2]) > 0.85:
                    add("ordinal_overlap", [i1, i2], f"{noun} from {side}: n={n1} and n={n2} share a box")
            ordered = sorted(items)
            xs = [cx(b[i]) for _, i in ordered]
            mono = all(a <= c for a, c in zip(xs, xs[1:])) if side == "left" else all(a >= c for a, c in zip(xs, xs[1:]))
            if len(ordered) >= 2 and not mono:
                scoped = any(SCOPE.search(q[i].split(side, 1)[0]) for _, i in ordered)
                add("order_violation", [i for _, i in ordered], f"{noun} from {side}" + (" (scoped)" if scoped else ""))
        for a, c in ANTONYMS:
            for i, j in itertools.combinations(ids, 2):
                qi, qj = q[i].lower(), q[j].lower()
                if (a in qi and c in qj) or (a in qj and c in qi):
                    if iou(b[i], b[j]) > 0.8:
                        add("antonym_shared", [i, j], f"{a}/{c} share a box (iou={iou(b[i], b[j]):.2f})")
        persons = [i for i in ids if PERSON.search(q[i])]
        for i in persons:
            for word, sign in (("leftmost", -1), ("far left", -1), ("rightmost", 1), ("far right", 1)):
                if word in q[i].lower():
                    outer = [j for j in persons if j != i and sign * (cx(b[j]) - cx(b[i])) > 0.02 and iou(b[i], b[j]) < 0.3]
                    if outer:
                        add("extreme_outside", [i] + outer, f"'{word}' but {len(outer)} person box(es) further out")
        texts = collections.defaultdict(list)
        for i in ids:
            texts[q[i].strip().lower()].append(i)
        for same in texts.values():
            if len(same) > 1 and any(iou(b[same[0]], b[j]) < 0.5 for j in same[1:]):
                add("same_text_diff", same, "identical query text, different boxes")
        w = sizes.get(img, (1920, 1080))[0]
        if w < 800:
            add("tiny_frame", ids, f"frame width {w}px: review on contact sheets")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--dataset", help="to read frame sizes for tiny_frame")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sub = json.loads(Path(args.submission).read_text(encoding="utf-8"))
    sizes = {}
    if args.dataset:
        from PIL import Image
        for v in sub.values():
            stem = Path(v["visible"]).stem
            if stem not in sizes:
                with Image.open(Path(args.dataset) / v["visible"]) as im:
                    sizes[stem] = im.size
    found = scan(sub, sizes)
    Path(args.out).write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    c = collections.Counter(f["scan"] for f in found)
    print(f"[scan] {len(sub)} entries / {len({Path(v['visible']).stem for v in sub.values()})} images: {dict(c)}")
    print(f"[scan] copy proposals: {sum(1 for f in found if f.get('proposal'))} -> {args.out}")


if __name__ == "__main__":
    main()
