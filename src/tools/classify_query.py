"""Parse a referring expression into slots, assign categories Q1-Q7 and a skill route.

Rule-based first pass with high-precision lexicons. The agent then fills slots the
rules left empty (text-only reasoning, see skill `route-query`). Ordinal and
extreme words decided here are authoritative: their literal meaning is unambiguous.
"""
import argparse
import re
from _shared import emit, load_queries, require

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
            "sixth": 6, "seventh": 7, "eighth": 8, "1st": 1, "2nd": 2, "3rd": 3,
            "4th": 4, "5th": 5}
AXIS_WORDS = {"left": ("x", "asc"), "right": ("x", "desc"), "top": ("y", "asc"),
              "bottom": ("y", "desc"), "front": ("depth", "asc"), "back": ("depth", "desc")}
EXTREMES = {"leftmost": ("x", "asc"), "rightmost": ("x", "desc"), "topmost": ("y", "asc"),
            "uppermost": ("y", "asc"), "bottommost": ("y", "desc"), "lowest": ("y", "desc"),
            "nearest": ("depth", "asc"), "closest": ("depth", "asc"),
            "farthest": ("depth", "desc"), "furthest": ("depth", "desc"),
            "largest": ("area", "desc"), "biggest": ("area", "desc"),
            "smallest": ("area", "asc"), "tallest": ("height", "desc")}
RELATIONS = [("to the left of", "left"), ("to the right of", "right"), ("left of", "left"),
             ("right of", "right"), ("above", "above"), ("over", "above"), ("below", "below"),
             ("under", "below"), ("beneath", "below"), ("between", "between"),
             ("next to", "near"), ("beside", "near"), ("near", "near"), ("behind", "behind"),
             ("in front of", "in_front"), ("on top of", "above"), ("on the", "on"),
             ("holding", "holding"), ("riding", "on")]
PART_PATTERNS = [r"\b(?:of|on|attached to|belonging to) (?:the|a|an) ([a-z\- ]+?)(?:[,.]|$| (?:in|on|at|near|to)\b)",
                 r"\bthe ([a-z\-]+)'s\b"]
PART_NOUNS = {"wheel", "tire", "tyre", "mirror", "headlight", "taillight", "light", "door",
              "window", "windshield", "roof", "bumper", "plate", "handle", "head", "hand",
              "arm", "leg", "face", "hat", "helmet", "bag", "backpack", "sign", "lantern",
              "screen", "logo", "seat", "pole", "lid", "hood"}
COUNTS = {"two": 2, "three": 3, "four": 4, "pair of": 2, "both": 2, "group of": 0, "row of": 0}
VISIBILITY = {"occluded": "occluded", "obscured": "occluded", "partly": "occluded",
              "partially": "occluded", "hidden": "occluded", "cropped": "truncated",
              "cut off": "truncated", "edge of the": "truncated"}
MODAL = {"warm": "thermal", "hot": "thermal", "heat": "thermal", "glowing": "thermal",
         "thermal": "thermal", "bright": "thermal", "near": "depth", "far": "depth",
         "distance": "depth", "nearest": "depth", "farthest": "depth", "closest": "depth"}
GLOBAL_WORDS = ("first", "second", "third", "fourth", "fifth", "leftmost", "rightmost",
                "topmost", "bottommost", "nearest", "farthest", "closest", "middle",
                "center", "centre", "between", "from the")
ROUTE_ORDER = ["s-anchor", "s-part", "s-rank", "s-group", "s-partial", "s-modal"]
SKILL_OF = {"Q2": "s-part", "Q3": "s-anchor", "Q4": "s-rank", "Q5": "s-group",
            "Q6": "s-partial", "Q7": "s-modal"}


def has(text, word):
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text) is not None


def classify(query):
    q = " " + query.lower().strip().rstrip(".") + " "
    slots = {"ordinal": None, "relation": None, "anchor_phrase": None, "parent_phrase": None,
             "count": 1, "visibility": "full", "modality_cue": None}
    for word, k in ORDINALS.items():
        m = re.search(r"\b%s\b[^,.]*?\bfrom the (left|right|top|bottom|front|back)\b" % word, q)
        if m:
            axis, order = AXIS_WORDS[m.group(1)]
            slots["ordinal"] = {"k": k, "axis": axis, "order": order}
            break
    if slots["ordinal"] is None:
        for word, (axis, order) in EXTREMES.items():
            if has(q, word):
                slots["ordinal"] = {"k": 1, "axis": axis, "order": order}
                break
    for phrase, rel in RELATIONS:
        m = re.search(r"\b%s\b ([^,.]+)" % re.escape(phrase), q)
        if m and rel not in ("on",):
            slots["relation"], slots["anchor_phrase"] = rel, m.group(1).strip()
            break
    head = re.split(r"\b(?:of|on|attached|belonging|to|in|near|with)\b", q, maxsplit=1)[0]
    if any(has(head, n) for n in PART_NOUNS):
        for pattern in PART_PATTERNS:
            m = re.search(pattern, q)
            if m:
                parent = re.sub(r"^(?:front|back|rear|side|top|bottom|left|right) (?:of|side of) "
                                r"(?:the|a|an) ", "", m.group(1).strip())
                slots["parent_phrase"] = parent
                break
    for word, n in COUNTS.items():
        if has(q, word) and q.find(word) < 12:
            slots["count"] = n or 2
            break
    for word, vis in VISIBILITY.items():
        if word in q:
            slots["visibility"] = vis
            break
    for word, cue in MODAL.items():
        if has(q, word) and (cue == "thermal" or (slots["ordinal"] or {}).get("axis") == "depth"):
            slots["modality_cue"] = cue
            break
    cats = []
    if slots["parent_phrase"]:
        cats.append("Q2")
    if slots["relation"]:
        cats.append("Q3")
    if slots["ordinal"]:
        cats.append("Q4")
    if slots["count"] != 1:
        cats.append("Q5")
    if slots["visibility"] != "full":
        cats.append("Q6")
    if slots["modality_cue"]:
        cats.append("Q7")
    cats = cats or ["Q1"]
    route = [s for s in ROUTE_ORDER if s in {SKILL_OF.get(c) for c in cats}] or ["s-direct"]
    is_global = any(has(q, w) for w in GLOBAL_WORDS)
    return {"query": query, "slots": slots, "categories": cats, "global": is_global,
            "zoom_allowed": not is_global, "route": route,
            "cross_cutting": ["s-small", "s-sibling"], "needs_agent_completion": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query")
    group.add_argument("--dataset")
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    if args.query:
        emit(classify(args.query))
    else:
        _, _, queries = load_queries(args.dataset)
        ids = args.ids or list(queries)
        require(set(ids) <= set(queries), "Unknown sample IDs")
        emit({sid: classify(queries[sid]["query"]) for sid in ids})
