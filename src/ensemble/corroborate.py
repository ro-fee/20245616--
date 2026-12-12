"""按独立视角的支持情况决定是否采纳候选框，优先保留已有印证的原框。"""
import json

from utils import geometry as mz


THR = 0.5


def views_for(qid, sources):
    """Collect every available box for a query as (tag, box)."""
    out = []
    for tag, table, key in sources:
        b = table.get(qid, {}).get(key)
        if b and mz.sanity_ok(b):
            out.append((tag, b))
    return out


def endorsement(seed, views, thr=THR):
    """How many views land on the seed box."""
    return sum(1 for _, b in views if mz.iou(b, seed) >= thr)


def corroborated(cand, views, exclude_tag=None, thr=THR):
    """Is cand backed by at least one view other than itself?"""
    for tag, b in views:
        if tag == exclude_tag:
            continue
        if mz.iou(cand, b) >= thr:
            return True
    return False


def decide(qid, seed, candidate, cand_tag, sources, thr=THR,
           require_seed_unsupported=True):
    """Return the box to ship for one query.

    Rules, in order:
      1. no candidate            -> seed
      2. candidate ~= seed       -> seed (nothing to decide)
      3. seed still endorsed by a view -> seed
      4. candidate corroborated by another view -> candidate
      5. otherwise               -> seed
    """
    if candidate is None or not mz.sanity_ok(candidate):
        return seed, "no_cand"
    if mz.iou(candidate, seed) >= 0.9:
        return seed, "unchanged"
    views = views_for(qid, sources)
    if require_seed_unsupported and endorsement(seed, views, thr) > 0:
        return seed, "seed_endorsed"
    if corroborated(candidate, views, exclude_tag=cand_tag, thr=thr):
        return candidate, "adopt"
    return seed, "uncorroborated"


def apply_gate(queries, seeds, candidate_table, cand_tag, sources, thr=THR,
               require_seed_unsupported=True):
    """Apply the gate over a whole candidate table. Returns (boxes, stats)."""
    out, stats = {}, {}
    for qid in candidate_table:
        seed = seeds.get(qid, {}).get("bbox")
        if not seed:
            continue
        cand = candidate_table.get(qid, {}).get("bbox")
        box, why = decide(qid, seed, cand, cand_tag, sources, thr,
                          require_seed_unsupported)
        stats[why] = stats.get(why, 0) + 1
        if box is not seed:
            out[qid] = box
    return out, stats
