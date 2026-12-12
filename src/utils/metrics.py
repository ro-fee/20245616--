"""计算 ACC@IoU0.5 与 McNemar 双侧精确检验。"""
import json
import math

from .geometry import iou

IOU_THR = 0.5


def load_labels(path):
    with open(path) as fh:
        return json.load(fh)


def load_jsonl(path, key="qid"):
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out[rec[key]] = rec
    return out


def accuracy(pred, labels, thr=IOU_THR):
    """pred: qid -> 归一化 bbox。返回 (准确率, 样本数, 答对的 qid 集合)。"""
    hits = set()
    n = 0
    for qid, lab in labels.items():
        if qid not in pred or pred[qid] is None:
            n += 1
            continue
        n += 1
        if iou(pred[qid], lab["bbox"]) >= thr:
            hits.add(qid)
    return (len(hits) / n if n else 0.0), n, hits


def mcnemar(hits_a, hits_b):
    """对不一致样本做双侧精确 McNemar 检验。

    b = B 修好的数量（A 错 B 对），c = B 改坏的数量（A 对 B 错）。
    """
    b = len(hits_b - hits_a)
    c = len(hits_a - hits_b)
    n = b + c
    if n == 0:
        return {"fix": b, "brk": c, "net": 0, "p": 1.0}
    k = min(b, c)
    # 双侧精确二项检验，p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    p = min(1.0, 2.0 * tail)
    return {"fix": b, "brk": c, "net": b - c, "p": p}


def compare(name_a, pred_a, name_b, pred_b, labels, thr=IOU_THR):
    acc_a, n, hits_a = accuracy(pred_a, labels, thr)
    acc_b, _, hits_b = accuracy(pred_b, labels, thr)
    st = mcnemar(hits_a, hits_b)
    changed = sum(1 for q in pred_b
                  if pred_b.get(q) and pred_a.get(q)
                  and iou(pred_b[q], pred_a[q]) < 0.999)
    return {
        "a": name_a, "b": name_b, "n": n,
        "acc_a": round(acc_a, 4), "acc_b": round(acc_b, 4),
        "changed": changed, **st,
    }


def report(rows):
    """打印标准实验对照表。"""
    hdr = f"{'experiment':<28}{'changed':>8}{'fix':>6}{'brk':>6}{'net':>6}{'p':>10}{'acc':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['b']:<28}{r['changed']:>8}{r['fix']:>6}{r['brk']:>6}"
              f"{r['net']:>+6}{r['p']:>10.4f}{r['acc_b']:>9.4f}")


def collisions(pred, queries, thr=0.85):
    """仅作诊断：同图两条查询的框重叠超过阈值。

    碰撞说明两者至少一个错，但无法指出是哪一个，因此不能直接优化该指标。
    """
    by_img = {}
    for qid, box in pred.items():
        if box is None or qid not in queries:
            continue
        by_img.setdefault(queries[qid]["visible"], []).append((qid, box))
    pairs = []
    for members in by_img.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                if iou(members[i][1], members[j][1]) >= thr:
                    pairs.append((members[i][0], members[j][0]))
    return pairs
