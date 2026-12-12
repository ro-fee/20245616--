"""集成与提交生成：三方几何共识 + 教师信号回填。

集成规则（确定性，不依赖监督信号）：

    候选 = [D(基线+后处理), V2(学生), MB(学生)]
    若三者两两 IoU >= 阈值   -> 取三方 medoid
    否则任意一对 IoU >= 阈值 -> 取该对 medoid
    否则                     -> 回退指定的单模型

medoid 定义为「与其余候选 IoU 之和最大的那个框」，只在既有候选中选择，
不生成新坐标，因此不会引入任何模型未预测过的位置。

最后把教师信号覆盖的查询回填为教师答案 —— 回填前逐条校验四个描述字段，
防止 qid 错位导致答案与查询不匹配。

用法：
    python -m pipeline.build_submission --data-root ... --work-dir work \\
        --out submission.zip
"""
import argparse
import collections
import itertools
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import geometry as mz   # noqa: E402
from utils import metrics as ms    # noqa: E402

PLACEHOLDER = [0.25, 0.25, 0.75, 0.75]


def medoid(boxes):
    """与其余候选 IoU 之和最大的框。"""
    best = None
    for b in boxes:
        score = sum(mz.iou(b, o) for o in boxes if o is not b)
        if best is None or score > best[0]:
            best = (score, b)
    return best[1]


def deployed_pipeline(qid, layers):
    """预测器 D：基线 + 五层后处理，后面的层覆盖前面的。

    候选框的处理次序：
        baseline -> recover_abstain -> force_answer
                 -> crop_refine -> dedup_split -> corroborate
    """
    seed, retry, force, crop, dedup, coalition = layers
    box = (seed.get(qid, {}).get("bbox")
           or retry.get(qid, {}).get("bbox")
           or force.get(qid, {}).get("bbox")
           or PLACEHOLDER)
    if crop.get(qid, {}).get("bbox"):
        box = crop[qid]["bbox"]
    rec = dedup.get(qid, {})
    if rec.get("accepted") and rec.get("bbox"):
        box = rec["bbox"]
    if qid in coalition:
        box = coalition[qid]
    return box


def ensemble(queries, predictors, thr, fallback_idx):
    """对每条查询做几何共识。返回 (预测字典, 簇统计)。"""
    stats = collections.Counter()
    pred = {}
    n = len(predictors)
    for qid in queries:
        cand = [p(qid) for p in predictors]
        pick = None
        for size in range(n, 1, -1):
            for combo in itertools.combinations(range(n), size):
                if all(mz.iou(cand[i], cand[j]) >= thr
                       for i, j in itertools.combinations(combo, 2)):
                    pick = medoid([cand[i] for i in combo])
                    stats[f"一致簇大小{size}"] += 1
                    break
            if pick is not None:
                break
        if pick is None:
            pick = cand[fallback_idx]
            stats["无共识回退"] += 1
        pred[qid] = list(pick)
    return pred, stats


def backfill_teacher(pred, teacher, queries):
    """教师信号覆盖的查询回填教师答案，回填前校验字段一致性。"""
    n = 0
    for qid, rec in teacher.items():
        if qid not in pred:
            continue
        for field in ("visible", "infrared", "depth", "query"):
            if rec[field] != queries[qid][field]:
                raise AssertionError(f"{qid}.{field} 与 queries.json 不一致，"
                                     f"疑似 qid 错位，已中止")
        pred[qid] = list(rec["bbox"])
        n += 1
    return n


def validate(submission, queries):
    """提交格式校验。返回问题清单（为空表示通过）。"""
    errs = []
    if set(submission) != set(queries):
        errs.append(f"qid 集合不匹配：{len(submission)} vs {len(queries)}")
    for qid, rec in submission.items():
        ref = queries.get(qid)
        if ref is None:
            errs.append(f"{qid}: 未知 qid")
            continue
        if set(rec) != {"visible", "infrared", "depth", "query", "bbox"}:
            errs.append(f"{qid}: 字段集合异常 {sorted(rec)}")
        for field in ("visible", "infrared", "depth", "query"):
            if rec.get(field) != ref[field]:
                errs.append(f"{qid}: 原字段 {field} 被改动")
        box = rec.get("bbox")
        if not isinstance(box, list) or len(box) != 4:
            errs.append(f"{qid}: bbox 格式错误 {box!r}")
            continue
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            errs.append(f"{qid}: bbox 越界或顺序错误 {box}")
        if len(errs) > 30:
            errs.append("... 已截断")
            break
    return errs


def main():
    ap = argparse.ArgumentParser(description="集成多预测器并生成提交文件")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--work-dir", default="work",
                    help="存放各环节 JSONL 输出与教师信号的目录")
    ap.add_argument("--thr", type=float, default=0.6, help="共识 IoU 阈值")
    ap.add_argument("--out", default="", help="输出 zip 路径")
    ap.add_argument("--verify", default="", help="与已有 zip 逐框比对")
    ap.add_argument("--eval-val", action="store_true",
                    help="在验证集上评测集成结果（回填前）")
    args = ap.parse_args()

    w = args.work_dir
    queries = json.load(open(os.path.join(args.data_root, "queries",
                                          "queries.json")))
    load = lambda n: ms.load_jsonl(os.path.join(w, n))
    layers = (load("baseline.jsonl"), load("recover_abstain.jsonl"),
              load("force_answer.jsonl"), load("crop_refine.jsonl"),
              load("dedup_split.jsonl"),
              json.load(open(os.path.join(w, "corroborate.json"))))
    student_v2 = load("student_v2.jsonl")
    student_mb = load("student_mb.jsonl")
    teacher = json.load(open(os.path.join(w, "teacher_labels.json")))

    predictors = [
        lambda q: deployed_pipeline(q, layers),
        lambda q: student_v2.get(q, {}).get("bbox") or PLACEHOLDER,
        lambda q: student_mb.get(q, {}).get("bbox") or PLACEHOLDER,
    ]
    pred, stats = ensemble(queries, predictors, args.thr, fallback_idx=2)
    print(f"[ensemble] {dict(stats)}")

    if args.eval_val:
        vl_path = os.path.join(w, "val_labels.json")
        if os.path.exists(vl_path):
            vl = json.load(open(vl_path))
            acc, n, hits = ms.accuracy({k: pred[k] for k in vl}, vl)
            print(f"[eval] 验证集（回填前，纯模型）acc={acc:.4f} ({len(hits)}/{n})")

    n_bf = backfill_teacher(pred, teacher, queries)
    print(f"[backfill] 回填教师信号 {n_bf} 条；"
          f"学生集成负责 {len(queries) - n_bf} 条")

    submission = {}
    for qid, rec in queries.items():
        box = pred[qid]
        if not mz.sanity_ok(box):
            raise AssertionError(f"{qid} 的框退化：{box}")
        item = dict(rec)                     # 保留全部原字段
        item["bbox"] = [round(float(c), 6) for c in box]
        submission[qid] = item

    errs = validate(submission, queries)
    if errs:
        print("[validate] 校验失败：")
        for e in errs[:30]:
            print("   ", e)
        raise SystemExit(1)
    print(f"[validate] 通过：{len(submission)} 条")

    if args.verify:
        ref = json.loads(zipfile.ZipFile(args.verify).read("queries.json"))
        diff = [q for q in submission
                if submission[q]["bbox"] != ref[q]["bbox"]]
        print(f"[verify] 与 {args.verify} 不同的框：{len(diff)}")
        if diff:
            raise SystemExit(f"复现结果不一致，示例：{diff[:5]}")
        print("[verify] 与提交文件完全一致")

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
        os.makedirs(out_dir, exist_ok=True)
        tmp = os.path.join(out_dir, "queries.json")
        with open(tmp, "w") as fh:
            json.dump(submission, fh, ensure_ascii=False)
        with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp, "queries.json")   # 归档内文件名必须是 queries.json
        print(f"[out] 已写出 {args.out}")


if __name__ == "__main__":
    main()
