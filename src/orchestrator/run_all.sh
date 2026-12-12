#!/usr/bin/env bash
# KAgent + MRQC 全流程。对一个数据集无人值守地跑完标注、四轮质检和分级导出。
#   DATASET   数据集根目录（含 queries.json 与 Images/），只读
#   OUT       运行目录，必须在数据集之外
# 用法：DATASET=/data/ext_v3 OUT=/work/kagent_ext_v3 bash orchestrator/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATASET:?}" "${OUT:?}"
: "${KIMI_API_KEY:?需要设置 KIMI_API_KEY}"
W=${WORKERS:-4}
R="$OUT/runs"; Q="$OUT/qc"
run() { python orchestrator/run_batch.py --dataset "$DATASET" --runs-root "$R" --workers "$W" "$@"; }

# 第 1 遍：主标注（每张图一个会话，图内按依赖顺序作答）
run --stage p1_main --agent kagent

# R1：盲复核 + 镜像复核（新会话，读不到 p1_* 目录）
run --stage r1_blind --agent kagent-reviewer
run --stage r1_flip  --agent kagent-reviewer --extra FLIP=1

# 风险探针 → 困难样本清单（附处理提示）
python orchestrator/qc_probes.py probes --dataset "$DATASET" \
  --main "$R/p1_main/results.jsonl" --blind "$R/r1_blind/results.jsonl" \
  --flip "$R/r1_flip/results.jsonl" --out-dir "$Q"

# R2：困难样本专项（按提示加载对应 Skill 重做）
run --stage r2_hard --agent kagent --ids "$Q/hard_ids.json" --hints "$Q/hard.json"

# R3：主标注与 R2 冲突的样本，成对裁决，正反两种顺序分两个阶段问
python orchestrator/qc_probes.py pairs --dataset "$DATASET" \
  --main "$R/p1_main/results.jsonl" --r2 "$R/r2_hard/results.jsonl" \
  --hard-ids "$Q/hard_ids.json" --out-dir "$Q"
for o in ab ba; do
  run --stage "r3_$o" --agent kagent-judge --ids "$Q/judge_ids.json" \
      --hints "$Q/judge_$o.json" --result-file verdicts.jsonl
done

# 分级 + R0 结构复核 + 导出训练标签（只含 A/B 级，带样本权重）
python orchestrator/qc_grade.py grade --dataset "$DATASET" --probes "$Q/probes.json" \
  --main "$R/p1_main/results.jsonl" --blind "$R/r1_blind/results.jsonl" \
  --flip "$R/r1_flip/results.jsonl" --r2 "$R/r2_hard/results.jsonl" \
  --verdicts-ab "$R/r3_ab/results.jsonl" --verdicts-ba "$R/r3_ba/results.jsonl" \
  --hard-ids "$Q/hard_ids.json" --out-dir "$Q/out"

# 用 A 级标签标定各数据来源的深度值方向，供下一批任务的 DEPTH_DIRECTION 使用
python orchestrator/qc_grade.py calibrate-depth --dataset "$DATASET" \
  --graded "$Q/out/graded.json" --out "$Q/depth_direction.json"

echo "训练标签：$Q/out/teacher_labels.json"
