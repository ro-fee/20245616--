#!/usr/bin/env bash
# 一轮数据引擎：编写查询 → 本地模型预测 → 按分歧选样 → Kimi 盲定位 → 改写 → 导出。
#   IMAGES    新采集的图像根目录（Images/<来源>/{visible,infrared,depth}/），只读
#   OUT       本轮工作目录（在 IMAGES 之外）
#   PREDICT   本地预测命令模板（用绝对路径），{data} 换成数据视图、{out} 换成输出 JSONL；
#             例如 "cd /work/src && python -m infer.student_infer --data-root {data} --model /models/student-mb --out {out}"
#   MODELS    参与选样的本地模型名，与 PREDICT_<名> 环境变量对应，默认 "base v2 mb"
#   BUDGET    本轮送 Kimi 盲定位的查询上限
# 运行端：RUNNER 默认用 KRT（python -m krt），也可换成 opencode run。
set -euo pipefail
cd "$(dirname "$0")/.."
: "${IMAGES:?}" "${OUT:?}" "${KIMI_API_KEY:?}"
W=${WORKERS:-4}; BUDGET=${BUDGET:-0}; MODELS=${MODELS:-"base v2 mb"}
RUNNER=${RUNNER:-'["python", "-m", "krt", "run", "--agent", "{agent}", "--prompt", "{prompt}"]'}
R="$OUT/runs"; V="$OUT/views"
run() { python orchestrator/run_batch.py --runs-root "$R" --workers "$W" --runner "$RUNNER" "$@"; }

# 1. 编写：每张图 4–8 条唯一指向的描述 + 框
python orchestrator/author_cycle.py init --images-root "$IMAGES" --out "$V/author"
run --dataset "$V/author" --stage a1_author --agent kagent-author --result-file authored.jsonl
python orchestrator/author_cycle.py build --view "$V/author" --stages "$R/a1_author" --out "$V/g1"

# 2. 本地模型预测（只花 GPU 时间）
preds=()
for m in $MODELS; do
  var="PREDICT_$m"; cmd=${!var:-${PREDICT:?需要 PREDICT 或 PREDICT_$m}}
  cmd=${cmd//\{data\}/$V/g1}; cmd=${cmd//\{out\}/$OUT/pred_$m.jsonl}
  (eval "$cmd")
  preds+=("$OUT/pred_$m.jsonl")
done

# 3. 按分歧选样：本地模型与作者框一致的直接收录，其余送 Kimi
python orchestrator/select_active.py --gview "$V/g1" --pred "${preds[@]}" \
  --budget "$BUDGET" --out-dir "$OUT/active"

# 4. Kimi 盲定位（看不到作者框）+ 循环一致性检查
run --dataset "$V/g1" --stage g1_ground --agent kagent --ids "$OUT/active/kimi_ids.json"
python orchestrator/author_cycle.py check --gview "$V/g1" --grounding "$R/g1_ground/results.jsonl" \
  --ids "$OUT/active/kimi_ids.json" --prior-stage "$R/a1_author" --out-dir "$OUT/cycle1"

# 5. 有歧义的描述改写一次，再盲定位一次
run --dataset "$V/author" --stage a2_rewrite --agent kagent-author --result-file authored.jsonl \
  --ids "$OUT/cycle1/rewrite_ids.json" --hints "$OUT/cycle1/rewrite_hints.json"
python orchestrator/author_cycle.py build --view "$V/author" --stages "$R/a1_author" "$R/a2_rewrite" \
  --only-rewrites --out "$V/g2"
run --dataset "$V/g2" --stage g2_ground --agent kagent
python orchestrator/author_cycle.py check --gview "$V/g2" --grounding "$R/g2_ground/results.jsonl" \
  --out-dir "$OUT/cycle2"

# 6. 导出本轮训练数据（格式同 半决赛训练集 train.json）
python orchestrator/author_cycle.py export --out "$OUT/train.json" \
  --accepted "$OUT/cycle1/accepted.json" "$OUT/cycle2/accepted.json" "$OUT/active/corroborated.json"
echo "本轮数据：$OUT/train.json（图像相对于 $V/author）"
echo "下一步：python orchestrator/build_distill_set.py --batch <历次 train.json> ... 训练新学生，再进入下一轮"
