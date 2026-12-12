#!/usr/bin/env bash
# 路径 A 全流程：对一份测试查询自动标注、复核、筛查、核验、出包。
# 每一步对应日志里的一类会话：
#   agent_01..NN        p1_main      第 1 遍标注（candidate → reviewed）
#   agent_NN_tail/repair p1_tail     补尾、补修缺失与失败的样本
#   difficult_NN        p2_hard      unresolved / deferred / claim_mismatch 样本带提示重做
#   quality_NN          p3_quality   抽样盲复核（不同会话，读不到 p1 的结果）
#   Screen / Visual     s<N>_screen  叠加图整批筛查，只报高置信度错误
#   核验 + 汇总          v<N>_verify  放大、新旧框并排后才改答案
#
#   DATASET   数据集根目录（含 queries/queries.json 与 Images/），只读
#   OUT       工作目录，必须在数据集之外
#   ROUNDS    筛查—核验轮数，默认 2
#   SCREEN_TOP  每轮筛查的图像数，默认 200
#   RUNNER    会话运行端的 JSON 命令模板，默认 KRT；换成 opencode 时给 ["opencode","run","--agent","{agent}","{prompt}"]
# 用法：DATASET=/data/semi OUT=/work/semi bash orchestrator/run_semifinal.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATASET:?}" "${OUT:?}"
W=${WORKERS:-4}; ROUNDS=${ROUNDS:-2}; TOP=${SCREEN_TOP:-200}; QSAMPLE=${QUALITY_SAMPLE:-0.1}
RUNNER=${RUNNER:-'["python", "-m", "krt", "run", "--agent", "{agent}", "--prompt", "{prompt}"]'}
R="$OUT/runs"; Q="$OUT/qc"; SUB="$OUT/submission"
run() { python orchestrator/run_batch.py --dataset "$DATASET" --runs-root "$R" --workers "$W" --runner "$RUNNER" "$@"; }
mkdir -p "$Q"

# 1. 第 1 遍标注：每个会话一张图，worker 名 agent_NN；每条先 candidate，再回读写 reviewed
run --stage p1_main --agent kagent --worker-prefix agent_

# 2. 补尾：没有任何结果的样本再来一遍（对应 agent_NN_tail）
python orchestrator/make_stage_ids.py missing --dataset "$DATASET" --records "$R"/p1_main/*/answers.jsonl --out "$Q/tail_ids.json"
run --stage p1_tail --agent kagent --ids "$Q/tail_ids.json" --worker-prefix agent_tail_

# 3. 困难样本：unresolved / deferred / claim_mismatch，带原因提示重做（difficult_NN）
python orchestrator/make_stage_ids.py hard --dataset "$DATASET" --records "$R"/p1_main/*/answers.jsonl "$R"/p1_tail/*/answers.jsonl \
  --out-dir "$Q"
run --stage p2_hard --agent kagent --ids "$Q/hard_ids.json" --hints "$Q/hard_hints.json" --worker-prefix difficult_

# 4. 抽检：随机抽一部分，由独立会话盲复核（quality_NN）。盲复核者读不到 p1_*/p2_* 目录
python orchestrator/make_stage_ids.py sample --dataset "$DATASET" --fraction "$QSAMPLE" --out "$Q/quality_ids.json"
run --stage p3_quality --agent kagent-reviewer --ids "$Q/quality_ids.json" --worker-prefix quality_

# 5. 合并答案：reviewed 优先于 candidate，同级取后者；缺失的用兜底框占位并记入清单
python orchestrator/fix_ledger.py init --dataset "$DATASET" \
  --records "$R"/p1_main/*/answers.jsonl "$R"/p1_tail/*/answers.jsonl "$R"/p2_hard/*/answers.jsonl --out-dir "$SUB"

# 6. 筛查—核验循环：规则扫描 → 按风险渲染叠加图 → 筛查员上报 → 核验员逐条决定 → 应用并出包
screened=()
for n in $(seq 1 "$ROUNDS"); do
  python orchestrator/rule_scan.py --submission "$SUB/queries.json" --dataset "$DATASET" --out "$Q/scan_$n.json"
  python orchestrator/screen_batches.py --dataset "$DATASET" --submission "$SUB/queries.json" --scan "$Q/scan_$n.json" \
    --batch "$n" --top "$TOP" --out "$Q/screen" ${screened[@]:+--screened "${screened[@]}"}
  screened+=("$Q/screen/batch${n}_list.json")
  # 图越筛越少：这一轮没有可筛查的图就结束循环（前面各轮已经应用并出包）
  if [ "$(python -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$Q/screen/batch${n}_list.json")" = "0" ]; then
    echo "[loop] 第 $n 轮没有未筛查的图，结束筛查—核验循环"; break
  fi
  python orchestrator/run_batch.py --dataset "$Q/screen/b${n}_view" --runs-root "$R" --workers "$W" --runner "$RUNNER" \
    --stage "s${n}_screen" --agent kagent-screener --hints "$Q/screen/b${n}_hints.json" --result-file findings.jsonl \
    --images-per-session 25 --worker-prefix "screen_b${n}_g" --extra "SUBMISSION=$SUB/queries.json"
  python orchestrator/fix_ledger.py propose --submission "$SUB/queries.json" \
    --findings "$R/s${n}_screen"/*/findings.jsonl --scan "$Q/scan_$n.json" --out-dir "$Q/fix_$n"
  run --stage "v${n}_verify" --agent kagent-verifier --ids "$Q/fix_$n/verify_ids.json" --hints "$Q/fix_$n/verify_hints.json" \
    --result-file decisions.jsonl --worker-prefix verify_ --extra "SUBMISSION=$SUB/queries.json"
  python orchestrator/fix_ledger.py apply --submission "$SUB/queries.json" \
    --decisions "$R"/v*_verify/*/decisions.jsonl --zip "$OUT/submission.zip"
done

# 7. 审计：记录里声称看过的模态与运行时证明是否一致
python orchestrator/audit_claims.py --runs "$R"/p1_main/*/answers.jsonl "$R"/p2_hard/*/answers.jsonl || true
echo "答案：$SUB/queries.json    出包：$OUT/submission.zip    改动清单：$SUB/changes.json"
