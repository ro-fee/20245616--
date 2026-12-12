# 基于教师–学生蒸馏与双路仲裁的多模态视觉定位

给定英文指代表达和可见光、红外、深度三幅图像，系统在可见光图像上定位目标。输出为归一化边界框 `[x1, y1, x2, y2]`。智能体按查询调用视觉工具，学生模型直接生成坐标，仲裁程序选择一条完整预测。

## 1. 快速检查

在仓库根目录运行以下命令。规则测试只用 Python 标准库，不需要图像、GPU、网络或密钥。

```bash
python verify.py
```

脚本直接调用项目函数，检查 8 个仲裁场景和 6 个证据门控状态，包括 IoU 恰好等于 0.6、两路都缺失，以及修改坐标后原有渲染记录是否失效。门控测试使用模拟查看事件。断言失败时进程以非零状态退出。

## 2. 数据与报告复核

如已获得相应数据包，可在本地运行完整核对。两个参数须同时提供，脚本直接读取压缩包，无需解压。

```bash
python verify.py --train /path/to/train.zip --submission /path/to/best_result.zip
```

- 训练包根目录包含 `train.json`、`val.json` 和对应图像。两个 JSON 文件都是记录列表。
- 提交包根目录包含 `queries.json`，以查询编号为键。记录包含 `visible`、`infrared`、`depth`、`query` 和 `bbox`。
- 检查项包括图像路径、框合法性、类别分布、训练与验证的文件名交集、同名图上的文本及框匹配、坐标量化误差和水平平移敏感性。

水平平移实验保持宽高不变且不裁切。框宽为 w，平移量为 δ 时，IoU 达到 0.5 的条件为 w ≥ 3δ。保留率反映标注框对位移的敏感程度。提交框是预测，不能替代比赛真值来计算准确率。

## 3. 代码索引

| 项目环节 | 实现 |
| --- | --- |
| 查询分类和工具路由 | [classify_query.py](src/tools/classify_query.py)、[技能说明](configs/skills) |
| 查询编写、盲定位、选样与分级 | [author_cycle.py](src/orchestrator/author_cycle.py)、[select_active.py](src/orchestrator/select_active.py)、[qc_grade.py](src/orchestrator/qc_grade.py) |
| 标注台账与证据检查 | [fix_ledger.py](src/orchestrator/fix_ledger.py)、[gate.py](src/krt/gate.py) |
| 学生模型训练与合并 | [distill_lora.py](src/train/distill_lora.py)、[merge_adapter.py](src/train/merge_adapter.py) |
| 学生推理与仲裁 | [student_infer.py](src/infer/student_infer.py)、[arbitrate.py](src/pipeline/arbitrate.py) |
| 报告复核 | [verify.py](verify.py) |

半决赛智能体会话使用 OpenCode。仓库也包含独立运行端 KRT，脚本默认选择 KRT。多预测器共识、镜像探针等扩展代码与下列双路仲裁入口分开。

## 4. 运行条件

完整流程面向 Linux、Bash、Python 3.12 和 CUDA 12.8。建议使用独立环境。训练和推理依赖见 [requirements.txt](requirements.txt)。仅运行第 1、2 节无需安装这些依赖。

```bash
python -m pip install -r requirements.txt
```

仓库仅提供代码与配置。图像、标注、提交文件、日志和模型权重均由运行者在本地提供。智能体通过环境变量 `KIMI_API_KEY` 读取凭据，按需设置 `KIMI_BASE_URL` 和 `KIMI_MODEL`。运行智能体会向所配置的服务发送输入并可能产生费用。请仅使用有权交给该服务处理的材料。

## 5. 训练、推理与仲裁

以下命令在 `src/` 下执行。路径均为示例。训练需要已分级的批次记录或预先生成的训练视图。第 2 节的导出包用于统计复核，不包含训练视图所需的全部批次元数据。

```bash
cd src
export DR=/path/to/evaluation
export TRAIN_DR=/path/to/training_view
export BASE=/path/to/Qwen3-VL-32B-Instruct
export OUT=/path/to/output
mkdir -p "$OUT"
```

### 5.1 路径 A

`DR` 应包含 `queries/queries.json` 及其引用的图像。输出目录放在数据根目录以外。配置好服务凭据后运行。

```bash
DATASET="$DR" OUT="$OUT/agent" WORKERS=4 ROUNDS=2 bash orchestrator/run_semifinal.sh
```

### 5.2 路径 B

[build_distill_set.py](src/orchestrator/build_distill_set.py) 将含等级的批次整理成数据视图、标签和分片清单。若已有这些文件，可直接运行训练。按实际分片名称选择训练清单。

```bash
python -m train.distill_lora --data-root "$TRAIN_DR/dataset" --model "$BASE" \
  --labels "$TRAIN_DR/labels.json" --train-qids "$TRAIN_DR/split_B.json" \
  --out "$OUT/lora_mb" --epochs 4 --lr 1e-4 --batch-size 1 --grad-accum 8 \
  --lora-r 32 --lora-alpha 64 --max-w 1536 --seed 202

python -m train.merge_adapter --base "$BASE" --adapter "$OUT/lora_mb/final" \
  --out "$OUT/student-mb"

python -m infer.student_infer --data-root "$DR" --model "$OUT/student-mb" \
  --out "$OUT/student_mb.jsonl" --max-w 1536 --batch-size 8 --max-num-seqs 4
```

### 5.3 双路仲裁

```bash
python -m pipeline.arbitrate --data-root "$DR" \
  --agent "$OUT/agent/submission/queries.json" \
  --fallback-ids "$OUT/agent/submission/fallback_ids.json" \
  --student "$OUT/student_mb.jsonl" --thr 0.6 --out "$OUT/result/best_result.zip"
```

程序先排除非法框。A 路缺失或为占位框时取有效的 B 路结果，两路都不可用时返回占位框。若 A 有效而 B 缺失，保留 A。两框均有效时，仅当 IoU 低于 0.6 且查询属于初始未确认清单才改用 B。最终输出包括提交文件和仲裁分支统计。
