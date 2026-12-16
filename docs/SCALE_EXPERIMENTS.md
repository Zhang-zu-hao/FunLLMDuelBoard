# 揭棋与九路围棋扩量实验

**2026 年 12 月 16 日的实验尚未完成验收。** 本页记录方法、预算与复核步骤。表中的步数、局面数和对局数均为计划值。已核实的早期结果及正式棋力标准见[盘面接地模型的训练与评测](BOARD_GROUNDED_ROADMAP.md)。

## 对照设计

| 问题 | 控制条件 | 主要观察量 |
| --- | --- | --- |
| 7B 模型能否改进揭棋编码器的首选 | 从同一个 V4 检查点出发，分别做自由生成续训和 V5 八候选重排。使用 32,000 个训练局面，各更新 16,000 步 | 在相同的 1,006 个测试局面上报告首选命中率、候选覆盖、纠正数和改错数 |
| 揭棋新增独立对局是否改善棋力 | 从旧 32,000 版编码器出发，在新采集的 32,000 个局面及包含它们的 128,000 个局面上分别更新 5,600 步，批量 96 | 同一测试集上的策略交叉熵、教师首选命中率、价值平均绝对误差和换边对局 |
| 九路围棋的提升来自哪里 | 从 V2 出发，分别使用原 4,096 个局面、这些局面的八种旋转与镜像变换、新采集的 32,768 个局面。每组更新 7,200 步，批量 64 | V2 与三个续训版本在同一批新局面上比较。单列各组对 V2 的内部对战 |

### 揭棋选着

[候选生成与训练](../grounded/jieqi/rank_moves.py)只依赖公开局面与冻结编码器，从合法走法中取至多八个候选。按种子打乱显示顺序，同时在提示中保留编码器名次。教师仅提供训练标签。教师首选未入围时标为 `X`，该局面保留在命中率分母中。

每个局面保留三种决策。第一种是编码器首选，第二种是模型原始首 token，第三种是在可用字母中分数最高的着法。分别报告 `coverage`、`encoder_top1`、`raw_valid`、`raw_top1`、`abstained`、`top1` 和 `top3`。`forced` 表示只有一个合法候选的局面数。若要统计原始答案无效后被迫改选的次数，应另数 `raw_valid=false` 的记录。受限选择的合法率只反映候选过滤效果。

[自由生成评测](../eval/jieqi_proposals.py)将原 64 个试测局面与其余 942 个局面分开，记录无坐标、空起点、对方棋子、不可动的己方棋子和非法落点。两种训练的监督目标、采样和学习率不同，比较时保留这些差异。V5 每 1,000 步保存恢复状态，按开发集首选命中率选权，同分时选择较低损失。自由生成在整轮完成后保存权重。

### 九路围棋的数据隔离

[对称增强](../grounded/board/go_d4.py)只变换训练集，重放完整棋谱并校验停着、提子、同形禁着、候选与主变。副本保留原始对局 ID。若变换后的训练局面与开发集或测试集重合，准备阶段会报错。去重后样本可能少于 32,768 个，增强副本不计作独立对局。

[共同测试集评测](../eval/go_scale.py)从新测试集排除先前数据、试标数据、新训练集和开发集中的同局样本及对称等价局面，再对测试集自身去重。报告初始数量、各类剔除数量、保留局面数与独立对局数。四个版本使用相同的保留样本，KataGo 标签预算固定为每个根节点 32 次访问。

## 从哪里开始

### 无需真实权重的 CPU 检查

从仓库根目录运行，使用装有 [基础依赖](../requirements.txt)和[训练依赖](../requirements-llm.txt)的 Python 环境。以下测试使用构造局面或临时小模型，不会提交 GPU 作业。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=tests python -m unittest \
  test_jieqi_proposals test_rank_moves test_go_d4 test_go_scale test_scale_batch
```

### 已有数据时的最小命令

基础模型、实验切分、历史运行目录和引擎需在本地准备。`JQ_DATA` 指向含 `train.jsonl`、`dev.jsonl`、`test.jsonl` 和 `metrics.json` 的揭棋切分目录。`JQ_V4` 是匹配的 V4 运行目录，需保留 `recipe.json`、`metrics.json`、`sft/student.pt`、`after/moves.jsonl` 和清单引用的编码器。`BASE_7B` 是本地 Qwen2.5-7B-Instruct 目录。移动实验文件后先核对清单中的路径和 SHA-256。

```bash
OUT="$PWD/artifacts/scale"
python -m eval.jieqi_proposals --run "$JQ_V4" --data "$JQ_DATA" \
  --base "$BASE_7B" --out "$OUT/v4-test" --check
python -m grounded.jieqi.rank_moves --parent "$JQ_V4" --data "$JQ_DATA" \
  --base "$BASE_7B" --choices 8 --train-positions 32000 \
  --eval-positions 1006 --steps 16000 --out "$OUT/rank-v5" --check
```

`--check` 仅做输入验证。移除后，第一条命令评测 V4，第二条命令训练并评测 V5，各自要求一张可见的 CUDA GPU。自由生成续训入口为 `python -m grounded.jieqi.adapt_moves`，另需原始解说回放文件。

围棋的 `GO_V2` 指向包含历史数据和 V2 权重的实验目录。`GO_V3` 是独立的新实验目录。第一条命令在 CPU 上生成增强数据。第二条命令仅适用于四个编码器都已完成训练、历史排除文件和试标记录齐全之后。

```bash
python -m grounded.board.go_d4 --mode go9 --data "$GO_V2/data" \
  --out "$GO_V3/d4-data" --workers 4
python -m eval.go_scale --v2 "$GO_V2" --v3 "$GO_V3" \
  --out "$GO_V3/common-test" --check
```

### 批量复现

[揭棋采集脚本](../scripts/prepare_jieqi_128k.sh)和[围棋采集脚本](../scripts/prepare_go9_32k.sh)依赖上一轮的采集分片与引擎。前者计划采集 16 × 9,600 个原始局面，后者计划采集 40 × 960 个。先按脚本和[任务生成器](../train/scale_plan.py)核对目录结构。缺少旧数据时无法复现原有排除规则。生成任务清单不会自动完成采集或对称增强。

下面以已准备好历史实验根目录 `EXPERIMENT_ROOT`、可用 GPU 编号 `GPU_INDEX` 为例。第一条命令查询本机 GPU 并生成清单，不启动训练。完整模板包含 14 项任务。先逐项检查输入、输出与设备，再执行调度命令。

```bash
BATCH="$PWD/runs/scale"
python -m train.scale_plan --root "$EXPERIMENT_ROOT" \
  --devices "$GPU_INDEX" --out "$BATCH/jobs.json"
```

```bash
python -m train.scale_batch --jobs "$BATCH/jobs.json" --out "$BATCH/queue"
```

[批次调度器](../train/scale_batch.py)允许共享显卡，在指定设备上检查至少 30 秒的显存余量和利用率。各任务的 PyTorch 显存上限为 5 至 28 GiB，派发时额外预留 24 GiB。空余显存低于 14 GiB 时，调度器会终止本批对应工作进程并重新排队。缺少依赖文件的任务可能持续等待。可在另一个终端使用相同的变量查看本地进度。

```bash
python scripts/scale_progress.py --batch "$BATCH" --root "$EXPERIMENT_ROOT" \
  --out "$BATCH/PROGRESS.md" --watch 60
```

清单、日志和自动生成的进度表可能包含设备标识及本机路径，公开报告只摘录已核实的汇总数据。

## 何时可以下结论

- **完整性**。核对任务退出状态、配置、输入及输出指纹、实际样本量、配对数和双方换色记录。部分对局完成时也可能存在 `metrics.json`。仅凭文件存在不能确认实验完成。
- **揭棋重排**。固定公开历史，置换暗子身份，验证观察、候选及提示一致。以同一局面为单位记录相对编码器的纠正和改错，按原始对局分组估计命中率增益的 95% 区间。若区间包含零，保留编码器选着并用新对局盲测。P95 耗时和区间需另行测算。
- **对外实战**。揭棋旧版与 128,000 版分别用相同的 48 对开局挑战 PikaJieQi，每手 250 毫秒，最多 96 次模拟。两组都用 `--warmup`，旧版冷启动另列。围棋 V2 与新数据版各用 32 对开局挑战 KataGo，每手 1 秒，最多 160 次模拟。按开局对估计区间，另列截断、模型超时和引擎异常。
- **正式标准**。这些扩展对战与标准初筛分表报告。仍需通过 12 对初筛，再进行 300 对正式评测。未达到[既定非劣性标准](BOARD_GROUNDED_ROADMAP.md)前，不报告达到指定引擎棋力。
