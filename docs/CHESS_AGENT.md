# 国象战术 Agent

模型观察 FEN 和四个合法候选，对候选排序。控制器按模型排序在局面副本上试走至多两次，确认立即将杀时选择该步。每次试走记录 SAN、吃子、将军、将杀和走后 FEN。原局面保持可复用，轨迹可由同一规则裁判重新执行。

## 用 CPU 复算 256 题

在项目根目录安装 `requirements.txt` 后运行下列命令。复算使用已保存的候选排名和当前棋规，无需 GPU、引擎二进制或模型权重。它能检查汇总和试走逻辑，无法验证重新推理时模型是否会给出相同排名。

```bash
python -m eval.chess_replay_sample
python -m eval.chess_agent replay --trace examples/chess/traces.jsonl \
  --strategy sft --puzzle 004JD --html runs/corrected.html
python -m eval.chess_agent replay --trace examples/chess/traces.jsonl \
  --strategy sft --puzzle 005Ep --html runs/missed.html
```

打开生成的 HTML 可以切换原始棋盘和两次试走。两题都来自 Stockfish 独立产生候选的测试组。

| 回放 | 模型首选 | 两次试走后的选择 | 发生了什么 |
| --- | --- | --- | --- |
| [004JD](https://lichess.org/training/004JD) | `a3b5` | `a3c2` | 排第二的马步立即将杀，核查纠正首选 |
| [005Ep](https://lichess.org/training/005Ep) | `c7b7` | `c7b7` | 正确着 `d6d8` 排第三，超过两次试走预算 |

[精简数据](../examples/chess/engine-candidates.jsonl) 每行保存原始对局与题目 ID、局面、候选展示顺序、参考着法及引擎、基座和 LoRA 各自的排名。直选取各自排名第一的着法。模型排名只比较 A–D 四个候选的分数，不能用这个结果推断自由生成时的合法率。[两题完整轨迹](../examples/chess/traces.jsonl) 还保留模型原始输出及逐次核查结果，供离线回放比对。精简数据仅覆盖下表第二行。

## 数据与评测

构建器从 Lichess 谜题回放对手最后一步，以主变首着为标签，从同一局面的合法着法中抽三个干扰项。训练、验证和测试按原始对局 ID 分组，每局最多保留一题，并跨切分按 FEN 前四个字段去重。测试默认含 128 道唯一一步杀和 128 道其余战术题。选择题准确率衡量这套候选任务，整局胜负和更长的战术需要另行测试。[Lichess 数据与 CC0 许可](https://database.lichess.org/#puzzles)

基座与 LoRA 使用相同的棋盘、候选顺序和解码配置。报告记录首 token 是否为 A–D、四候选直接选着、试走后选着及耗时。固定随机排序也测试相同的两次工具预算。按验证损失选择权重，用独立测试集作最终对照。[SmolLM3-3B 模型卡](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)

## 单卡实测

一张 A800 完成 128 次 LoRA 更新，选取验证损失最低的第 128 步权重。训练日志中的峰值 PyTorch 分配约为 10.4 GiB。下表每列的分母都是 256，比较指标是首着是否命中 Lichess 参考。

| 评测 | 基座直选 | LoRA 直选 | LoRA 加试走 | Stockfish 首选 |
| --- | ---: | ---: | ---: | ---: |
| 四选一，候选含参考着 | 56 | 173 | 196 | — |
| Stockfish 独立选出四个候选 | 65 | 159 | 180 | 237 |

在独立候选组中，基座自由输出的首 token 为 A–D 的次数为 0/256，LoRA 为 256/256。基座的 65 次命中来自比较四个候选分数后的受限选择。

复算应得到 256 个局面，其中独立候选覆盖 250 个参考着，6 个漏选局面计入总分。试走在第二种候选设置下改对 21 题，未改错原本命中的题目。增益全部来自立即将杀核查，其余战术保持 67/128。两行使用同样的 256 个测试局面。首着命中率和局面覆盖率适用于当前测试任务，整局棋力需要单独测量。

### 复现实验的版本信息

2026 年 12 月 7 日这次实验取自 Lichess 谜题压缩文件的前 16 MiB。种子为 `20261207`，训练、验证与测试分别含 3,072、128 和 256 题。独立候选由 Stockfish 16 使用单线程、16 MiB 哈希表和 512 节点预算产生。复用当时的切分可避免上游数据更新带来的变化。

| 对象 | 版本或 SHA-256 |
| --- | --- |
| HuggingFaceTB/SmolLM3-3B | `a07cc9a04f16550a088caea529712d1d335b0ac1` |
| LoRA 适配器文件 | `79cd443844077d92b177954a95948f05211e7a0141e79045e2e3f4c43b5432da` |
| 截取的源数据 | `195ff76614da5f4c5d05f9819ed31ebf1f34973c893306cfbb504058492a4017` |
| 精简前 256 题的独立候选评测轨迹 | `5f88d2e0175b46f979660902b7a568d3d20741bcfde5957e9e7adc898eee8cb7` |

## 构建数据

在源码根目录使用项目 Python 环境。Web 和规则依赖在 `requirements.txt`，训练依赖和实测版本在 `requirements-llm.txt` 及 `requirements-lock.txt`。PyTorch CUDA wheel 需适配驱动。下载 Lichess 谜题的 CSV 或压缩版本后运行以下命令。

```bash
python -m train.move_sft.chess_tactics \
  --csv lichess_db_puzzle.csv.zst --out runs/chess-release/dataset
```

生成的 `data_manifest.json` 保存原始输入和输出文件的 SHA-256、切分数量与种子。复现某次已发布结果时使用该次产物附带的数据切分。

## 用实际搜索候选做对照

四选一数据包含参考着法。还可以在相同测试局面上让 Stockfish 自己提交四个候选，打乱展示顺序，再比较它自己的首选、模型重排和试走结果。评测另报有多少题的参考着法进入了候选，并把漏选计入总分。这里的得分以是否命中 Lichess 的参考着法计算；同等质量的不同走法需要用独立引擎评分衡量。

```bash
DATA=runs/chess-release/dataset
python -m eval.chess_candidates --data "$DATA/test.jsonl" \
  --engine /path/to/stockfish --nodes 512 --out "$DATA/engine_holdout"
python -m eval.chess_agent evaluate --rules-only \
  --data "$DATA/engine_holdout/test.jsonl" --out runs/chess-release/engine-eval
```

候选清单记录搜索节点预算、单线程配置、引擎与数据的 SHA-256。规则对照在 CPU 上运行。训练队列检测到 `engine_holdout/test.jsonl` 时，会用训练好的适配器额外做这套评测并写入 `evaluation_engine/`。

## 等待空闲 GPU 并训练

队列默认每 600 秒读取显存、利用率和 GPU 计算进程。候选卡要求无计算进程、利用率为零、已用显存最多 512 MiB。连续观测至少 30 秒并在启动前复查，才会通过 GPU UUID 将卡交给任务。单任务可申请 1–3 张，队列合计最多使用 3 张。读取设备清单失败时，`--watch` 模式会等待下一轮，普通模式以状态码 1 退出。磁盘可用空间低于 20 GiB 时暂停派发。

从源码根目录创建一份任务清单。`command` 是参数数组，以下单卡任务会训练 SmolLM3-3B LoRA，再在同一张卡上完成基座、LoRA 和规则工具对照。

```json
{
  "jobs": [
    {
      "name": "chess-tactics",
      "gpus": 1,
      "command": [
        "bash", "scripts/train_chess_agent_gpu.sh",
        "/path/to/SmolLM3-3B",
        "runs/chess-release/dataset",
        "python"
      ]
    }
  ]
}
```

```bash
python -m train.gpu_queue --jobs jobs.json --out runs/chess-release/gpu-queue --check
python -m train.gpu_queue --jobs jobs.json --out runs/chess-release/gpu-queue --max-gpus 3
```

队列可在 tmux 内运行。加上 `--watch` 后每十分钟重新读取清单和 GPU 进程。输出目录的 `status.json` 显示任务状态。每次启动有独立的 `attempt-N` 目录，内含训练日志、验证集选出的适配器和评测。本账号在服务器上的其他项目也计入三卡用量。检测到已分配卡出现外部进程时，队列结束自己的任务并重新等待。随队列运行的 SFT 使用 BF16、LoRA rank 16、128 次优化器更新。 [训练配置](../configs/train/chess_tactics.yaml)

## 离线回放

评测写出 `metrics.json` 和 `traces.jsonl`。使用所需尝试目录下的轨迹，回放仅需项目的 Web 和规则依赖。加 `--html replay.html` 会导出可直接用浏览器打开的棋盘回放。

```bash
python -m eval.chess_agent replay \
  --trace runs/chess-release/gpu-queue/chess-tactics/attempt-1/evaluation/traces.jsonl \
  --strategy sft
```
