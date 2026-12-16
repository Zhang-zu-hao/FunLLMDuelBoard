# 训练入口

在仓库根目录运行。激活 Python 环境后安装 `requirements.txt`，语言模型训练还需要 `requirements-llm.txt` 和与本机 CUDA 匹配的 PyTorch。数据集、引擎、基础模型和训练权重需另行准备。

## 目录与解释器

`LLMDB_EXP` 默认指向仓库下的 `artifacts/`，可改为独立存储目录。建议用绝对路径。通用训练脚本使用 `LLMDB_PYTHON` 指定的解释器，默认使用当前环境的 `python3`。旧变量 `LLMBOARD_EXP` 和 `LLMBOARD_PYTHON` 仍可用。

```bash
export LLMDB_EXP="$PWD/artifacts"
export LLMDB_PYTHON="$(command -v python3)"
python3 -m train.gpu_queue --help
python3 -m train.learner.sft --help
```

## 按目标选择入口

| 任务 | 入口 | 产物或说明 |
| --- | --- | --- |
| 国象战术候选排序 | [国象战术训练配置](../configs/train/chess_tactics.yaml) | 基座、LoRA 和试走对照 |
| 四棋着法监督 | `bash scripts/move_sft/build_chess.sh`，随后运行 `bash scripts/move_sft/train.sh chess 2` | `$LLMDB_EXP/data/play/chess/`，可换用 xiangqi、go、gomoku |
| 按棋种训练棋语模型 | `bash scripts/joint_sft_v1/build_chess.sh`，随后运行 `bash scripts/joint_sft_v1/train_chess_2gpu.sh` | `FOUR_ROOT` 默认是 `$LLMDB_EXP/four_games` |
| 混合棋谱监督 | `bash scripts/prepare_llmdb_sft.sh`，随后运行 `bash scripts/train_llmdb_2gpu.sh` | 准备阶段会下载外部数据。已有数据时设置 `SKIP_DOWNLOAD=1` |
| 五子棋独立实验 | [实验说明](../experiments/gomoku_language/README.md) | 生成数据、SFT、DPO 与评测 |
| 策略网络自对弈 | `python3 -m train.loop --help` 和 `python3 -m train.variant_loop --help` | 运行训练时通过 `--out-dir` 指定权重目录 |

双卡、八卡脚本按各自设置使用 GPU。请为训练安排好设备和输出位置。运行 `bash train/queue.sh` 会直接写入 `engines/policy_net/`，已有同名策略网络权重可能被替换。语言模型的候选权重通常写入 `$LLMDB_EXP/models/candidates/`。
