# 四棋分开训练

本流程按棋种分别构建走子与解说样本。只训练着法请看[四棋着法训练](PLAY_SFT.md)。

每套数据沿用线上棋语对话格式，包括系统提示 + 当前局面 + 助手给出的 `{"action","chat","side"}`。着法先经过仓库里的规则引擎，非法着法不会进训练集。默认训练只更新 LoRA，不改 `models/best/board-llm`，也不动 `engines/policy_net/` 和 `engines/zzh/` 中的策略权重。

命令从仓库根目录运行。实验根目录默认为 `artifacts/`，可用 `LLMDB_EXP` 覆盖。数据写入 `$FOUR_ROOT/<棋种>/`，默认 `FOUR_ROOT=$LLMDB_EXP/four_games`。

| 棋种 | 目录 | 来源 |
|---|---|---|
| 国际象棋 | `chess` | Lichess 2013-01 评分对局与谜题库，均为 CC0 |
| 中国象棋 | `xiangqi` | wukong-xiangqi 整理的 40711 局大师谱（ICCS） |
| 围棋 | `go` | Joe's Go Database 公有领域 19 路棋谱；9/13 路为规则自对弈 |
| 五子棋 | `gomoku` | Gomocup 2025/2026 对局；19 路为冲四/挡四自对弈 |

每个目录有 `sft.jsonl`、`index.npz`、`manifest.json`。索引用来训练，避免把整份 JSON 读进每个进程。

## 构建

在安装 `requirements.txt` 和 `requirements-llm.txt` 的环境中准备原始棋谱。脚本默认使用 `python3`，也可设置 `LLMDB_PYTHON`。

- 国象的 `lichess_2013-01.pgn` 和 `lichess_puzzles.csv` 放在 `$LLMDB_EXP/raw/chess/`。
- 象棋的 `xqdb_masters_40711_UCI_games.pgn.zip` 或解压后的 PGN 放在 `$FOUR_ROOT/raw/`。
- 围棋的 SGF 放在 `$LLMDB_EXP/raw/go/jgdb/`。
- 五子棋的比赛文件默认从 `$LLMDB_EXP/datasets/gomoku_language/gomocup/` 读取。设置 `GOMOKU_LLM_DATASETS` 可指定 `gomocup/` 的父目录。

一次按顺序构建四个棋种。

```bash
export LLMDB_EXP="${LLMDB_EXP:-$PWD/artifacts}"
export FOUR_ROOT="${FOUR_ROOT:-$LLMDB_EXP/four_games}"
bash scripts/joint_sft_v1/build_all.sh
```

也可以分开跑 `scripts/joint_sft_v1/build_chess.sh`、`build_xiangqi.sh`、`build_go.sh`、`build_gomoku.sh`。进程数用 `WORKERS`。

以国际象棋为例，校验索引、抽样和棋谱回放。

```bash
python -m train.joint_sft_v1.validate --dir "$FOUR_ROOT/chess"
```

## 训练

默认离线加载基座，可将 `BOARD_LLM_MODEL` 设为本地模型目录。脚本只选择已用显存低于 2500 MiB 且利用率低于 15% 的卡。空闲卡不足时默认退出。按棋种和卡数选择一条命令。

```bash
bash scripts/joint_sft_v1/train_chess_2gpu.sh
bash scripts/joint_sft_v1/train_chess_8gpu.sh
bash scripts/joint_sft_v1/train_xiangqi_2gpu.sh
bash scripts/joint_sft_v1/train_xiangqi_8gpu.sh
bash scripts/joint_sft_v1/train_go_2gpu.sh
bash scripts/joint_sft_v1/train_go_8gpu.sh
bash scripts/joint_sft_v1/train_gomoku_2gpu.sh
bash scripts/joint_sft_v1/train_gomoku_8gpu.sh
```

两卡默认 3000 个优化步，八卡默认 2500 步。要等卡空出来再跑：`WAIT_GPU=1 bash scripts/joint_sft_v1/train_chess_2gpu.sh`。八卡全参：`FULL=1 bash scripts/joint_sft_v1/train_chess_8gpu.sh`（更重，确认机器可以独占）。

一张空闲卡上的链路检查（只跑 2 步，不会学会下棋）：

```bash
bash scripts/joint_sft_v1/smoke.sh chess
```

权重在 `$LLMDB_EXP/models/candidates/four-<棋种>-<卡数>gpu/`。抽查通过后，可将 LoRA 接入棋语引擎。下例优先选择 `best`，其次为 `final`，要求目录中有 `adapter_config.json`。全参模型不适用此脚本。

```bash
bash scripts/joint_sft_v1/promote.sh chess 2
```

此命令会更新实验根目录下的符号链接 `models/best/four/chess`。对局选择棋语引擎时，若该棋种已 promote，就加载这一份；未设置专用模型时，还会查找同棋种着法适配器和默认棋语权重。也可以不 promote，直接设：

```bash
export LLMDB_BOARD_LLM_ADAPTER_CHESS=/path/to/adapter
export LLMDB_BOARD_LLM_ADAPTER_XIANGQI=/path/to/adapter
export LLMDB_BOARD_LLM_ADAPTER_GO=/path/to/adapter
export LLMDB_BOARD_LLM_ADAPTER_GOMOKU=/path/to/adapter
```

切换棋种会换一份 7B LoRA，不要在一张卡上同时压住别的训练任务。
