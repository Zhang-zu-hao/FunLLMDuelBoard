# 四棋分开训练

每套数据都是线上棋语同一种对话：系统提示 + 当前局面 + 助手给出的 `{"action","chat","side"}`。着法先经过仓库里的规则引擎，非法着法不会进训练集。训练只更新 LoRA，不改 `models/best/board-llm`，也不动 `engines/zzh/*.pt`。

数据目录：`/data/zhangzuhao/experiments/llmdb/four_games/<棋种>/`

| 棋种 | 目录 | 来源 |
|---|---|---|
| 国际象棋 | `chess` | Lichess 2013-01 评分对局与谜题库，均为 CC0 |
| 中国象棋 | `xiangqi` | wukong-xiangqi 整理的 40711 局大师谱（ICCS） |
| 围棋 | `go` | Joe's Go Database 公有领域 19 路棋谱；9/13 路为规则自对弈 |
| 五子棋 | `gomoku` | Gomocup 2025/2026 对局；19 路为冲四/挡四自对弈 |

每个目录有 `sft.jsonl`、`index.npz`、`manifest.json`。索引用来训练，避免把整份 JSON 读进每个进程。

## 构建

```bash
cd /home/zhangzuhao/IdeaTest/LLMDB
bash scripts/four/build_all.sh
```

也可以分开跑 `scripts/four/build_chess.sh`、`build_xiangqi.sh`、`build_go.sh`、`build_gomoku.sh`。进程数用 `WORKERS`。

检查：

```bash
python -m train.four.validate --dir /data/zhangzuhao/experiments/llmdb/four_games/chess
```

## 训练

脚本会先看显卡。已用显存超过 2500 MiB 或利用率超过 15% 的卡不会被选中。不够张数就直接退出，不排队抢卡。本机现在如果只有一张空闲卡，两卡脚本不会启动。

```bash
bash scripts/four/train_chess_2gpu.sh
bash scripts/four/train_chess_8gpu.sh
bash scripts/four/train_xiangqi_2gpu.sh
bash scripts/four/train_xiangqi_8gpu.sh
bash scripts/four/train_go_2gpu.sh
bash scripts/four/train_go_8gpu.sh
bash scripts/four/train_gomoku_2gpu.sh
bash scripts/four/train_gomoku_8gpu.sh
```

两卡默认 3000 个优化步，八卡默认 2500 步。要等卡空出来再跑：`WAIT_GPU=1 bash scripts/four/train_chess_2gpu.sh`。八卡全参：`FULL=1 bash scripts/four/train_chess_8gpu.sh`（更重，确认机器可以独占）。

一张空闲卡上的链路检查（只跑 2 步，不会学会下棋）：

```bash
bash scripts/four/smoke.sh chess
```

权重在 `/data/zhangzuhao/experiments/llmdb/models/candidates/four-<棋种>-<卡数>gpu/`。确认抽样对局可接受后：

```bash
bash scripts/four/promote.sh chess 2
```

这只会把链接放到 `models/best/four/chess`。对局选择棋语引擎时，若该棋种已 promote，就加载这一份；否则仍用原来的 `board-llm`。也可以不 promote，直接设：

```bash
export LLMDB_BOARD_LLM_ADAPTER_CHESS=/path/to/adapter
export LLMDB_BOARD_LLM_ADAPTER_XIANGQI=/path/to/adapter
export LLMDB_BOARD_LLM_ADAPTER_GO=/path/to/adapter
export LLMDB_BOARD_LLM_ADAPTER_GOMOKU=/path/to/adapter
```

切换棋种会换一份 7B LoRA，不要在一张卡上同时压住别的训练任务。
