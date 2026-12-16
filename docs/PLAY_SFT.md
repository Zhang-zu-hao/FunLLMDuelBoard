# 四棋着法训练

在仓库根目录运行下列命令。默认产物目录为 `artifacts/`，可设置 `LLMDB_EXP` 指向已有实验目录。准备好 `requirements.txt` 和 `requirements-llm.txt` 的依赖，脚本默认使用 `python3`，可通过 `LLMDB_PYTHON` 指定解释器。

每套数据只监督「当前局面该走哪一步」。助手文本是 `{"action":"...","side":"w"}`，没有模板闲聊。训练产物写到 `$LLMDB_EXP/models/candidates/play-<棋种>-时间/`，不会替换 `models/best/board-llm`。

| 棋种 | 标签从哪来 | 目标条数 |
|---|---|---|
| 国际象棋 | Lichess 谜题主变，加上双方等级分不低于 1500 的对局，由 Stockfish 19 重打 50ms | 10 万谜题局面 + 4 万引擎局面 |
| 中国象棋 | 皮卡鱼 50ms 自对弈；本机大师谱里能走通的实战着法一并收入 | 4 万 |
| 围棋 | JGDB 段位对局的实战着法。坐标按能把整盘棋走通的方向对齐 | 6 万 |
| 五子棋 | Rapfi 自对弈，15 路为主，约六分之一是 19 路 | 4 万 |

表中是构建目标。正式数据最低条数分别为国象 5 万、象棋 2 万、围棋 3 万和五子棋 2 万。按 `episode_id` 分组，约 5% 留作验证。样本不足或任一切分为空时，构建脚本只写出 `sft.partial.jsonl` 和 `meta.partial.json`，保留已有正式文件。重跑训练前核对 `$LLMDB_EXP/data/play/<棋种>/meta.json`。

## 造数据

先在 `$LLMDB_EXP/raw/chess/` 准备 `lichess_puzzles.csv` 和 `lichess_2013-01.pgn`，围棋 SGF 放入 `raw/go/jgdb/`，象棋谱放入 `raw/xiangqi/`。三个目录都相对实验根目录。可用 `STOCKFISH_BIN`、`PIKAFISH_BIN`、`PIKAFISH_NNUE`、`RAPFI_BIN` 指定引擎和网络的绝对路径。

构建在 CPU 上运行。以下命令并行构建四套数据，默认每套 8 个进程，可用 `WORKERS` 调低。

```bash
export LLMDB_EXP="${LLMDB_EXP:-$PWD/artifacts}"
bash scripts/move_sft/build_all.sh
```

日志在 `$LLMDB_EXP/runs/play_sft/`。只需一个棋种时，选择下列对应命令。

```bash
bash scripts/move_sft/build_chess.sh
bash scripts/move_sft/build_xiangqi.sh
bash scripts/move_sft/build_go.sh
bash scripts/move_sft/build_gomoku.sh
```

`build_all.sh` 会逐棋种抽查 200 条记录，检查局面还原与标签合法性。单独构建后可运行 `python -m train.move_sft.check --game chess --sample 200`。

## 训练

训练默认离线加载基座。将本地模型目录赋给 `BOARD_LLM_MODEL`，或把 Qwen2.5-7B-Instruct 放在 `$LLMDB_EXP/models/base/Qwen2.5-7B-Instruct/`。训练入口已迁移到 `train.move_sft`，配置仍在 `configs/play_sft/`。

按棋种和卡数选择一条命令。脚本先看 `nvidia-smi`。占用达到 1500 MiB 的卡不会被选中；空闲卡不够就退出，不会挤占别人的任务。

```bash
bash scripts/move_sft/train_chess_2gpu.sh
bash scripts/move_sft/train_chess_8gpu.sh
bash scripts/move_sft/train_xiangqi_2gpu.sh
bash scripts/move_sft/train_xiangqi_8gpu.sh
bash scripts/move_sft/train_go_2gpu.sh
bash scripts/move_sft/train_go_8gpu.sh
bash scripts/move_sft/train_gomoku_2gpu.sh
bash scripts/move_sft/train_gomoku_8gpu.sh
```

等价写法是 `bash scripts/move_sft/train.sh chess 2`。只有一张空闲卡时用 `train.sh chess 1`，全局 batch 仍是 64。

两卡配置是每卡 batch 4、累积 8 步。八卡是每卡 batch 4、累积 4 步。国际象棋训 1 个 epoch，另外三棋训 2 个 epoch。学习率 `2e-5`，LoRA `r=64`。

## 测试

```bash
# 将 ADAPTER 设为训练日志中保存的 final 或 best 目录
bash scripts/move_sft/eval.sh chess "${ADAPTER:?请指定适配器目录}" 64
```

报告写在 `$LLMDB_EXP/runs/play_sft/eval-*.json`，包含着法完全一致的比例，以及生成着法的合法率。两项均按模型原始输出统计。
