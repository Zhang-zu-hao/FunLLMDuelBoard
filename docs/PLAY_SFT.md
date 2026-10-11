# 四棋着法训练

每套数据只监督「当前局面该走哪一步」。助手文本是 `{"action":"...","side":"w"}`，没有模板闲聊。训练产物写到 `/data/zhangzuhao/experiments/llmdb/models/candidates/play-<棋种>-时间/`，不会替换 `models/best/board-llm`。

| 棋种 | 标签从哪来 | 目标条数 |
|---|---|---|
| 国际象棋 | Lichess 谜题主变，加上双方等级分不低于 1500 的对局，由 Stockfish 19 重打 50ms | 10 万谜题局面 + 4 万引擎局面 |
| 中国象棋 | 皮卡鱼 50ms 自对弈；本机大师谱里能走通的实战着法一并收入 | 4 万 |
| 围棋 | JGDB 段位对局的实战着法。坐标按能把整盘棋走通的方向对齐 | 6 万 |
| 五子棋 | Rapfi 自对弈，15 路为主，约六分之一是 19 路 | 4 万 |

少于上表下限时，正式的 `sft.jsonl` 不会生成，训练脚本也会拒绝启动。

## 造数据

不使用显卡。四套可以一起跑：

```bash
cd /home/zhangzuhao/IdeaTest/LLMDB
bash scripts/play_sft/build_all.sh
```

日志在 `/data/zhangzuhao/experiments/llmdb/runs/play_sft/`。单独重造一套：

```bash
bash scripts/play_sft/build_chess.sh
bash scripts/play_sft/build_xiangqi.sh
bash scripts/play_sft/build_go.sh
bash scripts/play_sft/build_gomoku.sh
```

造完会抽查 200 条：局面能还原，标签着法在当前规则下合法。

## 训练

脚本先看 `nvidia-smi`。占用超过 1500 MiB 的卡不会被选中；空闲卡不够就退出，不会挤占别人的任务。

```bash
bash scripts/play_sft/train_chess_2gpu.sh
bash scripts/play_sft/train_chess_8gpu.sh
bash scripts/play_sft/train_xiangqi_2gpu.sh
bash scripts/play_sft/train_xiangqi_8gpu.sh
bash scripts/play_sft/train_go_2gpu.sh
bash scripts/play_sft/train_go_8gpu.sh
bash scripts/play_sft/train_gomoku_2gpu.sh
bash scripts/play_sft/train_gomoku_8gpu.sh
```

等价写法是 `bash scripts/play_sft/train.sh chess 2`。只有一张空闲卡时用 `train.sh chess 1`，全局 batch 仍是 64。

两卡配置是每卡 batch 4、累积 8 步。八卡是每卡 batch 4、累积 4 步。国际象棋训 1 个 epoch，另外三棋训 2 个 epoch。学习率 `2e-5`，LoRA `r=64`。基础模型是本机的 Qwen2.5-7B-Instruct。

## 测试

```bash
# 先选一张空闲卡，再把候选目录里的 final 或 best 传进去
bash scripts/play_sft/eval.sh chess /data/zhangzuhao/experiments/llmdb/models/candidates/play-chess-.../final
```

报告写在 `runs/play_sft/eval-*.json`，包含着法完全一致的比例，以及生成着法的合法率。这个数字看的是模型原文，不是网站兜底之后的着法。
