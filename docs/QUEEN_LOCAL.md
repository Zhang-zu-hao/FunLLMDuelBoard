# QUEEN 接入与对照

QUEEN 用 Leela 棋盘编码器和门控交叉注意力给 SmolLM3 提供棋盘表征。论文先以当前和未来局面的静态、动态问答训练盘面接地，再把多个候选的后继局面分析合并为新监督，迭代改进模型。[论文](https://arxiv.org/abs/2610.03695) · [官方代码](https://github.com/queen-project/queen)

LLMDB 复用官方发布的国象权重和本项目的门控桥，可通过 PyTorch 运行。棋盘只编码一次，每一层桥的棋盘键值在这次生成内复用，生成结束后清空。历史局面按时间顺序传入，排除当前 FEN。包内自定义编码和解码代码直接从用户指定的本地目录加载。[官方模型卡](https://huggingface.co/princeton-nlp/queen_pawn-8)

## 已核查的运行链路

- `queen_pawn-8` 和 `queen_hce-4` 的 16 个门控桥均通过严格的参数名和尺寸检查。
- 用 `queen_pawn-8` 的真实权重，在本机 PyTorch 2.9.1（CUDA 12.8 构建）做了两次 CPU 前向核查。固定棋盘时，有无缓存的下一 token 分数完全一致。切换棋盘并传入真实上一帧时，分数发生变化。完整生成使用 GPU。
- 两个系统在相同的 25 个开局和中局局面完成实测。Stockfish 模板和 QUEEN 的推荐着都合法，完整变例分别通过 25 条和 24 条。重新独立判分时，每次搜索重置哈希表，单线程 Stockfish 深度 8 给出的平均厘兵损失分别为 11.32 和 16.92。
- 一张 A800 上，QUEEN 每次解说中位耗时 9.76 秒，P95 为 11.98 秒，峰值 PyTorch 显存分配 7.24 GiB。模型使用官方 2,048 输出 token 上限，平均实际生成 672 token。

```bash
python -m grounded.chess_queen --model-dir /path/to/queen_pawn-8 --verify-bundle --check-encoder
python -m eval.comment_quality --stockfish-baseline --games 2 --plies 12 \
  --sf-depth 4 --oracle-depth 8 --out-dir runs/queen/stockfish-template
```

在已分配的空闲 GPU 上，给同一份局面生成完整解说。

```bash
python -m eval.comment_quality --queen-model-dir /path/to/queen_pawn-8 \
  --positions runs/queen/stockfish-template/inputs.jsonl --oracle-depth 8 \
  --out-dir runs/queen/torch
```

既有命令 `python -m eval.queen_comment` 和 `python -m eval.queen_arena` 仍可用，分别复用 `eval.comment_quality` 和 `eval.grounded_arena`。旧版棋力评测保留 `queen_moves` 计数字段，新的入口使用 `grounded_moves`。

接入大厅时，可从现有盘面接地服务启动国象后端。默认端口 8890 对应大厅的 `grounded-chess-a`。

```bash
python -m grounded.core.grounded_service --game chess --ckpt /path/to/queen_pawn-8
```

## 四项对照

| 维度 | 当前统计 | 扩大评测时补充的测量 |
| --- | --- | --- |
| 棋力 | 选着是否合法，实走是否使用兜底，固定预算 Stockfish 的厘兵损失 | 固定对手和轮换棋色的整局胜、和、负及截断 |
| 佐证 | 逐步回放整条关键变例，记录非法步和复现失败 | 针对棋子、威胁和战略主张逐项盲评 |
| 连贯 | 解说字段是否齐全，首选是否与变例开头一致 | 比较不同模型自然语言的清楚程度和前后一致性 |
| 成本 | 每次解说的生成 token 数、延迟 P50/P95 和进程内峰值 GPU 分配 | 固定硬件和输出长度，比较不同推理后端 |

## 训练方法在项目中的位置

国象课程从 512 个训练局面和 64 个验证局面生成四类问答，每类各 576 条。题目覆盖当前格子的棋子、当前走法是否合法、走后格子的棋子、走后应手是否合法。每个局面保留一帧可复现的真实历史。

后继分支监督先由单线程 Stockfish 搜索两个候选，再分别试走，记录对手应手和原行棋方视角的分数，最后把两条分支写成带依据的推荐。当前 576 条监督来自一次固定搜索。论文的多轮自然语言 Bellman 更新还会让当前语言模型生成并合并后继解释，再把改进后的结果训回模型。[论文](https://arxiv.org/abs/2610.03695)

```bash
python -m grounded.chess_course --data runs/chess-release/dataset/train_val.jsonl \
  --lichess /path/to/lichess_db_puzzle.csv.zst --engine /path/to/stockfish \
  --out runs/queen/training-data
```

单卡试训从官方权重起步，冻结 Leela 和 SmolLM3，只更新门控桥。四类问答与后继监督各训练 32 次更新，保存问答结束和加入后继监督后的两个检查点，之后在同一份局面上分别评测。这是继续微调的实验。其他棋种的四阶段问答和迭代搜索分别使用 [train_grounding.py](../grounded/core/train_grounding.py) 和 [distill_pipeline.py](../grounded/core/distill_pipeline.py)。
