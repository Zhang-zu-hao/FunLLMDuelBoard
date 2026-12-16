# 盘面接地模型的训练与评测

截至 2026 年 12 月 11 日，揭棋和九路围棋编码器在留出局面上更常命中教师首选。九路围棋在 24 局内部对照中赢了 22 局。**四个棋种均未通过首轮外部引擎筛查。** 揭棋 7B 模型自由生成着法时，最常见的问题是从空格起步。

## 怎样读这些结果

棋盘编码器为合法着法分配概率，并估计局面价值。默认对弈使用编码器和树搜索选着。门控跨注意力桥把棋盘表征送入语言模型，后者可以根据给定的规则事件和候选着法生成解说。加 `--decoder-only` 可单独测量语言模型直接出招的表现。方法参考 [QUEEN](https://arxiv.org/abs/2610.03695)。

| 对照 | 观测结果 | 能支持的判断 |
| --- | --- | --- |
| 揭棋策略，1,006 个测试局面 | 教师首选命中率从起始权重的 22.96% 提至 8,000 局面版的 26.64%、32,000 局面版的 28.53% | 32,000 版对 8,000 版为 10 胜、1 和、10 负、3 局截断。对局尚未显示稳定优势 |
| 揭棋 7B 自由生成，V4 续训 4,200 步 | 38 盘棋中的 64 个局面，首着合法 8 个，首着命中教师 3 个，前三含教师首选 5 个，至少有一个候选合法 24 个 | 56 次非法首着中，39 次起点为空，5 次选到对方棋子，2 次选到无法移动的己方棋子，10 次落点非法 |
| 九路围棋策略，20 盘棋中的 304 个测试局面 | 教师首选命中率从 13.49% 提至 18.09%。相同搜索预算下对起始模型 22 胜 2 负 | 内部对照共 12 对开局，每手各做 48 次搜索模拟。对 KataGo 的棋力需另测 |
| 首轮外部引擎筛查 | 揭棋对 PikaJieQi、中国象棋对 Pikafish、15 路五子棋对 Rapfi 各 24 负。九路围棋对 KataGo 为 23 负、1 局引擎异常 | 合计 96 局，95 负、1 局异常。此批采用首轮权重 |
| 揭棋和九路围棋新版解说 | 两个棋种分别有 32/32 条通过自动检查 | 检查覆盖格式、证据编号及部分规则约束。仍需人工复核事实、因果与不确定性表述 |

[国际象棋战术实验](CHESS_AGENT.md)采用另一套评测。在 Stockfish 提供的四候选上，LoRA 直选命中 159/256，试走后命中 180/256。21 题增益均来自一步杀，其余战术仍为 67/128。这些分数衡量候选排序，不用于估计整局 Elo。

## 本地复现

从仓库根目录运行。按本机环境安装 [Web 与规则依赖](../requirements.txt)和[语言模型依赖](../requirements-llm.txt)。先做 CPU 回归检查，覆盖公开局面、合法着、成对开局和搜索预算。此命令无需下载模型或外部引擎。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=tests python -m unittest \
  test_jieqi_queen test_board_queen test_strength_scaling
```

下列命令演示如何重建流程。历史训练集、权重和第三方引擎需自行准备。重新采样的对局可能产生不同分数。建议把 `LLMDB_EXP` 设为绝对路径，并为不同配置使用独立输出目录。`BASE_7B` 与 `TEACHER_27B` 分别指向本地 Qwen2.5-7B-Instruct 和 Qwen3.8-27B 模型目录。两者的配置类型应分别为 `qwen2` 和 `qwen3_5`。

### 揭棋

[构建脚本](../scripts/build_pikajieqi.sh)会克隆指定版本的 PikaJieQi，修正 Zobrist 初始化越界，并针对支持 SSE4.1 和 POPCNT 的 x86-64 CPU 编译。使用新的专用目录，保存脚本输出的引擎 SHA-256。

```bash
export LLMDB_EXP="$PWD/artifacts"
JQ="$LLMDB_EXP/grounded/jieqi"
SRC="$LLMDB_EXP/engines/pikajieqi"
mkdir -p "$LLMDB_EXP/engines"
bash scripts/build_pikajieqi.sh "$SRC"
PIKAJIEQI="$SRC/src/PikaJieQi"

CUDA_VISIBLE_DEVICES="" python -m grounded.jieqi.prepare_queen \
  --engine "$PIKAJIEQI" --out "$JQ/data" \
  --positions 2000 --time-ms 85 --seed 20261207
python -m grounded.jieqi.queen --engine "$PIKAJIEQI" \
  --data "$JQ/data/expert-20261207.jsonl" --out "$JQ/run" \
  --base "$BASE_7B" --teacher "$TEACHER_27B" --check
```

采集器只把公开棋盘、剩余子池与已公开事件交给教师。搜索按剩余子池计算翻子分支。比较模型时，先固定公开历史并置换未揭棋子的身份，确认观察和候选不变。按原始对局分割训练集和开发集。

### 中国象棋、五子棋与围棋

以下示例需要设置引擎路径。`PIKAFISH` 指向带匹配 NNUE 的 Pikafish，`RAPFI` 指向带配置与权重的 Rapfi，`KATAGO` 和 `KATAGO_NETWORK` 分别指向 CPU 版 KataGo 和网络文件。可单独运行一个棋种的采集命令。

```bash
BOARD="${LLMDB_EXP:-$PWD/artifacts}/grounded/board"
python -m grounded.board.data --mode xiangqi --engine "$PIKAFISH" \
  --out "$BOARD/xiangqi" --time-ms 150
python -m grounded.board.data --mode gomoku15 --engine "$RAPFI" \
  --out "$BOARD/gomoku15" --time-ms 150
python -m grounded.board.data --mode go9 --engine "$KATAGO" \
  --weights "$KATAGO_NETWORK" --out "$BOARD/go9" --time-ms 250

python -m grounded.board.train --mode go9 --engine "$KATAGO" \
  --weights "$KATAGO_NETWORK" --data "$BOARD/go9/expert.jsonl" \
  --base "$BASE_7B" --teacher "$TEACHER_27B" --out "$BOARD/go9-run" --check
```

五子棋使用无禁手规则。围棋采用全局同形禁着与 6.5 贴目，连续停着后按盘上棋子与归属空点计分，保留全部盘上棋子。比较其他裁判的结果前要核对死子处理方式。

### 训练与复测

两条训练命令中的 `--check` 只做输入检查。去掉它会执行训练、解说标注和对局，完整 BF16 教师流程需要一张可见的 80 GB 级 GPU。参数见[揭棋配置](../configs/grounded/jieqi_queen.yaml)和[明棋配置](../configs/grounded/board_queen.yaml)。记录 `recipe.json`、`metrics.json` 和权重指纹。解说样本见 `decoder-eval/review.jsonl`。

要复测已有权重，分别将 `JQ_ENCODER` 和 `GO_ENCODER` 指向对应的编码器文件。以下两条命令分别运行 12 对换边对局。复测使用过校准的揭棋模型时，另传 `--calibration` 和对应训练产生的 `development/metrics.json`。

```bash
python -m grounded.jieqi.queen_play --encoder "$JQ_ENCODER" \
  --engine "$PIKAJIEQI" --pairs 12 --seed 284012121 --time-ms 250 \
  --simulations 96 --max-ply 180 --out "$JQ/pilot"
python -m grounded.board.play --mode go9 --encoder "$GO_ENCODER" \
  --engine "$KATAGO" --weights "$KATAGO_NETWORK" --pairs 12 \
  --seed 284012121 --time-ms 850 --simulations 96 --max-ply 180 \
  --out "$BOARD/go9-pilot"
```

## 棋力验收与下一步

1. **初筛**。每个开局换边两次对弈，共 12 对、24 局。揭棋、中国象棋和 15 路五子棋每手 250 毫秒，九路围棋每手 850 毫秒。引擎异常为零且保守得分至少 35% 才进入正式评测。
2. **正式评测**。使用未参与选型的 300 对开局，每手 1 秒。胜局计 1 分，和局计 0.5 分，负局、截断与异常均计 0 分。完整 600 局进入保守得分分母。模型超时或非法走子计负，引擎超时归入引擎异常。
3. **结论**。按开局对重采样估计区间。只有配对完整、引擎异常为零且相对指定对手的 Elo 差 95% 区间下界达到 −50，才报告通过该非劣性标准。实现见[配对统计](../grounded/core/paired_arena.py)。

下一轮先拆分揭棋起点识别与落点选择，再检查约束选着能否提高教师首选命中率。九路围棋应固定起始权重与更新预算，区分额外训练、棋盘对称增强和新增独立对局的贡献。此前编码器试验用测试集交叉熵决定是否适配解说模型，最终盲测应使用全新对局。
