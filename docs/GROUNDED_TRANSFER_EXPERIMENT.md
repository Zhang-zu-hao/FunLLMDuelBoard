# QUEEN 方法迁移实验记录 · 2026-11-20

## 实验问题

QUEEN 用棋类专家的多尺度表征给语言模型提供棋盘信息。LLMDB 将编码器换成 9×10 残差塔，每一层产生 90 个方格 token，明棋由 Pikafish 监督策略和价值。揭棋复用明棋残差塔，将输入从 21 个公开平面扩展到 48 个，新增输入通道的卷积权重初始为零。本轮固定在编码器阶段，另用微型解码器验证门控桥的训练入口。[QUEEN 官方实现](https://github.com/queen-project/queen)

## 明棋结果

| 模型与分布 | 局面数 | Pikafish 首选吻合 | 价值 Spearman |
| --- | ---: | ---: | ---: |
| 仓库旧策略塔，随机开发集，训练前 | 297 | 1.35% | 0.000 |
| 旧价值目标，随机开发集，650 步 | 297 | 30.30% | 0.000 |
| 修正价值目标并重置末层，同一开发集，重载保存权重 | 297 | 30.30%（90/297） | 0.160 |
| 同一冻结权重，大师实战盲测 | 256 | 7.03%（18/256） | 0.157 |

随机合法走子采样 2,048 局，产生 2,043 个有效标签。按局分组后，开发验证集再排除与训练方或同一验证集中重复的盘面，共移除 9 个，最终训练 1,737 个。教师使用单线程、深度 12、MultiPV 1。价值标签是由引擎分数映射的行棋方胜率代理。首选是经过合法着掩码后的单选命中率。

旧价值头在第一轮保存权重上，抽查的 16 个局面原始输出为 20.9 至 94.2，经过 FP32 的 tanh 后全部为 1。修复后对胜率用原始 logit 计算二元交叉熵，可以在预测饱和时继续学习。重新训练时仅清零价值头最后一层，保留策略塔。同一预算同时改变了损失和初始化，这个对照衡量两者的联合效果。

大师谱使用 Wukong 仓库的 `xqdb_masters_40711_UCI_games.pgn.zip`，归档 SHA-256 为 `e3eb0bf1bb7242aebbad49461469fd5fa3f869edd083e1e56d0b36f7553a3186`。现有解析器保留 40,707 条至少 8 半回合的记录。固定种子 20261122，棋谱去重，每局抽一处，经合法回放、盘面去重和开发集排重，本次实际覆盖第 16–118 半回合。模型冻结后一次性对照深度 12 的 Pikafish。旧策略塔的元数据记有 519 局，其逐局来源清单缺失，独立性核查覆盖本轮开发集。项目门槛为首选至少 25%、价值相关至少 0.15。随机开发集达到两项门槛，实战首选仍有明显差距。[棋谱来源](https://github.com/maksimKorzh/wukong-xiangqi/tree/main/xqdb/xqdb) · 实战样本与结果见本地输出 `$RUN/masters-blind/metrics.json`

## 揭棋翻子概率

每方 15 枚暗子由模拟器独立洗牌。每个样本先在公开合法走法中均匀抽一个可翻起点，再从该起点抽走法，在对局副本中实际翻子取得标签。输入只使用动作发生前的公开盘面。同色剩余子池的六种数量归一化，是均匀洗牌、无额外信息条件下的解析预测。模型在这个分布上学习残差，已耗尽的兵种概率固定为零。

修复了黑方公开池键大小写不一致和跨 90 个格子联合归一化的问题。现在对所选格所属颜色的六种身份计算损失，策略、价值和翻子头共享一次残差塔计算。PIMC 对每个候选先将各世界分数映射成胜率，再求均值；也会对短名单以外的合法着在同一组根世界上补评。

从 768 局得到 765 个策略/价值标签和 763 个翻子事件。两个编码器共用缓存、划分、网络宽度、优化器和 200 步预算。教师用 2 个世界、3 个候选、level 1、每次搜索 25 ms，缓存固定了限时搜索产生的标签。149 个开发验证局面上，从零训练的策略命中为 8.05%、价值相关为 0.039，明棋迁移为 10.07%、0.265。两组均未过揭棋策略门槛。

独立校准集使用种子 20261123 的 1,024 局，移除重复盘面 35 个、没有可用翻子的局面 7 个，每局仅取一次事件。三个方法在相同的 982 次翻子上比较。NLL 和 Brier 越低越好，ECE 采用十个等宽置信度区间。

| 翻子概率来源 | NLL | Brier | ECE |
| --- | ---: | ---: | ---: |
| 公开剩余子池 | **1.5112** | **0.7497** | 0.0360 |
| 明棋迁移后学习概率残差 | 1.5373 | 0.7585 | 0.0183 |
| 从零训练后学习概率残差 | 1.5510 | 0.7649 | 0.0237 |

迁移模型相对子池的逐局 NLL 差为 +0.0261，配对 bootstrap 95% 区间为 [+0.0110, +0.0408]。虽然分箱 ECE 较低，两个逐例概率评分都支持保留解析子池作为身份预测。这个实验给后续迁移留下了更合适的问题：用已知翻子概率计算行动后果和期望价值，检验这些信息对走法与解说的增益。迁移组及红黑分项见本地输出 `$RUN/jieqi-transfer/blind/metrics.json` · 从零对照见本地输出 `$RUN/jieqi-scratch/blind/metrics.json`

## 复现

在仓库根目录使用装有 PyTorch、cchess 和项目依赖的 Python。设置 `PIKAFISH_BIN` 与 `PIKAFISH_NNUE` 指向匹配的引擎和网络，`MASTERS_ZIP` 指向上述归档。下列命令共用一次性生成的本地标注。

```bash
export LLMDB_ENGINE_THREADS=1 OMP_NUM_THREADS=2
RUN=runs/grounded-transfer
MASTERS_ZIP="$RUN/xqdb_masters_40711_UCI_games.pgn.zip"
python -m grounded.xiangqi.train_encoder --positions 2048 --seed 20261120 \
  --max-ply 50 --oracle-depth 12 --blocks 16 --max-steps 650 --batch-size 64 \
  --val-fraction 0.15 --lr 0.0002 --init engines/zzh/xiangqi.pt \
  --reset-value-output --label-cache "$RUN/xiangqi/labels.pt" --out "$RUN/xiangqi-calibrated/xiangqi.pt"
python -m grounded.xiangqi.validate_masters --archive "$MASTERS_ZIP" \
  --encoder "$RUN/xiangqi-calibrated/xiangqi.pt" --development-labels "$RUN/xiangqi/labels.pt" \
  --positions 256 --depth 12 --seed 20261122 --device cuda --out "$RUN/masters-blind"

python -m grounded.jieqi.train_encoder --positions 768 --seed 20261121 \
  --worlds 2 --level 1 --time-sec 0.025 --max-candidates 3 --max-ply 40 \
  --blocks 16 --max-steps 200 --batch-size 48 --lr 0.0001 --val-fraction 0.2 \
  --init "$RUN/xiangqi-calibrated/xiangqi.pt" --label-cache "$RUN/jieqi/labels.pt" \
  --out "$RUN/jieqi-transfer/jieqi.pt"
python -m grounded.jieqi.validate_belief --encoder "$RUN/jieqi-transfer/jieqi.pt" \
  --development-labels "$RUN/jieqi/labels.pt" --out "$RUN/jieqi-transfer/blind" \
  --games 1024 --seed 20261123 --device cuda
```

从零对照复用同一揭棋命令，移除 `--init`，输出目录换为 `jieqi-scratch`。训练器会在落盘检查点与指标后报告走法验收失败，后续仍可单独评测翻子校准。实际桥接验证使用通过开发验收的明棋权重、SmolLM3 词表和微型解码器，完成静态课程 2 步并保存门控桥。完整 3B 解码器的棋力和解说质量尚待实测。桥接训练记录见本地输出 `$RUN/xiangqi-bridge-probe/metrics.json`
