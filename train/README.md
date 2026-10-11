# 训练

默认走 **GPU 满载**：并行策略自对弈（棋盘编码后整批送进 4090）+ AMP 残差网络（16×256）。训练阶段 batch=4096，反复抽样 replay，让 GPU 持续算而不是在 CPU 搜索上空转。

```bash
bash train/queue.sh
# 或
TRAIN_HOURS=3.0 bash train/queue.sh
python -m train.loop --mode all --hours 3.0 --batch-size 4096 --play-batch 256
```

需要 CUDA 版 PyTorch（2.1+）以及 `pip install -r requirements.txt`。

权重写入 `engines/zzh/<mode>.pt`（fp16，通常远小于 100MB）。大厅选 **自训练** 或 AI 对战里选「自训练模型」时加载。

当前 `train/loop.py --mode all` 覆盖七种中国象棋玩法（揭棋、明棋、暗棋、侦查、满洲、霸王、五虎）。队列完成中国象棋后会自动运行 `train/variant_loop.py`，分别训练 `chess.pt`、`go9.pt`、`go13.pt`、`go19.pt`、`gomoku15.pt`、`gomoku19.pt`。这些权重使用独立棋盘编码和 from/to 策略头，checkpoint 会校验棋种与棋盘尺寸，绝不复用中国象棋的 9×10 权重。

单独训练变体：

```bash
python -m train.variant_loop --mode all --hours 1.0 --games 64
```

变体训练样本由规则搜索教师产生，训练完成后大厅的「自训练模型」会按当前玩法自动加载对应权重；权重不存在、损坏或棋种不匹配时回退专用规则搜索。

揭棋 / 暗棋编码里，未翻开的子一律写成 `X`，网络看不到预定真身；教师搜索同样只用子力池期望。暗子在棋盘上的格子是公开信息（扣着的棋谁都能看见），隐藏的是身份不是坐标。

也可设 `LLMDB_ZZH_URL`，约定与 `LLMDB_CUSTOM_AI_URL` 相同。自己的 `.pt` 放到 `engines/local/` 或在大厅上传即可互战。

## 四棋着法模型

国际象棋、中国象棋、围棋、五子棋各自有一套着法数据集和 LoRA 训练入口，说明在 [`docs/PLAY_SFT.md`](../docs/PLAY_SFT.md)。训练只使用空闲显卡，不覆盖 `models/best/board-llm`，也不把模板闲聊当成走子标签。

```bash
bash scripts/play_sft/build_all.sh
bash scripts/play_sft/train.sh chess 2
bash scripts/play_sft/train.sh chess 8
```

## LLMDB 棋语模型（边下边聊）

当前棋语只训、只服务 **中国象棋、国际象棋、围棋、五子棋**。教师优先调用皮卡鱼、Stockfish 和 `engines/zzh/*.pt`。

```bash
# conda 环境名 LLMDB（由 EasyEdit clone）
conda activate LLMDB
chmod +x scripts/download_llmdb_datasets.sh scripts/train_llmdb_2gpu.sh
bash scripts/download_llmdb_datasets.sh
# 两卡训练，允许 GPU0 同时跑 Web 推理：
WITH_INFER=1 bash scripts/train_llmdb_2gpu.sh
```

公开数据：Lichess 谜题（CC0）、Joe's Go Database SGF、皮卡鱼/Stockfish 自对弈。完整中国象棋 4 万局大师谱在 Google Drive（CGLemon/wukong-xiangqi），本机脚本只拉 GitHub 直链样例。

权重默认 `/data/zhangzuhao/experiments/llmdb/models/`，**不会自动覆盖线上**，也不会覆盖 `engines/zzh/*.pt`。公网域名 / `LLMDB_PUBLIC_URL` 不变。

训练器的 `max_steps` 指优化器更新次数，`micro_step` 只用于记录梯度累积进度；数据集优先使用安全的整局 train/val 切分。完整审计和后续优化建议见 [`docs/LLMDB_AUDIT.md`](../docs/LLMDB_AUDIT.md)。

四种棋分开的大数据集和两卡/八卡脚本在 [`docs/FOUR_GAMES.md`](../docs/FOUR_GAMES.md)。数据在 `/data/zhangzuhao/experiments/llmdb/four_games/`。这些脚本看到显卡被占用会直接退出，不会抢卡，也不会自动替换线上 `board-llm`。
