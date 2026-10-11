# LLMDB训练与部署落地计划

版本：v2.0

日期：2026-09-14

适用项目：`LLMDB`（仓库路径 `xiangqi-arena`）

对照文档：[TRAINING_DEPLOYMENT_OPTIMIZATION_PLAN.md](./TRAINING_DEPLOYMENT_OPTIMIZATION_PLAN.md)（v1.1，算法 / 教师 / 硬件研究背景）

本文以当前仓库代码为真值，给出可执行落地顺序。算法目标仍遵循 v1.1 的三阶段组合；**90 天工程表与模块开工顺序以本文为准**，不要按 v1.1 第 11 / 14.10 节直接施工。

---

## 1. 结论先行

三阶段目标不变：

1. **强教师蒸馏**：用成熟引擎生成合法着法、MultiPV 分布、评估值和主变。
2. **搜索增强自博弈**：网络出 prior，PUCT / Gumbel / 信息集搜索出 improved policy。
3. **竞技门控发布**：candidate 对 best / 规则搜索 / 外部教师做固定预算盲测，过门槛才替换线上权重。

当前仓库 **不在这三阶段里的任何完整阶段**。它处于：

> **阶段 0：把可运行的原型训练，变成可复现、可热切换、可评测的 baseline。**

v1.1 规划的 `train/teachers`、`train/search`、`train/replay`、`train/eval`、`eval.arena`、`best.json` **在仓库中均不存在**。当前能跑的是：

- 中国象棋七种玩法：自身策略网络温度采样自博弈 + AMP 残差网；
- 国际象棋 / 围棋 / 五子棋：浅层规则搜索当标签，默认 16 局后长时间重复更新；
- 大厅能扫描 `engines/zzh/*.pt`，但每步重新 `torch.load`，没有模型缓存、没有 arena 门控。

因此本仓库的正确开工顺序是：**先修现有管线，再接外部强教师，再做 MCTS，最后才谈多卡和 LLM/GRPO。**

```text
P0 可服务基线 → P1 堵住过拟合 → P2 教师蒸馏
      → P3 单卡 PUCT + arena → P4 隐藏信息 IS-MCTS
      → P5 多卡 actor/learner → P6 LLM/GRPO（明确延后）
```

---

## 2. 代码现状审计（2026-09-14）

### 2.1 当前数据流

```text
train/loop.py  ──温度采样自博弈──┐
train/variant_loop.py ──规则搜索标签──┼──> engines/zzh/<mode>.pt
train/teacher.py（零引用，未接入）─┘              │
                                                   ▼
                              app/ai/zzh.py → train/infer.py
                              （每步 torch.load + 重建网络）
                                                   │
                              rooms.maybe_ai → run_in_executor
```

目标数据流（P2 之后才开始接近 v1.1）：

```text
CPU 教师/规则 actor ─┐
batched MCTS actor ──┼─> replay shard + manifest ─> learner
arena workers ───────┘                              │
                                                    ▼
                         immutable ckpt + best.json ─> 常驻推理缓存
```

### 2.2 已有能力

| 能力 | 位置 | 说明 |
| --- | --- | --- |
| 七种中国象棋玩法 GPU 自博弈 | `train/loop.py`、`train/net.py` | 16×256 from/to 残差网，AMP，channels-last，`play_batch=256`，`batch_size=4096`，`BUFFER_CAP=180000`，`max_ply=80`，`temperature=0.85` |
| 国际象棋 / 围棋 / 五子棋独立网络 | `train/variant_loop.py`、`train/variant_net.py` | 6×96，checkpoint 校验 `game_type` 与 `board_shape`，不复用 9×10 权重 |
| 暗子不泄漏真身 | `train/infer.py` 的 `encode_game` | 未翻开子编码为 `X`；揭棋教师搜索默认 `omniscient=False` |
| 线上 AI 不堵 WebSocket 循环 | `app/rooms.py` `maybe_ai` | `run_in_executor` 调 `choose_move`；非法着回退规则搜索 |
| 权重可被大厅发现 | `app/main.py` `/api/ais`、`app/ai/zzh.py` `list_local_checkpoints` | 扫描 `engines/zzh` 与 `engines/local`，新 `pt` 不必重启进程即可出现在列表里 |
| 皮卡鱼常驻 UCI（对弈侧） | `app/ai/pikafish.py`、`app/ai/uci.py` | 服务端进程可复用；训练侧未使用 |
| 走子解说 LLM | `app/ai/llm.py` | 仅 `chat/completions` 解说，**不是对弈模型** |
| 2026-09-13 baseline 权重 | `engines/zzh/` | 七个象棋变体各约 37MB；`chess.pt` / `go*.pt` / `gomoku*.pt` 约 2.1–2.7MB |

### 2.3 缺口对照

| 模块 | 现状 | 文件 | 下一步 |
| --- | --- | --- | --- |
| 中国象棋自博弈 | 用当前网络在合法着里按 0.85 温度采样，终局胜负训 policy/value；无 MCTS | `train/loop.py` `gpu_selfplay` | P1 接入教师；P3 再换 visit count |
| 教师接口 | `teacher_move()` 已写，**仓库内零引用** | `train/teacher.py` | P1 让 `loop.py` 真正调用 |
| 变体训练 | `queue.sh` 默认 `--games 16`；日志里 `gomoku19.pt` 在约 400 局面上跑到近 2 万 step | `train/variant_loop.py`、`train/queue.sh` | P1 验证集 / 早停 / 局数下限 |
| checkpoint 写入 | `loop.py` 直接 `torch.save` 覆盖同名文件，非原子；每次 `build_net()` 从头训练，不 resume | `train/loop.py` `_save` / `train_mode` | P0 原子 rename + 断点续训 |
| 变体保存 | 已用 `.tmp` + `replace`，可作模板 | `train/variant_loop.py` `save` | P0 把同一模式搬到 `loop.py` |
| 推理加载 | 每步 `torch.load` + `load_state_dict` + 重建网络 | `train/infer.py` `policy_move`、`train/variant_net.py` `policy_move` | P0 `(path, mtime, sha256, device)` 缓存 |
| 设备隔离 | `torch_device()` 有 CUDA 就用 CUDA | `train/device.py` | P0 线上默认 CPU 或独立 `CUDA_VISIBLE_DEVICES` |
| UCI 协议 | 只解析 `bestmove` 与单一 score，无 MultiPV，无进程池 | `app/ai/uci.py` `best_move` | P1/P2 扩展 MultiPV worker |
| 搜索训练 | 不存在 PUCT / Gumbel / batched leaf | 无 `train/search/` | P3 |
| Replay | 内存 tensor 环形缓冲，无 shard / hash 去重 / 按局切分 | `train/loop.py` `_append_buffer` | P1 起按局切分；P2 落盘 shard |
| 评测门控 | 无 arena、无 SPRT、无 `best.json` | 无 `train/eval/` | P0 最小合法性测试；P3 正式 arena |
| 发布 | 训练直接覆盖 `engines/zzh/<mode>.pt` | `train/loop.py`、`train/variant_loop.py` | P0 版本化文件；P3 才允许改 `best` |
| 单测 | 规则 / 搜索 / 房间容量有覆盖；**13 个 pt 的 CPU 推理未入库** | `tests/` | P0 补 checkpoint 合法着测试 |
| 多卡 / GRPO | 不存在 | 无 | P5 / P6，未完成 P0–P3 前不开工 |

### 2.4 4090 实测（2026-09-13 `train/logs/queue_20260913_112512.log`）

这些数字写入计划，避免以后用“显存占满”代替目标：

- 设备：NVIDIA GeForce RTX 4090，`CUDA_VISIBLE_DEVICES` 默认 0。
- 中国象棋 `batch=4096`：约 **1.08–1.13 万 pos/s**，显存峰值 **23.2GB**（几乎顶满 24GB）。
- 揭棋第一轮自博弈：1297 局、90095 局面；五虎结束时约 1054 局。
- 变体队列：`VARIANT_GAMES` 默认 16；`gomoku19.pt` 保存日志为 `games=16 size=2.8MB`，同时 `variant-train` 打到 `step=19900` 附近。
- 自博弈瓶颈是 Python 规则循环 + 整盘编码，不是 AlphaZero 式 batched leaf inference。
- 当前权重应称为 **baseline checkpoint**。loss 下降（揭棋从 ~17 降到 ~3，变体稳定在 ~0.5）不能推断棋力。

### 2.5 当前入口（不要假装新 runner 已经存在）

```bash
# 现有队列：象棋自博弈 + 变体规则教师
bash train/queue.sh
TRAIN_HOURS=3.0 VARIANT_GAMES=16 bash train/queue.sh

python -m train.loop --mode all --hours 3.0 --batch-size 4096 --play-batch 256
python -m train.variant_loop --mode all --hours 1.0 --games 16 --teacher-level 3
```

v1.1 里的 `python -m train.teacher_runner` / `python -m train.learner` / `python -m eval.arena` **尚未实现**。P2/P3 完成对应模块后再启用那些命令。

---

## 3. 硬约束（从 v1.1 保留，落地时不可破）

1. **隐藏信息不泄漏。** 揭棋 / 暗棋 / 侦查的 observation 只含玩家可见信息。禁止把 `_truth` 或 hidden seed 写入 FEN、输入平面或教师请求。明棋引擎（Pikafish / Fairy-Stockfish）不能当这些棋种的根教师。
2. **loss 不是发布条件。** candidate 必须过规则测试，并在 P3 之后过固定预算 arena。当前 13 个 `pt` 不得标成正式默认引擎。
3. **GPL 引擎走子进程。** 不把 Pikafish / Stockfish / Rapfi 静态链进服务。许可证与来源写入 manifest；分发二进制前核 `engines/THIRD_PARTY_NOTICES.md`（P2 补齐）。
4. **训练与线上隔离设备。** 共享机器时训练进程独占 GPU；线上推理默认 CPU，或使用另一张卡。训练不得重启、改写现有 Web PID。
5. **合法 mask 是最后一道盾。** 网络输出必须再经过服务端 `legal_moves` 过滤；空着、非法着、加载失败回退规则搜索，并打日志。
6. **同一局不能随机切到 train/val。** 按对局或 `state_hash` 分片，防止相邻局面泄漏。

教师 / 搜索 / 围棋多任务 / 硬件配额的研究细节见 v1.1 第 3–9 节。本文不重复论文综述。

---

## 4. 分阶段落地

每个阶段都写清：**改哪些文件、入口命令、完成定义**。未完成上一阶段的完成定义，不开始下一阶段的网络扩容或多卡。

### P0 可服务基线（约 1 周）

目标：热切换不抖动，权重可复现，训练崩溃不损坏线上文件，单测能证明 13 个 baseline 仍返回合法着。

主要改动文件：

- `train/infer.py`、`train/variant_net.py`、`app/ai/zzh.py`：进程内模型缓存，key 为 `(path, mtime, size 或 sha256, device)`；mtime/version 变化时后台加载，失败保留旧网。
- `train/device.py`、`app/config.py`：增加推理设备策略。建议环境变量 `LLMDB_INFER_DEVICE=cpu|cuda:0`，默认 `cpu`。
- `train/loop.py`：仿 `variant_loop.save` 做 `tmp` + 原子 `replace`；支持 `--resume` 从已有 `pt` 读 `state_dict` / optimizer。
- 新 `train/registry.py`（小文件即可）：写入 `engines/zzh/<mode>-<timestamp>.pt` 与 `run.json`（git commit、规则版本、games、seed、teacher、PyTorch/CUDA、文件 sha256）。暂不切换 `best` 软链。
- `tests/test_checkpoints.py`：对 `engines/zzh/*.pt` 做 CPU 推理，断言返回值 ∈ `legal_moves`。v1.1 第 16 节的手工 smoke test 必须入库。
- `train/queue.sh`：训练前 `export CUDA_VISIBLE_DEVICES=0`；文档写明网站进程应 `CUDA_VISIBLE_DEVICES=` 或 `LLMDB_INFER_DEVICE=cpu`。

建议验证命令：

```bash
CUDA_VISIBLE_DEVICES= python -m unittest tests.test_checkpoints
LLMDB_INFER_DEVICE=cpu python -m train.infer   # 若提供 smoke CLI；否则走 unittest
```

完成定义：

- 同一 `pt` 连续两步推理不再重复 `torch.load`。
- `loop.py` 保存中断时，旧 `pt` 仍可加载。
- `--resume` 能从现有 `jieqi.pt` 继续，而不是丢弃 37MB 权重。
- 13 个 baseline 的 CPU 合法着测试通过。
- 训练占用 GPU 时，网站进程不抢同一张卡。

### P1 堵住过拟合（约 1–2 周）

目标：变体不再用 16 局打两万 step；象棋自博弈真正用上已有教师；开始有验证集。

主要改动文件：

- `train/variant_loop.py`：
  - `--games` 下限提高到可配置的冒烟 / 正式两档（冒烟 ≥100 局，正式 ≥2000 局后再谈棋力）。
  - 按对局切分 train/val（例如 90/10），记录 val loss。
  - 早停：val loss 连续 N 次不降则停，禁止“有时间就重复抽样”。
  - 保存 `games`、`positions`、`val_loss`、`teacher_level` 到 checkpoint。
- `train/queue.sh`：默认 `VARIANT_GAMES` 从 16 改为至少 128；正式蒸馏前不要用 16 当发布训练。
- `train/loop.py`：自博弈着法改为可切换 `policy | teacher`；`teacher` 路径调用 `train.teacher.teacher_move`。先小比例混合（例如 30% 教师），不要一次关掉探索。
- `app/ai/uci.py`：增加 `multipv` 解析，返回 top-k 着法与 cp/mate。先给训练用，对弈默认仍可 top-1。
- `train/replay` 先不做分布式。在现有 tensor buffer 上增加 `game_id`，保证 val 集不混入同局。

建议验证命令：

```bash
python -m train.variant_loop --mode chess --games 128 --hours 0.2 --batch-size 512
python -m train.loop --mode xiangqi --hours 0.2 --play-games 64   # 确认 teacher 路径被打到日志
```

完成定义：

- 变体训练日志同时出现 `train_loss` 与 `val_loss`；step 数由早停决定，不由 `--hours` 单独决定。
- `teacher.py` 不再是死代码；象棋日志能看到 Pikafish 或启发式教师命中。
- 同局相邻局面不会同时出现在 train 与 val。
- 仍不扩大 `VariantPolicyNet`（保持 6×96），直到有效局面数过 10 万。

### P2 教师蒸馏（约 2–4 周，仍在 4090）

目标：每种明棋先有一份可复现的 teacher baseline 数据，而不是把规则搜索的单一最佳着当长期标签。

从现有文件长出模块，避免空目录大爆炸：

| 新模块 | 从哪里长出来 | 职责 |
| --- | --- | --- |
| `train/teachers/pikafish.py` | `app/ai/pikafish.py` + `train/teacher.py` | 常驻 UCI，固定 Threads/Hash，MultiPV |
| `train/teachers/stockfish.py` | 同上 UCI 封装 | 国际象棋 MultiPV + WDL |
| `train/teachers/rapfi.py` | 新适配 | 五子棋固定节点 / 时间 |
| `train/teachers/katago.py` | 后置 | JSON analysis；本阶段只留接口 |
| `train/actors/teacher_actor.py` | `variant_loop.collect` | 只生成数据，不在生成进程里 `fit` |
| `train/replay/shard.py` | `loop._append_buffer` | 压缩 shard + manifest |
| `engines/THIRD_PARTY_NOTICES.md` | 新文件 | GPL / 网络许可清单 |

最低数据量沿用 v1.1，但 **第一道门是每棋种 10 万可复现局面 + 验证指标**，不是一上来 1000 万：

| 棋种 | 冒烟 | 第一道门 | 长期 |
| --- | ---: | ---: | --- |
| 标准象棋 / 中国象棋 | 10 万 | 1000 万 | 持续 replay |
| 五子棋 | 10 万 | 500 万 | 持续 replay |
| 围棋 9 路 | 10 万 | 500 万 | 持续 replay |
| 围棋 13/19 路 | 10 万 | 1000 万 | 后置，KataGo 接入后再扩 |
| 隐藏信息变体 | 本阶段不做强教师蒸馏 | 见 P4 | 见 P4 |

建议入口（P2 实现后）：

```bash
CUDA_VISIBLE_DEVICES= python -m train.teachers.pikafish --mode xiangqi --workers 8 --multipv 4 --positions 100000
CUDA_VISIBLE_DEVICES=0 python -m train.learner --game xiangqi --batch-size 1024 --amp bf16
```

完成定义：

- 每条样本含 `state_hash`、合法着、MultiPV soft target、score/WDL、教师版本、搜索预算、许可证字段。
- 教师进程常驻，不为每个局面重新拉起二进制。
- policy top-1 / top-k、value 校准、合法率写入 `train/logs/distill_<run>.json`。
- 揭棋 / 暗棋 / 侦查 **不** 用 Pikafish 的 best move 当标签。

### P3 单卡 PUCT + arena（约 3–4 周）

目标：明棋象棋、国际象棋、无禁手五子棋先有“网络 prior + 搜索 improved policy + 对战门控”。围棋 ownership/score 与隐藏信息留到 P4；不在浅层 Negamax 上继续堆 step。

主要改动：

- 新 `train/search/puct.py`：根节点 Dirichlet 噪声仅用于训练自博弈；visit count 作 policy target。
- 新 `train/search/batch_infer.py`：叶节点批量送 GPU，禁止每个叶节点一次 Python `forward`。
- 新 `train/eval/arena.py`：candidate vs best、candidate vs 规则搜索、candidate vs 教师；双方换色；固定开局种子。
- `train/registry.py`：只有 arena 通过才更新 `engines/zzh/<mode>.pt` 或 `best.json`；失败保留旧 best。
- 变体网络是否从 6×96 调到 8×128 / 10×160，由 **arena Elo 与吞吐** 决定，不由 4090 显存空闲决定。

建议入口（P3 实现后）：

```bash
python -m train.eval.arena --game chess --candidate engines/zzh/chess-candidate.pt --best engines/zzh/chess.pt --games 400
```

完成定义：

- 训练自博弈的标签是 visit 分布，不再是网络自己采样的一手（允许 P1 教师混合作为过渡）。
- 400 局起步，双方换色；95% 置信下 candidate 不显著变差，才允许替换 best。
- 结果写入 `eval/runs/<run-id>/`。
- 线上仍走合法 mask；推理缓存继续工作。

第一阶段门槛与 v1.1 第 7 节一致：固定预算、换色、记录耗时与引擎版本。成熟后再上 SPRT / +30 Elo。

### P4 隐藏信息（揭棋 / 暗棋 / 侦查）

目标：信息集安全的搜索与评测。不能复用 P2 明棋教师的根标签。

要点：

- public encoder 只含可见棋盘、已知身份、动作历史、规则状态（现有 `encode_game` 的 `X` 平面是起点，不是终点）。
- belief sampler 按观察历史采样多个隐藏世界；每个世界可用明棋搜索当局部先验。
- 根节点只聚合公共动作。
- 可保存 `hidden_state_hash` 供复现，但不得输入网络。
- 评测分两类：同一 public observation 换不同真身；对手主动利用不确定性。

完成定义：隐藏信息测试集上无真身泄漏；模型不因训练 hidden seed 而异常变强；失败模型不得上线。

### P5 多卡（2× / 8× A800）

前置：P0–P3 在 4090 上已经能测出 **数据等待、engine calls/s、actor 队列深度**。GPU 低利用率时优先加 actor / 修 Python 规则循环，而不是 DDP。

4090 本阶段继续只做 learner + 批量推理；教师与规则 actor 留 CPU。

两张 A800 先按 GPU0 inference / GPU1 learner 拆，确认队列饱和后再 DDP。八张卡再按 v1.1 第 5.3 节做 6/2 或 4/4，并单独留 arena 资源。

完成定义：

- 同一 checkpoint 格式可在 4090 与 A800 之间 resume。
- learner 数据等待占比 < 10% step time。
- 8 卡 DDP scaling efficiency ≥ 70%（有卡时才验收）。
- 训练不覆盖线上 best；发布仍走 P3 gate。

### P6 LLM/GRPO（明确延后）

当前 [`app/ai/llm.py`](../app/ai/llm.py) 只在走子后请求一句解说。仓库没有 GRPO 训练入口、没有 Game IR 对弈模型、没有 0.5B+ 权重。

**未完成 P0–P3 前，不引入语言模型对弈，也不把解说 LLM 报成棋力。**

差异化研究问题（共享表示、Game IR、引擎验证 GRPO、解释忠实性）见 v1.1 第 14 节。落地时只记住：

- 动作必须经 grammar parser + legal shield + `state_hash` 检查。
- 棋类奖励由规则 / 引擎验证，按棋种归一化。
- 第一阶段产品价值是“多棋种 + 强搜索 + 可复盘解释”，不是“一个 LLM 不搜索就打败 Pikafish / Stockfish / KataGo”。

---

## 5. 目标模块树（从现有文件长出）

保持 `app/game` 与 `app/ai` 的对弈接口稳定。新训练代码按下面长，不要一上来建空包。

```text
train/
  loop.py              # 现有；P0 原子保存/resume，P1 接 teacher
  variant_loop.py      # 现有；P1 验证集/早停
  teacher.py           # 现有死代码；P1 接入后，P2 拆到 teachers/
  infer.py             # 现有；P0 加缓存
  net.py / variant_net.py
  device.py            # P0 推理设备策略
  registry.py          # P0 新建：manifest、版本化 pt、原子发布
  teachers/            # P2：pikafish / stockfish / rapfi / katago
  actors/              # P2：teacher actor；P3：self-play actor
  search/              # P3：puct、batch_infer；P4：ismcts
  replay/              # P2：shard writer / sampler / manifest
  learner/             # P2：从 loop.fit_gpu 抽出，P5 再 DDP
  eval/                # P3：arena、hard-case；P0 先用 tests/

app/ai/
  zzh.py               # P0 走缓存后的 infer
  uci.py               # P1 MultiPV
  pikafish.py          # 对弈保持不变；训练侧复制/复用为 teacher worker
  llm.py               # 维持解说；P6 之前不对弈

engines/zzh/
  <mode>.pt            # 当前 best 的兼容路径
  <mode>-<ts>.pt       # P0 起版本化
  run.json / best.json # P0 manifest；P3 起 best 门控
```

推荐迁移顺序与 v1.1 第 10 节一致，但插入了 P0（缓存 / 原子保存 / 单测）和 P1（过拟合 / 死教师），这两步必须先做。

---

## 6. 成功标准

方案完成不以“显存占满”或“loss 下降”为准。

- 每个棋种的数据、模型、教师、评测都有可复现 manifest。
- 所有合法动作经 mask；规则边界测试无回归；checkpoint CPU 推理测试入库。
- candidate 仅在 arena / Elo gate 通过后替换 best。
- 线上模型可热切换、可回滚；`torch.load` 不再出现在每一步走子路径上。
- 训练 GPU 与网站推理隔离；AI 异常不阻塞房间 WebSocket（现有 `run_in_executor` 必须保持）。
- 隐藏信息棋种在信息集测试中无真身泄漏。
- 4090 上数据等待占比进入可测量状态；有 A800 时再验收 8 卡 ≥70% scaling efficiency。
- 当前 13 个 `pt` 继续作为可发现的 baseline，通过 P3 之前不设为大厅默认最强引擎。

---

## 7. 明确不做什么

- 不在 16 局 / ~400 局面上扩大 `VariantPolicyNet`。
- 不把当前 `chess.pt`、`go*.pt`、`gomoku*.pt` 以及七个象棋 `pt` 标成成熟棋力模型。
- 不把 `app/ai/llm.py` 的解说当成棋力，也不在 P0–P3 完成前训练 0.5B+ 对弈 LLM。
- 不把 KataGo / Rapfi / Stockfish 二进制打进发行包却不写许可证与来源。
- 不把隐藏真身交给 Pikafish / Fairy-Stockfish 生成揭棋 / 暗棋 / 侦查标签。
- 不以 4090 显存 23.2GB、GPU util 95% 作为“训练成功”。
- 不实现 v1.1 示例命令里尚未存在的模块，却在文档或脚本里假装它们已经能跑。
- 训练过程不修改现有网站 PID、不强制重启 tunnel、不改公网域名。

---

## 8. 90 天工程表（替代 v1.1 第 11 / 14.10 节）

| 周次 | 阶段 | 必须交付 |
| --- | --- | --- |
| 第 1 周 | P0 | 推理缓存、原子保存、resume、设备隔离、checkpoint 合法着单测、run manifest |
| 第 2–3 周 | P1 | 变体验证集/早停、`teacher.py` 接入 `loop.py`、UCI MultiPV、按局切分 |
| 第 4–6 周 | P2 | Pikafish/Stockfish/Rapfi 常驻 worker；每明棋棋种先到 10 万可复现局面 |
| 第 7–10 周 | P3 | 单卡 PUCT + batched leaf；400 局 arena；未过门槛不发布 |
| 第 11–12 周 | P4 起步 / P5 评估 | 揭棋 IS-MCTS 原型；4090 actor/learner 队列基准。有 A800 再开 2 卡拆分 |
| 之后 | P5 / P6 | 8 卡与 GRPO 仅在 P3 门控稳定后立项 |

若某一周的完成定义未达成，顺延，不靠堆 batch 或换大网追进度。

---

## 9. 与 v1.1 的分工

| 文档 | 用途 |
| --- | --- |
| [TRAINING_DEPLOYMENT_OPTIMIZATION_PLAN.md](./TRAINING_DEPLOYMENT_OPTIMIZATION_PLAN.md) v1.1 | 教师选型、算法演进、硬件配额、许可证、LLM/GRPO 研究假设与论文索引 |
| 本文 v2.0 | 以仓库代码为真值的缺口表、文件级任务、阶段完成定义、90 天工程顺序 |

实现时发生“研究文档与代码不一致”，以代码加本文为准，并回写审计日期。算法选择（Pikafish / KataGo / IS-MCTS / GRPO 奖励设计）仍以 v1.1 为准。
