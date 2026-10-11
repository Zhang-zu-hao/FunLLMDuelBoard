# LLMDB训练与部署优化方案

版本：v1.1

日期：2026-09-13

适用项目：`LLMDB`（中国象棋及变体、国际象棋、围棋、五子棋）

> 工程落地与 90 天施工顺序以 [TRAINING_DEPLOYMENT_IMPLEMENTATION_PLAN.md](./TRAINING_DEPLOYMENT_IMPLEMENTATION_PLAN.md)（v2.0，2026-09-14）为准。本文保留算法、教师选型、硬件配额与 LLM/GRPO 研究背景；不要按第 11 / 14.10 节直接开工。

## 1. 先给结论

后期应该找强引擎当教师，但不能把方案理解成“找一个引擎，跑几盘棋，再把着法塞进网络”。推荐采用三阶段组合：

1. **强教师蒸馏**：用成熟引擎生成合法着法、MultiPV 分布、评估值和主变，先建立可靠的棋力基线。
2. **搜索增强自博弈**：网络只负责评估，MCTS/PUCT 或 Gumbel 搜索负责决策；用自博弈产生新数据，网络和搜索交替提升。
3. **竞技门控发布**：候选模型必须和当前最佳模型、规则搜索、外部教师进行固定预算的盲测；达到胜率置信门槛才替换线上模型。

教师的作用是启动训练、提供多样的高质量局面和发现明显错误，不是永久替代自博弈。国际象棋、标准中国象棋和五子棋适合“教师蒸馏 + 搜索自博弈”；围棋更适合直接参考 KataGo 的多任务 AlphaZero-like 训练；揭棋、暗棋和侦查象棋必须使用信息集搜索，不能把隐藏真身交给普通明棋引擎。

## 2. 当前项目基线和主要问题

当前代码可以运行，但训练路线仍是原型级别，不能把它称为完整 AlphaZero：

- `train/loop.py` 的中国象棋训练使用当前策略网络在合法着法中按 `temperature=0.85` 采样，然后用最终胜负训练 policy/value。它没有 MCTS，也没有调用 `train/teacher.py` 中已经存在的教师接口。
- 中国象棋网络是 9x10 棋盘、17 个输入平面、16 个残差块、256 通道，损失为走法交叉熵加价值均方误差。
- 当前中国象棋经验池最多 180,000 个局面，单次训练 batch 为 4096，自博弈同时维护约 256 盘，单盘最多 80 ply。
- `train/variant_loop.py` 的国际象棋、围棋、五子棋使用规则搜索的单一最佳着法作为标签，默认只跑 16 局，国际象棋本轮曾只有 402 个局面，却进行十万级重复更新，容易过拟合。
- 变体网络只有 6 个残差块、96 通道，适合快速冒烟验证，不适合作为长期棋力模型。
- `app/ai/zzh.py` 当前推理路径会在走子时调用 `torch.load` 加载 checkpoint；正式部署应改成常驻模型缓存，并按文件 mtime 或模型版本原子切换。
- 训练和线上服务共享机器时没有资源隔离。GPU 满载训练不应和线上 GPU 推理争抢同一块卡；当前网站主要使用 CPU/外部引擎，后期仍应显式隔离设备和线程。

因此，当前权重应称为 **baseline checkpoint**，不能用训练 loss 直接推断棋力。以后每个模型都必须同时记录数据量、教师预算、搜索预算、验证损失、对战胜率和版本元数据。

## 3. 教师引擎选择

### 3.1 标准中国象棋

主教师建议使用 **Pikafish**：

- 官方仓库：[official-pikafish/Pikafish](https://github.com/official-pikafish/Pikafish)
- GPL-3.0；UCI/UCCI 生态成熟，带 NNUE 和多线程搜索。
- 现有项目已经有 `app/ai/pikafish.py` 的 UCI 子进程封装，可优先扩展为常驻 worker 池。
- 采样时固定 `depth`、`nodes` 或 `movetime`，同时记录 `MultiPV`、score、WDL（如果版本支持）和 PV，不要只记录第一着。

第二教师使用 **Fairy-Stockfish** 做交叉验证和多样性：

- [fairy-stockfish/Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish)
- GPL-3.0；支持 Xiangqi、Manchu 等规则、UCI/UCCI/USI/XBoard 和 `variants.ini`。
- 不应把它当成揭棋/暗棋教师。它支持的是公开规则变体，不会替代信息集搜索。

可选的弱教师/回归教师：

- [ElephantEye](https://github.com/xqbase/eleeye)，LGPL-2.1，适合制造多样性和回归样本，不作为主教师。
- [XQWLight](https://github.com/xqbase/xqwlight)，GPL-2.0，适合轻量规则交叉验证。

训练策略：先用 Pikafish 深度 12--20 或固定节点预算蒸馏；当候选模型达到教师的 70%--80% 相对胜率后，降低教师占比，转入 MCTS 自博弈。要保留教师不一致局面：Pikafish 与 Fairy-Stockfish 选择不同着法，或者 MultiPV 熵高的局面优先进入 replay。

### 3.2 揭棋、暗棋、侦查象棋

这些玩法没有可以直接替代的成熟公开教师。核心红线：

- 不能将隐藏棋子真身写入 FEN 或输入特征后交给 Pikafish/Fairy-Stockfish；这会让教师看到玩家不可见的信息，训练出的模型线上必然信息泄漏。
- 不能把明棋引擎的最佳着法直接当作猜子、翻子或侦查动作的标签；动作空间和终局条件不一致。

推荐路线：

1. 规则模拟器生成合法动作和公共观察状态。
2. 用 determinization/PIMC 或 IS-MCTS，从当前玩家可见信息采样多个隐藏世界。
3. 每个隐藏世界可以调用明棋搜索作为局部先验，但根节点只聚合公共动作，禁止将隐藏真身写入 observation encoder。
4. 训练目标使用信息集 policy、胜率、猜子置信度和翻子价值；评测时按同一信息集随机化隐藏真身。

完全公开的残局或开局阶段可以使用 Fairy/Pikafish 先验，但必须在数据中标记 `information_set=true/false`，并在隐藏信息测试集上单独验收。

### 3.3 国际象棋

推荐形成“CPU 强教师 + GPU 神经教师”的组合：

- **Stockfish**：[official-stockfish/Stockfish](https://github.com/official-stockfish/Stockfish)，GPL-3.0，NNUE、UCI、MultiPV、Syzygy tablebase 生态成熟。
- **Lc0**：[LeelaChessZero/lc0](https://github.com/LeelaChessZero/lc0)，GPL-3.0，GPU 加速神经网络 MCTS，适合生成搜索分布和进行自博弈对照。
- **NNUE PyTorch**：[official-stockfish/nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch)，GPL-3.0，可参考其稀疏数据加载、TensorBoard、自动对战和 Ordo 门控流程。
- 规则层继续使用 `python-chess`，但训练数据要保留 FEN、UCI、PGN、半回合时钟和残局表库来源。

蒸馏时优先记录 Stockfish MultiPV 1/2/4 的 score 分布，不要只保存 best move。将 score 转成温度 softmax 时必须固定温度和截断范围，避免一个极端 mate 分数压扁整个 policy。Syzygy 只用于可覆盖的残局，且要单独记录 tablebase 许可证和来源。

### 3.4 围棋

围棋主教师建议使用 **KataGo**，而不是继续扩大当前的浅层候选点 Negamax：

- [lightvector/KataGo](https://github.com/lightvector/KataGo)
- 官方 README 支持 7x7--19x19、GTP、JSON analysis、score/territory/ownership、多种规则和贴目。
- 论文：[Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)
- 方法文档：[KataGoMethods.md](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)
- JSON analysis 可批量提交多局面，比每个请求启动一个 GTP 进程更适合服务和训练。
- NVIDIA 上优先 benchmark CUDA/cuDNN 与 TensorRT；KataGo README 说明 transformer 网络对后端差异更敏感，必须实测线程数和 batch。

KataGo 的可借鉴点包括 score/territory/ownership 多任务、动态搜索常数、policy surprise weighting、短期 value/score 目标、uncertainty 估计、合法点 mask 和图搜索。当前项目可以先以外部 KataGo 生成 policy/value/ownership/score 标签，再逐步替换为本项目自己的 MCTS 训练器。

### 3.5 五子棋

主教师建议使用 **Rapfi**：

- [dhbloo/rapfi](https://github.com/dhbloo/rapfi)
- GPL-3.0；强 Gomoku/Renju 引擎，支持 Alpha-Beta、经典评估、NNUE、Piskvork/Yixin 协议和多线程。
- [rapfi-networks](https://github.com/dhbloo/rapfi-networks) 的网络许可为 CC0-1.0；训练器 [pytorch-nnue-trainer](https://github.com/dhbloo/pytorch-nnue-trainer) 必须逐文件核对许可后再分发。
- Rapfi 的自由五子棋和连珠禁手/Swap2 规则不同；本项目当前是无禁手五子棋，必须明确 `rule_set`，不能混用标签。

Rapfi 适合作为强战术教师生成固定节点/时间的 MultiPV 样本；自博弈阶段再使用 threat-space search + PUCT。MiniZero 也原生支持 Gomoku，可作为 Apache-2.0 的 AlphaZero/MuZero 训练框架参考。

### 3.6 统一研究框架

[OpenSpiel](https://github.com/google-deepmind/open_spiel)（Apache-2.0）适合验证 CFR、MCTS、REINFORCE、 imperfect-information API 和评测指标，但它不是现成的强棋力引擎。新游戏或信息集实验可以借鉴其状态、动作、信息集和 exploitability 抽象，线上规则仍以本项目实现为准。

[MiniZero](https://github.com/rlglab/minizero)（Apache-2.0，论文：[arXiv:2310.11305](https://arxiv.org/abs/2310.11305)）提供 server、多 self-play worker、optimizer、storage、MCTS/AlphaZero/MuZero/Gumbel 组件，支持 Go 和 Gomoku。若后期要统一训练框架，应先做独立分支 PoC，确认编码、规则和许可证后再迁移，不能直接替换当前线上协议。

## 4. 推荐算法演进

### 阶段 A：教师蒸馏基线

每种棋先做一个可复现的 teacher baseline：

- 生成器只负责取局面和调用外部教师，不在生成进程中训练。
- 每个教师进程常驻，避免每个局面重复启动二进制。
- UCI/GTP 请求使用进程池；每个进程设置固定 `Threads`、`Hash`，避免 CPU 过量争抢。
- 记录 MultiPV、score、主变、搜索节点、耗时、引擎版本、规则版本和输入状态哈希。
- policy 使用 soft target；value 使用 WDL/胜负/score；Go 额外保存 ownership 和 territory。
- 训练集按棋局和局面哈希分片，按 90/5/5 或 80/10/10 划分 train/validation/test，不能随机把同一局相邻局面拆到不同集合。

推荐最低数据量：

| 棋种 | 冒烟 | 第一个可用 baseline | 长期目标 |
|---|---:|---:|---:|
| 标准象棋/中国象棋 | 10 万局面 | 1000 万局面 | 1 亿以上局面或持续 replay |
| 五子棋 | 10 万局面 | 500 万局面 | 5000 万局面 |
| 围棋 9 路 | 10 万局面 | 500 万局面 | 5000 万局面 |
| 围棋 13/19 路 | 10 万局面 | 1000 万局面 | 持续自博弈 replay |
| 隐藏信息变体 | 10 万信息集 | 100 万信息集 | 按信息集覆盖率扩展 |

当前 `variant_loop.py` 的 16 局只适合作为管线测试，不能作为发布模型训练集。

### 阶段 B：AlphaZero/MCTS 自博弈

教师蒸馏模型作为初始网络，搜索器负责生成 improved policy：

1. 根节点加入 Dirichlet 噪声，只用于训练自博弈，不用于线上对弈。
2. PUCT/特定棋种的 Gumbel search 访问合法子节点。
3. 用 visit count 分布作为 policy target，而不是网络自己采样的一手。
4. 使用 z/value target，终局或短期 bootstrap 目标按棋种选择。
5. replay 采用固定新鲜度窗口、优先级采样和局面哈希去重。
6. 每轮训练后进行 arena；胜率未达到门槛不替换 best checkpoint。

国际象棋和标准中国象棋可参考 AlphaZero： [Mastering Chess and Shogi by Self-Play](https://arxiv.org/abs/1712.01815)。搜索较昂贵时可研究 Gumbel MuZero、Sampled MuZero 或 batched leaf inference；不要在当前浅层 Negamax 上继续堆训练步数。

### 阶段 C：围棋专用多任务和 reanalysis

围棋不应只训练“下一手分类”：

- policy：落子分布。
- value：胜率、短期 outcome。
- score：最终目差。
- ownership：每个交叉点归属概率。
- uncertainty：在搜索和数据采样中衡量不确定性。

后期加入 reanalysis：用新网络和更高 playout 重新评估旧 replay，更新 policy/value/score，而不是永久相信旧教师标签。KataGo 的公开方法文档是主要参考，不要求一开始完整复制全部方法。

### 阶段 D：隐藏信息专项

揭棋/暗棋/侦查采用信息集 MCTS：

- public state encoder 只包含玩家能看到的棋盘、已知身份、动作历史和规则状态。
- belief sampler 生成多个符合观察历史的隐藏世界。
- 每个世界使用相同公共动作集合，根节点按动作聚合结果。
- 训练时可保存隐藏 seed 供复现，但不把真身平面输入网络。
- 评测分为“同一信息集不同真身”和“对手主动利用不确定性”两类。

## 5. 硬件分阶段计划

### 5.1 当前 RTX 4090：正确性和蒸馏阶段

目标不是把显存填满，而是先让数据和评测闭环可靠。

- GPU 只负责 learner 和批量网络推理；教师引擎、规则模拟、MCTS actor 尽量使用 CPU 进程池。
- 使用 BF16/AMP、channels-last、pinned host memory、异步预取；4090 支持 BF16，但仍要检查 loss scale 和 NaN。
- 变体网络先提高数据量，再把 `6x96` 调到 `8x128` 或 `10x160`；不要在 402 个局面上扩大网络。
- 小棋盘可将自博弈 leaf 批量设为 256--1024，训练 batch 从 512 逐步压测到 1024--4096。
- 每次 benchmark 记录 samples/s、MCTS leaves/s、GPU utilization、显存峰值、CPU 利用率、单步延迟和有效吞吐，不以显存占用作为唯一目标。
- 网站服务和训练共享机器时设置 `CUDA_VISIBLE_DEVICES`，线上推理默认 CPU 或单独 GPU；训练过程不修改现有网站 PID。

建议阶段性命令（实现新 runner 后采用）：

```bash
CUDA_VISIBLE_DEVICES=0 python -m train.teacher_runner --game chess --workers 16 --multipv 4
CUDA_VISIBLE_DEVICES=0 python -m train.learner --game chess --batch-size 1024 --amp bf16
python -m eval.arena --candidate models/chess/candidate.pt --best models/chess/best.pt --games 400
```

以上是目标接口示例，不代表当前仓库已经提供这些模块；当前可用入口仍是 `train/queue.sh`、`train/loop.py` 和 `train/variant_loop.py`。

### 5.2 两张 A800：数据管线和搜索并行阶段

先按“推理/自博弈 GPU + learner GPU”拆分，通常比一开始就 DDP 更容易让两张卡都忙：

- GPU0：batched MCTS leaf inference 或 KataGo/棋类网络推理。
- GPU1：learner，使用 BF16、梯度累积和 DDP 单进程训练。
- CPU：16--32 个规则/教师 actor，向共享 replay 写入压缩 shard。
- 当 GPU0 的推理队列持续饱和后，再改成两卡 DDP learner；不要在 actor 供不上数据时盲目扩大 learner。

A800 40GB 或 80GB 的 batch、网络大小和 worker 数量必须用基准测试决定。初始建议：训练 batch 2048--8192，梯度累积 1--4，replay 每 shard 256MB--1GB，单进程只绑定一张 GPU。所有进程显式设置 `CUDA_VISIBLE_DEVICES`、`OMP_NUM_THREADS` 和 `MKL_NUM_THREADS`。

### 5.3 八张 A800：成熟分布式阶段

推荐架构：

```text
教师/规则 actor (CPU) ─┐
MCTS self-play actors ──┼─> replay shards / object storage ─> learner ranks (DDP/FSDP)
评测 arena workers ─────┘                                  └─> candidate/best registry
```

初始 8 卡配额可以是：

- 6 张卡：self-play batched inference worker，每卡多个搜索 actor，共享一个推理服务。
- 2 张卡：DDP learner；若 learner 供不满，再调整为 4/4。
- 至少保留一组 CPU/小卡资源做固定预算 arena，避免候选模型训练时没有独立评测。

工程要求：

- `torchrun --nproc_per_node=8` 或 Ray placement group 管理 GPU，NCCL 做梯度同步。
- 训练数据使用本地 NVMe cache + 共享对象存储/NFS；不要让所有 rank 直接读取同一个巨大压缩文件。
- shard 采用顺序读、预取、固定随机种子和 epoch/step manifest；checkpoint 用临时文件写完后原子 rename。
- DDP 先验证 loss、梯度和单卡结果一致，再启用 FSDP/ZeRO；网络规模未达到显存瓶颈时优先 DDP，简单且吞吐稳定。
- 使用 BF16、TF32、`torch.compile`、CUDA Graphs、异步 host-to-device 拷贝前先各自做 A/B benchmark。编译失败或动态动作 mask 不稳定时，保留 eager fallback。
- 每个 rank 记录 all-reduce 时间、数据等待时间、forward/backward 时间、GPU 利用率和有效 samples/s；优化目标是减少 `data_wait + idle`，不是追求 99% 的瞬时 utilization。

建议目标（需实测后调整）：

| 指标 | 目标 |
|---|---:|
| learner GPU utilization | 80%--95% |
| inference GPU utilization | 70%--95% |
| 显存峰值 | 总显存 60%--90%，留出搜索和碎片余量 |
| 数据等待占比 | < 10% step time |
| DDP scaling efficiency（8 卡） | 70% 以上 |
| checkpoint 恢复 | 最近一个完整 shard/step 内可恢复 |

GPU 低利用率通常表示 actor、CPU 规则模拟、UCI/GTP 串行、数据解压或小 batch 是瓶颈；直接加大网络未必有效。

## 6. 数据和 replay 设计

每条训练样本至少包含：

```json
{
  "game": "chess|xiangqi|go19|gomoku15|jieqi",
  "rule_set": "standard|free_gomoku|chinese_counting|...",
  "state": "canonical fen/observation",
  "state_hash": "sha256",
  "legal_moves": ["..."],
  "policy_target": {"move": 0.42},
  "value_target": 0.18,
  "score_target": null,
  "ownership_target": null,
  "side": "w|b",
  "ply": 42,
  "game_result": "w|b|draw",
  "teacher": "pikafish-...|stockfish-...|katago-...|rapfi-...|mcts",
  "search_budget": {"nodes": 100000, "time_ms": 500},
  "seed": 123,
  "information_set": true,
  "hidden_state_hash": null
}
```

隐藏信息棋种可以保存 `hidden_state_hash` 以便复现，但不能保存或输入真实隐藏身份；它只用于离线审计和重新采样。

replay 采样建议：

- 70% 新鲜自博弈，20% 高 surprise/高不确定性局面，10% 历史保留集。
- 局面哈希去重，按棋局切分 train/validation/test，防止相邻局面泄漏。
- 对终局、将杀、打吃、活四、劫争、升变、重复和规则边界单独建 hard-case bucket。
- 每个 checkpoint 同时保存 optimizer、scheduler、数据 manifest、git commit、规则版本和 CUDA/PyTorch 版本。

## 7. 评测和模型门控

训练 loss 不能作为发布条件。每个棋种都应有以下测试层：

1. **规则测试**：现有单元测试、perft/合法着法、随机长局不崩溃、重复/和棋/禁着/计分边界。
2. **战术测试**：一步制胜、强制应对、吃子、将军、升变、围棋提子/劫、五子棋活四和双威胁。
3. **教师对战**：固定搜索预算，双方颜色交换，开局种子固定，记录胜率和平均耗时。
4. **候选对战**：candidate 对 best、candidate 对规则搜索、candidate 对上一版本；不得只与随机策略比较。
5. **隐藏信息测试**：同一 public observation 换不同隐藏世界；确认模型不读取 truth feature，不因隐藏 seed 泄漏而异常变强。
6. **线上 shadow/canary**：先旁路计算不落子，再放少量房间；异常自动回退 best/规则搜索。

建议第一阶段门槛：固定 400 局起步，双方换色，95% 置信区间下候选不显著变差；成熟阶段使用 SPRT/Elo gate，候选相对 best 至少 +30 Elo 或明确改善指定 hard-case bucket 后才发布。所有结果写入 `eval/runs/<run-id>/`。

## 8. 推理与部署优化

### 8.1 模型服务

线上不要每步 `torch.load`：

- 启动时加载当前 `best` 到 CPU/GPU，建立 `{game, rule_set, board_shape, model_version}` 缓存。
- 采用 `models/<game>/best.pt` 和 `models/<game>/candidate.pt`，发布时先写新文件，再原子替换 `best` 软链接或 manifest。
- watcher 只在 mtime/version 变化时后台加载新模型，校验 hash、棋种、棋盘尺寸和网络结构，加载失败继续使用旧模型。
- inference worker 维护请求队列，按棋种和 batch 窗口合并请求；超时直接回退规则搜索，不阻塞 WebSocket 事件循环。
- 所有模型输出再次经过服务端合法着法过滤；非法、空着法或推理异常必须记录并回退。

### 8.2 搜索和教师服务

- UCI 引擎常驻进程池：每个进程固定 Threads/Hash，按请求发送 `position` 和 `go`，进程异常自动拉起。
- KataGo 优先使用 JSON analysis batch；Rapfi 使用 Piskvork 协议多进程实例；Stockfish/Pikafish 使用 MultiPV。
- MCTS 采用 batched leaf evaluation；不要为每个叶节点启动一次 Python 模型。
- 线上房间按棋种/AI 难度设置搜索预算和并发 semaphore，避免机机房间耗尽线程池。

### 8.3 不中断发布和回滚

模型更新不应重启现有 Web 服务：

1. 训练完成写入版本化文件，例如 `chess-20260913T150000.pt`。
2. 离线校验 metadata、hash、规则测试和最小 arena。
3. 原子更新 `best` manifest；推理 watcher 在下一个请求批次切换。
4. 观察错误率、AI 延迟、fallback 率和对局结果。
5. 出现问题只把 manifest 指回上一版，不删除旧模型。

当前服务尚未实现完整的常驻缓存和 watcher，这应作为部署优化的第一批代码任务；在此之前替换权重虽然可能被下一次请求读取，但会产生重复加载和 GPU 内存抖动。

## 9. 许可证和分发边界

引擎不是“下载后随意打包”：

- Pikafish、Stockfish、Lc0、Fairy-Stockfish、Rapfi 主要为 GPL 系列；如果分发二进制、修改版本或将其静态合并，必须遵守对应 GPL、提供许可证和相应源代码/修改说明。优先使用外部子进程和清晰的 `engines/THIRD_PARTY_NOTICES.md`。
- KataGo 核心仓库标注 MIT，但依赖库、网络文件和数据集可能有独立许可证；逐项保留依赖清单，不把网络许可误写成代码许可。
- MiniZero/OpenSpiel 为 Apache-2.0，仍需保留 NOTICE 和版权声明。
- Pika Xiangqi Zero 数据/网络、Rapfi 网络等要单独记录数据和权重许可证。Pikafish README 提到相关数据的 ODbL 条款；不要把数据重新打包进 GPL 源码而遗漏归属。
- 每个 checkpoint manifest 记录 `source_engine`, `source_commit`, `network_license`, `dataset_license` 和 `distribution_allowed`。

## 10. 建议的代码拆分和迁移顺序

建议新增以下模块，保持现有 `app/game` 和 `app/ai` 接口不变：

```text
train/
  teachers/       # pikafish, stockfish, katago, rapfi adapters
  actors/         # rules, self-play, IS-MCTS workers
  search/         # PUCT, Gumbel, information-set MCTS
  replay/         # shard writer, sampler, manifest, priority
  learner/        # policy/value/score/ownership, DDP
  eval/           # perft, arena, SPRT/Elo, hard cases
  registry/       # model metadata, best/candidate, atomic publish
```

推荐顺序：

1. 修复 `variant_loop.py` 的小样本过拟合：参数化局数、局面上限、验证集、早停、checkpoint resume 和 MultiPV soft target。
2. 把 `train/teacher.py` 扩成常驻教师 worker；先接 Pikafish、Stockfish、Rapfi，随后接 KataGo JSON。
3. 将 `app/ai/zzh.py` 改为常驻模型缓存和合法 mask 推理，加入 mtime/version watcher。
4. 实现单卡 PUCT + batched leaf inference，只在国际象棋、标准中国象棋、五子棋上先做。
5. 实现围棋 score/ownership head 和 KataGo 风格 reanalysis。
6. 实现揭棋/暗棋/侦查的 information-set MCTS，不复用明棋 truth state。
7. 在 2 张 A800 上完成 actor/learner 解耦和吞吐 benchmark，再迁移 DDP。
8. 在 8 张 A800 上扩展 NCCL DDP、sharded replay、arena gate 和故障恢复。

## 11. 90 天落地计划

### 第 1--2 周：可观测和可复现

- 增加 run manifest、固定种子、状态 hash、规则版本、教师版本和数据统计。
- 为每棋种建立 hard-case 测试集和固定预算 arena。
- 修复模型重复加载，确保旧服务可以通过原子 manifest 使用新权重。

### 第 3--4 周：教师蒸馏

- 4090 上完成 Pikafish/Stockfish/Rapfi 常驻 worker 和 MultiPV 数据生成。
- 围棋接入 KataGo JSON analysis，先生成 9 路样本。
- 每棋种至少生成 100 万局面；验证 policy top-1/top-k、value calibration 和合法率。

### 第 5--8 周：搜索自博弈

- 单卡实现 PUCT 和 batched inference。
- 候选模型和 best 进行 400 局起步的 arena；未过门槛的模型不发布。
- 变体网络从 6x96 逐步扩展，网络规模由吞吐和对战提升决定，不由显存空闲决定。

### 第 9--12 周：两卡到八卡

- 两张 A800：先做 GPU0 inference/GPU1 learner，再测两卡 DDP。
- 完成 replay shard、异步预取、断点续训、NCCL 监控和故障恢复。
- 八张 A800：6 inference/self-play + 2 learner 起步；以 scaling efficiency 和 Elo 增益决定是否改为 4/4。

## 12. 成功标准

方案完成不以“显存占满”或“loss 下降”为标准，而以以下结果为准：

- 每个棋种都有可复现的数据、模型、教师和评测 manifest。
- 模型对所有合法动作有合法 mask，规则边界测试无回归。
- candidate 只有在 arena/Elo gate 通过后才替换 best。
- 4090、2xA800、8xA800 使用同一 checkpoint 格式，能断点续训和跨设备推理。
- 训练 GPU 的数据等待占比低于 10%，八卡 DDP scaling efficiency 达到 70% 以上。
- 线上模型可热切换、可回滚，AI 推理异常不会阻塞房间 WebSocket。
- 隐藏信息棋种在信息集测试中没有真身泄漏，且模型不是依靠训练时的 hidden seed 作弊。

## 13. 参考资料索引

- AlphaZero：<https://arxiv.org/abs/1712.01815>
- MuZero：<https://arxiv.org/abs/1911.08265>
- Gumbel MuZero：<https://arxiv.org/abs/2102.11730>
- EfficientZero：<https://arxiv.org/abs/2111.00210>
- KataGo：<https://arxiv.org/abs/1902.10565>
- OpenSpiel：<https://arxiv.org/abs/1908.09453>
- Pikafish：<https://github.com/official-pikafish/Pikafish>
- Pika Xiangqi Zero：<https://github.com/official-pikafish/px0>
- Fairy-Stockfish：<https://github.com/fairy-stockfish/Fairy-Stockfish>
- Stockfish：<https://github.com/official-stockfish/Stockfish>
- Lc0：<https://github.com/LeelaChessZero/lc0>
- KataGo：<https://github.com/lightvector/KataGo>
- MiniZero：<https://github.com/rlglab/minizero>
- Rapfi：<https://github.com/dhbloo/rapfi>
- OpenSpiel：<https://github.com/google-deepmind/open_spiel>

## 14. LLM + 引擎 + RL/GRPO 多棋种路线

### 14.1 先明确目标边界

不建议让一个通用 LLM 直接从自然语言自由生成着法，并期待它在相同搜索预算下击败 Stockfish、Pikafish 或 KataGo。更可行的目标是训练一个**规则条件化、信息安全、可搜索、可解释的多棋种模型**：共享表示负责迁移，棋种适配器负责规则和动作空间，合法动作屏蔽器负责安全，搜索和教师引擎负责把有限模型能力放大。

推荐的系统形态如下：

```text
共享 Transformer trunk
  + board/graph state encoder
  + Game IR / rule adapter
  + per-game action codec and policy/value heads
  + legal-action shield
  + engine/MCTS verifier
  + language explanation head
```

因此，“媲美引擎”应写成可测量的条件目标：在固定棋力引擎、固定节点/时间预算、固定硬件和固定开局分布下，候选模型的 Elo、胜率和引擎 regret 达到门槛；不能把不受限搜索的顶级引擎分数直接归因于 LLM 本身。第一阶段的产品价值可以是“多棋种 + 强搜索 + 可复盘解释”，后续再逐步提高模型脱离搜索的棋力。

### 14.2 相关工作和我们要避开的误读

目前公开工作已经分别触及“多棋种”“共享表示”“搜索蒸馏”和“语言模型强化学习”，但还没有一个公认方案同时解决所有目标：

| 工作/方向 | 已验证的启发 | 对本项目的限制或机会 |
| --- | --- | --- |
| **AlphaViT**（Fujita，arXiv:[2408.13871](https://arxiv.org/abs/2408.13871)，PeerJ Computer Science 2025，DOI [10.7717/peerj-cs.3403](https://doi.org/10.7717/peerj-cs.3403)，[MIT 代码](https://github.com/KazuhisaFujita/AlphaViT)） | 在 AlphaZero 框架中用共享权重 ViT 处理多种棋盘尺寸和多个游戏；AlphaViD/AlphaVDA 进一步用 decoder/动作嵌入适配动作空间；摘要报告多游戏联合训练可接近或超过单游戏训练。 | 它是视觉/强化学习路线，不是 LLM；可借鉴共享 trunk、尺寸无关 token、跨棋种 curriculum 和 action decoder，但需要补上自然语言、规则 IR、引擎工具调用和解释忠实性。 |
| **MyGO**、**Latent Graft** | 当前可核验的 [`zjukg/MyGO`](https://github.com/zjukg/MyGO) 是 AAAI 2025《Tokenization, Fusion, and Augmentation: Towards Fine-grained Multi-modal Entity Representation》的多模态知识图谱实体表示项目（仓库未声明可再分发许可证），不是围棋/藏棋教师；“Latent Graft”暂未找到唯一论文、arXiv 或公开仓库。 | 用户所指的棋类 MyGO 可能是另一个项目，需提供 DOI/链接后再引用；在此之前不能把二手描述写成棋力结论。可以保留待复现实验：跨棋种 adapter、冻结/嫁接 value 表示、零样本新棋种，但必须先锁定来源。 |
| **Transfer of fully convolutional policy-value networks between games and game variants**（arXiv:[2102.12375](https://arxiv.org/abs/2102.12375)） | 说明 policy/value 表示在棋类和变体之间迁移是可研究的。 | 我们应比较卷积、ViT 和共享 Transformer + adapter，而不是默认 LLM 一定更好。 |
| **Amortized planning with large-scale transformers**（arXiv:[2402.04494](https://arxiv.org/abs/2402.04494)） | 探索用大 Transformer 学习规划/搜索结果，说明“把搜索摊销进模型”可减少每步规划成本。 | 需要用固定预算引擎和棋力门控验证是否真的保留残局和战术能力，不能只看离线准确率。 |
| **Mastering chess with a transformer model**（arXiv:[2409.12272](https://arxiv.org/abs/2409.12272)） | 提供 Transformer 直接建模国际象棋局面的参照。 | 国际象棋结果不能直接外推到围棋、隐藏信息象棋或自然语言解释；各棋种要有独立规则和评测。 |
| **DeepSeekMath / GRPO**（arXiv:[2402.03300](https://arxiv.org/abs/2402.03300)）与 **DeepSeek-R1**（arXiv:[2501.12948](https://arxiv.org/abs/2501.12948)） | 证明 group-relative reward、采样多答案和可验证奖励适合推理后训练。 | 棋类奖励必须由规则/引擎验证，且按棋种归一化；不能直接把数学 outcome reward 原样搬过来。 |
| **TRL GRPO、verl、OpenRLHF** | 提供可落地的 GRPO/分布式 rollout/learner 工具链。 | 需要自建棋类环境、合法动作屏蔽、引擎 worker、缓存和 arena gate；框架本身不会保证棋规正确。 |
| **ChessGPT**（NeurIPS 2023，arXiv:[2306.09200](https://arxiv.org/abs/2306.09200)，[Apache-2.0 代码](https://github.com/waterhorse1/ChessGPT)） | 将棋局策略学习与语言建模结合，适合棋谱建模、自然语言复盘和解释接口。 | 不能当作强引擎替代；我们的动作仍由规则环境验证，棋力主指标仍由固定预算 engine/arena 给出。 |
| **TS-LLM**（arXiv:[2309.17179](https://arxiv.org/abs/2309.17179)） | 用学习到的价值函数和 AlphaZero 风格树搜索指导 LLM 解码/训练，提示“候选生成 + 搜索重排”可以统一语言和规划。 | 需要把树搜索接到 Game IR 和 legal mask 后面；不能让语言模型绕过规则执行器。 |
| **Can LLMs Play Games?**（arXiv:[2403.05632](https://arxiv.org/abs/2403.05632)） | 以 LLM 做候选动作剪枝/价值代理并进行 MCTS self-play，提供无额外训练的基线。 | 适合做低成本 ablation；必须报告候选合法率、搜索调用和与纯规则搜索的差距，不能只看少量对局。 |
| **Emergent World Models and Latent Variable Estimation in Chess-Playing LMs**（arXiv:[2403.15498](https://arxiv.org/abs/2403.15498)） | 观察棋局语言模型中出现的棋盘状态/玩家技能 latent，可作为状态跟踪和 skill conditioning 的分析基线。 | latent 可解释性不等于棋力；我们要用反事实状态、动作一致性和引擎 regret 验证表示是否真的支持决策。 |
| **ChessBench / Amortized Planning**（arXiv:[2402.04494](https://arxiv.org/abs/2402.04494)） | 大规模 Stockfish 标注和 Transformer 摊销 action/value，提供“把搜索结果蒸馏进模型”的可复现参照。 | 用固定教师版本、节点预算和数据许可证生成自己的棋种数据，比较显式搜索与摊销推理的成本-棋力曲线。 |
| **Maia-2**（arXiv:[2409.20553](https://arxiv.org/abs/2409.20553)）与 **Human-aligned Chess with a Bit of Search**（arXiv:[2410.03893](https://arxiv.org/abs/2410.03893)） | 说明 skill-aware、时间自适应搜索和人类行为建模对教学陪练有独立价值。 | 教学/人类风格分支与竞技棋力分开训练和评测，不把“更像人”误报成“更强”。 |
| **POAD**（arXiv:[2405.15821](https://arxiv.org/abs/2405.15821)） | 通过动作分解改善长序列 RL 的 token credit assignment。 | 对 UCI/ICCS 多 token 动作、解释和工具调用很有用，但最终动作仍必须由 codec 一次性校验。 |

上述工作共同留下一个清晰的差异化空间：**规则条件化的多棋种共享模型 + 引擎验证的 GRPO + 信息集安全 + 解释忠实性评测**。这比宣称“一个 LLM 不借助搜索就学会所有棋”更可实现，也更容易形成可复现实验。

### 14.3 研究问题和可发表的差异化假设

把项目拆成以下可证伪问题，每个问题都要有 ablation，而不是只做最终胜率：

1. **多棋种能力还是零样本迁移？** 在训练过的棋种上测棋力，在未见棋种或新尺寸上测少量适配步数、合法率和样本效率。
2. **固定棋盘张量还是统一 Game IR？** 比较 CNN、ViT、结构化 board token、自然语言规则 token 和混合输入。
3. **SFT、偏好优化、引擎奖励 RL 谁贡献最大？** 保持教师和搜索预算相同，分别做 SFT-only、DPO/IPO/ORPO、GRPO、GRPO+MCTS。
4. **竞技、教学还是协作？** 分开报告胜率/棋力、复盘错误定位、自然语言解释忠实性和人类选择改善，避免用一个分数掩盖目标冲突。
5. **搜索是否被模型真正摊销？** 测相同节点预算下的强度、每步延迟和引擎调用次数，并测试减少搜索后是否优雅退化。

建议的论文/项目主张是：

> 一个规则条件化、信息安全、引擎验证的多棋种推理模型，使用共享语言/棋盘表示、棋种 adapter、搜索兼容的 policy/value heads，并用解释忠实性和跨棋种迁移作为一等评测指标。

### 14.4 统一 Game IR 和动作协议

训练样本、推理请求和评测记录使用同一份结构化协议。文本解释只作为辅助字段，不能替代真实的 action/value 标签。

```json
{
  "game": "chess|xiangqi|go19|gomoku15",
  "rule_set": "standard|free_gomoku|chinese_counting",
  "state_hash": "sha256:...",
  "observation": {"board": "...", "side": "w", "history": "..."},
  "legal_actions": ["e2e4", "g1f3"],
  "action": "e2e4",
  "legal": true,
  "value": 0.12,
  "engine_score": 34,
  "engine_wdl": [0.43, 0.12, 0.45],
  "rationale": "..."
}
```

实现要点：

- 输入带 `game`、`rule_set`、棋盘尺寸、当前方、阶段和历史摘要 token；共享 trunk 之后接每棋种 adapter/action head。
- 每棋种维护独立动作 codec：国际象棋用 UCI，象棋用 ICCS，围棋用点位/`pass`，五子棋用点位；服务端先解析并通过规则引擎生成 legal mask。
- LLM 生成的动作必须经过 grammar parser、legal-action shield 和 `state_hash` 一致性检查；解析失败时不得猜测或绕过规则。
- 揭棋、暗棋、侦查象棋只把公开 observation 输入模型，隐藏真身只能存在于环境和 chance/ISMCTS worker 中。
- 同一 checkpoint 同时保存 policy、value、棋种 adapter、action codec 版本、规则版本和训练 manifest，避免“模型能下但无法复现”的情况。

### 14.5 四阶段训练流程

#### 阶段 A：规则和教师蒸馏（SFT/离线）

每棋种先从可靠规则实现和固定版本教师引擎生成局面，而不是直接让 LLM 自博弈。每条样本保留：公开状态 hash、合法动作集合、MultiPV 前 k、WDL/score、主变、搜索预算、引擎 commit 和数据许可证。

- 国际象棋：Stockfish MultiPV + WDL，补充 Syzygy 可覆盖的残局样本。
- 标准中国象棋：Pikafish 为主教师，Fairy-Stockfish/ElephantEye 做多样性和回归对照。
- 围棋：KataGo JSON analysis，同时记录 winrate、score、ownership、territory 和 pass 价值。
- 五子棋：Rapfi 的胜负/威胁评估，加入活三、冲四、双杀和必防题库。
- 隐藏信息棋：确定化/ISMCTS/POMCP 生成信息集标签；禁止把真实隐藏状态或随机种子写入 observation。

目标不是只拟合 top-1，而是学习带温度和置信度的 MultiPV 分布，并单独训练 value/score/ownership 等头。语言 rationale 先与策略标签分离保存，避免模型学会“听起来合理但与实际动作无关”的解释。

#### 阶段 B：偏好和后训练

从同一局面构造候选对：合法优先、引擎 regret 小、战术题通过、规则声明正确的动作为 chosen；非法、漏杀、违反禁入点、引擎 regret 超阈值的动作为 rejected。可先用 DPO/IPO/ORPO 或加权 SFT，稳定后再进入 GRPO。

引擎分数不能跨棋种直接比较。对每个 `game + rule_set + engine_version + budget` 独立计算 z-score、分位数或 WDL 标定；围棋用 winrate/score，五子棋用胜负和威胁等级，象棋/国际象棋用 WDL 或归一化 regret。

#### 阶段 C：引擎奖励 GRPO

对同一个状态采样 K 个**已过合法 mask 的动作或短轨迹**，用组内相对优势训练；可采用以下奖励向量：

```text
R = w_legal R_legal
  + w_terminal R_terminal
  + w_engine R_engine
  + w_tactic R_tactic
  + w_rule R_rule
  + w_faithful R_faithful
  - w_cost R_search_cost
```

建议训练初期 `w_legal`、`w_rule`、`w_tactic` 较大，随后逐步增加 `w_engine` 和跨棋种迁移项；所有权重、裁剪、KL 系数、参考模型和 engine budget 写入 manifest。

- `R_legal`：解析成功且动作在环境合法集合中为 1，否则为强负奖励并丢弃后续轨迹。
- `R_terminal`：终局胜负、和棋、围棋计分和五子棋成线由环境真值计算，不由文本解释判断。
- `R_engine`：固定 engine/search budget 的 normalized WDL/regret；缓存相同 `state_hash + action + budget`，减少昂贵调用。
- `R_tactic`：将军/杀棋、吃子、活三/冲四、围棋劫和征子等可验证题型的结果。
- `R_faithful`：解释中声称的关键威胁、胜负判断与反事实局面测试一致；解释不参与决定真实动作。
- `R_search_cost`：对超时、重复搜索、无意义 pass 或高成本候选施加轻微惩罚，避免奖励黑客。

GRPO 的工程要点：保持 KL/reference model 约束；按棋种和难度分桶归一化 advantage；对长轨迹截断并做 credit assignment；将 engine worker 与 learner 解耦；固定引擎二进制、网络和节点预算；用 replay/reanalysis 重用昂贵标签；设置每棋种回归门槛防止混合训练遗忘。

#### 阶段 D：搜索和自博弈闭环

模型输出 policy/value prior，PUCT、Gumbel MCTS 或信息集 MCTS 用有限预算改进动作分布。保留搜索 visit count、root value、principal variation 和最终结果，作为下一轮 replay。候选模型必须经过固定预算 arena：对当前 best、规则搜索、外部教师和不同开局/尺寸做盲测，达到置信区间门槛后才进入线上 manifest。

### 14.6 多棋种数据和采样策略

- 训练集按棋种、规则变体、棋盘尺寸、阶段（开局/中局/残局/终局）分桶，使用温度采样或 uncertainty sampling，避免 19 路围棋的海量简单局面淹没五子棋战术题。
- 每个 shard 保存 `state_hash`、规则版本、观察权限、合法动作 mask、教师版本、采样预算和 license；训练/验证/测试按对局或 hash 去重，不能随机切同一局。
- 建立 hard-case replay：非法动作、一步杀、必防、劫争、重复局面、长将、残局 tablebase、隐藏信息误判等进入高优先级队列。
- 对共享 trunk 使用 game-balanced batch；对 adapter 使用棋种局部 batch；周期性做全棋种回归，防止灾难性遗忘。
- 解释训练用 counterfactual board perturbation：只改变一个威胁或关键子，检查 rationale 中的因果描述是否随之改变。

### 14.7 评测矩阵和发布门槛

每个 checkpoint 必须有独立 report，不得只报 loss：

| 维度 | 指标 | 发布要求 |
| --- | --- | --- |
| 规则 | legal move rate、非法格式率、状态 hash 一致率 | 合法率先达到 99.9%，关键规则 perft/题库无回归 |
| 棋力 | 固定预算 Elo、胜率、SPRT、引擎 regret、top-k agreement | 相对 best 在 95% 置信下不退化；候选提升才发布 |
| 战术 | 杀棋、必防、活三/冲四、围棋死活/劫、残局题准确率 | 每棋种独立门槛，不能用平均分掩盖短板 |
| 迁移 | 已见棋种、新尺寸、少样本适配步数、零样本合法率 | 报告 transfer gain 和适配成本；没有证据不称零样本 |
| 解释 | action/rationale 一致率、反事实一致率、引用规则正确率 | 解释错时不影响合法动作，且错误可检测 |
| 信息安全 | hidden-state 泄漏、随机种子泄漏、观测外特征依赖 | 隐藏信息测试集零泄漏；失败模型不得上线 |
| 系统 | p50/p95 延迟、engine calls/s、tokens/s、GPU 利用率、成本/步 | 以有效样本/s 和 Elo 增益为主，不以显存占用为唯一目标 |

最低可执行的 arena 方案是每个棋种 400 局起步、固定开局/随机种子/节点预算，使用 SPRT 或 bootstrap 置信区间；正式发布再按方差扩展到 1,000--10,000 局。所有比较必须记录硬件、线程、hash、引擎网络和时间控制。

### 14.8 4090、2 张 A800、8 张 A800 的实施配置

#### 当前 4090 阶段

- 目标：规则正确、教师蒸馏、合法 mask、离线 GRPO 小实验和单卡 batched search；不做 7B/14B 全参数预训练。
- 采用 0.5B--3B 模型的 LoRA/QLoRA 或较小共享 Transformer；BF16/FP16，必要时 4-bit 权重；CPU 运行常驻 Stockfish/Pikafish/Rapfi worker。
- GPU 只负责 learner 和批量 policy/value inference，engine rollout 放 CPU，多进程队列限制并发；先把数据等待、CPU parser、engine calls/s 测出来。
- 先做离线 10 万--100 万局面和 400 局 arena，验证 pipeline 后再扩模型；显存空闲不等于应该盲目增大 batch。

#### 2 张 A800 阶段

- 起步采用 GPU0 learner、GPU1 batched rollout/search，CPU 引擎池独立；确认 actor/learner 队列饱和后再切 DDP/FSDP2/ZeRO。
- 7B--14B 的 LoRA/QLoRA 视显存型号和上下文长度决定；全参数训练必须先做显存预算和小规模 profiling。
- 使用 BF16、梯度累积、activation checkpoint、FlashAttention（兼容时）、异步 NVMe replay；KataGo 等大型教师单独限制 GPU 配额，不能和 learner 抢同一卡。
- 记录 samples/s、engine calls/s、learner step/s、GPU utilization、数据等待占比和每 Elo 增益；以这些指标决定是扩 batch、增加 actors 还是升级模型。

#### 8 张 A800 阶段

- 初始切分 4--6 张做 rollout/search/inference，2--4 张做 DDP/FSDP learner，预留 1 张或 CPU 集群做评测；不要默认 8 卡全部训练。
- 使用 NCCL、FSDP2/ZeRO、sharded replay、对象存储或本地 NVMe cache、异步预取和断点恢复；vLLM/SGLang 只用于结构化批量推理，动作仍必须经过规则 shield。
- 以 scaling efficiency（目标至少 70%）、有效样本/s、engine queue depth 和 Elo/成本曲线调节 4/4、6/2 或 3/5 配置。
- 线上部署与训练隔离 GPU/CPU 配额；候选模型采用原子 manifest、mtime/version watcher、健康检查和一键回滚，不能训练完成就覆盖线上 best。

### 14.9 部署和模型更新策略

当前服务已经能够动态扫描 `engines/zzh` 并发现新 `pt` 文件，因此新增 checkpoint 不要求重启现有服务；但正式架构仍建议：

1. 训练完成后写入带 hash 的 immutable checkpoint 和 JSON manifest。
2. 做 CPU/GPU smoke test、规则题库、固定预算 arena 和 license 检查。
3. 原子更新 `best.json`/符号链接，服务 watcher 只在完整文件和 manifest 校验通过后切换。
4. 模型缓存按 `(path, mtime, sha256, device)` 复用，避免每步重复 `torch.load`；切换失败自动回滚上一个版本。
5. 每个房间请求带模型版本，记录 move latency、异常、legal fallback 和引擎调用，便于复盘。

目前这批 `chess.pt`、`go9.pt`、`go13.pt`、`go19.pt`、`gomoku15.pt`、`gomoku19.pt` 以及中国象棋变体权重可以作为服务可发现的 baseline，但由于样本量小、单一教师和重复更新，不能标记为成熟棋力模型；接入线上默认策略前必须先通过上面的 arena gate。

### 14.10 90 天扩展计划

1. **第 1--2 周**：补齐 Game IR、manifest、state hash、合法 mask、固定题库和 engine worker；把当前 checkpoint 变成可复现 baseline。
2. **第 3--4 周**：4090 上完成 MultiPV 蒸馏、MultiPV soft target、验证集/早停和常驻引擎；每棋种至少 100 万局面再谈棋力。
3. **第 5--8 周**：加入 policy/value + PUCT/Gumbel 搜索和 replay/reanalysis；做 SFT、DPO、GRPO 的消融和 400 局 arena。
4. **第 9--12 周**：2xA800 做异步 actor/learner 与 DDP benchmark；随后扩到 8xA800，加入 sharded replay、故障恢复、arena gate、隐藏信息 IS-MCTS 和解释忠实性测试。
5. **研究输出**：优先发布可复现实验表和失败分析，明确哪些收益来自共享表示、哪些来自引擎/搜索，避免把教师棋力误报成模型棋力。

### 14.11 运行风险和合规

- GRPO 的昂贵部分是引擎调用；必须缓存、批处理、固定预算，并先离线蒸馏再在线 RL。
- 奖励黑客包括反复走安全棋、利用时间预算差异、依赖 engine bug、生成漂亮但不忠实的解释；使用多教师、随机预算、反事实检查和隐藏回归集。
- 原始棋谱、引擎网络和训练数据分别记录来源与许可证；GPL/LGPL、CC BY-NC-SA、ODbL 等不能混写，公开发布前重新核对再分发条款。
- 训练服务和线上服务必须资源隔离；出现 GPU OOM、引擎僵死、非法动作或模型加载异常时，优先降级到已验证规则搜索并保留日志，不阻塞 WebSocket 房间。

## 15. LLM/RL 参考资料补充

- AlphaViT：<https://doi.org/10.7717/peerj-cs.3403>
- AlphaViT 预印本：<https://arxiv.org/abs/2408.13871>
- AlphaViT 代码：<https://github.com/KazuhisaFujita/AlphaViT>
- Transfer of fully convolutional policy-value networks：<https://arxiv.org/abs/2102.12375>
- Amortized planning with large-scale transformers：<https://arxiv.org/abs/2402.04494>
- Mastering chess with a transformer model：<https://arxiv.org/abs/2409.12272>
- ChessGPT：<https://arxiv.org/abs/2306.09200>
- TS-LLM：<https://arxiv.org/abs/2309.17179>
- Can LLMs Play Games?：<https://arxiv.org/abs/2403.05632>
- Maia-2：<https://arxiv.org/abs/2409.20553>
- Human-aligned Chess with a Bit of Search：<https://arxiv.org/abs/2410.03893>
- POAD：<https://arxiv.org/abs/2405.15821>
- DeepSeekMath / GRPO：<https://arxiv.org/abs/2402.03300>
- DeepSeek-R1：<https://arxiv.org/abs/2501.12948>
- Hugging Face TRL GRPO Trainer：<https://huggingface.co/docs/trl/main/en/grpo_trainer>
- verl：<https://github.com/volcengine/verl>
- OpenRLHF：<https://github.com/OpenRLHF/OpenRLHF>
- vLLM：<https://github.com/vllm-project/vllm>
- SGLang：<https://github.com/sgl-project/sglang>
- MyGO：可核验的多模态知识图谱项目为 <https://github.com/zjukg/MyGO>；若用户指棋类同名项目，请补充原始链接后再纳入相关工作。
- Latent Graft：当前未找到可核验论文、arXiv 或公开代码，暂不写入方法结论。

## 16. 2026-09-13 当前训练快照

- 中国象棋及变体本轮已完成 `jieqi.pt`、`xiangqi.pt`、`anqi.pt`、`zhencha.pt`、`manchu.pt`、`bawang.pt`、`wuhu.pt`。
- 国际象棋、围棋 9/13/19 路、五子棋 15/19 路权重均已生成：`chess.pt`、`go9.pt`、`go13.pt`、`go19.pt`、`gomoku15.pt`、`gomoku19.pt`。
- 本轮变体训练采用每个棋种 16 局教师自博弈、独立小网络和有限时长重复更新；训练集数量和教师预算不足，因此这些权重是 **baseline checkpoint**，不是成熟棋力模型。尤其不能仅凭 loss 或显存占用宣称已经接近 Stockfish/KataGo/Rapfi。
- 线上服务会动态扫描 `engines/zzh`，`/api/ais` 已能发现这些 `pt:zzh/*.pt`；使用显式 checkpoint 或 `selftrain` 时可以加载对应棋种权重。此次验证没有重启 Web 服务、没有重启 tunnel、没有改变现有公网域名。
- 2026-09-13 的本地 smoke test 覆盖 26 个规则/搜索测试，以及 6 个新棋种 checkpoint 的 CPU 推理；每个模型均返回当前合法动作。正式默认发布仍需按第 14.7 节完成更大数据、固定预算 arena、SPRT/Elo 和回归门槛。
