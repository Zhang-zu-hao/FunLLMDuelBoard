# LLMDB：LLM + 多棋类 + 引擎奖励强化学习科研项目计划

**文档版本**：v1.0（科研计划，非实现承诺）
**审计日期**：2026-09-14
**仓库**：`/data/zhangzuhao/lab/xiangqi-arena`（GitHub：<https://github.com/Zhang-zu-hao/FunLLMDuelBoard>）
**项目名称**：LLMDB author：ZZH
**文档性质**：可复现研究与工程实施计划

> 本文只新增计划文档，不修改代码，不重启现有 Web 服务或 Cloudflare tunnel，不改变公网域名，不执行 `git commit`、`git push`，不创建 PR。本文把“当前已经存在的能力”和“需要新增的研究模块”分开标记。所有 A800 吞吐、显存和时长都是带假设的预算，必须在目标机器上重新 benchmark 后才能写入论文。

## 目录

1. [项目摘要与边界](#1-项目摘要与边界)
2. [现有文档与代码审计](#2-现有文档与代码审计)
3. [复用、改造与新增矩阵](#3-复用改造与新增矩阵)
4. [研究问题、创新点与错位竞争](#4-研究问题创新点与错位竞争)
5. [总体混合架构](#5-总体混合架构)
6. [统一 Game IR 与多棋类表示](#6-统一-game-ir-与多棋类表示)
7. [技术栈与版本锁定](#7-技术栈与版本锁定)
8. [教师引擎与规则验证](#8-教师引擎与规则验证)
9. [数据构建、格式与质量控制](#9-数据构建格式与质量控制)
10. [训练阶段与可执行配置](#10-训练阶段与可执行配置)
11. [奖励、搜索与 RL 细节](#11-奖励搜索与-rl-细节)
12. [8×A800 并行、显存与吞吐方案](#12-8a800-并行显存与吞吐方案)
13. [当前 4090 与 2×A800 过渡方案](#13-当前-4090-与-2a800-过渡方案)
14. [评测、消融与发布门槛](#14-评测消融与发布门槛)
15. [训练产出、目录与模型卡](#15-训练产出目录与模型卡)
16. [里程碑与算力预算](#16-里程碑与算力预算)
17. [人员分工与工作流](#17-人员分工与工作流)
18. [风险、监控与应对](#18-风险监控与应对)
19. [可复现清单与验收命令](#19-可复现清单与验收命令)
20. [开放问题与决策记录](#20-开放问题与决策记录)
21. [参考资料](#21-参考资料)

## 1. 项目摘要与边界

### 1.1 目标

构建一个可复现的“规则环境 + 强棋类引擎 + 共享 LLM/Transformer + 搜索 + 强化学习”研究平台，覆盖：

- 中国象棋（标准、揭棋、暗棋、侦查象棋及仓库已有变体）；
- 国际象棋；
- 围棋 9/13/19 路；
- 五子棋 15/19 路；
- 后续可按同一协议加入国际跳棋、将棋或新的不完全信息棋。

研究目标不是把自然语言模型直接当作无约束的“万能引擎”，而是验证以下可证伪命题：

1. 一个共享的语言/棋盘表示，加上棋种 adapter 和规则 shield，能否在不牺牲单棋种棋力的前提下提高跨棋种迁移效率？
2. 固定引擎预算下，LLM 的候选选择、价值估计和解释是否能减少搜索次数，或在相同搜索预算下提高棋力？
3. 以引擎和规则环境为可验证奖励的 GRPO/PPO/RLOO，是否比纯 SFT、纯 DPO 或单一规则搜索标签更有效？
4. 把解释忠实性、隐藏信息安全和新棋种少样本适配作为一等指标，能否形成区别于已有 ChessGPT/AlphaZero 类工作的研究贡献？

### 1.2 成功定义

项目的“成熟结果”至少同时满足：

- 每种棋有版本化、可加载的 checkpoint、数据 manifest、训练日志和评测报告；
- 规则环境通过 perft/规则题库，线上任何动作都经过合法走法 mask；
- candidate 在固定搜索/时间预算的 arena 中相对 best、规则搜索和外部教师不退化，并以 SPRT 或 bootstrap 置信区间作为发布门槛；
- 报告合法率、战术题、引擎 regret、完整对局 Elo、解释忠实性和迁移样本效率，而不只报告 loss；
- 他人可用锁定版本、固定 seed 和公开脚本重跑核心表格；
- 线上服务可以原子切换并回滚模型，训练过程不抢占现有公网服务资源。

### 1.3 非目标与诚实边界

- 当前仓库中的 13 个 `.pt` 权重是可复现 baseline，不是接近 Stockfish、Pikafish、KataGo 或 Rapfi 的成熟棋力模型。
- `app/ai/llm.py` 目前是走子后的自然语言解说接口，不是对弈 LLM，也没有 GRPO/PPO 训练入口。
- 不承诺“裸 LLM、无搜索、一次采样”击败顶级引擎；研究比较的是固定预算下的混合系统、迁移和可解释性。
- 揭棋、暗棋、侦查象棋不能把隐藏真身交给明棋引擎生成根标签；否则得到的是信息泄漏的伪结果。
- 本文中的新模块名、命令和目标版本是实施计划，尚未表示仓库已经有这些文件。

### 1.4 研究假设与实验单位

所有比较以四元组定义实验条件：

```text
(game, rule_set, engine_version, search_budget)
```

不同棋种的 cp、胜率、目数和威胁分数不能直接相加。任何跨棋种总分都必须先按上述四元组做 WDL/分位数/z-score 标定，并同时报告每棋种原始指标。

### 1.5 棋力目标分层

“媲美引擎”必须绑定同一硬件、思考时间或节点预算，不能把教师深搜得到的标签冒充模型自身棋力：

| 层级 | 目标 | 验收 |
|---|---|---|
| T0 可用 | 稳定输出合法动作并完成对局 | legal ≥99.9%，规则题无关键回归 |
| T1 强 baseline | 超过当前规则搜索和现有 13 个小 checkpoint | 固定预算 arena，95% CI 不跨 50% |
| T2 教师蒸馏 | 接近受限预算教师 | 对同 nodes/time 的教师达到目标 WDL，regret 持续下降 |
| T3 混合系统 | LLM + 搜索在相同端到端预算下接近或超过单一教师 | 包含模型、引擎调用、CPU/GPU 和延迟的总预算对齐 |
| T4 长期研究 | 各棋种在公开协议下达到高水平引擎区间 | 独立赛事/arena 复验；顶级引擎级别属于多年目标，不作为 90 天承诺 |

近期可交付目标是 T0--T2；T3 是 8×A800 主线研究目标。围棋 19 路和隐藏信息变体难度显著更高，不能用国际象棋或五子棋的里程碑日期直接外推。

## 2. 现有文档与代码审计

### 2.1 已阅读的项目资料

本计划以以下仓库文件为事实来源：

| 文件 | 现状与可用信息 |
|---|---|
| [`README.md`](../README.md) | 项目入口、四类棋种、服务启动、AI 选择、权重目录和现有训练命令。 |
| [`train/README.md`](../train/README.md) | 4090 上的 GPU 自博弈 + AMP 残差网络、队列脚本和 checkpoint 说明。 |
| [`docs/TRAINING_DEPLOYMENT_OPTIMIZATION_PLAN.md`](./TRAINING_DEPLOYMENT_OPTIMIZATION_PLAN.md) | 教师引擎、搜索、LLM/GRPO 和硬件配额的研究背景。 |
| [`docs/TRAINING_DEPLOYMENT_IMPLEMENTATION_PLAN.md`](./TRAINING_DEPLOYMENT_IMPLEMENTATION_PLAN.md) | P0--P6 的工程落地顺序、缺口和完成定义。 |
| `tests/` | 中国象棋、变体、AI 对战和棋盘规则的现有回归测试。 |

### 2.2 当前运行链路

```text
浏览器
  └─ FastAPI / WebSocket (`app/main.py`, `app/rooms.py`)
       └─ create_game(mode) (`app/game/factory.py`)
            ├─ 中国象棋/变体规则 (`app/game/*.py`)
            ├─ ChessGame → python-chess
            ├─ GoGame → 提子、劫、全局同形、双停计分
            └─ GomokuGame → 落子、连五
       └─ AI 协议 (`app/ai/base.py`)
            ├─ UCI 常驻进程 (`app/ai/uci.py`, `pikafish.py`)
            ├─ 规则搜索 (`variant_search.py`, `jieqi_search.py`)
            ├─ 自训练权重 (`zzh.py` → `train/infer.py`)
            └─ 可选解说 LLM (`llm.py`)

训练（当前）
  ├─ `train/loop.py`: 中国象棋七种玩法，策略网络温度采样自博弈 + AMP 训练
  └─ `train/variant_loop.py`: 国际象棋/围棋/五子棋，规则搜索单一最佳着标签
```

### 2.3 规则与服务模块现状

| 模块 | 当前能力 | 研究计划中的用法 | 需要注意的边界 |
|---|---|---|---|
| `app/game/factory.py` | 用 `create_game(mode, seed)` 统一创建棋局，支持别名和棋盘尺寸。 | 作为 Game IR 的 environment adapter 注册点。 | 未来不能让训练代码绕过工厂另造一套规则。 |
| `app/game/xiangqi.py`、`grid_xq.py`、`xq_moves.py` | 中国象棋规则及坐标/走法辅助。 | 直接作为标准象棋规则真值和回放环境。 | 变体的特殊回合/隐藏信息需各自记录 rule_set。 |
| `app/game/chess.py` | `python-chess` 负责 UCI、王车易位、吃过路兵、升变、将死和声明和棋。 | 作为国际象棋环境、perft 和 PGN 转换器。 | python-chess 版本、FEN 和 claim-draw 语义必须锁定。 |
| `app/game/go.py` | 中国数子、6.5 贴目、提子、禁自杀、全局同形、双停和计分确认。 | 作为围棋规则 oracle；后续接 KataGo ownership/score。 | `w` 表示白、`b` 表示黑但黑先；协议映射必须统一。 |
| `app/game/gomoku.py` | 15/19 路无禁手、连五终局。 | 作为 Rapfi/题库验证环境。 | 若以后加入 Renju 禁手，必须新建 rule_set，不能静默改变旧模式。 |
| `app/rooms.py` | `run_in_executor` 调 AI，避免阻塞 WebSocket。 | 保持线上异步边界；模型服务独立进程。 | 训练进程不可和线上 GPU 抢卡。 |
| `app/main.py`、`catalog.py` | HTTP、WebSocket、玩法目录和 `/api/ais`。 | 读取模型 registry 和展示版本。 | 研究更新应走原子 manifest，不直接覆盖正在使用的文件。 |

### 2.4 当前训练代码审计

| 文件 | 已实现 | 关键缺口 |
|---|---|---|
| `train/net.py` | 9×10、17 输入平面、16×256 残差 from/to policy/value 网络。 | 非 Transformer/LLM；无搜索 visit target、无分布式训练。 |
| `train/loop.py` | GPU 批量编码、自博弈、AMP、channels-last、AdamW、内存 replay。默认 `batch_size=4096`、`play_batch=256`、`BUFFER_CAP=180000`、最大 80 ply。 | 策略网络直接温度采样，无 PUCT/MCTS；checkpoint 非原子且不完整 resume；无验证集、arena、SPRT。 |
| `train/variant_net.py` | 8×8 或 9/13/15/19 独立 6×96 残差 from/to 网络，checkpoint 校验棋种和尺寸。 | 规模适合冒烟，不适合长期棋力；没有共享 trunk、value/ownership 多任务头。 |
| `train/variant_loop.py` | 规则搜索教师、自博弈收集、独立权重保存。 | 默认曾只跑 16 局；单一 top-1 标签、无按局 train/val、无早停，存在严重重复过拟合。 |
| `train/teacher.py` | 已有 Pikafish/规则教师选择逻辑。 | 当前主训练流程基本零引用，属于尚未接入的死代码。 |
| `train/infer.py` | 中国象棋编码，暗子编码为 `X`，policy 走法经过合法列表过滤。 | 每步 `torch.load` 和重建网络；没有统一动作 codec 或模型缓存。 |
| `train/device.py` | CUDA 可用时默认使用 CUDA。 | 没有线上/训练设备隔离配置。 |
| `app/ai/uci.py` | 常驻 UCI 进程、锁、重启、bestmove 和单一 score 解析。 | 无 MultiPV、WDL、异步 worker 池；训练侧尚未复用。 |
| `app/ai/zzh.py` | 扫描 `engines/zzh` 和 `engines/local`，按玩法选择权重。 | 推理路径每步加载；没有 candidate/best registry 和 arena 门控。 |
| `app/ai/llm.py` | OpenAI 兼容 `/chat/completions` 的一句话解说。 | 不输出结构化动作，不参与棋力训练。 |

### 2.5 当前 checkpoint 与质量定位

当前目录中可见的 baseline：

```text
engines/zzh/
  jieqi.pt xiangqi.pt anqi.pt zhencha.pt manchu.pt bawang.pt wuhu.pt
  chess.pt go9.pt go13.pt go19.pt gomoku15.pt gomoku19.pt
```

审计结论：

- 中国象棋七种玩法来自温度采样自博弈；变体网络来自规则搜索教师。
- 变体本轮默认约 16 局；国际象棋曾只有约 402 个局面，却进行大量重复更新，不能视为泛化棋力。
- 当前权重可以输出合法动作，是服务接线和回归测试的 baseline；没有固定预算 arena、Elo 或外部引擎对照，不能宣称成熟。
- 2026-09-13 4090 日志显示中国象棋 `batch=4096` 约 1.08--1.13 万 positions/s，显存峰值约 23.2GB；这说明当前瓶颈还包括 Python 规则循环和编码，不能只用显存占用评价训练质量。

### 2.6 环境事实

当前已观察到的训练环境：

```text
环境: /data/zhangzuhao/miniconda3/envs/xiangqi-grpo
GPU: 1 × NVIDIA GeForce RTX 4090（约 24GB）
CPU: AMD EPYC 9654，可见约 64 核
RAM: 约 98GiB；/data 可用空间约 373GB
```

已安装版本：`torch==2.6.0+cu124`、`transformers==5.15.1`、`trl==1.11.0.dev0`、`accelerate==1.14.0`、`datasets==5.0.1`、`peft==0.20.0`、`pyarrow==25.0.1`、`zstandard==0.25.0`、`swanlab==0.9.7`、`python-chess==1.11.2`。当前环境未安装 DeepSpeed、FlashAttention、vLLM、SGLang、WandB、TensorBoard；安装前需做兼容性矩阵和离线 wheel 缓存。

## 3. 复用、改造与新增矩阵

### 3.1 复用原则

训练、评测和线上对局必须共享同一规则环境和动作 codec。任何“为了训练方便”而复制一套近似规则的实现，都必须以 `rule_oracle` 对拍，否则不能进入正式数据集。

| 类别 | 直接复用 | 改造目标 | 新增交付 |
|---|---|---|---|
| 规则 | `app/game/*`、`factory.py`、现有 tests | 增加统一 `GameAdapter`、规则版本、状态 hash、perft/题库接口 | `train/game_ir/`、规则回归数据集 |
| 动作协议 | `MoveRequest`/`MoveResponse`、ICCS/UCI/点位字符串 | 增加 codec、grammar、action id 映射、合法 mask | `game_ir/action_codec.py` |
| 引擎 | `app/ai/uci.py`、`pikafish.py` | MultiPV、WDL、超时、worker 池、版本和许可证记录 | `train/teachers/{pikafish,stockfish,rapfi,katago}.py` |
| 训练网络 | `train/net.py`、`variant_net.py` | 先保留 baseline；增加共享 Transformer、棋种 adapter、policy/value/score/ownership heads | `models/board_llm.py` |
| 数据 | 现有内存 tensor replay | shard、Parquet/Arrow、zstd、manifest、去重、按局切分 | `train/replay/` |
| 训练循环 | `loop.py`、`variant_loop.py` | 拆 actor/learner、SFT、reward、GRPO/PPO/RLOO、resume | `train/learner/`、`train/actors/` |
| 推理 | `train/infer.py`、`zzh.py` | 常驻缓存、原子版本切换、规则 shield、批量推理 | `serve/` 或现有模块扩展 |
| 评测 | 现有规则和 AI tests | arena、SPRT、Elo、题库、解释忠实性、泄漏测试 | `eval/arena.py`、`eval/metrics.py` |
| 实验记录 | SwanLab 0.9.7 | run manifest、配置 hash、曲线和 artifact 归档 | `configs/`、`runs/`、SwanLab project |

### 3.2 依赖关系和开工顺序

```text
P0: 规则/codec/state_hash/manifest/缓存
  → P1: 验证集/早停/教师接入/MultiPV
  → P2: shard replay + 引擎蒸馏
  → P3: batched PUCT + arena gate
  → P4: 隐藏信息 IS-MCTS
  → P5: 2×/8×A800 actor-learner
  → P6: LLM SFT → reward → GRPO/RL → 多棋种联合
```

LLM 和 GRPO 不应在 P0--P3 尚未通过规则和棋力门槛时提前占用大规模算力；否则无法区分收益来自教师、搜索还是语言模型。

## 4. 研究问题、创新点与错位竞争

### 4.1 研究问题（可证伪）

| 编号 | 问题 | 对照 | 主要指标 |
|---|---|---|---|
| RQ1 | 统一 Game IR 是否比每棋种独立网络提高新棋种/新尺寸样本效率？ | 独立 CNN、共享 trunk、共享+adapter | 适配步数、合法率、Elo/局面、负迁移 |
| RQ2 | MultiPV/搜索分布是否优于 top-1 模仿？ | top-1 SFT、soft policy SFT、visit target | top-k agreement、regret、arena |
| RQ3 | 引擎奖励 GRPO 是否能提升固定预算棋力？ | SFT-only、DPO、RLOO、GRPO | WDL、Elo、engine calls/步、KL |
| RQ4 | LLM 选择候选是否能摊销搜索？ | 引擎 top-1、纯 MCTS、LLM+MCTS | 相同节点预算的 Elo/延迟 |
| RQ5 | 结构化解释是否忠实而非事后合理化？ | 无解释、自由文本、受证据约束解释 | 反事实一致率、规则正确率、动作-解释一致率 |
| RQ6 | 隐藏信息公共观察训练能否抵抗真身泄漏？ | oracle、public-only、belief/ISMCTS | 泄漏探针、跨真身泛化、信息集胜率 |

### 4.2 核心创新点

1. **规则条件化的统一棋类接口**：把棋盘状态、规则文本、合法动作、引擎证据和自然语言反馈放进同一个 Game IR，但保留每种棋独立 codec 和终局 oracle。
2. **引擎验证的 LLM 决策**：引擎负责候选、搜索和值校验，LLM 负责候选排序、跨候选比较和面向人的解释；动作永远经过规则 shield。
3. **跨棋种迁移而非简单拼接数据**：共享 trunk + game/rule/size adapter + balanced sampling + 回归门槛，显式测新尺寸少样本适配和负迁移。
4. **解释忠实性一等目标**：解释中的威胁、胜负和规则断言必须能在反事实局面和引擎证据中复核，解释错误不能改变真实动作。
5. **信息安全的多棋类 RL**：揭棋/暗棋/侦查用公共观察和 IS-MCTS，明确禁止将 hidden state 作为输入或奖励捷径。

### 4.3 错位竞争点

本项目不与 Stockfish/Pikafish 的纯引擎性能正面竞争，也不把“能生成棋谱 token”当作棋力。错位竞争定位为：

> 在固定搜索预算和相同规则 oracle 下，做一个能跨中国象棋、国际象棋、围棋、五子棋迁移的结构化推理模型；它既能给出可验证动作，又能说明证据、识别规则边界，并在新棋种/新尺寸上用少量数据适配。

相对于已有路线的差异：

| 路线/工作 | 主要贡献 | 本项目不重复的部分 | 本项目的新增比较 |
|---|---|---|---|
| ChessGPT | 约 3B 的 RedPajama 基座继续预训练/SFT，联合历史棋局策略数据与自然语言分析，发布 ChessCLIP/ChessGPT；未做 RLHF | 不把 PGN/FEN 续写当成多棋种规则 oracle | 多棋种 Game IR、合法 shield、引擎奖励和迁移 |
| `ChessLLM` 线索所对应的 *Complete Chess Games Enable LLM Become A Chess Master* | 用完整棋局、FEN 和最佳着做国际象棋 SFT；论文报告特定评测协议下 10 次采样 Elo 1788 | 不把单棋种、采样增强的 SFT 结果外推成引擎级棋力 | 多棋种联合、在线引擎奖励、固定预算搜索与迁移评测 |
| Chess-R1 | Qwen2.5/Llama 结合 GRPO，用 Searchless Chess action-value critic 提供 dense Q 奖励；单国际象棋后训练 | 不假设 RL 能替代领域预训练、规则跟踪或 legal shield | 比较 dense/sparse/终局奖励，并扩展到跨棋种校准和负迁移 |
| Xiangqi-R1 | 5.1M board-move、52.9K 解说、52.8K 引擎 value，Qwen2.5-7B 多阶段 legal SFT→analysis SFT→GRPO；单中国象棋 | 不直接复用其单棋种奖励为跨棋种标尺，也不在许可未明确时搬运数据/代码 | 同一 Game IR 下的四棋种教师、联合训练、解释和信息集安全 |
| AlphaZero、MuZero、Gumbel MuZero | 搜索 + policy/value 自博弈 | 不替代其强搜索；借鉴其 visit target/自博弈闭环 | LLM 的候选比较、自然语言反馈和多棋种迁移 |
| AlphaViT | ViT/动作 embedding + AlphaZero，支持多棋盘尺寸 | 不把 ViT/AlphaZero 重新包装为 LLM | 语言规则条件、引擎工具调用、解释验证和新棋种少样本 |
| MyGO | 公开资料中可核验的 `zjukg/MyGO` 主要是 AAAI 2025 多模态知识图谱实体表示项目 | 不能把它误引为围棋引擎或多棋类 LLM | 若用户提供另一个同名围棋项目链接，再补精确对比 |
| Latent Graft | 截至本审计未找到可核验的 exact 论文/代码/DOI | 不编造作者、年份和实验结论 | 待原始链接确认后，只比较表示嫁接与本项目 adapter/IR |
| TS-LLM、Amortized Planning/ChessBench | 用树搜索指导 LLM 解码/训练 | 不只测单局面语言回答 | 加入规则 oracle、引擎预算、跨棋种和解释反事实测试 |

### 4.4 论文/项目主张的最小证据

只有满足以下条件，才可写“统一模型优于独立模型”或“LLM 学会多棋”：

- 同一训练 token/引擎预算和同一评测开局；
- 独立模型、共享模型、共享+adapter 都有至少 3 个 seed；
- 训练过棋种和未训练棋种/新尺寸分开报告；
- 引擎、规则、搜索和语言奖励分别消融；
- 负迁移、失败局面和解释错误不隐藏在平均分中。

### 4.5 可复用的公开实验锚点

相关工作的数字只用于确定复现实验量级，不能与本项目不同数据、硬件和评测协议下的结果直接横比：

| 工作 | 可复现锚点 | 本项目对应实验 |
|---|---|---|
| ChessGPT | 论文数据包含约 17.5M Lichess 对局、440K 职业对局、3M CCRL 对局、3.2M 棋题和 1.9M 规则建模样本 | 作为“棋谱+语言”SFT 数据上限参照；单独消融语言样本，避免将数据规模优势误算为架构创新 |
| Chess-R1 | 报告使用 Qwen2.5-3B/7B、Llama-3.1-8B；19.2K position-action 训练、10K puzzle 测试；GRPO rollout 8、batch 128、学习率 `1e-6`、KL `1e-3`、clip `0.2`，4×A100 80GB 约 14h | 将其作为单棋种 dense-Q GRPO baseline；保持 K=8 的首轮对照，再测 K=16 与多棋种分桶归一化 |
| Searchless Chess/ChessBench | 约 10M games、530M states、15B Stockfish action-value labels，最大约 270M Transformer | 证明高质量教师标注规模的重要性；本项目先设 100k smoke、1M 第一门，再分阶段扩到 10M，不把小样本结果与其棋力直接比较 |
| Xiangqi-R1 | 5.1M board-move + 52.9K commentary + 52.8K engine-value，Pikafish depth 25；4×A6000、LoRA r16/alpha32、rollout 8 | 作为中国象棋数据规模/课程/奖励对照；另加多棋种 adapter、固定预算 arena 和许可证审计 |
| AlphaViT | Connect4/Gomoku/Othello、多尺寸、共享 ViT/decoder/action embedding + MCTS | 对照动态动作头、尺寸 token 和小棋盘到大棋盘迁移；区别在 LLM/规则文本/引擎奖励/解释 |

这些锚点给出一项重要预期：GRPO 本身不会凭空补足棋盘状态跟踪和规则知识。正式 RL 前必须先完成规则/格式训练、合法 mask 和有覆盖度的教师蒸馏；否则 reward 上升可能只是 critic 偏差或格式投机。

Chess-R1 报告 dense-Q 通常优于 sparse/SFT，但棋题准确率仍约 25%--30%，其规则/状态跟踪诊断也暴露明显错误；这是本项目必须复现的负结果。Xiangqi-R1 的 Pikafish 多维 Move/Analysis/Format reward 可作为单象棋对照，但其摘要中的 legality/analysis 相对提升不能替代完整对局 Elo，且代码/数据许可证在采用前仍需核验。

## 5. 总体混合架构

### 5.1 组件图

```text
                         ┌────────────────────────────┐
公开棋盘/规则文本 ───────>│ Game IR + board/graph encoder │
历史/阶段/side ──────────>│ shared Transformer/LLM trunk   │
                         └──────────────┬─────────────┘
                                        │
                 ┌──────────────────────┼──────────────────────┐
                 ▼                      ▼                      ▼
        game/size adapter       policy/value heads       language head
        action codec            score/ownership heads    evidence rationale
                 │                      │                      │
                 └──────────────┬───────┴──────────────┬───────┘
                                ▼                      ▼
                    legal-action shield          engine/MCTS verifier
                                │                      │
                                └──────────┬───────────┘
                                           ▼
                                action + evidence + feedback
```

### 5.2 离线训练闭环

```text
规则环境/棋谱 ──> teacher actors ──> replay shards ──> SFT/reward learner
                                      ▲                     │
                                      │                     ▼
                           MCTS self-play/reanalysis <── candidate
                                      │                     │
                                      └──── arena/quality gate ──> best registry
```

### 5.3 在线决策流程

1. 环境提供 `observation`、`legal_actions`、`state_hash` 和规则阶段。
2. 引擎或搜索 worker 生成候选动作、评价、PV/ownership/威胁证据。
3. LLM 在 grammar 约束下输出候选 id 或 codec 动作，不直接输出任意字符串。
4. parser 校验语法，legal mask 校验动作，state hash 校验没有过期局面。
5. 规则环境执行动作并决定终局；解释 head 只读取已执行动作和证据。
6. 失败时记录错误并回退规则搜索/外部引擎，绝不猜测非法动作。

### 5.4 责任分离

| 责任 | 真值来源 |
|---|---|
| 合法动作、将军、提子、禁手、终局 | `app/game` / `python-chess` / 版本化规则 oracle |
| 候选和数值评价 | 固定版本引擎或 MCTS，带预算和版本 |
| 最终结构化动作 | LLM policy + legal shield；shield 可拒绝 LLM |
| 胜负和得分 | 环境终局/围棋计分，不由文本生成 |
| 自然语言解释 | LLM explanation head，必须附证据 id |

## 6. 统一 Game IR 与多棋类表示

### 6.1 IR 设计目标

Game IR 要同时满足训练、推理、回放、评测和审计：可序列化、可 hash、可屏蔽动作、可表达隐藏信息、可保留引擎证据。文本字段不能替代结构字段。

### 6.2 推荐样本 schema

```json
{
  "schema_version": "game-ir-1.0",
  "game": "chess|xiangqi|jieqi|anqi|zhencha|go9|go13|go19|gomoku15|gomoku19",
  "game_type": "chess|xiangqi|go|gomoku",
  "rule_set": "standard|chinese_counting|free_gomoku|hidden_public_v1",
  "board_size": [19, 19],
  "state": "canonical-fen-or-board-string",
  "observation": {
    "side": "w",
    "phase": "play",
    "board_tokens": [],
    "history_tokens": [],
    "komi": 6.5,
    "public_only": true
  },
  "state_hash": "sha256:...",
  "legal_actions": ["e2e4", "g1f3"],
  "legal_action_ids": [123, 456],
  "action": "e2e4",
  "policy_target": {"e2e4": 0.62, "g1f3": 0.21},
  "value_target": 0.12,
  "score_target": null,
  "ownership_target": null,
  "engine": {
    "name": "stockfish",
    "version": "commit-or-binary-sha256",
    "budget": {"nodes": 100000, "movetime_ms": 250},
    "multipv": [{"move": "e2e4", "score": 34, "wdl": [0.43, 0.12, 0.45], "pv": []}]
  },
  "rationale": {"text": "...", "evidence_ids": [0], "verified": false},
  "outcome": null,
  "seed": 1001,
  "episode_id": "...",
  "license": "source-and-engine-notice-id"
}
```

### 6.3 棋盘状态编码

采用“共享 token 语义 + 棋种结构 encoder”的双通路，而不是强行把所有棋盘 resize 成同一张图片：

| 棋种 | 结构输入 | 必须保留的规则状态 | 目标头 |
|---|---|---|---|
| 中国象棋 | 9×10 piece planes + side + river/palace + history | 将军、重复/长将、变体回合 | from/to policy、win/value、候选排序 |
| 国际象棋 | 8×8 piece/color planes + castling/en-passant/clocks | 易位权、吃过路兵、半回合/重复声明 | UCI policy、value、WDL |
| 围棋 | 9/13/19 交叉点 graph/planes + ko + captures + komi | 劫、禁自杀、全局同形、pass streak、计分 phase | point/pass policy、win/score/ownership |
| 五子棋 | 15/19 网格 + current/opponent/last move planes | 禁手 rule_set（当前 free）和连线方向 | point policy、win/value、威胁类别 |
| 揭棋/暗棋/侦查 | public board + observed identity + action history | 可见性、belief、翻子/猜子、信息集 | public-action policy、belief value、风险 |

共享输入加入显式 token：`<GAME=go> <RULE=chinese_counting> <SIZE=19> <SIDE=b> <PHASE=play>`。尺寸和规则不隐含在 padding 中。

### 6.4 动作空间和 codec

动作空间采用每棋种独立 codec，统一映射到 `action_id`，避免字符串碰撞：

| Codec | 规范 | 示例 | 特殊动作 |
|---|---|---|---|
| `uci` | python-chess UCI | `e2e4`, `e7e8q` | 无合法着为空；升变在 token 中编码 |
| `iccs` | 中国象棋 ICCS | `h2e2` | 变体动作带 namespace，不复用标准象棋 id |
| `go_point` | GTP/内部点位 | `q16` 或 `a0-a0` | `pass`, `resign`, `dead:*`, `score`, `resume` |
| `grid_point` | 网格点位 | `h7-h7` | 五子棋落子 |
| `hidden_action` | 结构化 JSON | `{"kind":"flip","point":"d3"}` | 猜子、翻子、ready、toggle |

每个 codec 提供：`parse(text) -> Action`、`format(action)`、`all_actions(board_size)`、`index(action)`、`decode(index)`、`mask(state)` 和版本号。训练标签保存 codec 版本，不能依赖当前 Python 默认排序。

### 6.5 合法走法 mask 与安全链

```text
LLM logits
  → grammar mask（结构格式）
  → codec parser
  → state_hash 相等检查
  → environment.legal_actions()
  → legal-action mask
  → optional engine candidate intersection
  → apply(validate=True)
```

若候选交集为空，优先使用环境的完整合法集并记录 `engine_miss=true`；若环境没有合法动作，由环境决定终局。mask 的拒绝率、parser 错误率和 fallback 率必须作为指标。

### 6.6 规则文本、反馈和解释

规则文本只作为条件输入和教学数据，不能成为终局真值。每条解释采用：

```json
{
  "action": "e2e4",
  "claims": [
    {"type": "threat", "object": "中心控制", "evidence_id": 0},
    {"type": "rule", "object": "王未进入攻击格", "evidence_id": 1}
  ],
  "text": "...",
  "verified": true
}
```

验证器根据棋盘差分、引擎 PV、规则 oracle 和反事实局面检查 claim；不通过时保留动作但标记解释不可信，训练时降低 `R_faithful`，不让语言奖励压过合法性。

### 6.7 跨棋种迁移策略

- 共享：token embedding、Transformer trunk、通用价值/工具调用层。
- 专用：棋种/规则/尺寸 adapter、board encoder、action head、围棋 ownership/score head、隐藏信息 belief head。
- 训练采样：game-balanced（每 batch 先均衡棋种，再按难度/阶段采样），避免 19 路简单局面淹没五子棋战术题。
- 课程：规则和短局面 → 单步战术 → MultiPV 轨迹 → 搜索自博弈 → 隐藏信息；棋盘尺寸从 9/8/15 小尺寸到 19/10 大尺寸。
- 迁移：冻结共享 trunk 做新棋种 adapter；达到合法率 99.9% 后逐步解冻上层；每 1k step 做全棋种回归，发现任一棋种下降超过门槛即暂停联合训练。

## 7. 技术栈与版本锁定

### 7.1 语言、框架和实验工具

| 层 | 推荐锁定 | 用途 | 替代/取舍 |
|---|---|---|---|
| Python | 3.11.x（现有代码兼容 3.10+） | 环境、规则 adapter、数据 actor | 3.10 更保守；不要在同一 run 混用小版本 |
| PyTorch | 2.6.0 + CUDA 12.4（现环境已装） | 模型、AMP、FSDP、compile | 2.5.x 可作为兼容回退；以目标驱动版本为准 |
| Transformers | 当前环境 5.15.1 | LLM tokenizer/model | 若目标基座只支持 4.x，建立单独 lockfile，禁止隐式升级 |
| TRL | 当前 `1.11.0.dev0`；正式实验改为可复现 release/commit | SFT、DPO、GRPO、PPO 组件 | OpenRLHF/verl 适合大规模 actor-learner |
| Accelerate | 1.14.0 | launch、设备配置、FSDP/DeepSpeed glue | torchrun 适合固定拓扑 |
| PEFT | 0.20.0 | LoRA/QLoRA、adapter | native FSDP full-param 用于最终大模型 |
| Datasets | 5.0.1 + PyArrow 25.0.1 | Arrow/Parquet 数据集 | WebDataset 适合顺序 shard；避免随机小文件 |
| 规则 | python-chess 1.11.2；仓库 `app/game` | 国际象棋与其他棋种真值 | OpenSpiel 作为额外环境/评测，不替代仓库协议 |
| 分布式 | `torch.distributed`/NCCL；FSDP2；DeepSpeed ZeRO-3 0.16.x 候选 | 多卡参数、梯度、optimizer 分片 | 先 DDP，再按 profile 启用 FSDP/ZeRO |
| 推理 | vLLM 0.7.x 候选、SGLang 0.4.x 候选；结构化输出 | 批量 LLM rollout/serving | Transformers eager 作为兼容回退 |
| 注意力 | FlashAttention-2 2.7.x 候选 | 长序列显存/吞吐 | PyTorch SDPA fallback；安装失败不能阻塞实验 |
| 编排 | Ray 2.4x 或 Slurm | actor/learner/arena placement | 2 卡先用 multiprocessing/torchrun，减少运维复杂度 |
| 日志 | SwanLab 0.9.7（本机已有） | loss、吞吐、显存、指标、artifact | WandB/TensorBoard 作为导出/对照，不强依赖公网 |
| 配置 | Hydra 1.3.2 + OmegaConf 2.3.x | 可组合 YAML、命令行覆盖 | 单一 dataclass 配置可用于小实验 |
| 数据压缩 | zstandard 0.25.0、Parquet | replay shard、manifest | gzip 兼容性好但解压吞吐较低 |

> 版本号是“建议锁定值/候选值”而不是已经全部安装的事实。每次正式 run 保存 `pip freeze`、CUDA/NCCL 版本、GPU 型号、git commit 和所有引擎 SHA256。当前环境未安装的组件不能写成“已可运行”。

### 7.2 LLM 基座选型

首个可复现实验建议使用两个尺寸，而不是直接在 8×A800 上盲目全参训练：

| 基座 | 首选用途 | 选择理由 | 风险/替代 |
|---|---|---|---|
| Qwen2.5-3B-Instruct | 4090/2×A800 端到端验证 | 中文、英文和结构化输出较好；LoRA 成本低；适合快速做 Game IR/解释 ablation | 可换 Qwen2.5-1.5B 做 smoke；检查模型许可证和 tokenizer |
| Qwen2.5-7B-Instruct | 2×/8×A800 主实验 | 语言能力、上下文和中文规则解释平衡；7B 便于 LoRA、全参小步验证 | 显存或吞吐不足时降到 3B |
| Llama-3.1-8B-Instruct | 英文/国际象棋对照 | 生态、量化、vLLM 支持成熟；作为跨语言 baseline | Meta license 和再分发条款需单独记录 |
| DeepSeek-R1-Distill-Qwen-7B | 推理/奖励后训练对照 | 可研究长推理蒸馏与 GRPO 风格行为 | 不把其已有推理能力误算为本项目收益；控制 reasoning token 成本 |
| DeepSeek-Math/较小 Qwen | GRPO 机制 smoke | 便于复现组相对奖励和格式约束 | 不作为最终多棋类棋力模型 |

选择原则：先用 Qwen2.5-3B 验证规则、codec、reward 和评测，再用 7B 做主结果；Llama/DeepSeek 只作为跨基座对照。所有模型卡、许可证、revision 和下载 hash 写入 manifest。基座不是“棋力教师”，其语言能力和原有推理 checkpoint 必须在 ablation 中隔离。

### 7.3 并行策略选择

| 策略 | 何时用 | 推荐配置 | 不足 |
|---|---|---|---|
| 数据并行/DDP | 模型能放进单卡，吞吐优先 | 每卡独立 batch，NCCL all-reduce | optimizer/参数复制，显存浪费 |
| FSDP/FSDP2 | 7B--14B 全参或长上下文 | `FULL_SHARD`，BF16，auto-wrap Transformer block | shard 通信和 checkpoint 复杂 |
| DeepSpeed ZeRO-3 | 需要成熟 offload/optimizer 分片 | stage 3，contiguous gradients，overlap comm | 额外依赖，需和 PyTorch/FlashAttention 兼容 |
| 张量并行 TP | 单层/模型超出单卡或批量推理 | 2/4/8-way，优先 vLLM/DeepSpeed inference | 每层 all-reduce，短序列可能变慢 |
| 流水线并行 PP | 大模型、长序列、显存分层 | 2--4 stage，micro-batch ≥ 8 | pipeline bubble，调度复杂 |
| 混合 DP+TP+PP | 8 卡大模型正式实验 | 2-way TP × 2-way PP × 2-way DP 等 | 只有 profile 证明必要时启用 |

推荐顺序：单卡 eager → DDP → FSDP/ZeRO-3；TP/PP 只在 14B+ 或推理吞吐有明确瓶颈时开启。不要因为“有 8 张卡”自动采用最复杂的并行。

### 7.4 显存优化开关

- BF16 参数/激活/梯度；A800 原生支持，4090 以 BF16 或 FP16 A/B 测试；loss scaler 仅在 FP16 必要。
- gradient checkpointing/activation recompute：默认启用 Transformer block；预计省约 25%--45% 激活显存，代价是 15%--35% 计算。
- FlashAttention-2 或 PyTorch SDPA；动态 action mask 不兼容时只对 LLM attention 使用，policy head 保持 eager。
- `use_cache=false`（训练）、TF32 matmul、`torch.compile`/CUDA Graphs 作为独立实验开关。
- 梯度累积、packing、sequence bucketing，减少 padding；长轨迹从 2K/4K 开始，必要时 8K。
- CPU offload / NVMe offload 只在模型放不下时启用；offload 产生 PCIe 延迟，不能当默认提速手段。
- 4-bit NF4 QLoRA 用于 4090/快速适配，不用于需要精确 value/logit 的最终公平棋力比较，除非有同等精度对照。

### 7.5 实验记录与可视化约定

SwanLab 是本机已有且默认启用的主记录器，project 建议为 `funny-board-rl`；每次 run 记录同一组命名空间：

| 命名空间 | 必记字段 |
|---|---|
| `train/*` | policy/value/language/reward loss、lr、grad norm、entropy、KL、tokens/s |
| `data/*` | 每棋种样本/token、去重率、shard wait、engine cache hit、invalid rows |
| `game/<name>/*` | legal rate、top-k、regret、题库准确率、WDL/Elo、平均 ply |
| `system/*` | 每卡利用率/显存、CPU/RAM、I/O、all-reduce%、data wait%、engine calls/s |
| `explain/*` | claim precision、反事实一致率、unsupported claim、人工抽样分数 |
| `safety/*` | fallback、state hash mismatch、hidden leakage probe、reward anomaly |

SwanLab 离线目录、JSONL 原始日志和最终 `metrics.json` 一起归档；若团队需要 WandB/TensorBoard，只从同一事件流导出，不能让三个 logger 各自计算不同指标。每张论文图必须能由 `eval/runs/<run-id>/metrics.json` 和版本化绘图脚本重建。

## 8. 教师引擎与规则验证

### 8.1 明棋教师矩阵

| 棋种 | 主教师 | 多样性/交叉教师 | 协议与输出 | 初始预算 | 许可证/注意事项 |
|---|---|---|---|---|---|
| 标准中国象棋 | Pikafish | Fairy-Stockfish、ElephantEye/XQWLight | UCI/UCCI、MultiPV、cp/WDL、PV | depth 12--20 或 100k--1M nodes | GPL/LGPL 依版本核验；以子进程分发并保留 notices |
| 国际象棋 | Stockfish | Lc0、Syzygy（残局） | UCI、MultiPV、WDL、PV | 100k nodes/250ms smoke；正式固定 nodes | GPL；Syzygy 来源和许可单独记录 |
| 围棋 | KataGo | Lc0 不适用；可用不同 KataGo net/规则配置 | GTP/JSON analysis、winrate、score、ownership、territory | 200--800 visits smoke；正式按 visits 固定 | KataGo 与网络文件版本、规则/贴目必须记录 |
| 五子棋 | Rapfi | 规则搜索、题库和第二 Rapfi 版本 | 固定 nodes/time、胜负/威胁标签 | 10k--100k nodes smoke | 二进制、网络和许可证写入 notices |

`app/ai/uci.py` 的常驻进程和锁是训练 worker 的复用起点，但必须增加 MultiPV/WDL 解析和 worker 池；不能为每个局面启动进程。

### 8.2 隐藏信息棋教师

揭棋、暗棋、侦查象棋没有可直接替代的公开标准教师。采用：

1. 规则环境生成合法公共动作。
2. belief sampler/determinization 采样与观察一致的隐藏世界。
3. 每个隐藏世界可调用明棋搜索作为局部先验，但根节点只聚合公共动作。
4. 使用 IS-MCTS/POMCP 或公共观察策略生成 policy、胜率、猜子置信度和风险标签。
5. `hidden_state_hash` 可写入审计字段，但不得输入模型；测试时随机换真身。

### 8.3 教师数据原则

- 保存 MultiPV 分布，不只保存 best move；对极端 mate/cp 做棋种内标定和截断。
- 固定引擎 binary/network SHA256、线程、Hash、nodes/movetime、规则和开局 seed。
- Pikafish/Fairy/Stockfish 的分数不跨棋种直接比较；围棋使用 winrate/score/ownership，五子棋使用胜负/威胁等级。
- 教师意见不一致或 MultiPV 熵高的局面优先进入 hard-case replay，避免只学单一开局线。
- GPL/LGPL 引擎以独立进程调用，发布时附源码/许可证说明，不静态链接进本服务。

## 9. 数据构建、格式与质量控制

### 9.1 数据来源

| 数据源 | 内容 | 用途 | 质量门槛 |
|---|---|---|---|
| 公开棋谱 | PGN、ICCS、SGF、五子棋记录 | 规则/语言 SFT、开局多样性 | 来源许可证、重复局和异常时间戳检查 |
| 引擎分析 | MultiPV、WDL、PV、ownership | policy/value 蒸馏、偏好对 | 固定 engine/budget；缓存 state/action |
| 引擎自对弈 | 搜索 visit、根值、终局 | PUCT/GRPO replay | 双方换色、随机开局、无隐藏泄漏 |
| 棋题 | 将杀、必防、死活、劫、活三/冲四 | hard-case、奖励校验 | 人工/规则 oracle 双重验证 |
| 规则文本 | 官方规则、仓库规则说明 | 规则条件、教学解释 | 版本号、引用 URL、语言审核 |
| 自然语言注释 | PV 证据生成的解释 | 解释 SFT/忠实性 | 先结构化 claim，再生成文本 |

### 9.2 规模计划

| 棋种/模式 | 冒烟集 | 第一研究门 | 长期目标 |
|---|---:|---:|---:|
| 标准中国象棋 | 100k 局面 | 1M--10M | 10M+ 持续 replay |
| 国际象棋 | 100k | 1M--10M | 10M+ |
| 五子棋 15/19 | 各 100k | 各 500k--5M | 5M+ |
| 围棋 9 | 100k | 500k--5M | 5M+ |
| 围棋 13/19 | 各 100k | 各 1M--10M | 10M+（KataGo 接入后） |
| 揭棋/暗棋/侦查 | 100k 公共观察 | 500k 信息集 | 按隐藏世界覆盖持续扩展 |
| 偏好对 | 每棋种 10k | 每棋种 100k--500k | 1M+ hard-case 对 |

“第一研究门”指有独立 train/val/test 和可重跑 manifest 后才允许比较模型；不是保证棋力达到某个 Elo。

### 9.3 存储格式

- 原始层：PGN/SGF/JSONL，只追加不覆盖，保存 `source_id`、license、下载日期。
- 标准层：Arrow/Parquet，按 `game/rule_set/board_size/phase` 分区。
- replay 层：256MB--1GB zstd shard，顺序读取，带 `manifest.json` 和每 shard SHA256。
- 训练层：packed token/board tensor，可生成但不作为唯一真值；生成脚本和 tokenizer revision 必须记录。
- 评测层：每局一个 JSON，包含 seed、双方模型版本、引擎预算、动作序列、终局和耗时。

### 9.4 去重、切分与泄漏控制

1. 对棋局按完整局 `episode_id` 切分 train/val/test，不能把同一局相邻局面随机拆开。
2. 对公开状态按 canonical `state_hash` 去重；相同局面不同历史若规则状态不同，hash 必须包含必要 history（如易位、劫、重复）。
3. 隐藏信息数据按 public observation 切分，并在测试中换 hidden seed；禁止用 hidden state、引擎全知 FEN 或随机种子作为输入。
4. 规则文本和棋谱来源按文档/赛事切分，避免同一注释模板泄漏。
5. 训练 manifest 固定采样权重、随机种子、过滤器版本和 schema 版本。

### 9.5 样本质量检查

每个 shard 入库前运行：

- `apply(validate=True)` 回放全局动作；
- legal mask 与存储 `legal_action_ids` 一致；
- 终局 winner/value 与环境一致；
- 引擎 score/PV 的 side-to-move 方向一致；
- 围棋提子、劫、pass/score 阶段和五子棋连五边界题通过；
- 解释 claim 的 evidence id 可定位；
- state hash 重算一致；
- 许可证字段非空。

## 10. 训练阶段与可执行配置

下表给出主实验的起始配置。时长按 7B、2K token、A800 80GB、有效吞吐 20k--60k tokens/s/GPU 的保守范围估算；实际以 benchmark 为准。`global batch` 是所有卡和梯度累积后的有效 batch，不能与每卡 micro batch 混淆。

### 10.0 阶段 0：工程基线（先于 LLM）

| 项目 | 起始值 |
|---|---|
| 目标 | 13 个 baseline checkpoint 可加载、合法、可原子更新；规则/codec/state hash 固定 |
| 数据 | 每模式至少 1k smoke 局面 + 固定规则题库 |
| 训练 | 不追求新棋力；只复跑现有 `loop.py`/`variant_loop.py` |
| 验证 | CPU checkpoint 合法着测试；同局 train/val 不交叉；保存/恢复中断测试 |
| 预计时间 | 4090 上 1--3 天工程时间（不含大量训练） |
| checkpoint | `candidate-{run_id}.pt` + `manifest.json`；通过 gate 后才更新 `best.json` |

必须先完成：推理缓存、`train/loop.py` 原子保存/resume、变体验证集/早停、`teacher.py` 至少一条真实调用链、设备隔离和最小 arena。

### 10.1 阶段一：监督微调 SFT

#### 目标

让基座模型学习 Game IR、规则条件、合法动作格式、引擎证据读取和短解释；policy/value 的结构化标签与自由文本解释分开训练。

#### 数据与模型配置

| 项目 | 4090 smoke | 2×A800 | 8×A800 主实验 |
|---|---:|---:|---:|
| 基座 | Qwen2.5-1.5B/3B QLoRA | Qwen2.5-3B/7B LoRA | Qwen2.5-7B（LoRA 起步，必要时全参） |
| 每棋种局面 | 10k--50k | 100k--500k | 1M 起步、长期 10M |
| 总 token | 20M--100M | 0.5B--2B | 2B--20B（按预算分 run） |
| 序列长度 | 2,048 | 2,048→4,096 | 4,096；长轨迹再到 8,192 |
| micro batch/GPU | 1--2 | 2--8 | 4--16（profile 后定） |
| grad accumulation | 16--64 | 4--16 | 2--8 |
| global sequence batch | 32--128 | 64--256 | 256--1,024 |
| 学习率 | LoRA `2e-4`；全参 `1e-5` | LoRA `1e-4`；全参 `5e-6`--`1e-5` | LoRA `5e-5`--`1e-4`；全参 `5e-6` |
| scheduler | cosine，warmup 3% | cosine，warmup 3% | cosine，warmup 2%--3% |
| steps/epoch | 按 token 计 | 按 token 计 | 按 token 计 |
| 总 steps | 5k--20k | 20k--80k | 50k--200k |
| 精度 | BF16/FP16 + checkpointing | BF16 + checkpointing | BF16 + FlashAttention/SDPA |

#### SFT 任务配比

起始混合：结构化动作 45%、规则问答/规则边界 15%、引擎 PV 比较 20%、棋题 15%、解释 5%。解释比例故意较低，避免模型先学会好听但不忠实的句子。每 2k step 做一次每棋种验证；连续 3 次无提升早停。

#### 时长与保存

- 4090：20M token smoke 约 2--8 小时；100M token 约 1--2 天（取决于量化和序列长度）。
- 2×A800：0.5B token 约 8--24 小时；2B token 约 1--3 天。
- 8×A800：2B token 约 6--18 小时；10B token 约 1--3 天。
- 每 500 step 保存 LoRA adapter；每 2k step 保存完整可加载 checkpoint 和 optimizer shard；保留最近 3 个、最佳 2 个、最终 1 个。

#### SFT 完成定义

- 结构化动作格式正确率 ≥99.5%，环境合法率 ≥99.9%；
- 每棋种 val loss、format error、legal error 均有曲线；
- 解释不参与动作真值，claim 可单独验证；
- 3 个 seed 的 checkpoint 可恢复并重算同一 smoke 指标。

### 10.2 阶段二：奖励建模与引擎奖励接口

#### 两条并行路线

1. **偏好奖励模型（RM）**：同一状态生成 chosen/rejected 对，训练一个棋种条件 reward head，学习合法、战术、引擎 regret 和解释忠实性。
2. **无 RM 的引擎奖励接口**：直接调用缓存的规则/引擎 evaluator，适合先验证 GRPO；避免 RM 误差被误认为棋力提升。

#### 数据与配置

| 项目 | 起始值 |
|---|---:|
| 偏好对 | 每棋种 10k smoke；正式 100k--500k |
| 候选数/状态 | 8（GRPO 时 K=8；hard-case 可 16） |
| 序列长度 | 1,024--2,048（动作+短 rationale）；长 PV 另存 |
| RM 模型 | 3B LoRA reward head；共享 trunk 可冻结 |
| RM micro/global batch | 8/GPU；global 128--512 |
| RM 学习率 | `1e-5`（全参）或 `5e-5`（LoRA） |
| RM steps | 5k smoke；20k--50k 正式 |
| 预计时长 | 4090 2--8h；2×A800 4--16h；8×A800 2--8h |
| 保存 | 每 500 step；按 per-game pair accuracy 和 calibration 选 best |

#### 奖励标定

按 `(game, rule_set, engine, budget)` 单独做 WDL/logistic 或分位数标定。奖励缓存 key：`state_hash + action_id + engine_version + budget`。同一状态重复调用必须命中缓存或显式记录 cache miss。

RM 发布门槛：pair accuracy ≥70%（仅为起点，不是棋力保证）、合法动作拒绝率接近 100%、跨棋种 calibration 不混淆、对抗非法/奖励作弊样本无明显漏洞。

### 10.3 阶段三：RL 后训练（推荐 GRPO，备选 DPO/PPO/RLOO）

#### 算法选择

| 方法 | 推荐级别 | 适用场景 | 主要问题 |
|---|---|---|---|
| GRPO | **主路线** | 同一局面 K 个候选、引擎可并行打分、无需单独 value model 的初期 | 组内奖励尺度和长轨迹 credit assignment |
| DPO/IPO/ORPO | 稳定备选 | 已有高质量 chosen/rejected，想低成本验证偏好收益 | 不能直接利用连续引擎分数；容易过拟合偏好分布 |
| PPO | 后期备选 | 已有可靠 value head、长轨迹和在线 rollout | 显存、稳定性和 value collapse 风险较高 |
| RLOO | 小规模对照 | K 个 rollout、希望减少 value model 偏差 | 引擎调用成本高；方差仍需控制 |

推荐顺序：`SFT → DPO smoke → GRPO 主实验 → PPO/RLOO 消融`。不在没有合法 shield 和 reward cache 时直接上 PPO。

#### GRPO 起始配置

| 参数 | 4090 | 2×A800 | 8×A800 |
|---|---:|---:|---:|
| 基座 | 1.5B/3B QLoRA | 3B/7B LoRA | 7B LoRA，最终可全参小 run |
| 每状态候选 K | 8 | 8--16 | 16（引擎吞吐允许时） |
| prompt batch/GPU | 1--2 | 4--8 | 8--32 |
| rollout global batch | 32--64 | 128--512 | 512--2,048 |
| max completion | 512--1,024 tokens | 1,024 | 1,024--2,048 |
| learning rate | `1e-6`--`3e-6` | `1e-6`--`5e-6` | `5e-7`--`3e-6` |
| KL coefficient | 0.02 起步 | 0.02--0.05 | 0.01--0.05，按漂移监控 |
| clip/range | 0.2（PPO-style） | 0.2 | 0.1--0.2 |
| update steps | 2k--10k | 10k--50k | 30k--150k |
| engine budget | smoke 固定低预算 | 固定中预算 | 训练/评测双预算：低预算 rollout、高预算 gate |
| 预计时长 | 6--24h | 1--4 天 | 1--7 天/实验 |

#### RL checkpoint 策略

- 每 250--500 update 保存 policy adapter、reference revision、optimizer、scheduler、采样 seed 和 reward 统计。
- 每 2k update 跑 1k 状态固定验证；每 5k update 跑每棋种 100 局小 arena。
- 只有候选通过规则、解释和 arena gate 才更新 `best.json`；训练中的 `candidate` 不覆盖线上 `.pt`。
- KL 超阈值、某棋种合法率下降 >0.1 个百分点、或 value 饱和时立即回滚到上一个 checkpoint。

### 10.4 阶段四：多棋种联合训练、课程和迁移

#### 联合训练配比（起始）

```text
xiangqi 20%  chess 20%  go19 15%  go9/13 15%
gomoku15/19 15%  hidden-information variants 15%
```

配比按有效 hard-case 和 token 成本动态调整，但每个 batch 至少含 3 个棋种；每 1k step 做全棋种回归。隐藏信息棋在 P4 规则和 IS-MCTS 完成后才进入正式混合训练。

#### 课程阶段

| 课程 | 数据 | 退出条件 |
|---|---|---|
| C0 规则格式 | 1-step 合法/非法、终局、规则文本 | legal ≥99.9% |
| C1 战术 | 将杀、必防、死活、双杀、劫 | 每棋种题库 ≥80% |
| C2 搜索蒸馏 | MultiPV/visit/PV | top-4 agreement 和 regret 达标 |
| C3 混合自博弈 | 低预算 MCTS + engine reward | 固定预算 arena 不退化 |
| C4 迁移 | 新尺寸/少样本 adapter | 比独立 scratch 少 ≥30% 样本达到同合法率 |
| C5 隐藏信息 | public-only IS-MCTS | 泄漏探针无显著超 oracle 依赖 |

#### 防灾难性遗忘

- game-balanced sampler + 每棋种 replay reservoir；
- shared trunk 学习率为 adapter 的 0.1--0.3 倍；
- 旧棋种回放比例至少 30%；
- 每棋种独立 adapter 或 LoRA 可作为回滚点；
- EWC/约束 KL 仅作为消融，不默认增加复杂度；
- 任一旧棋种合法率下降 >0.1pp 或 Elo 下降超过 30 Elo，暂停发布并回滚。

#### 联合训练具体配置

| 参数 | 4090 课程 smoke | 2×A800 联合适配 | 8×A800 主实验 |
|---|---:|---:|---:|
| 有效数据 | 每棋种 10k--50k，约 50M--200M token | 每棋种 100k--500k，约 1B--3B token | 每棋种 ≥1M，约 5B--20B token |
| 序列长度 | 2,048 | 2,048--4,096 | 4,096；轨迹消融 8,192 |
| micro batch/GPU | 1--2 | 2--8 | 4--12 |
| grad accumulation | 16--32 | 4--16 | 2--8；目标 global 256--768 sequence |
| trunk 学习率 | LoRA/冻结；解冻时 `5e-7` | `5e-7`--`1e-6` | `2e-7`--`1e-6` |
| adapter/head 学习率 | `1e-5`--`5e-5` | `5e-6`--`2e-5` | `2e-6`--`1e-5` |
| 训练步数 | 5k--15k | 20k--60k | 50k--150k |
| 预计时长 | 6--24h | 1--4 天 | 2--8 天/seed |
| checkpoint | 每 500 step adapter；2k step 全量 | 每 500 step，2k step 全棋种回归 | 每 500--1k step；2k step 回归；5k step 小 arena |

联合训练至少跑 3 个 seed。对照组使用相同总 token 和引擎调用预算：每棋种独立模型、无 adapter 的完全共享模型、共享 trunk + adapter 三组。若 19 路围棋使 sequence/batch 明显膨胀，则按 token 而不是样本条数加权，避免表面“均衡”实际算力失衡。

### 10.5 阶段五：评测、消融、复盘与迭代

每个阶段都必须输出固定测试集、arena、失败样本和下一轮数据增量；不能只在最终阶段评测。纯评测不做梯度更新，因此学习率、训练 batch 和训练步数标为 N/A；若用失败集启动一轮修复训练，则必须创建新 run，不能在评测过程中原地改 candidate。

| 项目 | Smoke gate | 正式评测 | Hard-case 修复迭代 |
|---|---:|---:|---:|
| 固定状态 | 每棋种 1k | 每棋种 10k--100k | 每棋种新增 10k--100k |
| 棋题 | 每棋种/类别 100 | 每棋种/类别 ≥500 | 只采误答及邻域反事实 |
| 完整对局 | 每棋种 400 局 | 每棋种 1k--10k 局 | 每次修复后先 400 局 |
| 推理 batch | 16--128 状态/GPU | 由模型延迟 profile 决定 | 训练 global batch 128--512 |
| 序列长度 | 与候选训练一致 | 2K/4K 分层，长轨迹 8K 单列 | 2,048--4,096 |
| 学习率 | N/A | N/A | LoRA `1e-5`--`5e-5`；全参 `2e-7`--`1e-6` |
| 步数 | N/A | N/A | 2k--20k，连续 3 次验证不升即停 |
| 时间 | 2--12h | 12--72h，取决于 engine budget | 4090 6--24h；2×A800 4--24h；8×A800 2--12h |
| checkpoint | 评测 immutable candidate | 不生成新权重，只生成 signed report | 每 500 step 保存，必须重新走完整 gate |

复盘将失败按规则、感知、战术、长程规划、搜索预算、解释和系统超时分桶。只把可复现且不在 test set 中的失败邻域写入 hard-case train shard；正式 test/arena 局面永远不回流训练。每轮最多只改变一个主要变量，便于判断收益来源。

## 11. 奖励、搜索与 RL 细节

### 11.1 混合奖励定义

对合法动作/短轨迹定义：

```text
R = w_legal R_legal
  + w_terminal R_terminal
  + w_engine R_engine
  + w_tactic R_tactic
  + w_rule R_rule
  + w_faithful R_faithful
  - w_cost R_search_cost
```

建议 warm-up 权重：`(w_legal,w_terminal,w_engine,w_tactic,w_rule,w_faithful,w_cost)` = `(3.0, 2.0, 1.0, 2.0, 1.5, 0.3, 0.05)`；通过规则和战术门槛后逐步把 `w_engine` 提到 2.0--4.0，把解释项保持在 0.2--0.5，避免语言奖励压过棋力。

| 项 | 计算 | 防作弊措施 |
|---|---|---|
| `R_legal` | parser 成功且 action 在环境 legal set 中为 1，否则 -1 | 非法轨迹立即截断；非法率单独监控 |
| `R_terminal` | 环境胜负、围棋计分、五子连五 | 只读环境，不读文本 |
| `R_engine` | 棋种内归一化 WDL/regret/score/ownership | 固定 budget、缓存、随机引擎 seed；不跨棋种混分 |
| `R_tactic` | 规则题 oracle 是否完成杀、必防、死活、威胁 | 反事实验证，不依赖 LLM 自评 |
| `R_rule` | 易位、劫、禁自杀、变体特殊动作正确 | perft/规则测试作为硬门槛 |
| `R_faithful` | claim 与 PV/差分/反事实一致 | 解释不改变动作；未验证 claim 得 0 |
| `R_search_cost` | 超时、重复搜索、无意义 pass 的轻惩罚 | 权重小，不能鼓励低质量快下 |

### 11.2 PUCT/Gumbel 搜索

明棋自博弈采用网络 prior/value + PUCT；根节点训练时加 Dirichlet 噪声，评测时关闭。policy target 使用 visit count 分布而非最终采样的一手：

```text
U(s,a) = c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
Q(s,a) = mean backed-up value
select argmax(Q + U)
```

起始预算：国际象棋/中国象棋 64/128/256 visits，五子棋 128/256/512，围棋 256/512/1024；每棋种独立调参。Gumbel MCTS 作为消融，只有在根排序和吞吐有收益时替代基础 PUCT。

### 11.3 候选选择架构

引擎先输出 top-k 候选和证据，LLM 不必逐 token 生成长 PV，而是输出：

```json
{"candidate_id": 2, "confidence": 0.71, "reason_claim_ids": [0, 3]}
```

这样可以把动作格式错误降到最低，并把语言生成和决策棋力分开测。需要自然语言时，再由 explanation head 根据已验证 claim 生成短反馈。

### 11.4 奖励黑客、规则错误和漂移防线

- reward 计算在独立进程/服务中完成，LLM 不能修改分数、legal list 或 engine output；
- 随机抽样人工复核高奖励轨迹，重点查循环、无意义 pass、解释套话和搜索超时；
- 对每棋种设置 hard constraint：非法、规则错误、隐藏泄漏一票否决；
- engine reward 用双教师交叉、固定预算和置信区间，不把单一引擎 bug 当真值；
- reference policy 的 KL、per-game calibration、action entropy 和 value distribution 监控漂移；
- 每轮 RL 保留 frozen SFT、上一 best 和规则搜索 baseline，回归失败自动回滚；
- 训练/验证按 episode/hash 隔离，防止 memorization 伪提升。

### 11.5 隐藏信息安全

公开观察 encoder 只看到可见子、公开动作历史和规则状态。环境内部的真身用于模拟和终局，但：

- 不写入 observation token、FEN、日志 prompt 或 teacher request；
- hidden seed 只在 `audit` 字段加密/哈希保存；
- 训练时使用多个与观察一致的 hidden worlds，根动作按公共动作聚合；
- 测试时固定 public observation，替换真身并测策略稳定性；
- 用 probe classifier 检查模型 hidden embedding 是否能恢复真身，显著高于随机即失败。

## 12. 8×A800 并行、显存与吞吐方案

### 12.1 拓扑假设与先验检查

目标机器假设 8×A800 80GB，可能是 SXM/NVLink 或 PCIe。正式 run 前必须保存：

```bash
nvidia-smi -L
nvidia-smi topo -m
python - <<'PY'
import torch
print(torch.__version__, torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, round(p.total_memory/2**30, 1), 'GiB')
PY
```

若为 PCIe，跨 NUMA/PCIe root complex 的 all-reduce 和引擎数据搬运可能显著变慢；`NCCL_SOCKET_IFNAME`、CPU affinity、`NCCL_IB_HCA`（如有 IB）写入 run manifest。

### 12.2 参数/显存估算

以下是粗略上界，不含 tokenizer、KV cache、搜索和 CUDA 碎片；实际需 `max_memory_allocated` 实测：

| 模型 | BF16 参数 | Adam 状态+梯度全参粗估 | LoRA/QLoRA 粗估 | 推荐 |
|---|---:|---:|---:|---|
| 1.5B | 3GB | 18--25GB | 4--8GB | 4090 smoke |
| 3B | 6GB | 36--50GB | 6--12GB | 4090/2×A800 |
| 7B | 14GB | 84--115GB | 10--24GB | 2×/8×A800 |
| 14B | 28GB | 168--230GB | 18--40GB | 8×A800 FSDP/ZeRO |

全参粗估按参数、梯度、FP32 master/Adam 状态的 12--16 bytes/parameter；序列激活和 batch 另计。QLoRA 省参数显存但不省 rollout/engine/上下文成本。

### 12.3 8 卡角色配额

推荐先做异步 actor/learner，而不是 8 卡全部塞给一个 learner：

| 配置 | GPU 分工 | 适用阶段 | 调整信号 |
|---|---|---|---|
| 6+2 | 6 张 batched rollout/search/inference，2 张 learner | engine/PUCT 调用重、模型较小 | inference queue 深度不足则改 4+4 |
| 4+4 | 4 张 rollout，4 张 FSDP/DDP learner | learner 与 actor 平衡 | data_wait <10%、scaling ≥70% |
| 2+6 | 2 张 rollout，6 张 learner | 大模型 SFT/全参 RL，数据已充足 | actor backlog/engine calls 不能成为瓶颈 |
| 7+1 | 7 张并行教师/评测，1 张小 learner | 数据构建/蒸馏 | 不适合长时间全参训练 |

评测 arena 使用 CPU/独立小 GPU 资源，不能让训练 rank 自己评自己。线上服务 GPU 通过 `CUDA_VISIBLE_DEVICES` 或 CPU 推理隔离。

#### 按训练阶段分配

| 阶段 | 默认 GPU 分配 | 原因 | 空闲资源处理 |
|---|---|---|---|
| 数据/教师构建 | 0--2 张 KataGo/Lc0/批量编码；其余按需 | Stockfish/Pikafish/Rapfi 主要吃 CPU，强占 8 卡没有收益 | 其余卡关闭作业或并行跑独立 seed，不用无意义占显存 |
| SFT | 8 张 learner（DDP 或 FSDP） | 数据离线完备，训练吞吐可线性扩展 | 留 CPU 做下一批 shard 和小型评测 |
| Reward model/DPO | 4--8 张 learner | 模型较小可同时跑 2 个独立 seed（4+4） | 优先提高实验并行度而非单 run 复杂度 |
| GRPO/PPO/RLOO | 4 张 rollout + 4 张 learner 起步 | 解耦采样、引擎评分和更新 | 按 queue depth 在 6+2、4+4、2+6 间动态调整 |
| PUCT/自博弈 | 6 张 batched leaf inference + 2 张 learner | 搜索 actor 通常比 learner 更易供不满 | 每轮留 CPU arena；需要独立 GPU 评测时改 5+2+1 |
| 多棋种联合 | 4 张 rollout + 4 张 FSDP learner | 兼顾不同棋种 bucket 和在线 replay | 每 5k step 切 1 张短时跑小 arena |
| 正式评测 | 1--4 张推理，CPU 引擎池 | 评测要求固定预算，更多卡只加并发不应改变单局强度 | 未用卡释放给下一 seed，不能计入本实验 GPUh |

### 12.4 并行实现细节

#### SFT/Reward learner

- 7B LoRA：优先 DDP，每卡独立 batch；若 context 4K/全参放不下，启用 FSDP2 `FULL_SHARD` 或 ZeRO-3。
- 14B 全参：8 卡 FSDP/ZeRO-3，必要时 2-way TP；PP 只在 profile 显示单层显存仍不够时用。
- `bf16=True`、gradient checkpointing、packed sequence、异步 prefetch；每 rank 记录 forward/backward/all-reduce/data wait。

#### Rollout/搜索

- 每张 inference GPU 常驻一个 vLLM/SGLang/Transformers worker，批量处理同一棋种/长度 bucket；动作输出采用 JSON grammar 或 candidate id。
- 引擎 worker 在 CPU 进程池，UCI/GTP 进程常驻；GPU 只接收 leaf batch，不为每个叶节点单独 forward。
- replay 写入本地 NVMe shard，learner 顺序预取；队列 backpressure 防止内存无限增长。

#### 可执行的 FSDP/ZeRO 起始配置（实现后）

```yaml
# configs/distributed/a800_8x.yaml
world_size: 8
precision: bf16
distributed:
  primary: fsdp2
  sharding_strategy: full_shard
  auto_wrap: transformer_block
  backward_prefetch: backward_pre
  forward_prefetch: true
  use_orig_params: true
  activation_checkpointing: true
  cpu_offload: false
  sync_module_states: true
checkpoint:
  format: torch_distributed_checkpoint
  save_every_steps: 500
  async_save: true
  keep_last: 3
fallback_deepspeed:
  zero_stage: 3
  overlap_comm: true
  contiguous_gradients: true
  reduce_bucket_size: auto
  stage3_prefetch_bucket_size: auto
  offload_optimizer: false
  offload_param: false
```

默认关闭 CPU offload，因为 A800 80GB + FSDP 足以覆盖 7B/14B 的多数 LoRA/全参配置；只有实测 OOM 且减 batch/checkpointing 无法满足目标时才开启。先用 100 step profile 对比 DDP、FSDP2 和 ZeRO-3，再固定一种方案跑正式 seed，避免在训练中途改变数值路径。

### 12.5 吞吐和时间估算

以 7B、4K context、BF16、有效 global batch 512 为例：

| 阶段 | 假设吞吐 | 1B token 估算 | 8B token 估算 |
|---|---:|---:|---:|
| 4090 LoRA | 2k--8k tok/s（整机） | 35--140h | 12--47 天 |
| 2×A800 LoRA | 15k--35k tok/s | 8--19h | 2.5--6 天 |
| 8×A800 DDP/FSDP | 60k--180k tok/s | 1.5--4.6h | 12--37h |

这些是数量级预算；FlashAttention、packing、序列长度、通信和 tokenizer 会改变 2 倍以上。引擎自博弈通常不是 token throughput 瓶颈：若每动作 250ms 且每局 80 ply，CPU teacher 需要按 actor 数量扩展；用 `engine_calls/s` 和 queue depth 决定加卡，而非显存余量。

建议验收目标：learner GPU utilization 80%--95%、inference 70%--95%、data wait <10%、显存峰值 60%--90%、8 卡 scaling efficiency ≥70%。达不到时优先查数据解压、CPU 规则、UCI/GTP 串行、padding 和 all-reduce，不盲目扩大网络。

### 12.6 弹性训练与故障恢复

- 每个 shard、checkpoint、manifest 使用临时文件写完后原子 rename；对象存储/NVMe 采用 checksum。
- 保存 global step、epoch、sampler state、RNG（Python/NumPy/Torch/CUDA）、optimizer/scheduler、engine version 和 replay manifest。
- rank 失败时由 launcher/Slurm/Ray 重启；从最近完整 checkpoint 恢复，不从半写文件恢复。
- actor 可无状态重启；episode seed 和 shard offset 保存在 manifest，避免重复或不可审计数据。
- NCCL timeout、OOM、engine crash、NaN 都写结构化 error event；连续三次失败自动降 batch/关闭 compile 后再重试。
- 训练候选和线上 best 分离；恢复过程不得触碰现有服务 PID、端口或 tunnel。

### 12.7 全参、LoRA、QLoRA 和冻结层取舍

| 方案 | 优点 | 缺点 | 本项目用途 |
|---|---|---|---|
| 全参 BF16 | 最大适应能力、可研究表示变化 | 成本高、灾难性遗忘和恢复复杂 | 8 卡最终 ablation/主结果 |
| LoRA rank 32/64 | 快、可按棋种独立回滚、适合迁移 | 上限可能受限，adapter 组合需管理 | 4090/2 卡主线和多棋种 adapter |
| QLoRA 4-bit NF4 | 24GB 卡可跑 3B/7B、小成本 | 量化误差，value/长上下文稳定性需验证 | 4090 smoke、格式/RL 原型 |
| 冻结底层、解冻上层 | 保留通用语言，减少遗忘 | 新棋种结构差异可能适配不足 | C4 新尺寸少样本 |

## 13. 当前 4090 与 2×A800 过渡方案

### 13.1 4090（当前可做）

- 运行规则、codec、state hash、教师缓存和 arena；不做 7B 全参。
- Qwen 1.5B/3B QLoRA 或小模型，2K context，K=8 GRPO smoke。
- Stockfish/Pikafish/Rapfi/KataGo worker 用 CPU；GPU 只做 batched policy/value。
- 目标是 100k--1M 数据、400 局 arena、三 seed 可复现，而不是“显存占满”。
- 网站线上推理默认 CPU 或独立 GPU；训练显式 `CUDA_VISIBLE_DEVICES=0`，不重启现有服务。

### 13.2 2×A800（第一轮正式）

推荐 GPU0 learner、GPU1 rollout/search；CPU 运行 16--32 个规则/引擎 actor。先让 queue 饱和，再切 2 卡 DDP/FSDP。起始参数：

```yaml
model: Qwen2.5-3B-Instruct
max_seq_len: 2048
precision: bf16
gradient_checkpointing: true
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
global_batch_sequences: 64
lora_r: 64
lora_alpha: 128
engine_workers: 16
rollout_candidates: 8
replay_shard_mb: 512
```

完成定义：数据等待 <10%、单卡/双卡结果差异可解释、checkpoint 跨 4090/A800 可恢复、固定 arena 有显著但可重复的收益。

### 13.3 现有服务隔离

本计划不执行任何服务重启。后续实施时训练 runner 必须：

- 通过独立 shell/作业调度器设置 `CUDA_VISIBLE_DEVICES`；
- 线上 `LLMDB_INFER_DEVICE=cpu` 或分配未用于训练的 GPU；
- 不覆盖当前 `engines/zzh/<mode>.pt`，只写版本化 candidate；
- 通过原子 `best.json`/manifest watcher 切换，失败回滚；
- 保留现有域名、端口、Web PID 和 tunnel 生命周期。

## 14. 评测、消融与发布门槛

### 14.1 指标矩阵

| 维度 | 指标 | 起始门槛/报告方式 |
|---|---|---|
| 规则 | legal move rate、parser error、state hash、fallback | 合法率 ≥99.9%；关键规则题 100% |
| 国际象棋/中国象棋棋力 | 固定 nodes/time Elo、WDL、engine regret、top-k agreement | 每棋种 ≥400 局 smoke；正式 1k--10k 局，双方换色 |
| 围棋 | winrate、score diff、ownership KL、pass/ko 错误 | 9/13/19 分开报告，规则/贴目固定 |
| 五子棋 | 胜率、必防/活三/冲四准确率、平均 ply | 15/19 分开报告；无禁手 rule_set 明确 |
| 战术 | 将杀、残局、死活、劫、连五 | 每棋种每类 ≥500 题；报告置信区间 |
| 迁移 | 新尺寸/未见棋种合法率、达到目标的样本数 | 与 scratch baseline 比少样本效率 |
| 解释 | action/rationale 一致、claim 正确、反事实一致 | 解释错误不改变动作；独立人工抽样 |
| 信息安全 | hidden-state probe、跨真身稳定性 | probe 不高于随机基线；失败不发布 |
| 系统 | p50/p95 延迟、tokens/s、engine calls/s、GPU util、成本/步 | 与搜索预算绑定，不只报显存 |

### 14.2 Arena 与 SPRT

每个 candidate 对：当前 best、规则搜索、外部主教师；固定开局/随机种子、双方换色、相同时间/nodes、独立 worker。每棋种至少 400 局 smoke，正式按方差扩到 1,000--10,000 局。采用 SPRT 或 bootstrap 95% CI；只有“相对 best 不显著退化且至少一项目标提升”才更新 best。

记录：模型 hash、引擎 binary/network hash、线程/Hash、节点/时间、开局、随机种子、动作序列、终局、耗时和异常。候选不能自己选择评测对手或预算。

### 14.3 消融表

最小论文消融：

| 实验 | 去掉的组件 | 目的 |
|---|---|---|
| A | 独立棋种网络 | 测共享 trunk/迁移收益 |
| B | Game/rule/size token | 测显式条件化必要性 |
| C | MultiPV soft target → top-1 | 测分布标签收益 |
| D | 无 engine reward | 测引擎验证贡献 |
| E | DPO/PPO/RLOO vs GRPO | 测后训练算法 |
| F | 无 legal shield | 仅作失败对照，不可发布 |
| G | 无解释忠实性奖励 | 测解释与棋力的关系 |
| H | oracle hidden state vs public-only | 测信息泄漏和真实泛化 |
| I | 无 replay/regression | 测灾难性遗忘 |
| J | 4/4 vs 6/2 GPU 配额 | 测 actor/learner 资源效率 |
| K | latent adapter graft vs feature concat/LoRA/shared trunk | 把“Latent Graft”作为本项目自定义表示嫁接假设测试，而非冒充已有论文 |

每个关键消融至少 3 seed；报告均值、标准差和计算成本。

### 14.4 发布门槛与回滚

```text
规则 gate → 数据/manifest gate → 固定题库 gate
  → candidate-vs-best arena → 许可证/安全 gate
  → 原子 best.json → 线上 smoke → 可回滚
```

任何 gate 失败都保留 candidate 供分析，但不覆盖线上 best。线上每步记录模型版本、合法 fallback、延迟和错误率。

## 15. 训练产出、目录与模型卡

### 15.1 预期产出

- 可加载 checkpoint：LLM base revision、adapter/全参权重、policy/value/score/ownership heads；
- immutable checkpoint、`best.json`、SHA256 和完整 run manifest；
- 数据 shard、schema、来源/许可证和生成脚本；
- SwanLab 曲线、JSONL 事件、TensorBoard/WandB 导出（若启用）；
- 规则、棋题、arena、Elo/SPRT、解释和信息泄漏报告；
- 消融表、失败局面可视化、搜索 PV/ownership 图；
- 一键复现脚本、环境 lockfile、模型卡和数据卡；
- 服务接入说明、模型版本热切换和回滚记录。

### 15.2 建议目录（计划新增）

```text
configs/
  game_ir.yaml model/qwen25_3b.yaml train/sft.yaml train/grpo.yaml
train/
  game_ir/ codecs/ teachers/ actors/ replay/ learner/ search/ eval/
data/
  raw/ standardized/ shards/ manifests/
models/
  candidates/<run-id>/ best/<game>/
eval/runs/<run-id>/
  arena.jsonl metrics.json report.md plots/
runs/<run-id>/
  config.yaml env.txt git.txt engine-notices.json swanlab/
engines/THIRD_PARTY_NOTICES.md
model_cards/<model-id>.md
```

### 15.3 Manifest 最小字段

```json
{
  "run_id": "2026...",
  "git_commit": "...",
  "base_model": {"name": "Qwen...", "revision": "...", "sha256": "..."},
  "games": ["xiangqi", "chess", "go19", "gomoku15"],
  "rule_versions": {"xiangqi": "...", "go": "..."},
  "engine_versions": {"stockfish": "...", "katago": "..."},
  "data_manifest_sha256": "...",
  "seed": 20260914,
  "hardware": {"gpu": [], "cuda": "...", "nccl": "..."},
  "parallel": {"strategy": "fsdp", "world_size": 8},
  "hyperparameters": {},
  "metrics": {},
  "license_ids": [],
  "checkpoint_sha256": "..."
}
```

### 15.4 模型卡必须说明

用途、支持棋种/规则/尺寸、训练数据来源和许可证、教师引擎和预算、是否使用隐藏信息、已知棋力和失败模式、合法 shield 要求、延迟/硬件、偏见/安全风险、不可用于的场景、复现命令和版本 hash。

## 16. 里程碑与算力预算

### 16.1 90 天里程碑

| 周次 | 阶段 | 可执行项 | 退出条件 |
|---|---|---|---|
| 1 | P0 | Game IR、codec、state hash、原子保存、checkpoint 合法测试 | 13 个 baseline 可回放且可恢复 |
| 2--3 | P1 | 按局 train/val、早停、teacher.py 接入、UCI MultiPV | 日志含 val loss 和真实教师调用 |
| 4--6 | P2 | Stockfish/Pikafish/Rapfi worker、KataGo 接口、100k/棋种 shard | 数据可重建、许可证和 hash 齐全 |
| 7--10 | P3 | batched PUCT/Gumbel 原型、candidate/best、400 局 arena | 固定预算结果可重复，未过 gate 不发布 |
| 11--12 | P4/P5 起步 | IS-MCTS 安全测试、4090 actor/learner profile、2×A800 smoke | 无 hidden leakage，data wait 可量化 |
| 之后 | P5/P6 | 8 卡扩展、SFT/DPO/GRPO、跨棋种迁移和解释消融 | 以研究问题和报告为准，不以日历强行上线 |

### 16.2 GPU/CPU/存储预算

| 工作包 | 4090 GPUh | 2×A800 GPUh | 8×A800 GPUh | CPU/存储 |
|---|---:|---:|---:|---|
| P0/P1 工程和规则 | 20--60 | 10--30 | 0--16 | 64--128 CPUh；20GB |
| 教师蒸馏 100k/棋种 | 50--150 | 30--80 | 16--48 | 500--2,000 CPUh；50--200GB |
| PUCT/replay/arena | 100--300 | 80--200 | 64--160 | 1,000--5,000 CPUh；100--500GB |
| SFT smoke + 3 seeds | 100--300 | 100--300 | 64--192 | 100--500GB |
| GRPO/RL 主实验 | 150--500 | 300--800 | 300--1,200 | 500--3,000 CPUh；200GB--2TB |
| 评测/消融 | 50--150 | 80--240 | 80--320 | 1,000--10,000 CPUh；100--500GB |

正式预算按 GPU-hour 记录；若需要货币预算，用供应商实际 A800 单价乘以表中小时，不在文档中假设租赁价格。引擎调用量、网络文件和存储成本也单独记账。

### 16.3 资源效率指标

每个 run 强制记录：有效 token/s、positions/s、games/hour、engine calls/s、MCTS leaves/s、data wait%、all-reduce%、GPU util、显存峰值、每 1 Elo 的 GPUh、每合法动作的 engine cost。显存低不一定是坏事，GPU 空闲也不等于应增加 batch；先定位流水线瓶颈。

## 17. 人员分工与工作流

| 角色 | 责任 | 交付 |
|---|---|---|
| 规则/环境负责人 | `app/game`、Game IR、perft、隐藏信息 oracle | 规则版本、题库、泄漏测试 |
| 引擎/搜索负责人 | UCI/GTP worker、MultiPV、PUCT/IS-MCTS | 引擎 adapter、搜索 benchmark、许可证清单 |
| LLM/后训练负责人 | SFT、RM、DPO/GRPO/PPO/RLOO、adapter | 配置、checkpoint、训练曲线、消融 |
| 分布式/平台负责人 | FSDP/ZeRO、actor-learner、数据 shard、故障恢复 | 吞吐 profile、恢复演练、资源隔离 |
| 评测/复现负责人 | arena、SPRT/Elo、解释与迁移指标 | 独立报告、固定 seeds、模型/数据卡 |
| 产品/服务负责人 | `app/ai` 缓存、热切换、线上监控 | 不重启服务的 candidate 发布/回滚 |

每个 PR/实验（未来开发阶段）必须附：配置、manifest、测试结果、指标 JSON、失败样本和是否改变线上默认模型的声明。研究 run 与服务发布 run 分开审批。

## 18. 风险、监控与应对

| 风险 | 早期信号 | 应对与止损 |
|---|---|---|
| 规则错误 | perft/题库失败、非法 fallback 上升 | 规则 oracle 一票否决；环境版本 pin；回放差分 |
| 多棋种负迁移 | 某棋种 val/Elo/合法率下降 | balanced sampler、独立 adapter、旧 replay、冻结 trunk、回滚 |
| 奖励黑客 | 高 reward 但 engine regret/胜率下降；重复 pass/循环 | 独立 evaluator、hard constraint、双教师、人工抽检、成本惩罚 |
| 灾难性遗忘 | 旧棋种回归超过 30 Elo 或合法率 -0.1pp | frozen best、每 1k step 回归、KL/EWC 消融、分棋种 adapter |
| 隐藏信息泄漏 | probe 能恢复真身、换 seed 性能骤降 | public-only schema、hidden hash 不入 prompt、IS-MCTS 聚合、失败不发布 |
| 通信瓶颈 | all-reduce 占比高、8 卡 scaling <70% | DDP/FSDP profile、bucket、拓扑/NUMA 绑定、调整 4/4 或 6/2 |
| CPU/引擎瓶颈 | GPU util 低、engine queue 空/满、data wait >10% | 常驻 worker、批量 leaf、增加 actor、缓存 PV、规则环境向量化 |
| 评测偏差 | 开局依赖、单引擎优势、seed 方差大 | 双方换色、多开局、三 seed、多教师、SPRT/CI |
| 过拟合小数据 | train loss 降而 val/arena 不动 | 最小局面数、按局切分、早停、去重、hard-case |
| LLM 格式/幻觉 | parser error、解释声称不存在威胁 | grammar/candidate id、evidence verifier、动作与解释解耦 |
| checkpoint 损坏 | 训练中断后 `.pt` 无法加载 | tmp+atomic rename、checksum、保留上一 best、恢复演练 |
| 线上资源争抢 | Web 延迟、OOM、引擎超时 | `CUDA_VISIBLE_DEVICES`/CPU 隔离、队列限流、训练不碰服务 PID |
| 许可证/来源不清 | 引擎或棋谱无 notice | `THIRD_PARTY_NOTICES.md`、binary/network hash、发布前合规 gate |
| 模型安全/滥用 | 自然语言指令覆盖规则、越权工具调用 | 结构化工具 schema、白名单、服务端再次校验和审计 |

## 19. 可复现清单与验收命令

### 19.1 当前仓库（只读验证）

以下是当前已有入口；新计划中的 `teacher_runner`、`learner`、`eval.arena` 在实现前不能直接声称可用：

```bash
cd /data/zhangzuhao/lab/xiangqi-arena
python -m unittest discover -s tests -v
python -m train.loop --mode xiangqi --hours 0.1 --batch-size 512 --play-batch 32
python -m train.variant_loop --mode chess --hours 0.1 --games 128 --batch-size 256
```

正式训练前应另建作业环境，不要在现有公网服务所在 shell 里覆盖环境变量或杀进程。

### 19.2 计划新增入口（实现后才可运行）

```bash
# 数据/教师
python -m train.teachers.stockfish --game chess --multipv 4 --positions 100000
python -m train.replay.validate --manifest data/manifests/chess.json

# SFT / RL
torchrun --nproc_per_node=8 -m train.learner.sft --config configs/train/sft.yaml
torchrun --nproc_per_node=8 -m train.learner.grpo --config configs/train/grpo.yaml

# 评测和发布
python -m eval.arena --game chess --candidate models/candidate.pt --best models/best.pt --games 400
python -m eval.report --run runs/<run-id>
python -m train.registry.promote --candidate models/candidate --gate eval/runs/<run-id>/gate.json
```

### 19.3 每次 run 必须通过的清单

- [ ] `git commit`、环境、模型、tokenizer、引擎和网络文件 hash 已记录；
- [ ] Game IR schema、rule_set、codec、board size 和 state hash 可重算；
- [ ] train/val/test 按 episode/hash 隔离；
- [ ] 所有动作过 grammar + legal mask + `apply(validate=True)`；
- [ ] hidden information 数据没有真身/seed 泄漏；
- [ ] engine budget、线程、Hash、MultiPV、规则/贴目已固定；
- [ ] checkpoint 可从中断恢复，旧 best 可回滚；
- [ ] 每棋种合法率、题库、arena、Elo/WDL 和解释指标齐全；
- [ ] 训练/线上设备和进程隔离；
- [ ] 引擎和数据许可证、来源、notice 齐全；
- [ ] 结果能用一条命令重跑或明确记录未能重跑的原因。

### 19.4 当前文档变更验收

本次只新增本文档。提交前仅做只读检查：

```bash
git diff --check
wc -l docs/MULTI_GAME_LLM_RESEARCH_PROJECT_PLAN.md
grep -n '^## ' docs/MULTI_GAME_LLM_RESEARCH_PROJECT_PLAN.md
```

不执行 `git commit`、`git push`、PR、服务重启或 tunnel 变更。

## 20. 开放问题与决策记录

1. **A800 拓扑**：拿到目标机器后先确认 SXM/NVLink、NUMA 和 IB；在此之前所有 scaling 数字都是区间。
2. **LLM 基座最终 revision**：先锁 Qwen2.5-3B/7B 的具体 revision 和许可证，再比较 Llama/DeepSeek；不把“模型系列名”当可复现实验配置。
3. **围棋正式规则**：当前 `GoGame` 是中国数子、6.5 贴目、双停计分；KataGo 的规则配置必须与其一致，日韩规则另建 rule_set。
4. **五子棋禁手**：当前为 15/19 路无禁手；Renju/有禁手必须新增环境和题库，不能改写旧 checkpoint 语义。
5. **Latent Graft 引用**：截至 2026-09-14 尚未找到可核验论文或代码；收到原始 DOI/URL 后再写正式 related work。
6. **MyGO 引用**：当前可核验的 `zjukg/MyGO` 不是围棋引擎；若用户指向另一个仓库，须补链接并重新核对许可证和实验。
7. **线上模型切换**：现有服务能扫描新 `.pt`，但正式 candidate/best watcher、缓存和原子 registry 属于 P0/P3 后续实现，不在本次文档变更中完成。
8. **训练完成判据**：以固定预算 arena、合法率、迁移和解释指标为主，loss/显存/utilization 只作诊断。

## 21. 参考资料

以下链接用于设计和复现，具体版本、许可证和可用性以各项目当前仓库/模型卡为准：

### 棋类搜索与环境

- Silver et al., **Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero)**, arXiv:1712.01815, <https://arxiv.org/abs/1712.01815>
- Schrittwieser et al., **Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero)**, arXiv:1911.08265, <https://arxiv.org/abs/1911.08265>
- Danihelka et al., **Policy Improvement by Planning with Gumbel**（Gumbel MuZero）, arXiv:2102.11730, <https://arxiv.org/abs/2102.11730>
- Wu, **Accelerating Self-Play Learning in Go**, KataGo, arXiv:1902.10565, <https://arxiv.org/abs/1902.10565>
- OpenSpiel: <https://github.com/google-deepmind/open_spiel>
- MiniZero: <https://github.com/rlglab/minizero>
- Stockfish: <https://github.com/official-stockfish/Stockfish>
- Lc0: <https://github.com/LeelaChessZero/lc0>
- Pikafish: <https://github.com/official-pikafish/Pikafish>
- Fairy-Stockfish: <https://github.com/fairy-stockfish/Fairy-Stockfish>
- ElephantEye: <https://github.com/xqbase/eleeye>
- KataGo: <https://github.com/lightvector/KataGo>
- Rapfi: <https://github.com/dhbloo/rapfi>

### 棋类 LLM、搜索指导与后训练

- Feng et al., **ChessGPT: Bridging Policy Learning and Language Modeling**, arXiv:2306.09200, <https://arxiv.org/abs/2306.09200>；代码：<https://github.com/waterhorse1/ChessGPT>
- **TS-LLM: AlphaZero-like Tree-Search can Guide Large Language Model Decoding and Training**, arXiv:2309.17179。
- **Amortized Planning and ChessBench**，arXiv:2402.04494, <https://arxiv.org/abs/2402.04494>。
- **Can Large Language Models Play Games?**, arXiv:2403.05632, <https://arxiv.org/abs/2403.05632>。
- **Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models**, arXiv:2403.15498。
- **Human-aligned Chess with a Bit of Search**, arXiv:2410.03893。
- **Maia-2**, arXiv:2409.20553。
- **POAD**, arXiv:2405.15821。
- Wang et al., **Explore the Reasoning Capability of LLMs in the Chess Testbed (MATE)**, arXiv:2411.06655（约 1M 国际象棋局面及策略/战术解释，可作解释 SFT 对照）。
- Guo et al., **Mastering Board Games by External and Internal Planning with Language Models**, arXiv:2412.12119（外部/内部规划相关对照，采用前复核具体实验协议）。
- Zhang et al., **Complete Chess Games Enable LLM Become A Chess Master**, NAACL 2025 Short Papers, arXiv:2501.17186, <https://aclanthology.org/2025.naacl-short.1/>。
- Hwang et al., **Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess (Chess-R1)**, arXiv:2507.00726, <https://arxiv.org/abs/2507.00726>；代码：<https://github.com/krafton-ai/Chess-R1>。
- Chen et al., **Xiangqi-R1: Enhancing Spatial Strategic Reasoning in LLMs for Chinese Chess via Reinforcement Learning**, arXiv:2507.12215, <https://arxiv.org/abs/2507.12215>；代码：<https://github.com/MINE-USTC/Xiangqi-R1>（截至审计未确认明确开源许可证）。
- Ruoss et al., **Amortized Planning with Large-Scale Transformers: A Case Study on Chess**, NeurIPS 2024, arXiv:2402.04494, <https://github.com/google-deepmind/searchless_chess>。
- **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**, arXiv:2402.03300（GRPO 相关背景）。
- **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning**, arXiv:2501.12948。
- AlphaViT: **A flexible game-playing AI for multiple games and variable board sizes**, arXiv:2408.13871, <https://arxiv.org/abs/2408.13871>；代码：<https://github.com/KazuhisaFujita/AlphaViT>。
- `zjukg/MyGO`（需注意其可核验版本是知识图谱项目）：<https://github.com/zjukg/MyGO>。

### 训练与系统

- Hugging Face Transformers/TRL/PEFT/Accelerate：<https://github.com/huggingface/transformers>、<https://github.com/huggingface/trl>、<https://github.com/huggingface/peft>、<https://github.com/huggingface/accelerate>
- DeepSpeed ZeRO：<https://github.com/microsoft/DeepSpeed>
- OpenRLHF：<https://github.com/OpenRLHF/OpenRLHF>
- verl/HybridFlow：<https://github.com/volcengine/verl>
- vLLM：<https://github.com/vllm-project/vllm>
- SGLang：<https://github.com/sgl-project/sglang>
- FlashAttention：<https://github.com/Dao-AILab/flash-attention>
- SwanLab：<https://github.com/SwanHubX/SwanLab>

> “Latent Graft”在本次审计中未能通过 exact title/DOI/代码核验；本文刻意不补写未经证实的作者、年份或结果。相关工作表应在获得原始引用后更新，并把该更新记录进版本历史。
