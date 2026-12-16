# FunLLM Duel Board · LLMDB

[![LLMDB checks](https://github.com/Zhang-zu-hao/FunLLMDuelBoard/actions/workflows/ci.yml/badge.svg)](https://github.com/Zhang-zu-hao/FunLLMDuelBoard/actions/workflows/ci.yml)
[![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)

**在浏览器里下棋，让两个 AI 对弈，或检查模型为什么走错一步。** 平台支持中国象棋及其变体、国际象棋、围棋和五子棋。默认玩法是揭棋。内置规则和搜索可以在普通电脑上运行，无需下载大模型或安装外部引擎。

<p align="center">
  <img src="images/中国象棋揭棋规则界面.png" width="46%" alt="揭棋规则界面：将帅明放，其余暗子扣放，满盘待翻">
  <img src="images/国际象棋对局界面.png" width="49%" alt="国际象棋对局界面：LLMDB棋语 边下边聊，侧栏走子记录与解说">
</p>

## 快速开始

使用 Python 3.10 及以上版本。下面的命令适用于 Linux 和 macOS，持续集成使用 Python 3.12。

```bash
git clone https://github.com/Zhang-zu-hao/FunLLMDuelBoard.git
cd FunLLMDuelBoard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --host 127.0.0.1 --port 8877 --no-tunnel
```

打开[本机大厅](http://127.0.0.1:8877)，选择人机对弈、双人房间或 AI 对战。服务状态可在 [健康检查](http://127.0.0.1:8877/health) 查看。每次走子后的记录默认保存到 `artifacts/records/`，可配置 `LLMDB_RECORDS_DIR`。

以上命令只监听回环地址。对外开放前请确认网络访问范围，并为权重上传设置 `LLMDB_UPLOAD_TOKEN`。设置后，请求 `POST /api/local-ai` 需携带 `Authorization: Bearer <token>`。只加载来源可信的权重。更多配置见 [环境示例](.env.example) 和 [服务与模型接入](docs/LLMDB.md)。

## 在 CPU 上复算国象战术题

完成上面的安装后，在项目根目录运行。复算读取 256 个局面的已保存排名。无需准备模型、GPU 或 Stockfish。

```bash
python -m eval.chess_replay_sample
python -m eval.chess_agent replay --trace examples/chess/traces.jsonl \
  --strategy sft --puzzle 004JD --html runs/corrected.html
```

打开 `runs/corrected.html` 查看第二候选如何完成一步将杀。换成题号 `005Ep` 可以看到同一方法遗漏排名第三的正确着法。

Stockfish 给出的四个候选覆盖了 250/256 个参考着。LoRA 直选命中 **159/256**，用规则引擎试走最多两次后命中 **180/256**。21 次纠正都来自一步杀。查看[实验设计、数据指纹与 GPU 队列](docs/CHESS_AGENT.md)了解其余战术和基线。

## 玩法

|  顺序 | 模式     | 说明                                 |
| :-: | :----- | :--------------------------------- |
|  1  | **揭棋** | 将帅明放，其余扣放；暗子按开局占位子走，走完翻开           |
|  2  | 中国象棋   | 传统明棋，皮卡鱼引擎                         |
|  3  | 暗棋     | 4×8 翻翻棋：翻子或走一格                     |
|  4  | 侦查象棋   | 暗子可伪装走法，吃暗须猜真身                     |
|  5  | 满洲棋 | 红方一枚「满洲车」兼车/马/炮，以少敌多                    |
|  6  | 霸王棋    | 红方帅+车，每回合两次行动                      |
|  7  | 五虎棋    | 红方五兵仕相帅，兵可连动                       |
|  8  | 国际象棋   | 标准 8×8，含王车易位、升变与和棋判定               |
|  9  | 围棋     | 9/13/19 路，中国数子、提子、禁自杀、全局同形、双停后计分确认 |
|  10 | 五子棋    | 15/19 路，默认无禁手，也支持黑方禁手规则                 |

规则全文与图示在大厅点选玩法时弹出，亦写在 `app/catalog.py`。

## 对战引擎

规则裁判负责校验走法。评测时分别记录模型原始输出、非法走法以及规则兜底，避免把最终走法的合法率当成模型的原始合法率。

| 棋种   | 引擎                                                              | 说明                                                                                        |
| ---- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| 中国象棋 | [Pikafish](https://github.com/official-pikafish/Pikafish)       | UCI 可执行文件及对应的 NNUE 网络 |
| 国际象棋 | [Stockfish](https://github.com/official-stockfish/Stockfish) | 适配操作系统和 CPU 指令集的 UCI 可执行文件 |
| 围棋   | [KataGo](https://github.com/lightvector/KataGo)                 | 准备网络和 OpenCL 或 Eigen 版。无可用 GPU 时优先使用已配置的 CPU 版，再回退变体搜索                           |
| 五子棋  | [Rapfi](https://github.com/dhbloo/rapfi)                        | `pbrain-rapfi-linux-clang-avx512vnni`，Gomocup 协议                                          |

外部引擎和对应网络可通过 [环境变量](.env.example) 指定。大模型可以使用本地模型、LoRA 适配器或兼容 OpenAI 的服务。棋语模型支持标准中国象棋、国际象棋、围棋和五子棋。

## 模型权重

使用本地 `.pt` 需要另装 PyTorch。只安装 Web 依赖时可使用内置搜索。新训练的策略网络默认放在 [engines/policy_net](engines/policy_net)。未指定目录时也会读取 [engines/zzh](engines/zzh) 内的 13 个历史权重。旧的 `pt:zzh/` 标识仍可用。自定义目录请设置 `LLMDB_POLICY_NET_DIR`。更多变化见[命名与迁移](docs/NAMING_MIGRATION.md)。

| Release | 权重 | 基座 |
|---|---|---|
| [llm-weights-v1](https://github.com/Zhang-zu-hao/FunLLMDuelBoard/releases/tag/llm-weights-v1) | LLMDB棋语（四棋边下边聊）、play-sft 国象/五子棋 | Qwen/Qwen2.5-7B-Instruct |
| [gomoku-llm-weights-v1](https://github.com/Zhang-zu-hao/FunLLMDuelBoard/releases/tag/gomoku-llm-weights-v1) | 五子棋独立实验 SFT + DPO | Qwen/Qwen3-8B |

在对应版本页下载适配器和校验清单。先按发布说明核验，再将棋语模型解压到 默认目录 `artifacts/models/best/board-llm`，或设置 `LLMDB_BOARD_LLM_ADAPTER` 指向适配器目录。基座模型须另行准备。用 `BOARD_LLM_MODEL` 指定棋语基座，用 `LLMDB_BASE_LLM_MODEL` 指定未微调的对弈模型。旧版 play-sft 国象权重只训练过两步，供检查流程使用。

## 训练与实验

- [策略网络与自对弈](train/README.md)介绍策略学习和规则搜索教师。
- [四棋联合训练](docs/FOUR_GAMES.md)与[走法微调](docs/PLAY_SFT.md)使用统一的 [Game IR](train/game_ir)。[数据来源](docs/DATASETS.md)列出早期混合样本。
- [五子棋语言模型实验](experiments/gomoku_language)独立准备数据、训练和评测。在该目录执行 `python -m gomoku_language.pipeline --check` 可核对入口。
- [整局奖励配置](configs/train/grpo_episode.yaml)供 GRPO 实验使用，需单独准备训练环境。

## 盘面接地实验

棋盘编码器负责比较合法走法。语言模型根据棋盘表征、候选走法和规则事件生成解说。揭棋测试还会置换暗子的真实身份，检查模型看到的公开信息是否一致。

| 实验 | 已核对的结果 | 仍需验证 |
| --- | --- | --- |
| 揭棋 | 在 1,006 个局面中，教师首选命中率从 22.96% 提至 28.53% | 32k 版对 8k 版 10 胜 1 和 10 负，另有 3 局截断 |
| 九路围棋 | 在 304 个局面中，教师首选命中率从 13.49% 提至 18.09% | 22 胜 2 负来自对旧模型的内部对战 |

四个棋种首轮对外部引擎的 96 局初筛合计 95 负、1 局引擎异常。详细方法见[训练与棋力评测](docs/BOARD_GROUNDED_ROADMAP.md)、[象棋到揭棋的迁移实验](docs/GROUNDED_TRANSFER_EXPERIMENT.md)与[国象模型接入](docs/QUEEN_LOCAL.md)。

### 进行中的扩量实验

[揭棋与九路围棋的对照设计](docs/SCALE_EXPERIMENTS.md)介绍八候选重排、对称增强、新局面采集、GPU 调度和成对开局评测。12 月 16 日这批实验尚未验收。表中的预算和任务清单只描述实验设置。

## 测试

在已激活的虚拟环境中运行。Web 检查会临时启动服务。若 8877 端口被占用，可通过 `CI_PORT` 指定空闲端口。

```bash
python -m pip install -r requirements-test.txt
bash scripts/check_ci.sh web
# 另安装 CPU 版 PyTorch、numpy 和 pyyaml 后运行
bash scripts/check_ci.sh cpu
```

外部引擎集成、跳过条件和 WebSocket 对战见[测试说明](docs/TESTING.md)。第三方模型、引擎和数据分别适用各自的使用条件。

[GPL-3.0-or-later](LICENSE) · [版权声明](NOTICE) · ZZH
