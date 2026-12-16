<div align="center">

# FunLLM Duel Board

**LLMDB · 大模型下棋与强化学习实验平台 — ZZH**

让大模型在中国象棋、国际象棋、围棋与五子棋上「会走、会聊、可训」：统一规则环境 + 多引擎对战 + LLM 对弈/SFT/RL 训练管线

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python\&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi\&logoColor=white)](https://fastapi.tiangolo.com/)

GitHub [FunLLMDuelBoard](https://github.com/Zhang-zu-hao/FunLLMDuelBoard) · 缩写 **LLMDB** · 默认玩法 **揭棋**

[功能](#功能) · [玩法](#玩法) · [快速开始](#快速开始) · [AI](#ai-难度与对战) · [训练](#训练) · [研究方向](#研究方向llm--rl) · [许可证](#许可证)

</div>

***

## 简介

LLMDB（FunLLM Duel Board）是一个面向**大模型下棋**研究的一体化实验平台：浏览器即开即玩，后端把 **规则裁判、强引擎、LLM 对弈、SFT/RL 训练管线** 接在同一套 Game IR 上，保证「模型输出」与「系统兜底后合法走法」可分别评测。

- **大模型对弈**：未微调基础模型（Qwen2.5-7B / Qwen3.8-27B 等）或 OpenAI 兼容服务直接下棋；服务端规则引擎校验并兜底非法着法
- **棋语 LoRA**：Qwen2.5-7B 边下边聊 SFT 模型「LLMDB棋语」，输出统一 JSON（合法走法 + 中文解说）
- **强引擎基线与教师**：Pikafish（中国象棋/揭棋）、Stockfish（国际象棋）、KataGo（围棋）、Rapfi（五子棋）+ 自训练残差网络，可对战、可出教师标签
- **训练与 RL**：GPU 自对弈 + AMP 残差策略/价值网络；LLM 侧 SFT 双卡/八卡 DDP 管线，`train/learner/grpo.py` 为基于引擎奖励的 GRPO 强化学习原型
- **不完全信息变体**：[揭棋](https://image.qqchess.qq.com/test_160324/activity/html/jieqiguize.html) 暗子不能丢给标准象棋引擎，项目内置专用规则树（negamax / 迭代加深 / 静态搜索），高强度档叠加皮卡鱼开局提示

## 界面预览

<p align="center">
  <img src="images/中国象棋揭棋规则界面.png" width="46%" alt="揭棋规则界面：将帅明放，其余暗子扣放，满盘待翻">
  <img src="images/国际象棋对局界面.png" width="49%" alt="国际象棋对局界面：LLMDB棋语 边下边聊，侧栏走子记录与解说">
</p>

<p align="center">
左：默认玩法<strong>揭棋</strong>开局（将/帅明放，其余 30 子扣放待翻）；右：<strong>国际象棋</strong>人机对局，LLMDB棋语同步给出走法与中文解说。
</p>

## 功能

- **四类棋种**：中国象棋（含揭棋、暗棋、侦查、满洲、霸王、五虎等变体）、国际象棋、围棋、五子棋
- **人机 / AI 对战 / 在线房间**：每种模式都可让两个本地引擎互斗；也可上传自己的 `.pt`
- **可插拔 AI**：皮卡鱼 UCI、变体规则搜索、启发式、自训练权重、HTTP 自定义模型、基础大模型、棋语 LoRA
- **LLMDB棋语**：Qwen LoRA，在中国象棋 / 国际象棋 / 围棋 / 五子棋边下边聊（见 [`train/README.md`](train/README.md)）
- **基础大模型对弈**：直接加载未做棋类微调的 HuggingFace 模型或 OpenAI 兼容推理服务；非法着法自动从合法列表兜底
- **研究可复现**：统一 Game IR、对局逐回合 JSON 落盘、引擎 regret / raw 合法率 / arena 评测脚本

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
|  10 | 五子棋    | 15/19 路，无禁手，连成五子即胜                 |

规则全文与图示在大厅点选玩法时弹出，亦写在 `app/catalog.py`。

## 快速开始

需要 **Python 3.10+**。

```bash
git clone https://github.com/Zhang-zu-hao/FunLLMDuelBoard.git
cd FunLLMDuelBoard

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py --host 127.0.0.1 --port 8877 --no-tunnel
```

用浏览器打开 [本机对弈大厅](http://127.0.0.1:8877)。上述命令仅监听本机。

- **局域网 / 本机**：`http://127.0.0.1:8877` 或 `http://<内网IP>:8877`（同网段走内网，更快）
- **公网**：默认开 Cloudflare **临时**隧道（`https://….trycloudflare.com`）。每次重启域名都会变，旧链接会 Error 1033。要固定、更稳的地址，用下面的 Named Tunnel。

同一房间两条入口都能进。只想内网时加 `--no-tunnel`。

| 参数 / 环境变量                                    | 默认        | 说明                                            |
| -------------------------------------------- | --------- | --------------------------------------------- |
| `--host` / `LLMDB_HOST`                 | `0.0.0.0` | 监听地址                                          |
| `--port` / `LLMDB_PORT`                 | `8877`    | 端口                                            |
| `--no-tunnel` / `LLMDB_TUNNEL=off`      | 默认开启公网    | 关掉本进程里的 cloudflared                           |
| `--public-url` / `LLMDB_PUBLIC_URL`     | 空         | 大厅展示的固定公网地址，如 `https://chess.example.com`     |
| `--tunnel-token` / `CLOUDFLARE_TUNNEL_TOKEN` | 空         | Named Tunnel token；有 token 时不再用 trycloudflare |

### 固定公网域名（推荐）

临时 `trycloudflare.com` 不能预约域名。要固定入口需要一个已接入 Cloudflare 的域名，建 **Named Tunnel**：

1. [Cloudflare Zero Trust](https://one.dash.cloudflare.com/) → Networks → Tunnels → Create → Cloudflared，复制 token。
2. Public Hostname：`chess.你的域名` → `http://127.0.0.1:8877`（类型 HTTP）。
3. 启动：

```bash
export CLOUDFLARE_TUNNEL_TOKEN='eyJ...'   # 仪表盘里的 token
export LLMDB_PUBLIC_URL='https://chess.你的域名'
python run.py --port 8877
```

也可把 cloudflared 做成系统服务，本仓库用 `--no-tunnel --public-url https://chess.你的域名` 只负责 Web。校园若已有公网 IP / 反代，同样设 `LLMDB_PUBLIC_URL`，不必再开临时隧道。

本地配置示例见 [.env.example](.env.example)。对局记录和实验产物默认写入 `artifacts/`，可通过 `LLMDB_EXP` 指向独立磁盘。

## 开源引擎

自动对局优先用下面这些开源引擎。二进制和权重放在 `$LLMDB_EXT_ENGINES/`，不进仓库。找不到或起不来时，回退内置变体搜索或启发式。

| 棋种   | 引擎                                                              | 说明                                                                                        |
| ---- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| 中国象棋 | [Pikafish](https://github.com/official-pikafish/Pikafish)       | 本机 glibc 2.35 跑不了官方包，使用按该环境编译的 `pikafish-src/src/pikafish` 和 2026-09-06 的 `pikafish.nnue` |
| 国际象棋 | [Stockfish 19](https://github.com/official-stockfish/Stockfish) | `stockfish/stockfish-linux-x86-64-universal`                                              |
| 围棋   | [KataGo](https://github.com/lightvector/KataGo)                 | OpenCL 版加 `kata1-b18.bin.gz`。只有完全空闲的 GPU 才会启动，避免挤占别人的卡；否则回退变体搜索                           |
| 五子棋  | [Rapfi](https://github.com/dhbloo/rapfi)                        | `pbrain-rapfi-linux-clang-avx512vnni`，Gomocup 协议                                          |

对应环境变量：`PIKAFISH_BIN`、`PIKAFISH_NNUE`、`STOCKFISH_BIN`、`KATAGO_BIN`、`KATAGO_MODEL`、`KATAGO_EIGEN_BIN`、`RAPFI_BIN`。

模型权重（棋语 LoRA、基础大模型、自训练 `.pt`）只在选中该引擎后加载。`LLMDB_GPU_DEVICE` 未设置时，只会用**没有其他计算进程**的 GPU；两张卡都在忙时用 CPU。

## AI 难度与对战

对局侧栏会显示当前引擎名称与关键参数。

| 档位      | 揭棋                                    | 中国象棋       | 其他变体  |
| ------- | ------------------------------------- | ---------- | ----- |
| 1–3     | 浅层 minimax                            | 皮卡鱼浅层      | 浅层规则树 |
| 4–6     | 皮卡鱼开局提示 + 揭棋搜索（不看暗子真身）                | 皮卡鱼轻量 NNUE | 标准搜索  |
| 7–9     | 皮卡鱼提示 + 揭棋全量搜索                        | 皮卡鱼标准深度    | 深度搜索  |
| 10      | 最长思考                                  | 皮卡鱼极限      | 最长思考  |
| **自训练** | 加载 `engines/zzh/<mode>.pt`；失败则回退 10 级 | 同左         | 同左    |

大厅 **AI 对战**：为红、黑分别选择引擎（皮卡鱼 / 启发式 / 变体搜索 / 自训练 / LLMDB棋语 / 基础大模型 / 你上传的本地权重）和难度。也可在对局席位下拉框中途换引擎。

### 直接和未做棋类微调的基础模型下棋

大厅选择 **基础大模型（未微调）** 即可使用。模型只接收统一 Game IR 和当前合法着法列表，不加载
`board-llm` 的 LoRA adapter；服务端规则环境仍是最终裁判，模型输出非法着法时自动从合法列表兜底。

默认本地模型路径为：

```text
artifacts/models/base/Qwen2.5-7B-Instruct
```

也可以连接 OpenAI 兼容的 `/chat/completions` 服务：

```bash
export LLMDB_BASE_LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLMDB_BASE_LLM_API_MODEL=Qwen2.5-7B-Instruct
export LLMDB_BASE_LLM_API_KEY=       # 可选
```

选中基础大模型后才加载权重。有空闲 GPU 时加载到那张卡，否则用 CPU：

```bash
export LLMDB_BASE_LLM_MODEL=/path/to/base-model
export LLMDB_BASE_LLM_DEVICE=cuda:0
```

「选择本地 AI」会把 `.pt` 存到 `engines/local/`（不入库）。自训练权重体积较小，随仓库发布。

已下载的 Qwen3.8-27B（`artifacts/models/base/Qwen3.8-27B`）是 `Qwen3_5ForConditionalGeneration` 视觉语言包装，不是普通 CausalLM。基础对弈会按这个结构加载，并关闭思考模式，否则生成额度会被 `<think>` 占满、着法 JSON 出不来。空闲卡示例：

```bash
CUDA_VISIBLE_DEVICES=1 LLMDB_BASE_LLM_MODEL=artifacts/models/base/Qwen3.8-27B \
  LLMDB_BASE_LLM_DEVICE=cuda:0 LLMDB_BASE_LLM_PRELOAD=1 \
  LLMDB_BOARD_LLM_PRELOAD=0 bash scripts/serve_base_llm.sh
```

不占 GPU 的检查：

```bash
CUDA_VISIBLE_DEVICES="" LLMDB_BOARD_LLM_PRELOAD=0 LLMDB_BASE_LLM_PRELOAD=0 \
  python -m unittest discover -s tests -q
```

### 对局记录

每走一步、认输或重开一局，服务会把当前局面写成一个 JSON。目录按日期分文件夹，文件名是 `时分秒_房间号.json`，内容包括棋种、双方引擎、着法、解说和终局结果。默认写到：

```text
artifacts/records/
```

## 配置

| 变量                                                                            | 作用                                                                                       |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `LLMDB_CUSTOM_AI_URL`                                                    | 自定义着法服务。`POST` JSON `{"mode","fen","legal_moves","side","level"}` → `{"move","comment"}` |
| `LLMDB_CUSTOM_AI_KEY`                                                    | 可选，`Authorization: Bearer …`                                                             |
| `LLMDB_ZZH_URL`                                                          | 自训练档 HTTP 模型（约定同上）                                                                       |
| `LLMDB_ZZH_DIR`                                                          | 自训练权重目录，默认 `engines/zzh`                                                                 |
| `LLMDB_LOCAL_AI_DIR`                                                     | 用户上传的本地权重，默认 `engines/local`                                                             |
| `LLMDB_LLM_BASE_URL` / `LLMDB_LLM_API_KEY` / `LLMDB_LLM_MODEL` | OpenAI 兼容解说                                                                              |
| `LLMDB_BOARD_LLM_ADAPTER`                                                | LLMDB棋语 LoRA 目录；默认扫描 `models/best/board-llm`                                        |
| `LLMDB_BOARD_LLM_DEVICE`                                                 | `auto` / `cuda:0` / `cpu`；训练时请让网站用 `cpu` 或空闲卡                                            |
| `LLMDB_BASE_LLM_MODEL`                                                   | 未做棋类微调的本地基础模型目录或 HuggingFace model id                                                    |
| `LLMDB_BASE_MODEL`                                                       | `LLMDB_BASE_LLM_MODEL` 的别名                                                          |
| `LLMDB_BASE_LLM_BASE_URL`                                                | 基础模型 OpenAI 兼容服务地址（与本地模型二选一）                                                             |
| `LLMDB_BASE_LLM_API_MODEL`                                               | 远程基础模型服务使用的模型名，默认 `qwen2.5`                                                              |
| `LLMDB_BASE_LLM_API_KEY`                                                 | 远程基础模型服务的可选 API key                                                                      |
| `LLMDB_BASE_LLM_DEVICE`                                                  | 基础模型设备，默认 `cpu`；可显式设为 `cuda:0`                                                           |
| `LLMDB_BASE_LLM_MAX_NEW`                                                 | 基础模型单次最多生成 token 数，默认 `256`                                                              |
| `LLMDB_BASE_LLM_TIMEOUT`                                                 | 远程基础模型请求超时秒数，默认 `60`                                                                     |
| `LLMDB_BASE_LLM_PRELOAD`                                                 | 默认不预加载。设为 `1` 才在启动时加载基础模型                                                                |
| `LLMDB_BOARD_LLM_PRELOAD`                                                | 默认不预加载。设为 `1` 才在启动时加载棋语 LoRA。选中哪个引擎，才加载那一份权重                                             |
| `LLMDB_RECORDS_DIR`                                                      | 对局记录目录。默认 `$LLMDB_EXP/records`，否则 `artifacts/records` |
| `LLMDB_ENGINE_THREADS` / `LLMDB_ENGINE_HASH`                        | 皮卡鱼线程与 Hash（MB）                                                                          |
| `LLMDB_ENGINE_DIR`                                                       | 引擎根目录，默认 `engines/`                                                                      |
| `CLOUDFLARED_BIN`                                                             | 公网隧道可执行文件                                                                                |
| `CLOUDFLARE_TUNNEL_TOKEN` / `LLMDB_TUNNEL_TOKEN`                         | Named Tunnel token，固定域名                                                                  |
| `LLMDB_PUBLIC_URL`                                                       | 大厅/分享用的固定公网 URL                                                                          |
| `LLMDB_MAX_CLIENTS`                                                      | WebSocket 同时连接上限；`0` 不限                                                                  |
| `LLMDB_MAX_CLIENTS_PER_ROOM`                                             | 单个房间连接人数上限；`0` 不限                                                                        |
| `LLMDB_MAX_ROOMS`                                                        | 同时保留的房间数上限；`0` 不限                                                                        |

例如限制为 100 个同时在线连接、每房间 20 人、最多 50 个房间：

```bash
LLMDB_MAX_CLIENTS=100 LLMDB_MAX_CLIENTS_PER_ROOM=20 LLMDB_MAX_ROOMS=50 bash scripts/run.sh
```

连接上限只限制 WebSocket 对局连接，静态页面和健康检查仍可访问。空房间在最后一个客户端离开后自动清理。
这些变量在服务进程启动时读取；修改后需要下一次正常启动才能生效，不会动态改变已经运行的进程。

> **命名与旧变量兼容**：项目全称 **FunLLM Duel Board**，缩写 **LLMDB**（conda 环境、目录、环境变量均用缩写）。历史前缀 `XIANGQI_*`、`LLMBOARD_*`、`FUNNYBOARD_*`、`FUNNY_LLM_*` 仍被接受，由 `app/env_compat.py` 自动映射到对应的 `LLMDB_*`（新名称优先）。旧引擎 ID（`llmboard`、`board-llm`）和旧数据格式标签 `llmboard-sft-v1` 同样继续可用。

## 训练

用 GPU 大批次策略自对弈 + AMP 残差网络训练（batch 4096，约 3 小时排队）；队列随后训练独立的国际象棋、围棋、五子棋策略网络：

```bash
bash train/queue.sh
python -m train.loop --mode all --hours 3.0 --batch-size 4096 --play-batch 256
```

详见 [`train/README.md`](train/README.md)。变体策略网络使用规则搜索教师，权重加载前会校验棋种和棋盘尺寸，不匹配就回退对应规则搜索。自训练权重约 37MB/个，随仓库发布。

多棋类 **边下边聊**（Qwen2.5-7B LoRA，仅中国象棋 / 国际象棋 / 围棋 / 五子棋）：

```bash
conda activate LLMDB
bash scripts/prepare_llmdb_sft.sh
WITH_INFER=1 bash scripts/train_llmdb_2gpu.sh
```

详见 [`docs/LLMDB.md`](docs/LLMDB.md) 与 [`docs/DATASETS.md`](docs/DATASETS.md)。训练候选不会自动覆盖线上，也不会覆盖 `engines/zzh/*.pt`。大厅选 **LLMDB棋语** 即可边下边聊。**公网域名与 `LLMDB_PUBLIC_URL` 不变。**

当前实现审计、已修复问题、数据集/训练策略/显卡分工和发布门槛见 [`docs/LLMDB_AUDIT.md`](docs/LLMDB_AUDIT.md)。

## 模型权重

自训练残差网络（13 个 `.pt`）随仓库发布在 [`engines/zzh/`](engines/zzh)。LLM LoRA 体积较大，通过 GitHub Release 分发：

| Release | 权重 | 基座 |
|---|---|---|
| [llm-weights-v1](https://github.com/Zhang-zu-hao/FunLLMDuelBoard/releases/tag/llm-weights-v1) | LLMDB棋语（四棋边下边聊）、play-sft 国象/五子棋 | Qwen/Qwen2.5-7B-Instruct |
| [gomoku-llm-weights-v1](https://github.com/Zhang-zu-hao/FunLLMDuelBoard/releases/tag/gomoku-llm-weights-v1) | 五子棋独立实验 SFT + DPO | Qwen/Qwen3-8B |

```bash
# 棋语 LoRA 示例（默认扫描 $LLMDB_EXP/models/best/board-llm）
mkdir -p "$LLMDB_EXP/models/best" && cd "$LLMDB_EXP/models/best"
curl -LO https://github.com/Zhang-zu-hao/FunLLMDuelBoard/releases/download/llm-weights-v1/llmdb-board-llm.tar.gz
tar -xzf llmdb-board-llm.tar.gz
```

基座模型请从 HuggingFace 下载（Release 包内 `adapter_config.json` 已指向对应 HF id）；play-sft 中国象棋暂缺、国象为 2 步冒烟产物，详见各 Release 说明。校验：`sha256sum -c SHA256SUMS`。

## 研究方向（LLM / RL）

平台后续工作聚焦「让大模型学会下棋」，统一在规则裁判下度量模型能力：

1. **裸模型合法率与棋力评测**：区分模型原始输出与规则兜底后的走法；用 raw 合法率、战术题正确率、对强引擎的 regret 和固定预算 arena Elo 报告结论（`eval/`、`train/four/validate.py`）。
2. **SFT 数据与联合训练**：公开棋谱/谜题 + 强引擎教师对局，走法与中文棋语联合输出；按整局切分防泄漏，检验四棋联合训练的收益与负迁移。
3. **引擎奖励强化学习**：`train/learner/grpo.py` 以规则合法性 + 引擎对局结果/优势曲线构造奖励，做 GRPO 后训练；研究奖励塑形（不只奖励文字长度）、非法着法惩罚与难度条件化。
4. **人类水平条件化陪练**：参考 Maia 思路，让模型按档位生成「合适强度」而非单一最强风格，用于分级陪练。
5. **不完全信息扩展**：揭棋/暗棋/侦查棋的信念状态建模，是标准象棋 LLM 之外的差异化课题。
6. **跨棋种泛化与世界模型**：统一 Game IR 下检验多棋种共享表示、局面状态跟踪（world model）与搜索摊销（searchless amortized planning）。

相关文献笔记（ChessGPT、MATE、Searchless Chess、Maia2、KataGo、MuZero 等）见 [`docs/paper/`](docs/paper/README.md)。

## 仓库结构

```
FunLLMDuelBoard/
├── app/                 # FastAPI 服务与对局逻辑
│   ├── catalog.py       # 玩法、难度、界面标题
│   ├── main.py          # HTTP / WebSocket / 本地 AI 上传
│   ├── rooms.py         # 房间、人机与 AI 对战调度
│   ├── game/            # 各玩法规则
│   └── ai/              # 皮卡鱼 / 揭棋搜索 / 变体搜索 / 自训练 / 基础LLM / 棋语LLM
├── web/                 # 大厅与棋盘前端
├── train/               # 自对弈残差网络 + LLM SFT/GRPO 训练
├── gomoku_llm/          # 五子棋 LLM 独立 SFT/DPO 实验
├── engines/zzh/         # 自训练权重（入库）
├── engines/local/       # 用户自己的权重（不入库）
├── tests/
├── run.py
└── LICENSE              # GPL-3.0
```

## HTTP / WebSocket

| 路径                               | 说明                                                                                           |
| -------------------------------- | -------------------------------------------------------------------------------------------- |
| `GET /`                          | 大厅页面                                                                                         |
| `GET /health`                    | 健康检查                                                                                         |
| `GET /api/info`、`GET /api/modes` | 项目元数据与玩法目录                                                                                   |
| `GET /api/ais?mode=`             | 当前玩法可选引擎（含本地权重）                                                                              |
| `POST /api/local-ai`             | 上传 `.pt` 到 `engines/local/`                                                                  |
| `WS /ws`                         | `create`（`vs=ai\|human\|aivsai`）/ `join` / `move` / `seat` / `new_game` / `resign` / `level` |

## 测试

在 Linux 和 Python 3.12 下运行轻量测试。脚本会在本机短暂启动服务，检查大厅与 WebSocket 房间，完成后自动退出。

```bash
python -m pip install -r requirements-test.txt
bash scripts/check_ci.sh web
```

安装 PyTorch、NumPy 和 PyYAML 后可运行 `bash scripts/check_ci.sh cpu`。已配置 Pikafish、Stockfish 和 Rapfi 时，再运行 `bash scripts/check_ci.sh engines` 验证真实出招与兜底情况。

```bash
# 单元测试 + 传统引擎/自训练权重冒烟（纯 CPU）
bash scripts/smoke/run_smoke.sh

# 仅单元测试
python -m unittest discover -s tests -v
```

需要先启动服务的端到端测试（WebSocket 房间协议、棋语/裸模型对弈合法率与兜底率、KataGo GPU 验证）：

```bash
bash scripts/smoke/run_smoke.sh --ws            # 房间/人机/聊天
python scripts/smoke/ws_duel.py --suite board   # 棋语 LoRA 四棋
python scripts/smoke/ws_duel.py --suite base    # 裸基础大模型四棋
```

完整测试体系、指标定义（LLM 兜底率如何统计）与最近一次全量基线见 [`docs/TESTING.md`](docs/TESTING.md)。
皮卡鱼相关单测在 `engines/pikafish` 不存在时自动跳过。

## 致谢

- [Pikafish](https://github.com/official-pikafish/Pikafish)（GPL-3.0）
- [cchess](https://pypi.org/project/cchess/)（GPL）

## 许可证

[GPL-3.0](LICENSE)。与皮卡鱼、cchess 的传染性协议兼容。欢迎学习、对局与二次开发。

开发者 **ZZH** · [Zhang-zu-hao/FunLLMDuelBoard](https://github.com/Zhang-zu-hao/FunLLMDuelBoard)
