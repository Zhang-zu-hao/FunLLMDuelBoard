# 测试说明

## 1. 在干净环境中运行

从仓库根目录启动。自动化检查使用 Linux、Python 3.12 和 Bash。Web 检查还需要 `curl`，默认端口为 8877，可用 `CI_PORT` 覆盖。

```bash
python -m pip install -r requirements-test.txt
bash scripts/check_ci.sh web
```

该命令运行 Web 相关单元测试，自动启动仅监听本机的服务，检查 `/`、`/health` 和 `/api/modes`，再验证三组 WebSocket 房间场景。无需模型或外部引擎。测试记录写入 `runs/ci/records/`。

## 2. CPU 测试与引擎集成

在上述环境里安装 CPU 版 PyTorch、NumPy 和 PyYAML 后运行全量单元测试。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pyyaml
bash scripts/check_ci.sh cpu
```

也可单独执行 `CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v`。测试覆盖棋规、Game IR、数据切分、训练入口和记录回读。缺少可选引擎、适配器或模型服务的用例会列明跳过原因。模拟测试仍会验证引擎选择和降级。

要验证真实引擎，请配置 `PIKAFISH_BIN`、`PIKAFISH_NNUE`、`STOCKFISH_BIN` 和 `RAPFI_BIN` 后执行 `bash scripts/check_ci.sh engines`。该入口设置 `LLMDB_REQUIRE_ENGINES=1`，三种引擎中任意一个不可用即报告失败，并检查实际引擎名、首着合法性和兜底标记。

## 3. 引擎选择与「自动」映射

前端人机 / 机机对战默认引擎为「自动」，后端 `app.ai.resolve("auto", mode)` 按棋种和可用性选择引擎。
`ai_comment.engine_name` 广播的是实际行棋引擎名。大模型（棋语 / 基础大模型 / 着法模型）、自训练权重只在手动点选时使用。

| 棋种 | 自动选择 | 不可用时降级 |
| --- | --- | --- |
| 中国象棋 | 皮卡鱼 | 启发式 |
| 揭棋 | 规则树搜索，可用皮卡鱼开局提示 | 规则树搜索 |
| 国际象棋 | Stockfish | 变体搜索 |
| 围棋 9/13/19 | KataGo（OpenCL 或 CPU） | 变体搜索 |
| 五子棋 15/19 | Rapfi | 变体搜索 |
| 暗棋 / 侦查 / 满洲 / 霸王 / 五虎 | 变体搜索 | 启发式 |

## 4. 传统引擎 / 自训练权重冒烟

```bash
python scripts/smoke/smoke_engines.py
```

直调 `app.ai.choose_move`，对 14 组引擎组合各打一局短对局，逐手断言：

- 返回着法在当前合法列表内（否则打印 `ILLEGAL`）；
- 着法应用到局面不抛异常（`APPLY-EXC`）；
- 统计 `fallback`（兜底）次数——传统引擎/自训练权重期望 **0 兜底**；
- 记录每手平均耗时。

矩阵包含皮卡鱼、Stockfish、Rapfi、变体搜索和策略权重的短局。检查每行的兜底次数，脚本的退出码只反映异常和合法性等条件。`ply-limit` 表示达到短局上限。KataGo 在第 6 节单独验证。

自训练权重优先从 `engines/policy_net/` 加载，缺少的文件从 `engines/zzh/` 读取。`pt:policy_net/xiangqi.pt`、`pt:policy-net/xiangqi.pt` 和 `pt:zzh/xiangqi.pt` 均可用。目录和旧配置见[迁移说明](NAMING_MIGRATION.md)。

准备好引擎和策略权重后，`bash scripts/smoke/run_smoke.sh` 可串行执行全量单测和短局矩阵。追加 `--ws` 连接已启动的服务，追加 `--ws --no-llm` 只跳过聊天场景，仍会执行短局矩阵。`PYTHON` 可指定解释器。

## 5. WebSocket 端到端（房间协议）

手动验证时，在第一个终端启动服务。

```bash
CUDA_VISIBLE_DEVICES="" python run.py --host 127.0.0.1 --port 8877 --no-tunnel
```

在第二个终端运行 `python scripts/smoke/ws_rooms.py --no-llm`。测试聊天时需先配置棋语适配器和推理依赖，启动服务时允许使用选定的 GPU，再运行 `python scripts/smoke/ws_rooms.py`。

| 用例 | 验证点 |
| --- | --- |
| 人机对弈 | 人执红连走 3 手，AI 每手应招，history 正常推进 |
| 双人房间 | 两个连接 join 同一房间，按 side 严格交替落子（异步广播下不抢步） |
| 重新开局 | `new_game` 后 history 归零 |
| 聊天 + 认输 | 棋语 AI 回复聊天消息，`resign` 后 `over=true` |

## 6. LLM 对弈评测（重点）

```bash
# 棋语 LoRA：四棋各一局，打印每手解说
python scripts/smoke/ws_duel.py --suite board --plies 16 --comments
# play-sft 着法 LoRA（国象对 Stockfish、五子棋对 Rapfi）
python scripts/smoke/ws_duel.py --suite play
# 裸基础大模型（Qwen3.8-27B 等）四棋合法率
python scripts/smoke/ws_duel.py --suite base
# KataGo GPU 验证
python scripts/smoke/ws_duel.py --suite katago
```

`--suite quick` 是单局象棋棋语快速验证。目标地址用 `--url` 或 `LLMDB_SMOKE_URL` 覆盖。

### 指标定义

- **LLM 步数**：广播过 `ai_thinking` 且引擎 id 以 `board-llm / base-llm / play-sft` 开头的行棋次数。
- **兜底次数 / 兜底率**：LLM 输出的着法不在合法列表、被服务端改走合法着法的手数。
  注意兜底后广播的引擎名会变成传统引擎名，脚本按 `ai_thinking(side) → 下一条同 side 的
  ai_comment` 配对统计，不能只看引擎名，否则会漏计。
- **均延迟 / 峰延迟**：从 `ai_thinking` 到 `ai_comment` 的墙钟时间，含模型推理。
- **解说**：`--comments` 打印每条 `ai_comment`，检查是否千篇一律、是否贴合吃子/将军等事件。

### 2026-10-11 基线（GPU1，A800-80G）

| 套件 | 结果 |
| --- | --- |
| 单元测试 | 93 全过 |
| 传统引擎矩阵 | 14/14 局正常，零兜底 |
| 棋语 LoRA · 象棋 | 0 兜底，解说自然；长局对皮卡鱼 6/6 合法（含将军、兑子解说） |
| 棋语 LoRA · 国象/围棋/五子棋 | 着法基本合法；非象棋解说退化为默认句（SFT 带解说样本稀疏，数据问题），吃子时已用局面事件兜底解说 |
| play-sft | 国象 9/10、五子棋 3/4 合法 |
| 裸 Qwen3.8-27B | 四棋 20/20 全合法零兜底；对皮卡鱼长局 8 手全合法后告负（裸模型棋力符合预期），约 2.5–3 s/手 |
| KataGo | go9 对局正常，确认落在指定 GPU（OpenCL 遵守 CUDA_VISIBLE_DEVICES） |
| 模型热切换 | 棋语 ↔ 27B 双向加载/卸载正常，单例互斥 |
| 房间协议 | 4/4 通过 |
| 上传端点 | `.pt` 上传正常，120MB 上限生效 |

### 该历史基线的限制

- play-sft 中国象棋未训练；当时围棋借用五子棋权重，不能代表围棋模型能力；国象仅 2 步冒烟产物。
- 四棋 SFT 的 chat 样本按周期稀疏采样（象棋 1/20、国象 1/24、围棋 1/16–18、五子棋 1/14–16），
  非象棋棋种的解说多样性不足，需在重训数据中提高 chat 配比，不是服务端 bug。

## 7. GPU 使用约定

- 冒烟脚本默认 `CUDA_VISIBLE_DEVICES=""`，不与训练任务抢卡。
- LLM 服务选卡走 `app/ai/gpu_pick.py`：完全空闲卡优先；只被本服务进程树占用且显存充足的卡可共享
  （用于已加载模型后再拉起 KataGo 子进程）；他人进程占用的卡不碰。
- 跑大模型前用 `nvidia-smi` 确认目标卡空余显存：棋语 LoRA 约 16GB，Qwen3.8-27B bf16 约 54GB。
