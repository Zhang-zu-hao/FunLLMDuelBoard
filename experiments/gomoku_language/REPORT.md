# Qwen3-8B 五子棋棋力与对话联合训练报告

日期：2026-09-17。项目：`LLMDB`。实验目录：`gomoku_llm/`。

## 1. 结论与模型选择

两张 80G A800、且必须使用 **LLMDB conda**（`transformers 5.5.4`）时，不宜硬上 Qwen3.8-27B：

- 该权重是 `Qwen3_5ForConditionalGeneration` 视觉语言模型，64 层混合 Gated DeltaNet，需要 `transformers>=5.8` 与 `language_model_only` 加载；本任务完全不用视觉。
- 同目录的 Qwen3.5-9B 同样是 VL 包装，问题相同。
- 本机已下载、环境可直接 LoRA 的最强纯文本模型是 **Qwen3-8B**（`Qwen3ForCausalLM`，约 16GB bf16）。双卡可开 batch=4×2、accumulation=4（全局 32）、seq=1536、LoRA r=64，显存预计 30–50GB/卡，并把剩余预算用时长（SFT≥8h + DPO≥3h）换棋力，而不是卡在加载 27B VL 骨干。

回退链：`Qwen3-8B` → `Qwen2.5-7B-Instruct`。

## 2. 论文与训练路线

面向五子棋 + 中文边下边聊，采用「教师蒸馏 SFT → 偏好 DPO → 规则验证评测」，而不是在 8B 上现做全程 MCTS/PPO（双卡 11 小时更适合把数据质量和监督做满）。

| 来源 | 用到的思想 | 本实验对应 |
|---|---|---|
| ChessGPT (Feng et al., 2023) | 策略数据与语言联合训练 | play JSON 着法 + chat 中文 + 20% 通用对话防遗忘 |
| Complete Chess Games (Zhang et al., 2025) | 整局监督、长上下文 | 威胁教师自博弈整局；按 `episode_id` 切分 val |
| Grounded Chess Distillation (Tang et al., 2026) | 蒸馏专家推理而非只模仿最终着 | chat 里写明成五/挡四/双威胁等标签 |
| Xiangqi-R1 / Chess-R1 | 引擎反馈后训练 | DPO：教师着+正确阵营 vs 非法着/随手+阵营反了 |
| LLM-Gomoku (Wang, 2025) | 读盘、规则、策略、自博弈、减少非法坐标 | ASCII 棋盘、候选点、战术题、合法率指标 |
| Searchless Chess (Ruoss et al., 2024) | 把规划摊销进前馈策略 | 推理期不再搜索，搜索只在数据生成 |
| LoRA (Hu et al., 2021) | 双卡可训练 8B | 全 `proj` 模块 r=64 |
| KataGo / AlphaZero | 候选点、自博弈 | nearby 半径 2；温度随手数衰减 |

**不在本轮做的**：Rapfi 完整 NNUE 教师（磁盘 `/data` 仅余约 80G，避免再拉大引擎）；GRPO 在线 rollout（8B 双卡生成太慢，改用离线 DPO）。代码里 DPO 接口可扩成 GRPO。

## 3. 数据与教师

CPU 生成，不占 GPU。

1. **战术题**（约 2.4 万 15 路 + 0.4 万 19 路）：程序构造活四/冲四，标签为唯一成五点或必防点。
2. **威胁空间自博弈**（约 1800 局 15 路 + 180 局 19 路）：优先级 成五 > 挡五 > 双威胁 > 活四/冲四/活三 > 中腹。
3. **已有引擎棋谱**：`/data/zhangzuhao/experiments/llmdb/data/engine_gomoku15.jsonl` 等（`gomoku15.pt` 教师，项目 GPL-3.0）。
4. **Gomocup 自由五子 15 路官方赛谱**（2025/2026，只收 `Freestyle15_*`，排除连珠/Caro）。
5. **开源语言数据**（脚本 `data_opensource.py`；通用对话压到约 3%，棋类条目优先）：
   - Chinese-LLaMA-Alpaca `alpaca_data_zh_51k`（Apache-2.0）：约 2.5k。
   - GPT-4-LLM / ModelScope `alpaca-gpt4-data-zh`（CC BY-NC-4.0）：约 3k。
   - HC3-Chinese（CC BY-SA-4.0）：约 1.5k。
   - BELLE `zh_seed_tasks`（Apache-2.0）。
   - 中文维基「五子棋」「连珠」（CC BY-SA）与 gobang/myblog 教程切块。
   - 五子棋讲棋课 / 多轮陪练（补语言监督，避免通用对话压过棋）。
6. **五子棋规则/陪练对话**：活四、坐标、阵营、无禁手。

DPO 约 1.2 万对：chosen 为教师 JSON；rejected 为盘外/占子非法着，或随机合法着 + 故意把「我执黑/白」说反。

许可证：见 `/data/zhangzuhao/datasets/gomoku_llm/SOURCES.md`。Rapfi 若后续接入为 GPL-3.0；本项目代码 GPL-3.0。

## 4. 训练配置（2×A800）

| 项 | SFT | DPO |
|---|---|---|
| 基座 | Qwen3-8B | 接 SFT best/last |
| 并行 | torch DDP 2 卡 | 同左 |
| LoRA | r=64 α=128 七个 proj | 续训同一 adapter |
| batch | 4 / 卡，accum 4 | 2 / 卡 |
| seq | 1536 | 1280 |
| 时长 | min 8h / max 9.2h | min 3h / max 3.5h |
| 学习率 | 8e-5 cosine | 4e-5 |
| 精度 | bf16 + gradient checkpoint | 同左 |
| 日志 | SwanLab `llmdb-gomoku` | 同项目 |

`enable_thinking=False`，避免 Qwen3 把着法写进思考块。只在 assistant 段计算 loss。checkpoint 每 150 step 写 `last`，按 val_loss 保留 `best`。

## 5. 资源与故障

- **等卡**：`wait_gpu.py` 轮询 `nvidia-smi`。检测到其他人（当前为 `zhongqishan` 的 PiSSA）或本用户其它任务则等待；**不 kill**。空闲后再确认 45 秒，然后占 0 和 1 两张卡。
- **崩溃**：`scripts/watchdog.sh` 90 秒后从 `last` 恢复；OOM 则 batch 4→2→1。
- **磁盘**：权重与 jsonl 写 `/data/zhangzuhao/experiments/gomoku_llm`，不复制 16G 基座。
- **隔离**：不改 `engines/zzh/*.pt`，不自动 promote 到线上 `board-llm`。

## 6. 评测指标

| 指标 | 含义 |
|---|---|
| tactic_acc | 成五/挡四等战术题 top-1 |
| legal_rate | 输出落在候选合法点 |
| json_rate | 可解析 action/chat/side |
| camp_rate | side 与「我执黑/白」一致 |
| winrate / Elo | 对威胁教师（锚定 1500） |
| chinese_rate | 对话含中文 |

教师自身对随机的胜率作为数据质量下限（CPU 可测）。

## 7. 运行命令

```bash
export GOMOKU_LLM_PYTHON=/data/zhangzuhao/miniconda3/envs/LLMDB/bin/python
bash /home/zhangzuhao/IdeaTest/LLMDB/gomoku_llm/scripts/prepare.sh
bash /home/zhangzuhao/IdeaTest/LLMDB/gomoku_llm/scripts/launch.sh
# 日志
tail -f /data/zhangzuhao/experiments/gomoku_llm/logs/watchdog.nohup.log
cat /data/zhangzuhao/experiments/gomoku_llm/runs/pipeline_status.json
```

评测：`bash gomoku_llm/scripts/eval.sh`

## 8. 已执行结果

### 8.1 数据（CPU，GPU 被他人占用时完成）

| 来源 | 条数 | 说明 |
|---|---:|---|
| tactic15 | 24000 | 成五 / 挡四 / 开局形状 |
| tactic19 | 4000 | 19 路战术 |
| selfplay15 | 31645 | 威胁教师自博弈（含 chat/compare） |
| selfplay19 | 3023 | 19 路自博弈 |
| engine_old | 4260 | 既有 `gomoku15/19.pt` 教师棋谱 |
| gomocup | 122760 | Gomocup 2025/2026 自由五子 15 路赛谱 |
| rules | 2400 | 五子棋规则与讲棋问答 |
| **SFT 合计** | **192088** | train 176721 / val 15367；不含 Alpaca |
| DPO | 12000 | 教师 JSON vs 非法着或阵营说反 |

任务分布全部是五子棋：`gomoku15` 184672，`gomoku19` 7416。通用 Alpaca 已从 mix 中删除（11995 条）。

棋谱文件：`/data/zhangzuhao/datasets/gomoku_llm/gomocup/`（Gomocup 2025/2026 zip + `SOURCES.md`）。

样例 assistant：

```json
{"action":"f10-f10","chat":"我执黑，走f10。先冲四，逼你来应。","side":"b","confidence":0.8}
```

### 8.2 教师棋力（CPU）

威胁空间教师执黑对随机：40 胜 0 负（`eval/teacher_baseline.json`）。说明标签至少强于随机，适合作为 LLM 蒸馏上限的低配教师。

### 8.3 训练进程

- 启动时 GPU0/1 被用户 `zhongqishan` 的 PiSSA 各占 33832MiB。本实验 **未杀进程**。
- `scripts/watchdog.sh` pid 已在跑，`pipeline_status.phase=wait_gpu`。
- 两卡均空闲并二次确认 45s 后，将用 LLMDB conda 双卡 DDP 训练 Qwen3-8B LoRA：SFT ≥8h + DPO ≥3h，合计训练墙钟 ≥11h。
- SwanLab：`project=llmdb-gomoku`，实验名 `gomoku-qwen3-8b-sft` / `gomoku-qwen3-8b-dpo`。
- 日志：`/data/zhangzuhao/experiments/gomoku_llm/logs/watchdog.nohup.log`
- 状态：`/data/zhangzuhao/experiments/gomoku_llm/runs/pipeline_status.json`
- 权重：`.../models/sft-qwen3-8b/{best,last,final}`，随后 `dpo-qwen3-8b/`
- 评测：训练结束后写 `eval/final.json`（战术准确率、合法率、对教师胜率/Elo、对话中文率）

### 8.4 查看命令

```bash
tail -f /data/zhangzuhao/experiments/gomoku_llm/logs/watchdog.nohup.log
tail -f /data/zhangzuhao/experiments/gomoku_llm/logs/wait_gpu.log
cat /data/zhangzuhao/experiments/gomoku_llm/runs/pipeline_status.json
nvidia-smi
```
