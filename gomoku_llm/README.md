# 五子棋 LLM 专项：Qwen3-8B 棋力 + 对话

独立子目录，不改线上服务，不覆盖 `engines/zzh/*.pt`。

## 为什么不用 Qwen3.8-27B

`/data/zhangzuhao/models/Qwen3.8-27B` 和 `Qwen3.5-9B` 都是 **视觉语言模型**（`Qwen3_5ForConditionalGeneration` + Gated DeltaNet），LLMDB 的 conda（`transformers==5.5.4`）不能稳定做纯文本 LoRA，且本任务完全不用视觉。

改用本机已下载、环境原生支持的纯文本因果模型：

| 优先级 | 路径 | 架构 | 说明 |
|---|---|---|---|
| **主实验** | `/data/zhangzuhao/models/Qwen3-8B` | `Qwen3ForCausalLM` | 中文对话强、带 chat template，2×80G 可开大 batch LoRA |
| 回退 | `/data/zhangzuhao/models/Qwen2.5-7B-Instruct` | `Qwen2ForCausalLM` | 现有棋语基座 |
| 不采用 | Qwen3.8-27B / Qwen3.5-9B | VL 包装 | 视觉无用 |

环境：`conda activate LLMDB`，即 `/data/zhangzuhao/miniconda3/envs/LLMDB/bin/python`。

## 论文借鉴

| 论文 | 借鉴点 | 本目录落地 |
|---|---|---|
| ChessGPT | 棋谱策略 + 自然语言联合建模 | SFT 混合 play/chat/rule/dialogue |
| Complete Chess Games | 整局上下文、按局切分 | self-play 整局、episode 级 train/val |
| Grounded Chess Distillation | 专家证据而不仅最终着 | 威胁标签（成五/挡四/双威胁）写入 chat |
| Xiangqi-R1 / Chess-R1 | 引擎奖励后训练 | DPO：教师着 vs 非法/随手，阵营错误为负 |
| LLM-Gomoku | 读盘、规则、策略、自博弈、非法着 | 棋盘 ASCII、候选点、威胁教师、合法率评测 |
| Searchless Chess | 把搜索摊销进 Transformer | 威胁空间教师蒸馏，推理不再搜 |
| LoRA | 双卡高效微调 | r=64 全线性层 |
| DeepSeekMath GRPO | 组相对奖励 | 本轮先 DPO（省显存）；接口可扩 GRPO |

五子棋教师：自研威胁空间搜索（成五 > 挡五 > 双威胁 > 活四/活三 + 中腹），并导入已有 `gomoku15.pt` 教师棋谱。强引擎 Rapfi（GPL-3.0，https://github.com/dhbloo/rapfi）可作为后续升级，本轮未下载以免占满 `/data`（当前剩余约 80G）。

## 目录

```
gomoku_llm/
├── configs/default.yaml
├── gomoku_llm/          # Python 包
├── scripts/{prepare,watchdog,launch,eval}.sh
├── README.md
└── REPORT.md
```

数据与 checkpoint（大文件在 `/data`）：

```
/data/zhangzuhao/experiments/gomoku_llm/{data,models,runs,logs,eval}
/data/zhangzuhao/datasets/gomoku_llm/   # Gomocup 赛谱 + 开源中文指令/教程（见 SOURCES.md）
```

## 运行

```bash
# 1) 只备数据（CPU，可在别人占卡时跑）
bash /home/zhangzuhao/IdeaTest/LLMDB/gomoku_llm/scripts/prepare.sh

# 2) 后台：等双卡空闲 → SFT ≥8h → DPO ≥3h → 评测（合计训练 ≥11h）
bash /home/zhangzuhao/IdeaTest/LLMDB/gomoku_llm/scripts/launch.sh

# 3) 看状态
tail -f /data/zhangzuhao/experiments/gomoku_llm/logs/watchdog.nohup.log
cat /data/zhangzuhao/experiments/gomoku_llm/runs/pipeline_status.json
```

崩溃处理：`watchdog.sh` 不杀其他人进程；失败后 90s 重试并从 `last` adapter 恢复；OOM 则把 `GOMOKU_LLM_BATCH` 从 4→2→1。

SwanLab：`project=llmdb-gomoku`，环境变量 `SWANLAB_API_KEY`。

## 评测指标

- 战术准确率：成五 / 挡四
- 合法着率、JSON 解析率、阵营一致性（我执黑/白）
- 对威胁教师胜率与换算 Elo（教师锚定 1500）
- 对话：中文率、规则问答
