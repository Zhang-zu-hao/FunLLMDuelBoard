# FunLLM Duel Board（LLMDB）目录与环境

- 全称 **FunLLM Duel Board**，缩写 **LLMDB**（目录、conda、环境变量均用缩写）
- 仓库目录：`/home/zhangzuhao/IdeaTest/LLMDB`（原 `xiangqi-arena` 备份：`/data/zhangzuhao/backups/xiangqi-arena-20260914`）
- conda：`LLMDB`（从 EasyEdit clone）
- 训练产物：`/data/zhangzuhao/experiments/llmdb`
- **公网域名与 Cloudflare tunnel 配置不变**；配置变量统一为 `LLMDB_*` 前缀（旧 `XIANGQI_*` / `LLMBOARD_*` / `FUNNYBOARD_*` 名称仍兼容，自动映射）
- 界面品牌为 **FunLLM Duel Board（LLMDB）**（2026-10 定名，前身 LLMBoard）
- 棋语模型目前只支持：中国象棋、国际象棋、围棋、五子棋

## 开源引擎

自动档对应关系：中国象棋皮卡鱼、国际象棋 Stockfish 19、围棋 KataGo、五子棋 Rapfi。程序和网络在 `/data/zhangzuhao/experiments/llmdb/engines/`。官方皮卡鱼包需要 glibc 2.38，这台机器是 2.35，所以用的是源码编译的 `pikafish-src/src/pikafish`。KataGo 的 OpenCL 后端只在 `gpu_pick` 找到空卡时启动，并设置 `CUDA_VISIBLE_DEVICES` 只看见那一张；否则不下发到已有进程的卡上。

## 对局记录

每步覆盖写入一个 JSON，默认目录：

```text
/data/zhangzuhao/experiments/llmdb/records/YYYY-MM-DD/HHMMSS_房间号.json
```

可用 `LLMDB_RECORDS_DIR` 或 `LLMDB_EXP/records` 改位置。记录失败只打日志，不打断对局。

## 未微调基础模型对弈

Qwen3.8-27B 在 `/data/zhangzuhao/models/Qwen3.8-27B`。它的架构是 `Qwen3_5ForConditionalGeneration`，要用对应的加载类，不能当成 `AutoModelForCausalLM`。聊天模板默认会先写很长的思考，基础对弈必须传 `enable_thinking=False`，否则 200 多个 token 都耗在 `<think>` 里，解析不到着法。

国际象棋着法是 UCI（`e2e4`，行号从 1 开始）。棋盘内部坐标从 0 开始，前端选子落子时要加 1 再和合法着法比较。

不占 GPU 时：

```bash
CUDA_VISIBLE_DEVICES="" LLMDB_BOARD_LLM_PRELOAD=0 LLMDB_BASE_LLM_PRELOAD=0 \
  python -m unittest discover -s tests -q
```

项目还提供 `base-llm` 引擎，直接把统一 Game IR 和合法动作列表交给未经棋类微调的基础大模型。
它不加载棋语 LoRA；服务端仍会校验模型动作，非法输出自动兜底到当前合法着法。

基础模型默认使用 CPU，避免启动网站或运行普通测试时误占训练 GPU：

```bash
# 本地 HuggingFace 模型目录
export LLMDB_BASE_LLM_MODEL=/path/to/Qwen2.5-7B-Instruct
export LLMDB_BASE_LLM_DEVICE=cpu

# 或连接 OpenAI-compatible 服务（二选一）
export LLMDB_BASE_LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLMDB_BASE_LLM_API_MODEL=Qwen2.5-7B-Instruct
```

启动后在大厅中选择 **基础大模型（未微调）**。支持标准中国象棋、国际象棋、
9/13/19 路围棋和 15/19 路五子棋。

```bash
conda activate LLMDB
export LLMDB_EXP=/data/zhangzuhao/experiments/llmdb
bash scripts/prepare_llmdb_sft.sh
WITH_INFER=1 SKIP_DATA=1 SFT_DATA=$LLMDB_EXP/data/sft_mix.jsonl bash scripts/train_llmdb_2gpu.sh
# 测试站（不开隧道）：
bash scripts/serve_llmdb.sh
```
