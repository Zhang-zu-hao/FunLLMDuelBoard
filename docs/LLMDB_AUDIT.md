# LLMDB 当前审计与优化建议

更新时间：2026-09-17

## 当前系统是什么

LLMDB（全称 FunLLM Duel Board）是一个面向大模型下棋与强化学习的多棋种在线实验平台，产品界面展示全称 FunLLM Duel Board（LLMDB），前身名为 LLMBoard（旧环境变量名与引擎 ID 仍兼容）。它把规则环境、AI 选择、WebSocket 房间和训练产物接在了一起，LLM 负责四类标准棋的“走子 + 中文棋语”：中国象棋、国际象棋、围棋和五子棋。

```text
浏览器
  └─ FastAPI /ws ─ RoomManager ─ Game 环境
                              └─ choose_move
                                  ├─ Pikafish（中国象棋/揭棋提示）
                                  ├─ VariantSearch（国际象棋/围棋/五子棋）
                                  ├─ ZzhEngine（小型 policy/value .pt）
                                  ├─ BoardLLMEngine（Qwen2.5-7B LoRA）
                                  ├─ BaseLLMEngine（未微调基础模型，默认 CPU）
                                  └─ Heuristic / HTTP fallback
```

规则层在 `app/game/`，共覆盖 13 个 mode：7 个中国象棋及其变体、国际象棋、9/13/19 路围棋、15/19 路五子棋。`train/game_ir/` 将局面转换为统一 IR：棋种、规则、尺寸、当前方、公开棋盘、历史、完整合法动作和 `state_hash`。LLM 输出 JSON 后，`parse_reply`、动作 codec 和服务端合法动作集合共同做最后校验；非法输出会回退规则搜索。对局过程写到 `/data/zhangzuhao/experiments/llmdb/records/`，不占 GPU。国际象棋前端按 UCI 行号（从 1 起）和内部坐标（从 0 起）互转。

训练有两条路线：

1. `train/loop.py` 训练 9×10 中国象棋策略/价值残差网络；`train/variant_loop.py` 为国际象棋、围棋和五子棋分别训练独立棋盘网络。
2. `scripts/prepare_llmdb_sft.sh` 生成公开棋谱/谜题与引擎自对弈数据，`train/learner/sft.py` 对 Qwen2.5-7B-Instruct 做 LoRA SFT，`train/learner/grpo.py` 是尚需严格验证的 GRPO 原型。

## 当前证据和边界

本机已有一份 `/data/zhangzuhao/experiments/llmdb/models/best/board-llm` LoRA，以及 `engines/zzh/` 下的 13 个小网络 checkpoint。SFT 运行记录显示旧实现的 1,500/1,000 “step” 实际是微批次，分别约对应 187/125 次优化器更新；验证 loss 下降不能直接说明棋力提升。

最近一次清洗后的 `sft_mix.jsonl` 为 55,522 行：国际象棋 49,531、中国象棋 3,167、9/13/19 路围棋 1,930/218/49、15/19 路五子棋 570/57。国际象棋占比约 89%，19 路围棋和 19 路五子棋仍明显不足；公开导入数据约 48,195 行，主要来自 Lichess 谜题/棋谱，中国象棋样例很少，JGDB 围棋 SGF 当前没有成功导入记录。准备脚本现在会丢弃动作不在完整 `legal` 集合的旧行、去重，并按完整 episode 重写 train/val；本次清洗丢弃 1,920 条旧的截断合法集样本，重复 54 条。

因此现在可以说“训练和在线推理链路已跑通”，不能说模型已经证明跨棋种泛化、稳定棋力或忠实解释。`eval/legal_smoke.py` 更适合流程冒烟；正式棋力需要固定开局、固定引擎预算、双执棋色和足够局数的 arena。

## 本次已经修复

- SFT 将 `max_steps` 统一解释为优化器更新次数，单独记录 `micro_step`，并在 epoch 尾部刷新未满梯度累积的 batch；学习率、保存和验证间隔现在与优化器步一致。
- 长上下文样本先定位 assistant 边界，再从左侧截断，避免只截断提示或把用户提示当成监督目标。
- 导入器和自对弈生成器保留完整 `legal` 列表；提示只显示有限预览，奖励和评测可以验证 19 路棋盘的完整动作集合。
- 混合数据和训练器支持按 `game + episode_id` 分组切分；检测到旧文件把同一局拆到 train/val 时自动回退到安全的整局切分。
- 象棋 ICCS 合并脚本排除自己生成的 `all_iccs.pgn`，重复执行不会递归膨胀数据。
- 小网络推理加入按 checkpoint 文件版本、设备和 LRU 上限的缓存，连续对局不会每步重复 `torch.load`、建网和搬运权重；模型文件更新后自动使用新缓存 key。
- Pikafish 可用性现在执行 UCI 握手，而不是只检查文件权限。当前机器上的二进制要求 GLIBC 2.38，主机不满足，因此测试会跳过并由服务回退；UCI 启动失败也会关闭管道，避免泄漏文件描述符。

## 优化优先级

### 1. 先修数据，再扩模型

按 `棋种 × 尺寸 × 阶段 × 任务` 分桶采样，先解决当前国际象棋占比过高的问题。建议起步配额为每棋种至少 5 万个去重局面，19 路围棋/五子棋先补到 1 万，再讨论更大模型。每条记录保留来源棋局 ID、规则版本、完整合法动作、教师版本/预算、MultiPV 或 WDL/胜率、走后事件、解释证据和许可证。

动作样本与解释样本分开质量控制。`comment_for_move` 目前主要是模板式聊天，不能当作棋理真值；应在执行当前动作后生成差分事实，再把“关键意图、对手最强应手、风险”作为可选解释。比较任务必须有引擎分差或明确战术证据，不能把随机合法动作一律标成差动作。

中国象棋需要兼容主机 GLIBC 的 Pikafish 构建或固定的容器/远程教师；围棋需要 KataGo 分析（至少记录 winrate、score、ownership），五子棋需要 Rapfi 或可靠题库。没有强教师时应明确标记 `teacher=variant_search`，不能把浅层搜索标签写成专家答案。

### 2. 训练顺序

先做单棋种动作 SFT，再接解释 SFT，最后做引擎验证的偏好优化/GRPO。动作任务只要求结构化 JSON 和合法 action；解释任务使用同一局面的走前/走后状态。动作、side、格式和 chat 分别记录 loss 与准确率，避免长模板 token 把动作错误掩盖。

GRPO 进入长期训练前要先修算法实现：采样时的 old policy、KL reference、token mask、组内全对/全错处理和多卡梯度同步都要用小数据单测验证。奖励应按棋种归一化，包含合法、终局/战术、引擎 regret 和规则事实；字数奖励只能是很低权重的辅助项。

真正提高棋力应使用 policy/value + PUCT 或 Gumbel 搜索产生 improved policy，再把搜索 visit count 写入 replay。LLM 适合生成候选、解释和工具调用，规则环境始终是动作裁判；不要期待自由文本 LLM 在相同预算下取代 Stockfish、Pikafish 或 KataGo。

### 3. 显卡动态利用

优化目标是有效样本/s、数据等待占比和每 Elo 成本，不是瞬时显存占用率。建议按硬件分层：

| 硬件 | 推荐分工 |
| --- | --- |
| RTX 4090 | CPU 引擎/规则 actor + 单卡 batched policy/value；先做 10 万局面和 400 局 arena，使用 BF16/FP16、梯度检查点和 NVMe replay。 |
| 2×A800 | 默认一张 learner、一张 rollout/inference；队列饱和后再切 DDP。线上服务设置 `LLMDB_BOARD_LLM_DEVICE=cpu` 或独立 GPU，避免与训练抢卡。 |
| 8×A800 | 先测 4/4、6/2、3/5 rollout/learner 比例，再决定是否全卡 DDP/FSDP；目标 scaling efficiency ≥70%。保留一张卡或 CPU 做评测。 |

每个 actor/learner 记录 `samples/s`、`engine_calls/s`、`learner_step/s`、队列深度、数据等待时间、GPU 利用率、显存峰值、p50/p95 延迟。调度器应根据这些指标动态增加 actor、调整 batch 或暂停低优先级棋种；不要用“有空显存就把 batch 调到最大”作为策略。线上模型用 immutable checkpoint + manifest + 原子 symlink 切换，训练完成不自动覆盖当前线上模型。

## 发布门槛

候选模型至少通过：规则单测、裸模型 raw 合法率、隐藏信息零泄漏测试、每棋种战术题、固定预算 arena、p50/p95 推理延迟和解释事实抽检。arena 先每棋种 400 局并交换先后手，正式发布再用 SPRT 或 bootstrap 置信区间；候选未超过当前 best 时只保留在 `models/candidates/`。

建议下一轮实验只选一个主棋种。若目标是研究闭环，优先国际象棋，因为本机 Stockfish 可用、数据最多；若目标是产品体验，优先中国象棋，但第一项工作应是高质量 Pikafish 教师和棋谱来源，而不是继续增加 LoRA epoch。
