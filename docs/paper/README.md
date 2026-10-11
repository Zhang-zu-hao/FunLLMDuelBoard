# LLMDB 相关文献：按项目相关性排序

整理日期：2026-09-14。收录 27 篇独立论文，原始 PDF 共 58.4 MiB。

## 排序原则

排序针对当前项目，而非论文影响力：优先棋类语言模型的走法与语言联合学习、中国象棋和解释生成；其次为棋类后训练、引擎教师、多棋种和多棋盘迁移；最后为搜索/自博弈及通用 LoRA、GRPO 方法。分数是人工相关性判断。

项目定位依据当前 `train/learner/sft.py`、`train/replay/dataset.py`、`train/teacher.py`、`train/game_ir/prompts.py` 及研究计划：Qwen2.5-7B LoRA + 四棋局面/棋谱/教师监督 + JSON 走法与中文聊天；GRPO、解释忠实性、跨棋种迁移作为后续研究方向，而非全部已验证能力。

每篇都有三个文件：`.pdf` 为公开原始论文，`.md` 为中文项目导读和官方摘要，`.full.md` 为自动提取的英文 PDF 全文。全文提取可能丢失公式、图片和表格版式，不能替代原始 PDF，也不是作者发布的 Markdown 或中文全文翻译。

## 阅读目录

| 排名 | 论文 | 日期 | 分类 | 相关性 | 本地文件 |
|---:|---|---|---|---:|---|
| 01 | ChessGPT: Bridging Policy Learning and Language Modeling | 2023/06/15 | 棋谱与语言联合建模 | 100 | [PDF](01_ChessGPT.pdf) · [中文导读](01_ChessGPT.md) · [全文 MD](01_ChessGPT.full.md) |
| 02 | Bridging the Gap between Expert and Language Models: Concept-guided Chess Commentary Generation and Evaluation | 2025/4 | 引擎知识与解释忠实性 | 99 | [PDF](02_Concept_Guided_Chess_Commentary.pdf) · [中文导读](02_Concept_Guided_Chess_Commentary.md) · [全文 MD](02_Concept_Guided_Chess_Commentary.full.md) |
| 03 | Grounded Chess Reasoning in Language Models via Master Distillation | 2026/03/20 | 专家推理蒸馏与解释监督 | 99 | [PDF](03_Grounded_Chess_Master_Distillation.pdf) · [中文导读](03_Grounded_Chess_Master_Distillation.md) · [全文 MD](03_Grounded_Chess_Master_Distillation.full.md) |
| 04 | Xiangqi-R1: Enhancing Spatial Strategic Reasoning in LLMs for Chinese Chess via Reinforcement Learning | 2025/07/16 | 中国象棋与引擎奖励后训练 | 98 | [PDF](04_Xiangqi_R1.pdf) · [中文导读](04_Xiangqi_R1.md) · [全文 MD](04_Xiangqi_R1.full.md) |
| 05 | Hallucinations on the Board: Tool-Augmented Evaluation of LLM Chess Commentary | 2026/08/04 | 工具增强解释幻觉评测 | 98 | [PDF](05_Chess_Commentary_Hallucinations_ACT_Eval.pdf) · [中文导读](05_Chess_Commentary_Hallucinations_ACT_Eval.md) · [全文 MD](05_Chess_Commentary_Hallucinations_ACT_Eval.full.md) |
| 06 | Explore the Reasoning Capability of LLMs in the Chess Testbed | 2024/11/11 | 棋局推理与解释数据 | 97 | [PDF](06_MATE_Chess_Reasoning.pdf) · [中文导读](06_MATE_Chess_Reasoning.md) · [全文 MD](06_MATE_Chess_Reasoning.full.md) |
| 07 | Complete Chess Games Enable LLM Become A Chess Master | 2025/01/26 | 完整棋谱与 SFT | 96 | [PDF](07_Complete_Chess_Games_LLM_Master.pdf) · [中文导读](07_Complete_Chess_Games_LLM_Master.md) · [全文 MD](07_Complete_Chess_Games_LLM_Master.full.md) |
| 08 | How Reasoning Evolves from Post-Training Data: An Empirical Study Using Chess | 2026/04/06 | 最佳着与多步轨迹监督 | 96 | [PDF](08_Chess_Post_Training_Data_Reasoning_Evolution.pdf) · [中文导读](08_Chess_Post_Training_Data_Reasoning_Evolution.md) · [全文 MD](08_Chess_Post_Training_Data_Reasoning_Evolution.full.md) |
| 09 | Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess | 2025/07/01 | 棋类 GRPO 与密集奖励 | 95 | [PDF](09_Chess_R1_Strategic_Reasoning.pdf) · [中文导读](09_Chess_R1_Strategic_Reasoning.md) · [全文 MD](09_Chess_R1_Strategic_Reasoning.full.md) |
| 10 | LLM-Gomoku: A Large Language Model-Based System for Strategic Gomoku with Self-Play and Reinforcement Learning | 2025/03/27 | 五子棋语言模型与自博弈 | 95 | [PDF](10_LLM_Gomoku_Self_Play_RL.pdf) · [中文导读](10_LLM_Gomoku_Self_Play_RL.md) · [全文 MD](10_LLM_Gomoku_Self_Play_RL.full.md) |
| 11 | Mastering Board Games by External and Internal Planning with Language Models | 2024/12/02 | 语言模型与棋类规划 | 94 | [PDF](11_Board_Games_External_Internal_Planning.pdf) · [中文导读](11_Board_Games_External_Internal_Planning.md) · [全文 MD](11_Board_Games_External_Internal_Planning.full.md) |
| 12 | Learning to Generate Move-by-Move Commentary for Chess Games from Large-Scale Social Forum Data | 2018/7 | 棋盘条件解说与数据 | 92 | [PDF](12_Chess_Move_Commentary_ACL2018.pdf) · [中文导读](12_Chess_Move_Commentary_ACL2018.md) · [全文 MD](12_Chess_Move_Commentary_ACL2018.full.md) |
| 13 | Amortized Planning with Large-Scale Transformers: A Case Study on Chess | 2024/02/07 | 引擎蒸馏与棋类 Transformer | 91 | [PDF](13_Searchless_Chess_Amortized_Planning.pdf) · [中文导读](13_Searchless_Chess_Amortized_Planning.md) · [全文 MD](13_Searchless_Chess_Amortized_Planning.full.md) |
| 14 | AlphaViT: A flexible game-playing AI for multiple games and variable board sizes | 2024/08/25 | 多棋种与棋盘尺寸迁移 | 90 | [PDF](14_AlphaViT_Multiple_Games_Board_Sizes.pdf) · [中文导读](14_AlphaViT_Multiple_Games_Board_Sizes.md) · [全文 MD](14_AlphaViT_Multiple_Games_Board_Sizes.full.md) |
| 15 | Generalization or Memorization? Brittleness Testing for Chess-Trained Language Models | 2026/05/17 | 泛化、脆弱性与验证闭环 | 89 | [PDF](15_Chess_LLM_Generalization_Memorization.pdf) · [中文导读](15_Chess_LLM_Generalization_Memorization.md) · [全文 MD](15_Chess_LLM_Generalization_Memorization.full.md) |
| 16 | Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models | 2024/03/21 | 状态跟踪与棋盘表示 | 88 | [PDF](16_Chess_Language_Model_World_Models.pdf) · [中文导读](16_Chess_Language_Model_World_Models.md) · [全文 MD](16_Chess_Language_Model_World_Models.full.md) |
| 17 | Chess-World-Model: A 10M-Game Benchmark for Exact State Tracking from Chess Move Sequences | 2026/05/28 | 精确状态跟踪与分布外评测 | 87 | [PDF](17_Chess_World_Model_Exact_State_Tracking.pdf) · [中文导读](17_Chess_World_Model_Exact_State_Tracking.md) · [全文 MD](17_Chess_World_Model_Exact_State_Tracking.full.md) |
| 18 | Maia-2: A Unified Model for Human-AI Alignment in Chess | 2024/09/30 | 人类棋风与分级陪练 | 86 | [PDF](18_Maia2_Human_Aligned_Chess.pdf) · [中文导读](18_Maia2_Human_Aligned_Chess.md) · [全文 MD](18_Maia2_Human_Aligned_Chess.full.md) |
| 19 | Can Large Language Models Play Games? A Case Study of A Self-Play Approach | 2024/03/08 | 游戏决策与能力评测 | 84 | [PDF](19_Can_Large_Language_Models_Play_Games.pdf) · [中文导读](19_Can_Large_Language_Models_Play_Games.md) · [全文 MD](19_Can_Large_Language_Models_Play_Games.full.md) |
| 20 | Human-aligned Chess with a Bit of Search | 2024/10/04 | 人类陪练与搜索预算 | 83 | [PDF](20_Human_Aligned_Chess_With_Search.pdf) · [中文导读](20_Human_Aligned_Chess_With_Search.md) · [全文 MD](20_Human_Aligned_Chess_With_Search.full.md) |
| 21 | Alphazero-like Tree-Search can Guide Large Language Model Decoding and Training | 2023/09/29 | 语言模型搜索与训练闭环 | 81 | [PDF](21_TS_LLM_AlphaZero_Tree_Search.pdf) · [中文导读](21_TS_LLM_AlphaZero_Tree_Search.md) · [全文 MD](21_TS_LLM_AlphaZero_Tree_Search.full.md) |
| 22 | Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm | 2017/12/05 | 棋类搜索与自博弈基线 | 78 | [PDF](22_AlphaZero_Chess_Shogi_Self_Play.pdf) · [中文导读](22_AlphaZero_Chess_Shogi_Self_Play.md) · [全文 MD](22_AlphaZero_Chess_Shogi_Self_Play.full.md) |
| 23 | Accelerating Self-Play Learning in Go | 2019/02/27 | 围棋训练与多头监督 | 77 | [PDF](23_KataGo_Accelerating_Self_Play_Go.pdf) · [中文导读](23_KataGo_Accelerating_Self_Play_Go.md) · [全文 MD](23_KataGo_Accelerating_Self_Play_Go.full.md) |
| 24 | Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model | 2019/11/19 | 学习世界模型与规划 | 75 | [PDF](24_MuZero_Learned_Model_Planning.pdf) · [中文导读](24_MuZero_Learned_Model_Planning.md) · [全文 MD](24_MuZero_Learned_Model_Planning.full.md) |
| 25 | LoRA: Low-Rank Adaptation of Large Language Models | 2021/06/17 | 当前微调实现基础 | 72 | [PDF](25_LoRA_Low_Rank_Adaptation.pdf) · [中文导读](25_LoRA_Low_Rank_Adaptation.md) · [全文 MD](25_LoRA_Low_Rank_Adaptation.full.md) |
| 26 | DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | 2024/02/05 | GRPO 方法基础 | 70 | [PDF](26_DeepSeekMath_GRPO.pdf) · [中文导读](26_DeepSeekMath_GRPO.md) · [全文 MD](26_DeepSeekMath_GRPO.full.md) |
| 27 | Qwen2.5 Technical Report | 2024/12/19 | 当前中文基座背景 | 68 | [PDF](27_Qwen25_Technical_Report.pdf) · [中文导读](27_Qwen25_Technical_Report.md) · [全文 MD](27_Qwen25_Technical_Report.full.md) |

## 推荐阅读顺序

先读排名前 7 篇，建立走法监督、中文解释和引擎奖励的直接对照；再读无搜索棋类 Transformer、多棋种迁移、状态跟踪与人类棋风；最后读搜索、自博弈与通用训练方法。

优先实验：整局隔离的数据切分；动作/聊天分开统计 loss；规则 shield 的合法率；固定采样和搜索预算下的战术正确率/Elo；引擎验证解释忠实性；每棋种单独评测，避免国际象棋占比掩盖围棋和五子棋结果。

## 检索范围

从项目研究计划参考文献出发，补检索 arXiv 和 ACL Anthology；关键词包括 ChessGPT、LLM chess reasoning、Xiangqi-R1、LLM Gomoku、chess commentary、grounded chess reasoning、chess world model、multiple games variable board sizes。检索日期为 2026-09-14，包含已核实的 2026 年论文。

纳入标准：公开原始 PDF；标题与官方元数据一致；与项目任务或训练/评测有具体关联。排除付费墙、无法核验标题、只有项目名但无论文的线索。同一论文的 arXiv/会议版只计一篇，例如 CCC 只收 NAACL 2025 版，ChessBench 只收一个版本。

候选和补检索清单在两个 selection JSON 中保存，最终排序以 paper_selection_ranked.json、metadata.json 和文件名前缀为准。

## 来源与复现

- 仅使用 arXiv、ACL Anthology 等公开学术来源，不绕过登录或付费墙。
- `metadata.json`：官方标题、作者、日期、版本、摘要、下载地址、页数和 SHA-256。
- `references.bib`：可用于论文写作的 BibTeX（arXiv 项目按预印本记录，不能冒充会议最终版）。
- `paper_selection.json`：人工选题、排序、相关性说明和实验建议。
- `collect_papers.py`：低频串行抓取、标题核验、PDF 解析与索引生成脚本。
- 重跑需要 Python 3 和 `pypdf`；可通过 `--parser-path` 使用临时安装目录，不必改训练环境。
- 下载时间与许可证链接见每篇导读及 `metadata.json`；公开可访问不代表允许任意再分发。
- 这是项目定向文献集，不是穷尽性系统综述；不收录未经核实的标题或重复 arXiv/会议版本。
