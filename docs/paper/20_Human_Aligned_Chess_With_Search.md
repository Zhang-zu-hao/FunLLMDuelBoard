# 20. Human-aligned Chess with a Bit of Search

- 相关性排序：20；相关性分数：83/100（人工判断，非引用量或论文质量评分）。
- 分类：人类陪练与搜索预算。
- 作者：Zhang, Yiming; Jacob, Athul Paul; Lai, Vivian; Fried, Daniel; Ippolito, Daphne。
- 官方页面：[Human-aligned Chess with a Bit of Search](https://arxiv.org/abs/2410.03893)。
- 初始/发表日期：2024/10/04。
- 下载版本：[2410.03893v1](https://arxiv.org/abs/2410.03893v1)。
- 本地原始 PDF：[20_Human_Aligned_Chess_With_Search.pdf](20_Human_Aligned_Chess_With_Search.pdf)（19 页）。
- 自动提取全文：[20_Human_Aligned_Chess_With_Search.full.md](20_Human_Aligned_Chess_With_Search.full.md)。

## 中文导读

研究在人类对齐棋类模型中引入少量搜索，以兼顾人类风格与决策质量。适合作为陪练策略和有限预算搜索组合的对照。

## 与 LLMDB 的关系

对应可插拔棋类引擎、难度控制和候选排序；可研究有限引擎辅助是否让 LLMDB 在不失去陪练风格的情况下减少明显漏算。

## 可落地的实验

对同一人类风格策略设置零、少量和较多搜索预算；同时报告胜率、人类走法匹配度与延迟；比较引擎纠错前后的难度一致性。

## 阅读边界

搜索可能改变风格与难度；必须包含 CPU 与引擎调用开销，不能仅比较 GPU 推理时延。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Chess has long been a testbed for AI's quest to match human intelligence, and in recent years, chess AI systems have surpassed the strongest humans at the game. However, these systems are not human-aligned; they are unable to match the skill levels of all human partners or model human-like behaviors beyond piece movement. In this paper, we introduce Allie, a chess-playing AI designed to bridge the gap between artificial and human intelligence in this classic game. Allie is trained on log sequences of real chess games to model the behaviors of human chess players across the skill spectrum, including non-move behaviors such as pondering times and resignations In offline evaluations, we find that Allie exhibits humanlike behavior: it outperforms the existing state-of-the-art in human chess move prediction and "ponders" at critical positions. The model learns to reliably assign reward at each game state, which can be used at inference as a reward function in a novel time-adaptive Monte-Carlo tree search (MCTS) procedure, where the amount of search depends on how long humans would think in the same positions. Adaptive search enables remarkable skill calibration; in a large-scale online evaluation against players with ratings from 1000 to 2600 Elo, our adaptive search method leads to a skill gap of only 49 Elo on average, substantially outperforming search-free and standard MCTS baselines. Against grandmaster-level (2500 Elo) opponents, Allie with adaptive search exhibits the strength of a fellow grandmaster, all while learning exclusively from humans.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:08.130737+00:00。
- PDF SHA-256：`524d73f91a93634b7f00fa02222ff8c1b8ef5e44feb462c2e425f31e7ab1fa64`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
