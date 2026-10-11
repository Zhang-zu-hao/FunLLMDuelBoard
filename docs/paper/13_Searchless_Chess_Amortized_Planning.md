# 13. Amortized Planning with Large-Scale Transformers: A Case Study on Chess

- 相关性排序：13；相关性分数：91/100（人工判断，非引用量或论文质量评分）。
- 分类：引擎蒸馏与棋类 Transformer。
- 作者：Ruoss, Anian; Delétang, Grégoire; Medapati, Sourabh; Grau-Moya, Jordi; Wenliang, Li Kevin; Catt, Elliot; Reid, John; Lewis, Cannada A.; Veness, Joel; Genewein, Tim。
- 官方页面：[Amortized Planning with Large-Scale Transformers: A Case Study on Chess](https://arxiv.org/abs/2402.04494)。
- 初始/发表日期：2024/02/07。
- 下载版本：[2402.04494v2](https://arxiv.org/abs/2402.04494v2)。
- 本地原始 PDF：[13_Searchless_Chess_Amortized_Planning.pdf](13_Searchless_Chess_Amortized_Planning.pdf)（26 页）。
- 自动提取全文：[13_Searchless_Chess_Amortized_Planning.full.md](13_Searchless_Chess_Amortized_Planning.full.md)。

## 中文导读

通过大规模国际象棋专家标注训练 Transformer，将规划计算摊销到模型参数中，并研究不依赖在线搜索的棋类决策。是高质量引擎教师与规模效应的重要参考。

## 与 LLMDB 的关系

对应 train/teacher.py 的 Stockfish 标注和候选评价方向；可用来比较只模仿 top-1 走法与学习局面价值、动作价值的区别。

## 可落地的实验

固定教师思考预算，构建 top-1、top-k 分数和动作价值三类监督；画数据量与棋力曲线；将纯走法模型作为语言聊天模型的决策基线。

## 阅读边界

该工作是棋类专项 Transformer，不等同于通用中文 LLM；规模、标注质量和搜索预算差异不能被当作模型架构收益。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

This paper uses chess, a landmark planning problem in AI, to assess transformers' performance on a planning task where memorization is futile $\unicode{x2013}$ even at a large scale. To this end, we release ChessBench, a large-scale benchmark dataset of 10 million chess games with legal move and value annotations (15 billion data points) provided by Stockfish 16, the state-of-the-art chess engine. We train transformers with up to 270 million parameters on ChessBench via supervised learning and perform extensive ablations to assess the impact of dataset size, model size, architecture type, and different prediction targets (state-values, action-values, and behavioral cloning). Our largest models learn to predict action-values for novel boards quite accurately, implying highly non-trivial generalization. Despite performing no explicit search, our resulting chess policy solves challenging chess puzzles and achieves a surprisingly strong Lichess blitz Elo of 2895 against humans (grandmaster level). We also compare to Leela Chess Zero and AlphaZero (trained without supervision via self-play) with and without search. We show that, although a remarkably good approximation of Stockfish's search-based algorithm can be distilled into large-scale transformers via supervised learning, perfect distillation is still beyond reach, thus making ChessBench well-suited for future research.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:56.161770+00:00。
- PDF SHA-256：`669077facef3084a0731feec80f46f1e5d39c13f519b02659e23584db5e01dec`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
