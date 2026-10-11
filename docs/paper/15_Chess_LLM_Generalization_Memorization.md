# 15. Generalization or Memorization? Brittleness Testing for Chess-Trained Language Models

- 相关性排序：15；相关性分数：89/100（人工判断，非引用量或论文质量评分）。
- 分类：泛化、脆弱性与验证闭环。
- 作者：Tang, Ethan。
- 官方页面：[Generalization or Memorization? Brittleness Testing for Chess-Trained Language Models](https://arxiv.org/abs/2605.17565)。
- 初始/发表日期：2026/05/17。
- 下载版本：[2605.17565v1](https://arxiv.org/abs/2605.17565v1)。
- 本地原始 PDF：[15_Chess_LLM_Generalization_Memorization.pdf](15_Chess_LLM_Generalization_Memorization.pdf)（14 页）。
- 自动提取全文：[15_Chess_LLM_Generalization_Memorization.full.md](15_Chess_LLM_Generalization_Memorization.full.md)。

## 中文导读

审查棋类语言模型高分是否来自真实泛化或模式记忆，并研究脆弱性测试与验证器介入的效果。为严格评估棋类微调成果提供负结果和压力测试视角。

## 与 LLMDB 的关系

当前按样本随机切分，同局相邻局面可能分布在训练与验证；该方向直接对应乐观验证 loss、局面近重复和规则 shield 掩盖裸模型错误的风险。

## 可落地的实验

按整局、时间、棋局来源隔离测试集；进行局面近重复排查、表示重排和分布外合法序列测试；分别报告裸模型与 verifier/shield 纠错后的指标。

## 阅读边界

脆弱性测试结果依赖模型和扰动设计；必须区分纯表示扰动和改变真实局面，不能把小样本失败外推为所有棋类语言模型都无泛化。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Recent work has fine-tuned language models on chess data and reported high benchmark scores as evidence that the resulting models can understand the rules of chess, play full chess games at a professional level, or generate human-readable explanations grounded in expert knowledge. We train KinGPT, a 25M-parameter character-level language model trained only on (position, best-move) pairs, who exceeds 3B-parameter ChessGPT on a 600-puzzle mate-in-N suite and 4B-parameter C1-4B over a 20-theme puzzle benchmark. We examine several claims made in existing literature regarding chess-trained language models and assert that their impressive benchmark performance is largely explained by pattern-matching. We also demonstrate how LLM-Modulo, a verifier-in-the-loop framework, raises RedPajama 3B's best move accuracy from 1.2% to 21.2% and move generation validity from 19.3% to 95.3% on mate-in-N chess puzzles, comparable to gains achieved from ChessGPT's fine-tuning on chess-specific web corpora at a fraction of the cost. Our results illustrate how pairing a general LLM with an external verifier offers a more flexible alternative to directly training on synthetic data for well-defined domains. We open source all training/evaluation code, datasets, puzzle samples, and KinGPT model checkpoints for reproducibility.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:05:03.378247+00:00。
- PDF SHA-256：`bd9030cbe3e8e788c6b82e09f965084fedd9c711e4db9014cbd4f862e6c907d4`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
