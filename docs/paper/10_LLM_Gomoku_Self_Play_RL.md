# 10. LLM-Gomoku: A Large Language Model-Based System for Strategic Gomoku with Self-Play and Reinforcement Learning

- 相关性排序：10；相关性分数：95/100（人工判断，非引用量或论文质量评分）。
- 分类：五子棋语言模型与自博弈。
- 作者：Wang, Hui。
- 官方页面：[LLM-Gomoku: A Large Language Model-Based System for Strategic Gomoku with Self-Play and Reinforcement Learning](https://arxiv.org/abs/2503.21683)。
- 初始/发表日期：2025/03/27。
- 下载版本：[2503.21683v1](https://arxiv.org/abs/2503.21683v1)。
- 本地原始 PDF：[10_LLM_Gomoku_Self_Play_RL.pdf](10_LLM_Gomoku_Self_Play_RL.pdf)（9 页）。
- 自动提取全文：[10_LLM_Gomoku_Self_Play_RL.full.md](10_LLM_Gomoku_Self_Play_RL.full.md)。

## 中文导读

面向五子棋研究以语言模型理解棋盘、规则和策略，并结合自博弈、强化学习及并行局面评价形成决策系统。为项目五子棋模式提供比国际象棋外推更直接的专项文献。

## 与 LLMDB 的关系

直接对应 gomoku15/gomoku19，以及棋盘文本输入和非法坐标处理；可与当前教师走法 SFT 对照。

## 可落地的实验

严格区分无禁手五子棋与其他规则；统一棋盘坐标，在 15/19 路分别评估非法落子、必胜/必防战术及固定预算对局；比较 SFT 与自博弈增量训练。

## 阅读边界

预印本摘要主张不等于可复现强棋力；须核对 PDF 中模型、训练细节、基准和对手，缺失时不能补写实验数字。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

In recent years, large language models (LLMs) have shown significant advancements in natural language processing (NLP), with strong capa-bilities in generation, comprehension, and rea-soning. These models have found applications in education, intelligent decision-making, and gaming. However, effectively utilizing LLMs for strategic planning and decision-making in the game of Gomoku remains a challenge. This study aims to develop a Gomoku AI system based on LLMs, simulating the human learning process of playing chess. The system is de-signed to understand and apply Gomoku strat-egies and logic to make rational decisions. The research methods include enabling the model to "read the board," "understand the rules," "select strategies," and "evaluate positions," while en-hancing its abilities through self-play and rein-forcement learning. The results demonstrate that this approach significantly improves the se-lection of move positions, resolves the issue of generating illegal positions, and reduces pro-cess time through parallel position evaluation. After extensive self-play training, the model's Gomoku-playing capabilities have been notably enhanced.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:04:07.336626+00:00。
- PDF SHA-256：`a8eae00be637ca2e0e325413892c0a4cee96826510f09c9f004423e9d2ffa7a3`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
