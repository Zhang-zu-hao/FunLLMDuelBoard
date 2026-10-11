# 01. ChessGPT: Bridging Policy Learning and Language Modeling

- 相关性排序：1；相关性分数：100/100（人工判断，非引用量或论文质量评分）。
- 分类：棋谱与语言联合建模。
- 作者：Feng, Xidong; Luo, Yicheng; Wang, Ziyan; Tang, Hongrui; Yang, Mengyue; Shao, Kun; Mguni, David; Du, Yali; Wang, Jun。
- 官方页面：[ChessGPT: Bridging Policy Learning and Language Modeling](https://arxiv.org/abs/2306.09200)。
- 初始/发表日期：2023/06/15。
- 下载版本：[2306.09200v2](https://arxiv.org/abs/2306.09200v2)。
- 本地原始 PDF：[01_ChessGPT.pdf](01_ChessGPT.pdf)（47 页）。
- 自动提取全文：[01_ChessGPT.full.md](01_ChessGPT.full.md)。

## 中文导读

将历史棋局策略数据与自然语言分析一起用于棋类建模，提出 ChessGPT、ChessCLIP 及棋类语言模型评测框架。它是当前项目‘读棋盘、选择走法、生成解释’最直接的国际象棋先例。

## 与 LLMDB 的关系

对应 train/actors/import_games.py 的棋谱导入、train/learner/sft.py 的监督微调，以及 train/game_ir/prompts.py 的走法与聊天联合输出。当前 LLMDB 扩展到四类棋，因而需要进一步检验联合训练的收益和负迁移。

## 可落地的实验

在相同棋谱和 token 预算下比较仅走法、仅解释、走法加解释三种 SFT；分别统计每棋种合法率、战术题准确率和解释忠实性；保持验证集按整局隔离。

## 阅读边界

国际象棋结果不能直接外推为象棋、围棋、五子棋棋力；数据规模、表示方式和训练阶段必须对齐，不能只比较模型参数量。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

When solving decision-making tasks, humans typically depend on information from two key sources: (1) Historical policy data, which provides interaction replay from the environment, and (2) Analytical insights in natural language form, exposing the invaluable thought process or strategic considerations. Despite this, the majority of preceding research focuses on only one source: they either use historical replay exclusively to directly learn policy or value functions, or engaged in language model training utilizing mere language corpus. In this paper, we argue that a powerful autonomous agent should cover both sources. Thus, we propose ChessGPT, a GPT model bridging policy learning and language modeling by integrating data from these two sources in Chess games. Specifically, we build a large-scale game and language dataset related to chess. Leveraging the dataset, we showcase two model examples ChessCLIP and ChessGPT, integrating policy learning and language modeling. Finally, we propose a full evaluation framework for evaluating language model's chess ability. Experimental results validate our model and dataset's effectiveness. We open source our code, model, and dataset at https://github.com/waterhorse1/ChessGPT.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:35.149419+00:00。
- PDF SHA-256：`5ddaebb3e3df535cc5be85fae1770b154fb0b399398ab873389eee4468a7687b`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
