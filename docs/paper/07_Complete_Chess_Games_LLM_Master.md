# 07. Complete Chess Games Enable LLM Become A Chess Master

- 相关性排序：7；相关性分数：96/100（人工判断，非引用量或论文质量评分）。
- 分类：完整棋谱与 SFT。
- 作者：Zhang, Yinqi; Han, Xintian; Li, Haolong; Chen, Kedi; Lin, Shaohui。
- 官方页面：[Complete Chess Games Enable LLM Become A Chess Master](https://arxiv.org/abs/2501.17186)。
- 初始/发表日期：2025/01/26。
- 下载版本：[2501.17186v2](https://arxiv.org/abs/2501.17186v2)。
- 本地原始 PDF：[07_Complete_Chess_Games_LLM_Master.pdf](07_Complete_Chess_Games_LLM_Master.pdf)（7 页）。
- 自动提取全文：[07_Complete_Chess_Games_LLM_Master.full.md](07_Complete_Chess_Games_LLM_Master.full.md)。

## 中文导读

研究通过完整国际象棋对局监督提升语言模型的走棋能力，关注对局上下文与局面表示对训练的影响。它是当前棋谱导入和局面 SFT 最直接的训练配方对照之一。

## 与 LLMDB 的关系

当前数据按每个局面生成一条 messages，并携带有限历史；这篇论文可用来检验完整对局与独立局面监督的差别，以及历史长度对状态跟踪的影响。

## 可落地的实验

固定总训练 token，比较独立局面、最近 N 步和完整棋局三组；用整局/时间隔离测试集评估合法率、状态跟踪错误和固定采样预算 Elo。

## 阅读边界

采样次数、非法着处理和 Elo 对手协议必须一致；标题中的 chess master 是论文主张，不代表能击败强引擎或已推广到四棋。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Large language models (LLM) have shown remarkable abilities in text generation, question answering, language translation, reasoning and many other tasks. It continues to advance rapidly and is becoming increasingly influential in various fields, from technology and business to education and entertainment. Despite LLM's success in multiple areas, its ability to play abstract games, such as chess, is underexplored. Chess-playing requires the language models to output legal and reasonable moves from textual inputs. Here, we propose the Large language model ChessLLM to play full chess games. We transform the game into a textual format with the best move represented in the Forsyth-Edwards Notation. We show that by simply supervised fine-tuning, our model has achieved a professional-level Elo rating of 1788 in matches against the standard Elo-rated Stockfish when permitted to sample 10 times. We further show that data quality is important. Long-round data supervision enjoys a 350 Elo rating improvement over short-round data.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:45.491944+00:00。
- PDF SHA-256：`8f17c9fd15aeb512544ab4173525b5fd00865d556da66e82497af46abbd23938`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by-nc-sa/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
