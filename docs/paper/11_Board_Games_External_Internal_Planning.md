# 11. Mastering Board Games by External and Internal Planning with Language Models

- 相关性排序：11；相关性分数：94/100（人工判断，非引用量或论文质量评分）。
- 分类：语言模型与棋类规划。
- 作者：Schultz, John; Adamek, Jakub; Jusup, Matej; Lanctot, Marc; Kaisers, Michael; Perrin, Sarah; Hennes, Daniel; Shar, Jeremy; Lewis, Cannada; Ruoss, Anian; Zahavy, Tom; Veličković, Petar; Prince, Laurel; Singh, Satinder; Malmi, Eric; Tomašev, Nenad。
- 官方页面：[Mastering Board Games by External and Internal Planning with Language Models](https://arxiv.org/abs/2412.12119)。
- 初始/发表日期：2024/12/02。
- 下载版本：[2412.12119v3](https://arxiv.org/abs/2412.12119v3)。
- 本地原始 PDF：[11_Board_Games_External_Internal_Planning.pdf](11_Board_Games_External_Internal_Planning.pdf)（70 页）。
- 自动提取全文：[11_Board_Games_External_Internal_Planning.full.md](11_Board_Games_External_Internal_Planning.full.md)。

## 中文导读

研究将语言模型与外部、内部规划结合以完成棋盘游戏决策，讨论纯文本生成与显式规划之间的互补关系。适合作为‘LLM + 规则环境 + 搜索’的系统对照。

## 与 LLMDB 的关系

LLMDB 已有可插拔搜索与棋类引擎，语言模型负责走法和聊天；该方向对应固定预算下由引擎候选、语言模型比较和规则校验组成的混合决策系统。

## 可落地的实验

比较裸 LLM、教师引擎、候选排序 LLM 与搜索增强 LLM；对齐总延迟、引擎调用数、采样数和硬件预算，并在各棋种独立评测。

## 阅读边界

采用前核对论文的实际游戏、规划算法和评测协议；不能仅凭多游戏标题就认定覆盖了本项目所有棋种。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Advancing planning and reasoning capabilities of Large Language Models (LLMs) is one of the key prerequisites towards unlocking their potential for performing reliably in complex and impactful domains. In this paper, we aim to demonstrate this across board games (Chess, Fischer Random / Chess960, Connect Four, and Hex), and we show that search-based planning can yield significant improvements in LLM game-playing strength. We introduce, compare and contrast two major approaches: In external search, the model guides Monte Carlo Tree Search (MCTS) rollouts and evaluations without calls to an external game engine, and in internal search, the model is trained to generate in-context a linearized tree of search and a resulting final choice. Both build on a language model pre-trained on relevant domain knowledge, reliably capturing the transition and value functions in the respective environments, with minimal hallucinations. We evaluate our LLM search implementations against game-specific state-of-the-art engines, showcasing substantial improvements in strength over the base model, and reaching Grandmaster-level performance in chess while operating closer to the human search budget. Our proposed approach, combining search with domain knowledge, is not specific to board games, hinting at more general future applications.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:50.762294+00:00。
- PDF SHA-256：`e4ad3374b35beb3426a905f9701a848aea7fdd3918f7bf7e34bf339764ce26ff`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
