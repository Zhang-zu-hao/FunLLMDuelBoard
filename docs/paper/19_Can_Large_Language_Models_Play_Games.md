# 19. Can Large Language Models Play Games? A Case Study of A Self-Play Approach

- 相关性排序：19；相关性分数：84/100（人工判断，非引用量或论文质量评分）。
- 分类：游戏决策与能力评测。
- 作者：Guo, Hongyi; Liu, Zhihan; Zhang, Yufeng; Wang, Zhaoran。
- 官方页面：[Can Large Language Models Play Games? A Case Study of A Self-Play Approach](https://arxiv.org/abs/2403.05632)。
- 初始/发表日期：2024/03/08。
- 下载版本：[2403.05632v1](https://arxiv.org/abs/2403.05632v1)。
- 本地原始 PDF：[19_Can_Large_Language_Models_Play_Games.pdf](19_Can_Large_Language_Models_Play_Games.pdf)（33 页）。
- 自动提取全文：[19_Can_Large_Language_Models_Play_Games.full.md](19_Can_Large_Language_Models_Play_Games.full.md)。

## 中文导读

研究大型语言模型在游戏交互中的表现，为游戏规则理解、行动有效性和策略能力提供评测视角。它适合用作统一多游戏语言代理的基础能力检查。

## 与 LLMDB 的关系

对应项目多棋种统一接口和规则校验，提醒必须报告实际行动质量，而不只报告 JSON 格式或验证文本 loss。

## 可落地的实验

建立统一每棋种评测表，包含非法着、状态误解、规则题和对局胜率；固定提示、重试和非法着惩罚协议，避免规则 shield 掩盖裸模型错误。

## 阅读边界

应以论文实际游戏和交互协议为准；通用游戏基准结论不能替代围棋或象棋专项棋力测试。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Large Language Models (LLMs) harness extensive data from the Internet, storing a broad spectrum of prior knowledge. While LLMs have proven beneficial as decision-making aids, their reliability is hampered by limitations in reasoning, hallucination phenomenon, and so on. On the other hand, Monte-Carlo Tree Search (MCTS) is a heuristic search algorithm that provides reliable decision-making solutions, achieved through recursive rollouts and self-play. However, the effectiveness of MCTS relies heavily on heuristic pruning and external value functions, particularly in complex decision scenarios. This work introduces an innovative approach that bolsters LLMs with MCTS self-play to efficiently resolve deterministic turn-based zero-sum games (DTZG), such as chess and go, without the need for additional training. Specifically, we utilize LLMs as both action pruners and proxies for value functions without the need for additional training. We theoretically prove that the suboptimality of the estimated value in our proposed method scales with $\tilde{\mathcal O}\Bigl(\frac{|\tilde {\mathcal A}|}{\sqrt{N}} + \epsilon_\mathrm{pruner} + \epsilon_\mathrm{critic}\Bigr)$, where \(N\) is the number of simulations, $|\tilde {\mathcal A}|$ is the cardinality of the pruned action space by LLM, and $\epsilon_\mathrm{pruner}$ and $\epsilon_\mathrm{critic}$ quantify the errors incurred by adopting LLMs as action space pruner and value function proxy, respectively. Our experiments in chess and go demonstrate the capability of our method to address challenges beyond the scope of MCTS and improve the performance of the directly application of LLMs.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:05.596045+00:00。
- PDF SHA-256：`c90bac0b015faa0f06a4f1fcdb9704f8a9299b4c57feb9489f5ba2bd83da3215`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
