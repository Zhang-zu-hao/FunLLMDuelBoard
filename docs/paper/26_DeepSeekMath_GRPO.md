# 26. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models

- 相关性排序：26；相关性分数：70/100（人工判断，非引用量或论文质量评分）。
- 分类：GRPO 方法基础。
- 作者：Shao, Zhihong; Wang, Peiyi; Zhu, Qihao; Xu, Runxin; Song, Junxiao; Bi, Xiao; Zhang, Haowei; Zhang, Mingchuan; Li, Y. K.; Wu, Y.; Guo, Daya。
- 官方页面：[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)。
- 初始/发表日期：2024/02/05。
- 下载版本：[2402.03300v3](https://arxiv.org/abs/2402.03300v3)。
- 本地原始 PDF：[26_DeepSeekMath_GRPO.pdf](26_DeepSeekMath_GRPO.pdf)（30 页）。
- 自动提取全文：[26_DeepSeekMath_GRPO.full.md](26_DeepSeekMath_GRPO.full.md)。

## 中文导读

研究开放语言模型的数学推理训练，并提出 Group Relative Policy Optimization。它提供组内相对奖励后训练的算法背景，但不是棋类专项工作。

## 与 LLMDB 的关系

用于项目后续 GRPO 的优势计算、组采样、奖励与 KL 约束设计；棋类奖励仍应来自规则和棋类专家，而不是照搬数学答案奖励。

## 可落地的实验

针对同一局面采样多条 JSON 走法与解释，用合法性、引擎分数和解释证据奖励进行消融；按棋种分桶，检查组内奖励方差和奖励尺度。

## 阅读边界

数学推理结论不能直接外推到棋类战略推理；GRPO 会放大奖励设计问题，且不能用模型自评代替引擎与规则真值。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Mathematical reasoning poses a significant challenge for language models due to its complex and structured nature. In this paper, we introduce DeepSeekMath 7B, which continues pre-training DeepSeek-Coder-Base-v1.5 7B with 120B math-related tokens sourced from Common Crawl, together with natural language and code data. DeepSeekMath 7B has achieved an impressive score of 51.7% on the competition-level MATH benchmark without relying on external toolkits and voting techniques, approaching the performance level of Gemini-Ultra and GPT-4. Self-consistency over 64 samples from DeepSeekMath 7B achieves 60.9% on MATH. The mathematical reasoning capability of DeepSeekMath is attributed to two key factors: First, we harness the significant potential of publicly available web data through a meticulously engineered data selection pipeline. Second, we introduce Group Relative Policy Optimization (GRPO), a variant of Proximal Policy Optimization (PPO), that enhances mathematical reasoning abilities while concurrently optimizing the memory usage of PPO.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:22.463152+00:00。
- PDF SHA-256：`6cc20b3c5b8d25b8b53868fc4ec1792c144f07d67bdf7395138efd4422197e7b`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
