# 03. Grounded Chess Reasoning in Language Models via Master Distillation

- 相关性排序：3；相关性分数：99/100（人工判断，非引用量或论文质量评分）。
- 分类：专家推理蒸馏与解释监督。
- 作者：Tang, Zhenwei; Wen, Qianfeng; Grief-Albert, Seth; Elgabra, Yahya; Yang, Blair; Dong, Honghua; Anderson, Ashton。
- 官方页面：[Grounded Chess Reasoning in Language Models via Master Distillation](https://arxiv.org/abs/2603.20510)。
- 初始/发表日期：2026/03/20。
- 下载版本：[2603.20510v2](https://arxiv.org/abs/2603.20510v2)。
- 本地原始 PDF：[03_Grounded_Chess_Master_Distillation.pdf](03_Grounded_Chess_Master_Distillation.pdf)（17 页）。
- 自动提取全文：[03_Grounded_Chess_Master_Distillation.full.md](03_Grounded_Chess_Master_Distillation.full.md)。

## 中文导读

通过专家系统蒸馏棋局推理，而不只监督最终走法；研究 SFT 和后续强化学习如何利用有依据的战术推理过程。是当前项目模板聊天与可靠决策之间的重要直接对照。

## 与 LLMDB 的关系

对应 train/teacher.py 的专家走法和 train/game_ir/comments.py 的解释生成；可将局面、候选、关键战术证据和解释一起蒸馏到 Qwen LoRA。

## 可落地的实验

固定局面与 token 预算，比较最终走法监督、泛化模板解释、专家证据推理三组；按战术主题均衡采样，并在独立棋题和整局中评估。

## 阅读边界

专家推理监督可能提升棋题表现，但不能直接证明四棋迁移或所有解释因果忠实；具体模型、数据、评测和奖励以 PDF 为准。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Language models often lack grounded reasoning capabilities in specialized domains where training data is scarce but bespoke systems excel. We introduce a general framework for distilling expert system reasoning into natural language chain-of-thought explanations, enabling compact models to acquire domain expertise and the ability to generate faithful, grounded explanations. Rather than distilling only final outputs, we capture the full reasoning process, transforming opaque expert computations into transparent, step-by-step explanations. We demonstrate this approach in chess, a canonical reasoning domain where language models continue to underperform. Our 4B parameter model, C1, advances from a near-zero baseline to 48.1\% accuracy, outperforming all open-source models and most frontier proprietary systems. Notably, C1 surpasses its distillation teacher and generates solutions in two orders of magnitude fewer tokens than baselines. Unlike prior neural chess approaches that predict only best moves, C1 generates explainable solutions revealing strategic reasoning. Our pipeline combines supervised fine-tuning and reinforcement learning with theme-balanced data sampling for comprehensive tactical coverage. Master Distillation demonstrates how to inject expert-level knowledge into compact models for under-optimized domains, offering a recipe for unlocking RLVR where LLMs lack sufficient base capabilities.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:01:59.992424+00:00。
- PDF SHA-256：`7e828ae04581604b0a9150dc41c1aeb1122b1c512223b0fc8693449843859220`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
