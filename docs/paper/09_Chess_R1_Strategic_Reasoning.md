# 09. Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess

- 相关性排序：9；相关性分数：95/100（人工判断，非引用量或论文质量评分）。
- 分类：棋类 GRPO 与密集奖励。
- 作者：Hwang, Dongyoon; Lee, Hojoon; Choo, Jaegul; Park, Dongmin; Park, Jongho。
- 官方页面：[Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess](https://arxiv.org/abs/2507.00726)。
- 初始/发表日期：2025/07/01。
- 下载版本：[2507.00726v3](https://arxiv.org/abs/2507.00726v3)。
- 本地原始 PDF：[09_Chess_R1_Strategic_Reasoning.pdf](09_Chess_R1_Strategic_Reasoning.pdf)（28 页）。
- 自动提取全文：[09_Chess_R1_Strategic_Reasoning.full.md](09_Chess_R1_Strategic_Reasoning.full.md)。

## 中文导读

以国际象棋后训练研究语言模型能否发展战略推理，比较监督学习与强化学习，并探索专家价值反馈对训练的作用。它为当前 SFT 后续增加 GRPO 提供棋类专项基线。

## 与 LLMDB 的关系

对应项目 train/learner/grpo.py 与引擎奖励研究方向，可借鉴局面—动作奖励、规则约束以及战略推理诊断；不能把当前 SFT 进程描述为已经复现其 RL。

## 可落地的实验

比较仅 SFT、稀疏胜负奖励、密集动作价值奖励；固定 rollout 数、棋类专家预算和初始化 checkpoint；记录动作价值、战术准确率、完整对局 Elo 和推理错误。

## 阅读边界

价值奖励可能被模型利用，专家价值模型误差也可能传递；棋题指标、格式指标与完整对局胜率需分别报告。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

While reinforcement learning (RL) for large language models (LLMs) has shown promise in mathematical reasoning, strategic reasoning for LLMs using RL remains largely unexplored. We investigate whether LLMs can develop strategic reasoning capabilities through RL in chess. To this end, we leverage a chess-pretrained action-value network to provide dense reward on the LLM's output move quality, which can be seen as a form of knowledge distillation. Our experiments show that our distillation-based dense rewards often outperform sparse binary rewards. However, surprisingly, all models plateau far below expert levels. We provide SFT and RL ablations on chess reasoning training and find evidence that this limitation stems from a deficit in the pretrained models' internal understanding of chess-a deficit which RL alone may not be able to fully overcome. The code is available at https://github.com/krafton-ai/Chess-R1.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:48.232981+00:00。
- PDF SHA-256：`d65362b20857e12afa809e4b6e6a4bae4591cd04021e043b20107bc97ed2bc40`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
