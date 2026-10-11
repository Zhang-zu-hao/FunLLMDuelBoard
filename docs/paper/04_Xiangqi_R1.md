# 04. Xiangqi-R1: Enhancing Spatial Strategic Reasoning in LLMs for Chinese Chess via Reinforcement Learning

- 相关性排序：4；相关性分数：98/100（人工判断，非引用量或论文质量评分）。
- 分类：中国象棋与引擎奖励后训练。
- 作者：Chen, Yuhao; Liu, Shuochen; Lyu, Yuanjie; Zhang, Chao; Shi, Jiayao; Xu, Tong。
- 官方页面：[Xiangqi-R1: Enhancing Spatial Strategic Reasoning in LLMs for Chinese Chess via Reinforcement Learning](https://arxiv.org/abs/2507.12215)。
- 初始/发表日期：2025/07/16。
- 下载版本：[2507.12215v2](https://arxiv.org/abs/2507.12215v2)。
- 本地原始 PDF：[04_Xiangqi_R1.pdf](04_Xiangqi_R1.pdf)（13 页）。
- 自动提取全文：[04_Xiangqi_R1.full.md](04_Xiangqi_R1.full.md)。

## 中文导读

面向中国象棋空间和战略推理，研究使用强化学习改进语言模型，并将棋类专家反馈纳入后训练。它为中文象棋语言模型的走法、分析和格式约束提供专项对照。

## 与 LLMDB 的关系

与 Qwen 中文基座、中国象棋模式、皮卡鱼教师和结构化 JSON 走法高度匹配。当前进程为 SFT，而该论文主要用于设计后续引擎奖励与解释奖励实验。

## 可落地的实验

构建固定中国象棋局面集，对照 SFT 与 SFT+RL；分别记录合法率、皮卡鱼分差、战术正确率、阵营错误率和解释事实错误率，并限定相同引擎预算。

## 阅读边界

合法率或分析质量提升不等于完整对局 Elo 提升；使用代码、数据或权重前需核实其许可证与精确版本。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Game playing has long served as a fundamental benchmark for evaluating Artificial General Intelligence. While Large Language Models (LLMs) have demonstrated impressive capabilities in general reasoning, their effectiveness in spatial strategic reasoning, which is critical for complex and fully observable board games, remains insufficiently explored. In this work, we adopt Chinese Chess (Xiangqi) as a challenging and rich testbed due to its intricate rules and spatial complexity. To advance LLMs' strategic competence in such environments, we propose a training framework tailored to Xiangqi, built upon a large-scale dataset of five million board-move pairs enhanced with expert annotations and engine evaluations. Building on this foundation, we introduce Xiangqi-R1, a 7B-parameter model trained in multi-stage manner. Our Experimental results indicate that, despite their size and power, general-purpose LLMs struggle to achieve satisfactory performance in these tasks. Compared to general-purpose LLMs, Xiangqi-R1 greatly advances with an 18% rise in move legality and a 22% boost in analysis accuracy. Our results point to a promising path for creating general strategic intelligence in complex areas.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:40.481959+00:00。
- PDF SHA-256：`284959656f4d5d8588705337c70315ef4c0e1a589ad45975d0e5dfed41425165`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
