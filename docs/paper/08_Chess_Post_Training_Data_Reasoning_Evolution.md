# 08. How Reasoning Evolves from Post-Training Data: An Empirical Study Using Chess

- 相关性排序：8；相关性分数：96/100（人工判断，非引用量或论文质量评分）。
- 分类：最佳着与多步轨迹监督。
- 作者：Dionisopoulos, Lucas; Majamaki, Nicklas; Ammanabrolu, Prithviraj。
- 官方页面：[How Reasoning Evolves from Post-Training Data: An Empirical Study Using Chess](https://arxiv.org/abs/2604.05134)。
- 初始/发表日期：2026/04/06。
- 下载版本：[2604.05134v2](https://arxiv.org/abs/2604.05134v2)。
- 本地原始 PDF：[08_Chess_Post_Training_Data_Reasoning_Evolution.pdf](08_Chess_Post_Training_Data_Reasoning_Evolution.pdf)（32 页）。
- 自动提取全文：[08_Chess_Post_Training_Data_Reasoning_Evolution.full.md](08_Chess_Post_Training_Data_Reasoning_Evolution.full.md)。

## 中文导读

以国际象棋研究不同后训练数据如何影响推理演化，比较最佳着预测、多步轨迹监督及其后续 RL 表现，特别关注推理忠实性和训练稳定性。

## 与 LLMDB 的关系

当前样本主要监督单个动作和短模板 chat；该工作为是否加入专家变化轨迹、如何再接 GRPO 提供直接数据设计依据。

## 可落地的实验

固定 token 预算，比较 top-1 单着、带短变化轨迹、带解释轨迹的 SFT；用相同 RL 配置续训，检查训练稳定性、棋力和解释事实/因果一致性。

## 阅读边界

高最佳着准确率不一定代表解释忠实；更多轨迹也会增加序列长度和训练成本，必须控制数据量与计算预算。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

We study how reasoning evolves in a language model -- from supervised fine-tuning (SFT) to reinforcement learning (RL) -- by analyzing how a set of theoretically-inspired datasets influences language model performance in chess. We find that fine-tuning a model to directly predict the best move leads to effective RL and the strongest downstream performance -- however, the RL stage elicits \textit{unfaithful} reasoning (reasoning inconsistent with the chosen move). Alternatively, training on multi-move trajectories yields comparable downstream performance with faithful reasoning and more stable RL. We analyze multiple qualitative and quantitative measures and highlight how these evolve from SFT through RL; we find several SFT-checkpoint metrics -- spanning evaluation performance, hallucination rates, and reasoning quality -- to be predictive of post-RL model performance. Finally, we ground our results with an experiment measuring \textit{chess information density} in our custom datasets. We release models as well as training data, evaluations, and code that allowed us to surpass leading open-source reasoning models in chess with a 7B-parameter model. Code, models, and data are available at https://github.com/lucasdino/lang-chess.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:03:43.931713+00:00。
- PDF SHA-256：`80346d63133540cb4968f31f4aa406c638b4645466d5b179f16fa8291148e249`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
