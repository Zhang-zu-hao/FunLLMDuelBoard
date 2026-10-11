# 24. Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model

- 相关性排序：24；相关性分数：75/100（人工判断，非引用量或论文质量评分）。
- 分类：学习世界模型与规划。
- 作者：Schrittwieser, Julian; Antonoglou, Ioannis; Hubert, Thomas; Simonyan, Karen; Sifre, Laurent; Schmitt, Simon; Guez, Arthur; Lockhart, Edward; Hassabis, Demis; Graepel, Thore; Lillicrap, Timothy; Silver, David。
- 官方页面：[Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265)。
- 初始/发表日期：2019/11/19。
- 下载版本：[1911.08265v2](https://arxiv.org/abs/1911.08265v2)。
- DOI：[10.1038/s41586-020-03051-4](https://doi.org/10.1038/s41586-020-03051-4)。
- 本地原始 PDF：[24_MuZero_Learned_Model_Planning.pdf](24_MuZero_Learned_Model_Planning.pdf)（21 页）。
- 自动提取全文：[24_MuZero_Learned_Model_Planning.full.md](24_MuZero_Learned_Model_Planning.full.md)。

## 中文导读

结合学习到的模型与规划，研究在棋类和 Atari 等环境中的强化学习决策。提供表示、预测、动态模型和搜索相结合的经典框架。

## 与 LLMDB 的关系

为共享棋类表示和潜在规划提供背景；项目已有精确规则环境，因此更适合作为研究对照，而不是替代规则真值。

## 可落地的实验

比较精确规则环境规划和学习模型规划；分别测量状态预测误差、动作价值与搜索收益；在相同棋种和总预算下评估。

## 阅读边界

有精确棋类规则时未必需要学习动态模型；不同游戏分别训练的实验不能冒充一个共享多棋种模型的证据。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Constructing agents with planning capabilities has long been one of the main challenges in the pursuit of artificial intelligence. Tree-based planning methods have enjoyed huge success in challenging domains, such as chess and Go, where a perfect simulator is available. However, in real-world problems the dynamics governing the environment are often complex and unknown. In this work we present the MuZero algorithm which, by combining a tree-based search with a learned model, achieves superhuman performance in a range of challenging and visually complex domains, without any knowledge of their underlying dynamics. MuZero learns a model that, when applied iteratively, predicts the quantities most directly relevant to planning: the reward, the action-selection policy, and the value function. When evaluated on 57 different Atari games - the canonical video game environment for testing AI techniques, in which model-based planning approaches have historically struggled - our new algorithm achieved a new state of the art. When evaluated on Go, chess and shogi, without any knowledge of the game rules, MuZero matched the superhuman performance of the AlphaZero algorithm that was supplied with the game rules.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:17.708922+00:00。
- PDF SHA-256：`25588ee1d48690b33359a08a42fadfe86335aefefeee241d465b8bbd5eaa445c`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
