# 21. Alphazero-like Tree-Search can Guide Large Language Model Decoding and Training

- 相关性排序：21；相关性分数：81/100（人工判断，非引用量或论文质量评分）。
- 分类：语言模型搜索与训练闭环。
- 作者：Feng, Xidong; Wan, Ziyu; Wen, Muning; McAleer, Stephen Marcus; Wen, Ying; Zhang, Weinan; Wang, Jun。
- 官方页面：[Alphazero-like Tree-Search can Guide Large Language Model Decoding and Training](https://arxiv.org/abs/2309.17179)。
- 初始/发表日期：2023/09/29。
- 下载版本：[2309.17179v2](https://arxiv.org/abs/2309.17179v2)。
- 本地原始 PDF：[21_TS_LLM_AlphaZero_Tree_Search.pdf](21_TS_LLM_AlphaZero_Tree_Search.pdf)（30 页）。
- 自动提取全文：[21_TS_LLM_AlphaZero_Tree_Search.full.md](21_TS_LLM_AlphaZero_Tree_Search.full.md)。

## 中文导读

研究以 AlphaZero 式树搜索指导语言模型解码与训练，利用搜索过程改进生成和决策。它为候选探索、价值估计和搜索数据回灌提供通用框架。

## 与 LLMDB 的关系

对应项目‘引擎候选 + LLM 比较 + 训练回灌’的研究方向，也能帮助区分训练时搜索与推理时搜索的不同收益。

## 可落地的实验

比较一次生成、固定次数采样、树搜索和搜索数据蒸馏；对齐 token/节点预算；确保棋类规则和价值评估由可核验环境提供。

## 阅读边界

通用推理任务上的搜索结果不等于棋类 Elo；语言推理步骤的搜索树与合法着法搜索树需要明确区分。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Recent works like Tree-of-Thought (ToT) and Reasoning via Planning (RAP) aim to augment the reasoning capabilities of LLMs by using tree-search algorithms to guide multi-step reasoning. These methods rely on prompting a pre-trained model to serve as a value function and focus on problems with low search depth. As a result, these methods will not work in domains where the pre-trained LLM does not have enough knowledge to serve as an effective value function or in domains that require long-horizon planning. To address these limitations, we present an AlphaZero-like tree-search learning framework for LLMs (termed TS-LLM), systematically illustrating how tree-search with a learned value function can guide LLM decoding. TS-LLM distinguishes itself in two key ways. (1) Leveraging a learned value function and AlphaZero-like algorithms, our approach can be generally adaptable to a wide range of tasks, language models of any size, and tasks of varying search depths. (2) Our approach can guide LLMs during both inference and training, iteratively improving the LLM. Empirical results across reasoning, planning, alignment, and decision-making tasks show that TS-LLM outperforms existing approaches and can handle trees with a depth of 64.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:10.575286+00:00。
- PDF SHA-256：`5786e069ad57801c1322eea384d094d77b1aa396a1a2f22a0c92584ffae64ab8`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
