# 16. Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models

- 相关性排序：16；相关性分数：88/100（人工判断，非引用量或论文质量评分）。
- 分类：状态跟踪与棋盘表示。
- 作者：Karvonen, Adam。
- 官方页面：[Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models](https://arxiv.org/abs/2403.15498)。
- 初始/发表日期：2024/03/21。
- 下载版本：[2403.15498v2](https://arxiv.org/abs/2403.15498v2)。
- 本地原始 PDF：[16_Chess_Language_Model_World_Models.pdf](16_Chess_Language_Model_World_Models.pdf)（14 页）。
- 自动提取全文：[16_Chess_Language_Model_World_Models.full.md](16_Chess_Language_Model_World_Models.full.md)。

## 中文导读

通过棋类语言模型研究内部世界模型和隐变量估计，分析模型是否形成与棋盘真实状态对应的表示。为识别‘棋谱续写’是否真的追踪局面提供方法。

## 与 LLMDB 的关系

当前输入同时包含局面字符串、棋盘文本和历史着法；模型可能依赖表面语言模式。状态探针和反事实测试可以诊断非法走法、阵营混淆和不存在的棋子。

## 可落地的实验

对内部表示训练棋子位置/行棋方探针；构造棋盘改变但聊天风格不变的反事实局面；比较完整状态与仅历史输入下的状态恢复正确率。

## 阅读边界

可线性解码状态不等于模型因果使用该状态，也不保证棋力；解释探针结论时需要干预和行为测试。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Language models have shown unprecedented capabilities, sparking debate over the source of their performance. Is it merely the outcome of learning syntactic patterns and surface level statistics, or do they extract semantics and a world model from the text? Prior work by Li et al. investigated this by training a GPT model on synthetic, randomly generated Othello games and found that the model learned an internal representation of the board state. We extend this work into the more complex domain of chess, training on real games and investigating our model's internal representations using linear probes and contrastive activations. The model is given no a priori knowledge of the game and is solely trained on next character prediction, yet we find evidence of internal representations of board state. We validate these internal representations by using them to make interventions on the model's activations and edit its internal board state. Unlike Li et al's prior synthetic dataset approach, our analysis finds that the model also learns to estimate latent variables like player skill to better predict the next character. We derive a player skill vector and add it to the model, improving the model's win rate by up to 2.6 times.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:00.976865+00:00。
- PDF SHA-256：`fae80c521f3c5e5b4f1b949aae739d98817d095b0e12866e04479b67a5b0656d`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
