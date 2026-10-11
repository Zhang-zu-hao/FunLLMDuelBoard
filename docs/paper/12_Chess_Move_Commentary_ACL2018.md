# 12. Learning to Generate Move-by-Move Commentary for Chess Games from Large-Scale Social Forum Data

- 相关性排序：12；相关性分数：92/100（人工判断，非引用量或论文质量评分）。
- 分类：棋盘条件解说与数据。
- 作者：Harsh Jhamtani; Varun Gangal; Eduard Hovy; Graham Neubig; Taylor Berg-Kirkpatrick。
- 官方页面：[Learning to Generate Move-by-Move Commentary for Chess Games from Large-Scale Social Forum Data](https://aclanthology.org/P18-1154/)。
- 初始/发表日期：2018/7。
- DOI：[10.18653/v1/P18-1154](https://doi.org/10.18653/v1/P18-1154)。
- 发表来源：Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)。
- 本地原始 PDF：[12_Chess_Move_Commentary_ACL2018.pdf](12_Chess_Move_Commentary_ACL2018.pdf)（11 页）。
- 自动提取全文：[12_Chess_Move_Commentary_ACL2018.full.md](12_Chess_Move_Commentary_ACL2018.full.md)。

## 中文导读

从社交论坛棋谱构建逐步走法解说数据，研究将棋盘和着法信息映射为自然语言评论。虽然早于现代大语言模型，但其棋盘条件生成与人类解说数据设计十分贴近陪练聊天。

## 与 LLMDB 的关系

对应 train/game_ir/comments.py 的解释样本构建；可以用真实人类解说替代部分固定模板，并考察棋盘结构输入是否改善中文棋局说明。

## 可落地的实验

建立经过许可审查的人类逐步解说子集；区分战术、策略、复述走法与闲聊标签；比较模板训练和局面条件人类解说训练的事实正确性与信息量。

## 阅读边界

原始数据通常为英文，中文转换需质量核验；BLEU 等文本重合度不能单独衡量棋局解释正确性，论坛数据也可能包含错误评论。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

This paper examines the problem of generating natural language descriptions of chess games. We introduce a new large-scale chess commentary dataset and propose methods to generate commentary for individual moves in a chess game. The introduced dataset consists of more than 298K chess move-commentary pairs across 11K chess games. We highlight how this task poses unique research challenges in natural language generation: the data contain a large variety of styles of commentary and frequently depend on pragmatic context. We benchmark various baselines and propose an end-to-end trainable neural model which takes into account multiple pragmatic aspects of the game state that may be commented upon to describe a given chess move. Through a human study on predictions for a subset of the data which deals with direct move descriptions, we observe that outputs from our models are rated similar to ground truth commentary texts in terms of correctness and fluency.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:04:25.199074+00:00。
- PDF SHA-256：`2eb0a06061e37b3c77b48cc1d19bde88023de3182f46fffd4bb9b3994ea786b9`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/; https://creativecommons.org/licenses/by-nc-sa/3.0/; https://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
