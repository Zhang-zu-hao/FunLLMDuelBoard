# 05. Hallucinations on the Board: Tool-Augmented Evaluation of LLM Chess Commentary

- 相关性排序：5；相关性分数：98/100（人工判断，非引用量或论文质量评分）。
- 分类：工具增强解释幻觉评测。
- 作者：Hebbar, S. Ashwin; Sheng, Peiyao; Oh, Sewoong; Viswanath, Pramod。
- 官方页面：[Hallucinations on the Board: Tool-Augmented Evaluation of LLM Chess Commentary](https://arxiv.org/abs/2608.04240)。
- 初始/发表日期：2026/08/04。
- 下载版本：[2608.04240v1](https://arxiv.org/abs/2608.04240v1)。
- 本地原始 PDF：[05_Chess_Commentary_Hallucinations_ACT_Eval.pdf](05_Chess_Commentary_Hallucinations_ACT_Eval.pdf)（23 页）。
- 自动提取全文：[05_Chess_Commentary_Hallucinations_ACT_Eval.full.md](05_Chess_Commentary_Hallucinations_ACT_Eval.full.md)。

## 中文导读

利用工具增强评测分析语言模型棋局解说中的幻觉，将评论拆分为可核验命题，再结合棋类专家和工具检查内容。为解说事实正确性提供比单纯文本相似度更直接的评估路线。

## 与 LLMDB 的关系

对应项目解释中阵营、棋子、将军、吃子、威胁及假设变例的核验；特别适合检验当前低验证 loss 是否掩盖模板复述和棋局事实错误。

## 可落地的实验

将中文 chat 拆成原子命题，区分已发生事实、当前局面与未来假设；调用规则环境和引擎验证，再人工标注一小批形成中文四棋忠实性测试集。

## 阅读边界

自动命题拆分和工具判断自身也会出错；国际象棋工具需针对象棋、围棋、五子棋适配，不要将引擎评价变化当作全部事实真值。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Superhuman game engines in domains like chess have made expert-level evaluations easily accessible, yet they communicate what is true without the natural-language explanations that make such expertise educationally useful to experts and non-experts alike. Large language models could, in principle, bridge this gap, but they frequently hallucinate due to limited domain-specific knowledge, and standard reference-based or LLM-as-a-judge frameworks cannot reliably detect these errors. In this work, we present ACT-Eval, an evaluation framework that decomposes chess commentary into atomic claims and routes them to engine-supported tools and expert-annotated gold references to assess factual correctness, conceptual coverage, and move-quality judgment. We release a benchmark of 325 position--move pairs spanning pedagogical, tournament, and critical positions, including 125 positions with expert-verified gold atoms and a five-class error taxonomy. Evaluating leading proprietary and open-weight models, we find that factual hallucinations remain pervasive in chess commentary: GPT-5.4 without tools produces incorrect sub-claims 22.0% of the time, while smaller open-weight models exceed 40%. Although tool augmentation substantially improves factual correctness and move-quality assessment, coverage of expert strategic and tactical ideas remains limited across all models. Human calibration shows that ACT-Eval's factual judgments fall within the observed range of inter-human agreement, while its coverage scores correlate strongly with human assessments of strategic completeness.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:02:16.248366+00:00。
- PDF SHA-256：`9fd3c42a74f13489b1ba8e42c1a23b4cb122853dcc62abc6a63745760b2566f4`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
