# 02. Bridging the Gap between Expert and Language Models: Concept-guided Chess Commentary Generation and Evaluation

- 相关性排序：2；相关性分数：99/100（人工判断，非引用量或论文质量评分）。
- 分类：引擎知识与解释忠实性。
- 作者：Jaechang Kim; Jinmin Goh; Inseok Hwang; Jaewoong Cho; Jungseul Ok。
- 官方页面：[Bridging the Gap between Expert and Language Models: Concept-guided Chess Commentary Generation and Evaluation](https://aclanthology.org/2025.naacl-long.481/)。
- 初始/发表日期：2025/4。
- DOI：[10.18653/v1/2025.naacl-long.481](https://doi.org/10.18653/v1/2025.naacl-long.481)。
- 发表来源：Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)。
- 本地原始 PDF：[02_Concept_Guided_Chess_Commentary.pdf](02_Concept_Guided_Chess_Commentary.pdf)（20 页）。
- 自动提取全文：[02_Concept_Guided_Chess_Commentary.full.md](02_Concept_Guided_Chess_Commentary.full.md)。

## 中文导读

通过专家模型提供并筛选棋类概念，指导语言模型生成棋局解说，同时研究利用专家知识评估解说内容的方法。重点是连接强棋类专家与自然语言解释，而非仅生成流畅但可能不准确的评论。

## 与 LLMDB 的关系

直接对应 train/teacher.py 的引擎教师和 train/game_ir/comments.py 的中文解释。当前解释主要来自模板，缺乏专家概念证据；这篇论文为‘强引擎决策 + 忠实聊天’提供直接方法与评测对照。

## 可落地的实验

让 Stockfish/皮卡鱼为走法附加关键概念、候选分数和短变化证据；比较模板、裸 LLM、概念指导三组解说，并人工与引擎联合核验阵营、吃子、将军和威胁陈述。

## 阅读边界

自动解说评分仍需人工和规则核验；国际象棋概念体系不能不加适配地用于象棋或围棋。不要把语言流畅度当作解释忠实性。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Deep learning-based expert models have reached superhuman performance in decision-making domains such as chess and Go. However, it is under-explored to explain or comment on given decisions although it is important for model explainability and human education. The outputs of expert models are accurate, but yet difficult to interpret for humans. On the other hand, large language models (LLMs) can produce fluent commentary but are prone to hallucinations due to their limited decision-making capabilities. To bridge this gap between expert models and LLMs, we focus on chess commentary as a representative task of explaining complex decision-making processes through language and address both the generation and evaluation of commentary. We introduce Concept-guided Chess Commentary generation (CCC) for producing commentary and GPT-based Chess Commentary Evaluation (GCC-Eval) for assessing it. CCC integrates the decision-making strengths of expert models with the linguistic fluency of LLMs through prioritized, concept-based explanations. GCC-Eval leverages expert knowledge to evaluate chess commentary based on informativeness and linguistic quality. Experimental results, validated by both human judges and GCC-Eval, demonstrate that CCC generates commentary which is accurate, informative, and fluent.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:01:44.079376+00:00。
- PDF SHA-256：`70d89084a1638c8cb9e10c739486191efeb743305082206881265ed90c5d4b0d`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/; https://creativecommons.org/licenses/by-nc-sa/3.0/; https://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
