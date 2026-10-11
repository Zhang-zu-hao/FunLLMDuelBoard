# 06. Explore the Reasoning Capability of LLMs in the Chess Testbed

- 相关性排序：6；相关性分数：97/100（人工判断，非引用量或论文质量评分）。
- 分类：棋局推理与解释数据。
- 作者：Wang, Shu; Ji, Lei; Wang, Renxi; Zhao, Wenxiao; Liu, Haokun; Hou, Yifan; Wu, Ying Nian。
- 官方页面：[Explore the Reasoning Capability of LLMs in the Chess Testbed](https://arxiv.org/abs/2411.06655)。
- 初始/发表日期：2024/11/11。
- 下载版本：[2411.06655v2](https://arxiv.org/abs/2411.06655v2)。
- 本地原始 PDF：[06_MATE_Chess_Reasoning.pdf](06_MATE_Chess_Reasoning.pdf)（12 页）。
- 自动提取全文：[06_MATE_Chess_Reasoning.full.md](06_MATE_Chess_Reasoning.full.md)。

## 中文导读

利用国际象棋作为推理测试环境，研究语言模型的局面理解、战术和策略推理。棋局推理数据和评测方式可帮助区分‘输出格式学会了’与‘真正理解局面’。

## 与 LLMDB 的关系

对应当前 tactic、compare、chat 多任务样本；可为模板式解释补充更有信息量的局面分析，并为 train/replay/dataset.py 的文本监督提供独立能力评测。

## 可落地的实验

引入独立战术/策略局面集；比较无历史、有历史、完整 FEN 与棋盘文本表示；拆分动作正确性、关键概念正确性和中文表达指标。

## 阅读边界

必须核对数据许可和训练/测试交叉污染；模型写出合理推理文本并不保证走法正确，国际象棋结论需要跨棋种验证。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

Reasoning is a central capability of human intelligence. In recent years, with the advent of large-scale datasets, pretrained large language models have emerged with new capabilities, including reasoning. However, these models still struggle with long-term, complex reasoning tasks, such as playing chess. Based on the observation that expert chess players employ a dual approach combining long-term strategic play with short-term tactical play along with language explanation, we propose improving the reasoning capability of large language models in chess by integrating annotated strategy and tactic. Specifically, we collect a dataset named MATE, which consists of 1 million chess positions with candidate moves annotated by chess experts for strategy and tactics. We finetune the LLaMA-3-8B model and compare it against state-of-the-art commercial language models in the task of selecting better chess moves. Our experiments show that our models perform better than GPT, Claude, and Gemini models. We find that language explanations can enhance the reasoning capability of large language models.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:43.004921+00:00。
- PDF SHA-256：`6cda6d299d3c52920c892ffd8a744d725cf88832d512a1838e7ae0ff587f9810`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
