# 25. LoRA: Low-Rank Adaptation of Large Language Models

- 相关性排序：25；相关性分数：72/100（人工判断，非引用量或论文质量评分）。
- 分类：当前微调实现基础。
- 作者：Hu, Edward J.; Shen, Yelong; Wallis, Phillip; Allen-Zhu, Zeyuan; Li, Yuanzhi; Wang, Shean; Wang, Lu; Chen, Weizhu。
- 官方页面：[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)。
- 初始/发表日期：2021/06/17。
- 下载版本：[2106.09685v2](https://arxiv.org/abs/2106.09685v2)。
- 本地原始 PDF：[25_LoRA_Low_Rank_Adaptation.pdf](25_LoRA_Low_Rank_Adaptation.pdf)（26 页）。
- 自动提取全文：[25_LoRA_Low_Rank_Adaptation.full.md](25_LoRA_Low_Rank_Adaptation.full.md)。

## 中文导读

通过低秩可训练矩阵适配大型语言模型，在冻结大部分基座参数的情况下完成下游任务微调。是当前 PEFT LoRA 训练方式的基础文献。

## 与 LLMDB 的关系

当前训练使用 r=64、alpha=128，并作用于注意力和 MLP 投影；论文有助于设计 rank、目标模块和共享/每棋种 adapter 对照。

## 可落地的实验

在固定训练 token 下比较 r=8/16/32/64、仅注意力与注意力+MLP；报告训练参数、显存、速度和每棋种能力，检查高 rank 是否只拟合模板。

## 阅读边界

LoRA 的参数效率不意味着显存与 rank 线性对应，也不保证四棋正迁移；必须按实际基座和序列长度测量。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

An important paradigm of natural language processing consists of large-scale pre-training on general domain data and adaptation to particular tasks or domains. As we pre-train larger models, full fine-tuning, which retrains all model parameters, becomes less feasible. Using GPT-3 175B as an example -- deploying independent instances of fine-tuned models, each with 175B parameters, is prohibitively expensive. We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing the number of trainable parameters for downstream tasks. Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times. LoRA performs on-par or better than fine-tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite having fewer trainable parameters, a higher training throughput, and, unlike adapters, no additional inference latency. We also provide an empirical investigation into rank-deficiency in language model adaptation, which sheds light on the efficacy of LoRA. We release a package that facilitates the integration of LoRA with PyTorch models and provide our implementations and model checkpoints for RoBERTa, DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:20.187971+00:00。
- PDF SHA-256：`e9a0d3128767db616085dc0f4e6e455e672e89af823e8ed1282793682787395a`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
