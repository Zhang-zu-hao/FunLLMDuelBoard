# 27. Qwen2.5 Technical Report

- 相关性排序：27；相关性分数：68/100（人工判断，非引用量或论文质量评分）。
- 分类：当前中文基座背景。
- 作者：Qwen; Yang, An; Yang, Baosong; Zhang, Beichen; Hui, Binyuan; Zheng, Bo; Yu, Bowen; Li, Chengyuan; Liu, Dayiheng; Huang, Fei; Wei, Haoran; Lin, Huan; Yang, Jian; Tu, Jianhong; Zhang, Jianwei; Yang, Jianxin; Yang, Jiaxi; Zhou, Jingren; Lin, Junyang; Dang, Kai; Lu, Keming; Bao, Keqin; Yang, Kexin; Yu, Le; Li, Mei; Xue, Mingfeng; Zhang, Pei; Zhu, Qin; Men, Rui; Lin, Runji; Li, Tianhao; Tang, Tianyi; Xia, Tingyu; Ren, Xingzhang; Ren, Xuancheng; Fan, Yang; Su, Yang; Zhang, Yichang; Wan, Yu; Liu, Yuqiong; Cui, Zeyu; Zhang, Zhenru; Qiu, Zihan。
- 官方页面：[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)。
- 初始/发表日期：2024/12/19。
- 下载版本：[2412.15115v2](https://arxiv.org/abs/2412.15115v2)。
- 本地原始 PDF：[27_Qwen25_Technical_Report.pdf](27_Qwen25_Technical_Report.pdf)（26 页）。
- 自动提取全文：[27_Qwen25_Technical_Report.full.md](27_Qwen25_Technical_Report.full.md)。

## 中文导读

介绍 Qwen2.5 模型系列的训练与能力，提供中文及结构化输出等通用基座背景。它帮助理解当前 Qwen2.5-7B-Instruct 初始化的已有能力。

## 与 LLMDB 的关系

当前 SFT 与续训均基于 Qwen2.5-7B-Instruct；技术报告可作为模型来源引用，但不能作为棋类能力提升的证据。

## 可落地的实验

固定基座 revision，比较原始 Instruct、棋谱 SFT 和走法+聊天 SFT；保留中文对话与 JSON 输出的通用回归测试，判断领域微调是否损害基座能力。

## 阅读边界

系列技术报告不等于特定 checkpoint 的全部模型卡与许可证；必须额外记录本地权重的精确 revision 和使用条件。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

In this report, we introduce Qwen2.5, a comprehensive series of large language models (LLMs) designed to meet diverse needs. Compared to previous iterations, Qwen 2.5 has been significantly improved during both the pre-training and post-training stages. In terms of pre-training, we have scaled the high-quality pre-training datasets from the previous 7 trillion tokens to 18 trillion tokens. This provides a strong foundation for common sense, expert knowledge, and reasoning capabilities. In terms of post-training, we implement intricate supervised finetuning with over 1 million samples, as well as multistage reinforcement learning. Post-training techniques enhance human preference, and notably improve long text generation, structural data analysis, and instruction following. To handle diverse and varied use cases effectively, we present Qwen2.5 LLM series in rich sizes. Open-weight offerings include base and instruction-tuned models, with quantized versions available. In addition, for hosted solutions, the proprietary models currently include two mixture-of-experts (MoE) variants: Qwen2.5-Turbo and Qwen2.5-Plus, both available from Alibaba Cloud Model Studio. Qwen2.5 has demonstrated top-tier performance on a wide range of benchmarks evaluating language understanding, reasoning, mathematics, coding, human preference alignment, etc. Specifically, the open-weight flagship Qwen2.5-72B-Instruct outperforms a number of open and proprietary models and demonstrates competitive performance to the state-of-the-art open-weight model, Llama-3-405B-Instruct, which is around 5 times larger. Qwen2.5-Turbo and Qwen2.5-Plus offer superior cost-effectiveness while performing competitively against GPT-4o-mini and GPT-4o respectively. Additionally, as the foundation, Qwen2.5 models have been instrumental in training specialized models such as Qwen2.5-Math, Qwen2.5-Coder, QwQ, and multimodal models.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:24.845697+00:00。
- PDF SHA-256：`73b3292bead3ac8896679d3ac8be87439756faf356566cbda3ccc8a3dc7d79d3`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
