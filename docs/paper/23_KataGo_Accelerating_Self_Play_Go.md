# 23. Accelerating Self-Play Learning in Go

- 相关性排序：23；相关性分数：77/100（人工判断，非引用量或论文质量评分）。
- 分类：围棋训练与多头监督。
- 作者：Wu, David J.。
- 官方页面：[Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)。
- 初始/发表日期：2019/02/27。
- 下载版本：[1902.10565v5](https://arxiv.org/abs/1902.10565v5)。
- 本地原始 PDF：[23_KataGo_Accelerating_Self_Play_Go.pdf](23_KataGo_Accelerating_Self_Play_Go.pdf)（28 页）。
- 自动提取全文：[23_KataGo_Accelerating_Self_Play_Go.full.md](23_KataGo_Accelerating_Self_Play_Go.full.md)。

## 中文导读

针对围棋自博弈训练效率研究数据、网络和辅助监督方法，是 KataGo 的重要方法论文。为围棋价值、比分和棋盘相关辅助目标提供专项参考。

## 与 LLMDB 的关系

当前围棋样本少，且教师可能使用已有网络或通用搜索；该论文为后续接入强围棋教师和棋种专项监督提供依据。

## 可落地的实验

在 9/13/19 路分别增加价值、比分或棋盘相关辅助监督；比较仅走法 SFT 和围棋专项多头目标，并测量样本效率与终局计分正确性。

## 阅读边界

不能假设当前项目已使用 KataGo；应核对中国规则、贴目、同形禁着和终局计分协议，避免教师与环境规则不一致。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

By introducing several improvements to the AlphaZero process and architecture, we greatly accelerate self-play learning in Go, achieving a 50x reduction in computation over comparable methods. Like AlphaZero and replications such as ELF OpenGo and Leela Zero, our bot KataGo only learns from neural-net-guided Monte Carlo tree search self-play. But whereas AlphaZero required thousands of TPUs over several days and ELF required thousands of GPUs over two weeks, KataGo surpasses ELF's final model after only 19 days on fewer than 30 GPUs. Much of the speedup involves non-domain-specific improvements that might directly transfer to other problems. Further gains from domain-specific techniques reveal the remaining efficiency gap between the best methods and purely general methods such as AlphaZero. Our work is a step towards making learning in state spaces as large as Go possible without large-scale computational resources.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:15.137478+00:00。
- PDF SHA-256：`d14f28f99584ec0dfab14104023823665b83b9246f3f273331a984a023cf044f`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
