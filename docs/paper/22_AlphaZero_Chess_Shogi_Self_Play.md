# 22. Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm

- 相关性排序：22；相关性分数：78/100（人工判断，非引用量或论文质量评分）。
- 分类：棋类搜索与自博弈基线。
- 作者：Silver, David; Hubert, Thomas; Schrittwieser, Julian; Antonoglou, Ioannis; Lai, Matthew; Guez, Arthur; Lanctot, Marc; Sifre, Laurent; Kumaran, Dharshan; Graepel, Thore; Lillicrap, Timothy; Simonyan, Karen; Hassabis, Demis。
- 官方页面：[Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815)。
- 初始/发表日期：2017/12/05。
- 下载版本：[1712.01815v1](https://arxiv.org/abs/1712.01815v1)。
- 本地原始 PDF：[22_AlphaZero_Chess_Shogi_Self_Play.pdf](22_AlphaZero_Chess_Shogi_Self_Play.pdf)（19 页）。
- 自动提取全文：[22_AlphaZero_Chess_Shogi_Self_Play.full.md](22_AlphaZero_Chess_Shogi_Self_Play.full.md)。

## 中文导读

将策略/价值网络与蒙特卡洛树搜索、自博弈相结合，研究通用算法在国际象棋、将棋等棋类上的表现。是策略网络和搜索闭环的基础工作。

## 与 LLMDB 的关系

对应 train/net.py、train/variant_net.py 的非语言模型策略/价值基线，以及未来使用搜索访问分布作为监督目标的方向。

## 可落地的实验

用规则环境与统一算力预算建立策略/价值 + 搜索基线，再比较 LLM 候选排序是否真正减少搜索成本；对齐完整系统预算而非只对齐模型大小。

## 阅读边界

通用算法不意味着一个权重同时覆盖所有游戏；不要把现代 LLM 的棋谱 SFT 与 AlphaZero 自博弈训练视作同一方法。本地为 arXiv 预印本，非自动等同于后续 Science 最终版。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

The game of chess is the most widely-studied domain in the history of artificial intelligence. The strongest programs are based on a combination of sophisticated search techniques, domain-specific adaptations, and handcrafted evaluation functions that have been refined by human experts over several decades. In contrast, the AlphaGo Zero program recently achieved superhuman performance in the game of Go, by tabula rasa reinforcement learning from games of self-play. In this paper, we generalise this approach into a single AlphaZero algorithm that can achieve, tabula rasa, superhuman performance in many challenging domains. Starting from random play, and given no domain knowledge except the game rules, AlphaZero achieved within 24 hours a superhuman level of play in the games of chess and shogi (Japanese chess) as well as Go, and convincingly defeated a world-champion program in each case.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:51:12.824451+00:00。
- PDF SHA-256：`26c43408551c22f4fdc98e47f9b4592ab2161fac1ba5df27c897f46d8b6cec7f`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
