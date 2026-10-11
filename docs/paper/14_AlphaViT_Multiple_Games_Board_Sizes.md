# 14. AlphaViT: A flexible game-playing AI for multiple games and variable board sizes

- 相关性排序：14；相关性分数：90/100（人工判断，非引用量或论文质量评分）。
- 分类：多棋种与棋盘尺寸迁移。
- 作者：Fujita, Kazuhisa。
- 官方页面：[AlphaViT: A flexible game-playing AI for multiple games and variable board sizes](https://arxiv.org/abs/2408.13871)。
- 初始/发表日期：2024/08/25。
- 下载版本：[2408.13871v3](https://arxiv.org/abs/2408.13871v3)。
- DOI：[10.7717/peerj-cs.3403](https://doi.org/10.7717/peerj-cs.3403)。
- 本地原始 PDF：[14_AlphaViT_Multiple_Games_Board_Sizes.pdf](14_AlphaViT_Multiple_Games_Board_Sizes.pdf)（32 页）。
- 自动提取全文：[14_AlphaViT_Multiple_Games_Board_Sizes.full.md](14_AlphaViT_Multiple_Games_Board_Sizes.full.md)。

## 中文导读

研究适用于多个棋盘游戏和可变棋盘尺寸的游戏 AI，通过共享表示和可变动作空间减少为每种棋盘单独设计网络的需求。为五子棋和围棋尺寸迁移提供结构性参考。

## 与 LLMDB 的关系

直接对应 go9/go13/go19 与 gomoku15/gomoku19 多尺寸设置，以及共享模型与独立每棋种策略网络之间的对照。

## 可落地的实验

比较共享主干、每棋种 LoRA 和独立模型；训练小棋盘后测试大棋盘；统计各棋种正/负迁移，并使用动态合法动作掩码。

## 阅读边界

它是游戏专项架构，不能包装为语言模型成果；实际覆盖棋种与本项目并不完全相同，需分别验证规则和动作编码。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

We present three game-playing agents incorporating Vision Transformers (ViT) into the AlphaZero framework: AlphaViT, AlphaViD (AlphaViT with a transformer decoder), and AlphaVDA (AlphaViD with learnable action embeddings). These agents can play multiple board games of varying sizes using a single neural network with shared weights, thus overcoming AlphaZero's limitation of fixed board sizes. AlphaViT employs only a transformer encoder, whereas AlphaViD and AlphaVDA incorporate both a transformer encoder and a decoder. In AlphaViD, the decoder processes outputs from the encoder, whereas AlphaVDA uses learnable embeddings as the decoder inputs. The additional decoder in AlphaViD and AlphaVDA provides flexibility to adapt to various action spaces and board sizes. Experimental results show that the proposed agents, trained on either individual games or on multiple games simultaneously, consistently outperform traditional algorithms, such as Minimax and Monte Carlo Tree Search. They approach the performance of AlphaZero despite relying on a single deep neural network (DNN) with shared weights. In particular, AlphaViT performs strongly across all evaluated games. Furthermore, fine-tuning the DNN with weights pre-trained on small board games accelerates convergence and improves performance, particularly in Gomoku. Interestingly, simultaneous training on multiple games yields performance comparable to, or even surpassing, that of single-game training. These results indicate the potential of transformer-based architectures for developing more flexible and robust game-playing AI agents that excel in multiple games and dynamic environments.

## 溯源

- 抓取时间（UTC）：2026-09-14T12:50:58.643319+00:00。
- PDF SHA-256：`78b971a1b7f36111c907ff020c77dbf3ba4988902b2c9480acaa258d2fc2b61f`。
- 官网版权/许可链接：http://arxiv.org/licenses/nonexclusive-distrib/1.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
