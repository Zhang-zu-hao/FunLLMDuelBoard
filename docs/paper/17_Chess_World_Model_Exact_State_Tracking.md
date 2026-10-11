# 17. Chess-World-Model: A 10M-Game Benchmark for Exact State Tracking from Chess Move Sequences

- 相关性排序：17；相关性分数：87/100（人工判断，非引用量或论文质量评分）。
- 分类：精确状态跟踪与分布外评测。
- 作者：Walker, Benjamin; Lyons, Terry。
- 官方页面：[Chess-World-Model: A 10M-Game Benchmark for Exact State Tracking from Chess Move Sequences](https://arxiv.org/abs/2605.30100)。
- 初始/发表日期：2026/05/28。
- 下载版本：[2605.30100v1](https://arxiv.org/abs/2605.30100v1)。
- 本地原始 PDF：[17_Chess_World_Model_Exact_State_Tracking.pdf](17_Chess_World_Model_Exact_State_Tracking.pdf)（20 页）。
- 自动提取全文：[17_Chess_World_Model_Exact_State_Tracking.full.md](17_Chess_World_Model_Exact_State_Tracking.full.md)。

## 中文导读

构建由国际象棋走法序列恢复精确状态的基准，使用真实棋局和分布外合法序列研究模型是否真正掌握状态演化。适合诊断仅依赖常见棋谱模式的模型。

## 与 LLMDB 的关系

当前 prompts 同时提供棋盘和历史，历史与状态不一致时模型可能幻觉；该基准为有限历史、长对局和异常序列的精确状态测试提供路线。

## 可落地的实验

用规则环境生成真实和随机合法棋局；在不同历史长度下评估棋子位置、行棋方、特殊权利和合法动作恢复；添加棋盘与历史冲突的诊断组。

## 阅读边界

精确状态跟踪不等于战略能力；不能把国际象棋特殊权利直接映射到其他棋种，公开基准仍须审查数据许可和污染。

本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。

## 官方英文摘要

World models require state tracking, which is the ability to maintain a correct latent state across action sequences. Existing benchmarks are often synthetic or language-based, limiting their value as tests of structured state updates in realistic domains. We introduce Chess-World-Model, a large-scale state-tracking benchmark built from 10 million real chess games, where models predict the exact board state reached after a sequence of legal moves. Alongside a held-out real-game split, we include an out-of-distribution split from uniformly random legal play, which tests whether models learn the transition rules rather than shortcuts from common human positions. Prior theoretical and empirical work has shown that Transformers struggle to state-track, while input-dependent linear RNNs require expressive state-transition matrices to do so. We therefore benchmark a causal Transformer, block-diagonal SLiCE, Mamba-3, and Gated DeltaNet with negative eigenvalues under a matched interface and training protocol. The recurrent models strongly outperform the Transformer at 3 and 8 million parameters. Real-game performance saturates above 18 million parameters, but the random-uniform split remains discriminative up to 40 million, exposing failures otherwise hidden by scale. Additionally, ablations show that less expressive state-transition mechanisms reduce performance on the out-of-distribution split for all three recurrent models. Together, these results establish Chess-World-Model as a practical large-scale benchmark for state tracking that exposes failures model scale would otherwise conceal.

## 溯源

- 抓取时间（UTC）：2026-09-14T13:05:13.219880+00:00。
- PDF SHA-256：`1a2d990014ef0bc1a3dbe8003134d9a40b23505fa64463ba51d883ff4c4fd63a`。
- 官网版权/许可链接：http://creativecommons.org/licenses/by/4.0/。
- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。
