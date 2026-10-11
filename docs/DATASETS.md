# LLMDB 四棋数据来源

按棋种拆开、样本量足够做监督训练的数据在 `/data/zhangzuhao/experiments/llmdb/four_games/`。构建和两卡/八卡启动方式见 [`FOUR_GAMES.md`](FOUR_GAMES.md)。下面仍是早期混合小样本的来源说明。

棋语模型目前只训练、只服务：**中国象棋、国际象棋、围棋、五子棋**。变体（揭棋等）仍用皮卡鱼 / 搜索 / `engines/zzh/*.pt`，不进 LoRA。

| 棋种 | 公开数据 | 教师引擎 | 说明 |
|---|---|---|---|
| 中国象棋 | WXF 大师谱转 ICCS（[wukong-xiangqi/xqdb](https://github.com/maksimKorzh/wukong-xiangqi/tree/main/xqdb)；GitHub 直链目前只有样例，完整约 4 万局在作者网盘） | **Pikafish**（需 GLIBC≥2.38 的官方 2026 二进制在本机 Ubuntu 22.04 上无法运行，教师回退 `xiangqi.pt`） | 皮卡鱼是当前最强开源象棋引擎之一 |
| 国际象棋 | [Lichess Puzzle DB](https://database.lichess.org/#puzzles)（CC0）、Lichess rated 2013-01 PGN | **Stockfish 16** + `chess.pt` | 本机安装的是 sf_16（兼容 GLIBC 2.35）；谜题质量高 |
| 围棋 | [Joe's Go Database](https://pjreddie.com/projects/jgdb/) SGF（公有领域，50 万+ 局） | `go9/13/19.pt` + 规则搜索 | 19 路为主，9/13 路靠自对弈补 |
| 五子棋 | 公开 Gomocup 棋谱若能下到则导入；否则完全靠引擎 | `gomoku15/19.pt` + 规则搜索 | 自由五子，无禁手 |

下载与导入：

```bash
conda activate LLMDB
bash scripts/download_llmdb_datasets.sh
bash scripts/prepare_llmdb_sft.sh
WITH_INFER=1 SKIP_DATA=1 SFT_DATA=/data/zhangzuhao/experiments/llmdb/data/sft_mix.jsonl \
  bash scripts/train_llmdb_2gpu.sh
```

不会覆盖 `engines/zzh/*.pt`，也不会自动替换线上 `best/board-llm`。
