# 命名与目录迁移

本版统一了训练脚本、模型模块和服务名称。升级时保留已有权重和数据目录，按以下映射更新调用命令。

## 核心对照

| 旧名 | 新名 | 类型 |
|---|---|---|
| queen_gomoku | grounded/core + grounded/gomoku | 代码包 |
| gomoku_llm | experiments/gomoku_language | 实验目录/包 |
| app/ai/queen.py | app/ai/grounded_board.py | 模块 |
| app/ai/zzh.py | app/ai/policy_net.py | 模块 |
| QueenEngine / ZzhEngine | GroundedBoardEngine / PolicyNetEngine | 类 |
| queen-pawn8 / queen-hce4 | grounded-chess-a / grounded-chess-b | 引擎 ID |
| engines/zzh | engines/policy_net | 权重目录 |
| train/four | train/joint_sft_v1 | 训练管线 |
| train/play_sft | train/move_sft | 训练管线 |
| LLMDB_QUEEN_* | LLMDB_GROUNDED_* | 环境变量 |
| LLMDB_ZZH_* | LLMDB_POLICY_NET_* | 环境变量 |
| QUEEN_GOMOKU_* | GROUNDED_GOMOKU_* | 环境变量 |
| scripts/four | scripts/joint_sft_v1 | [四棋分开训练](FOUR_GAMES.md) |
| scripts/play_sft | scripts/move_sft | [着法训练](PLAY_SFT.md) |

## 迁移已有配置

- 使用 `python -m train.move_sft.check --game chess --sample 200` 等新模块命令。着法配置仍在 `configs/play_sft/`，适配器清单仍叫 `play_sft_manifest.json`。五子棋独立实验从 `experiments/gomoku_language/` 运行，包名为 `gomoku_language`。
- `LLMDB_EXP` 默认指向仓库的 `artifacts/`。沿用旧实验时把它设为已有实验根目录。对局默认写入其下的 `records/`，也可独立设置 `LLMDB_RECORDS_DIR`。升级不会自动移动文件。
- 自训练策略优先从 `engines/policy_net/` 读取，同名文件只列一次，缺少的文件逐个回退到 `engines/zzh/`。自定义目录可设置 `LLMDB_POLICY_NET_DIR` 或旧名 `LLMDB_ZZH_DIR`，前者优先。显式指定后只在该目录查找自训练权重。
- 大厅生成的权重 ID 形如 `pt:policy_net/xiangqi.pt`。`pt:policy-net/xiangqi.pt` 和 `pt:zzh/xiangqi.pt` 仍可解析。上传目录由 `LLMDB_LOCAL_AI_DIR` 指定，默认 `engines/local/`，对应 `pt:local/文件名.pt`。文件名保留大小写。
- 旧模块 `app.ai.queen`、`app.ai.zzh` 转发至新实现。`queen` 和 `queen-pawn8` 指向 `grounded-chess-a`。原有 `LLMDB_QUEEN_URLS` 可继续使用，建议改为 `LLMDB_GROUNDED_URLS`。
- 运行 `PYTHONPATH=tests python -m unittest -v test_policy_net_paths` 检查新旧目录、别名与加载。实际引擎冒烟见[测试说明](TESTING.md)。
