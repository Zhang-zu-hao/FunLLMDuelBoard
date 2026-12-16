# 15 路五子棋实验说明

训练使用无禁手规则。先用 [15 路配置](../../configs/grounded/gomoku15.yaml) 检查规则、课程问答与编码器，再用独立局面评估预测走法与 Rapfi 的一致率。短流程测试只用于检查代码，整局棋力应另外用固定开局、交换先后手的对战评估。

- 训练产物默认保存在 `artifacts/grounded/gomoku15/`。可用 `GROUNDED_GOMOKU_EXP` 指定其他目录，旧变量 `QUEEN_GOMOKU_EXP` 仍可用。
- 可选的预训练编码器来自 [gomoku_rl](https://github.com/hesic73/gomoku_rl)。将 `GROUNDED_GOMOKU_GOMOKU_RL` 设为可信的本地源码目录，检查点相对路径为 `pretrained_models/15_15/ppo/0.pt`。仓库不附带上游权重。
- 通过 `RAPFI_BIN` 或 `GROUNDED_GOMOKU_RAPFI` 指定引擎。保存版本、权重、每手时间和有明确评分的样本数，以便区分首选着法命中率和价值相关性。

可从项目根目录运行 `python -m unittest discover -s tests -p 'test_grounded_gomoku.py'`。部分测试会在缺少可选引擎或预训练网络时跳过。
