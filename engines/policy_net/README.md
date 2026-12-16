# 自训练权重

`python -m train.loop` 或 `bash train/queue.sh` 会把中国象棋玩法权重写到本目录：`<mode>.pt`；队列随后用 `python -m train.variant_loop` 生成 `chess.pt`、`go9.pt`、`go13.pt`、`go19.pt`、`gomoku15.pt`、`gomoku19.pt`。

大厅难度选 **自训练**，或 AI 对战里选「自训练模型」，即加载当前棋种对应文件。中国象棋网络为 9×10；其他棋种使用独立尺寸的 96×6 残差网，fp16 存盘。加载前会校验 `game_type` 和 `board_shape`。
