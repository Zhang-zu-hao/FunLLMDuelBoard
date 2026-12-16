"""QUEEN 方法在五子棋上的复现包（独立实验包，不侵入平台代码）。

对应论文 Language Models that Play Chess and Explain Their Moves 的两个组件：
1. 编码器-解码器 + Flamingo 门控跨注意力桥（encoder.py / bridge.py / model.py）；
2. 迭代搜索蒸馏（后续 distill.py）。
本包只依赖 train.game_ir 的五子棋纯逻辑与 app.game 规则环境，不反向依赖平台服务。
"""
