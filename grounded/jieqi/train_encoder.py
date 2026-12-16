#!/usr/bin/env python3
"""揭棋编码器训练入口；共享实现但检查点、配置与信息边界完全独立。"""
from __future__ import annotations

from grounded.xiangqi.train_encoder import main as xiangqi_main


def main() -> None:
    xiangqi_main("jieqi")


if __name__ == "__main__":
    main()
