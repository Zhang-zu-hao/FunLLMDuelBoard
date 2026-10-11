"""LLMDB 训练包。请使用 ``python -m train.loop`` 或 ``bash train/queue.sh``。"""

try:  # 旧 XIANGQI_*/LLMBOARD_*/FUNNYBOARD_* 环境变量名兼容
    from app import env_compat  # noqa: F401
except ImportError:
    pass
