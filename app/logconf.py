"""运行期日志配置。

- 所有 app.* 模块用 ``logging.getLogger(__name__)``；
- 日志同时落 ``logs/llmdb.log``（按大小轮转）并向上 propagate 到 root ——
  经 uvicorn 启动时由 uvicorn 的控制台 handler 输出，脚本直跑时这里补一个
  StreamHandler，避免日志静默；
- 训练/评测脚本是批处理作业，stdout 即产物（含 JSON 汇总行），不用本模块。
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config import ROOT

_CONFIGURED = False

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = os.environ.get("LLMDB_LOG_LEVEL", "INFO").strip().upper() or "INFO"
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)

    log_file = Path(os.environ.get("LLMDB_LOG_FILE", ROOT / "logs" / "llmdb.log"))
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter(_FORMAT))
        app_logger.addHandler(handler)
    except OSError:
        # 日志目录不可写时不应阻止服务启动。
        app_logger.warning("无法初始化文件日志：%s", log_file, exc_info=True)

    if not logging.getLogger().handlers:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT))
        logging.getLogger().addHandler(console)
        logging.getLogger().setLevel(level)

    _CONFIGURED = True
