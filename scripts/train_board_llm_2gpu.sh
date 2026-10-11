#!/usr/bin/env bash
# 兼容旧脚本名：转发到 LLMDB 双卡训练，且不再自动 promote 线上权重。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$ROOT/scripts/train_llmdb_2gpu.sh" "$@"
