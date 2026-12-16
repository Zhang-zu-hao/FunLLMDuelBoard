#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/train.sh" go 2
