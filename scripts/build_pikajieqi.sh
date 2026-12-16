#!/usr/bin/env bash
set -euo pipefail

revision=bcc83f88ee18760e60903d1a3aaa61ef6f70f2c9
source_repo=${PIKAJIEQI_SOURCE:-https://github.com/brianhliou/pikafish-jieqi-wasm.git}
checkout=${1:?pass a checkout directory for the pinned PikaJieQi engine}
if [[ ! -d $checkout/.git ]]; then
    git clone --depth 1 --single-branch --branch jieqi_old-mistboard "$source_repo" "$checkout"
fi
if [[ $(git -C "$checkout" rev-parse HEAD) != "$revision" ]]; then
    git -C "$checkout" fetch --depth 1 origin "$revision"
    git -C "$checkout" checkout --detach "$revision"
fi

# Upstream initializes 7 entries in each 5-entry Zobrist array. Only 0..4
# are used for the at most five remaining pieces of a given type.
python3 - "$checkout/src/position.cpp" <<'PY'
import sys
from pathlib import Path

source = Path(sys.argv[1])
contents = source.read_bytes()
if b"Key psqDark[PIECE_NB][5];" not in contents:
    raise SystemExit("PikaJieQi Zobrist source differs from the pinned snapshot")
original = b"for (int i = 0; i <= 6; ++i)"
replacement = b"for (int i = 0; i < 5; ++i)"
if contents.count(original) == 1:
    source.write_bytes(contents.replace(original, replacement, 1))
elif replacement + b"\n          Zobrist::psqDark" not in contents.replace(b"\r\n", b"\n"):
    raise SystemExit("PikaJieQi position source differs from the pinned snapshot")
PY

nice -n 12 make -C "$checkout/src" -j2 build ARCH=x86-64-sse41-popcnt
sha256sum "$checkout/src/PikaJieQi"
