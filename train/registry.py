"""candidate / best 注册，不覆盖线上 engines/policy_net/*.pt。"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from app.config import ROOT
from train.paths import BEST_DIR, CANDIDATE_DIR, ensure_dirs


def promote(src: str, name: str = "board-llm") -> Path:
    ensure_dirs()
    src_p = Path(src)
    if not src_p.is_dir():
        raise FileNotFoundError(src)
    dest = BEST_DIR / name
    tmp = BEST_DIR / f".{name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src_p, tmp)
    (tmp / "promote.json").write_text(json.dumps({
        "src": str(src_p), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "name": name,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if dest.exists():
        bak = BEST_DIR / f"{name}.bak"
        if bak.exists():
            shutil.rmtree(bak)
        dest.rename(bak)
    tmp.rename(dest)
    live = ROOT / "engines" / "policy_net" / name
    if live.exists() or live.is_symlink():
        if live.is_dir() and not live.is_symlink():
            shutil.rmtree(live)
        else:
            live.unlink()
    live.symlink_to(dest)
    return dest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", required=True)
    p.add_argument("--name", default="board-llm")
    args = p.parse_args()
    dest = promote(args.candidate, args.name)
    print(dest)


if __name__ == "__main__":
    main()
