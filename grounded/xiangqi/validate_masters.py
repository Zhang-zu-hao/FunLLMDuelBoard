"""在固定编码器上用大师实战局面盲测 Pikafish 首选一致率与价值排序。"""
from __future__ import annotations

import argparse
import random
import zipfile
from pathlib import Path

import torch

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.game_adapter import get_adapter
from grounded.xiangqi.train_encoder import collect, evaluate, position_key
from train.joint_sft_v1.build_xiangqi import _load_games


def sample_games(adapter, games: list[list[str]], n: int, seed: int, excluded: set[bytes]):
    order = list(range(len(games)))
    rng = random.Random(seed)
    rng.shuffle(order)
    seen_games = set()
    selected, manifest = [], []
    for index in order:
        moves = tuple(games[index])
        if len(moves) < 17 or moves in seen_games:
            continue
        seen_games.add(moves)
        ply = rng.randint(16, min(120, len(moves) - 1))
        game = adapter.new_game()
        try:
            for move in moves[:ply]:
                game.apply(move)
        except ValueError:
            continue
        if game.over or not game.legal_moves():
            continue
        key = position_key(adapter.encode_board(game))
        if key in excluded:
            continue
        excluded.add(key)
        game.episode_id = f"xqdb-{index}"
        selected.append(game)
        manifest.append({"episode_id": game.episode_id, "ply": ply, "board_sha256": key.hex()})
        if len(selected) == n:
            return selected, manifest
    raise ValueError(f"预定 {n} 个独立局面，仅找到 {len(selected)} 个")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--development-labels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--positions", default=256, type=int)
    parser.add_argument("--seed", default=20261122, type=int)
    parser.add_argument("--depth", default=12, type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.positions < 32:
        parser.error("大师谱盲测至少需要 32 个来自不同对局的盘面")
    with zipfile.ZipFile(args.archive) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".pgn")]
        if len(members) != 1:
            raise ValueError("预期压缩包中包含一份 ICCS PGN")
        games = _load_games(archive.read(members[0]).decode("latin1"))
    adapter = get_adapter("xiangqi")
    net = adapter.load_encoder(args.encoder).to(args.device)
    development = torch.load(args.development_labels, map_location="cpu", weights_only=True)
    if development["settings"]["game"] != "xiangqi":
        raise ValueError("需要本轮明棋训练所用的开发集标注")
    excluded = {position_key(board) for board in development["batch"]["board"]}
    roots, manifest = sample_games(adapter, games, args.positions, args.seed, excluded)
    oracle = adapter.make_oracle("pikafish", depth=args.depth, multipv=1)
    try:
        batch = collect(adapter, oracle, positions=args.positions, seed=args.seed, games=roots)
        teacher = {k: checkpoint_fingerprint(getattr(oracle.engine, k)) for k in ("path", "nnue")}
    finally:
        oracle.close()
    if len(batch.policy) != args.positions:
        raise RuntimeError("盲测集包含未完成的教师标注")
    results = evaluate(net, batch, torch.device(args.device), batch_size=32)
    results.update(seed=args.seed, depth=args.depth, games_in_archive=len(games), sample=manifest,
                   oracle=teacher, archive=checkpoint_fingerprint(args.archive),
                   development_labels=checkpoint_fingerprint(args.development_labels))
    write_metrics(args.out, results, [args.encoder])
    print({key: results[key] for key in ("positions", "top1", "value_spearman", "passed")}, flush=True)


if __name__ == "__main__":
    main()
