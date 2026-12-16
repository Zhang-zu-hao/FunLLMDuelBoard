"""Iteration of language search distillation over public chance successors."""
from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

from grounded.core.data import load_rows, write_jsonl
from grounded.jieqi.chance import outcomes, successor
from grounded.jieqi.pikajieqi import EngineSearchError, PikaJieqi, RootScore
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.queen_policy import PublicSearch, reply_values
from grounded.jieqi.queen_student import Student
from grounded.jieqi.queen_text import evidence


def mine(rows: list[dict], student: Student, search: PublicSearch, engine: Path, out: Path, *,
         simulations: int, time_ms: int, mix: float = 0.5) -> list[dict]:
    """Generate proposals, recurse after reveals, back up values and keep verified improvements."""
    output = []
    with PikaJieqi(engine) as verifier:
        for index, row in enumerate(rows):
            shard = out / "branches" / f"{index:06d}.jsonl"
            if shard.is_file():
                output.extend(load_rows(shard))
                continue
            root = restore(row)
            proposals, _ = student.proposed_moves(root)
            ranked = search.rank(root, simulations=simulations, proposed=proposals)
            legal = {item.move for item in ranked}
            moves = list(dict.fromkeys(
                [move for move in proposals if move in legal][:2]
                + [item.move for item in ranked[:3]]
                + [row["candidates"][0]["move"]]
            ))[:5]
            try:
                verified = verifier.analyze(root, movetime_ms=time_ms, multipv=len(moves), searchmoves=moves)
            except EngineSearchError as exc:
                print(f"[distill] verify skipped position {index}: {exc}", flush=True)
                verified = []
            if not verified or not ranked:
                write_jsonl([], shard)
                continue
            visits = {item.move: item for item in ranked}
            tree = {}
            scores = {}
            for candidate in verified:
                branch = reply_values(search.policy, root, candidate.move)
                expected = sum(item["p"] * item["root_value"] for item in branch)
                mcts = visits[candidate.move]
                updated = mix * (mcts.value if mcts.visits else expected) + (1 - mix) * expected
                scores[candidate.move] = 0.7 * candidate.value + 0.3 * updated
                tree[candidate.move] = branch
            acceptable = [candidate.move for candidate in verified if candidate.value >= verified[0].value - 0.06]
            selected = max(acceptable, key=scores.__getitem__)
            remainder = sorted(set(scores) - {selected}, key=scores.__getitem__, reverse=True)[:2]
            ordered = [selected, *remainder]
            latest = [
                asdict(RootScore(move, round(400 * math.atanh(max(-0.999, min(0.999, scores[move])))),
                                 None, verified[0].depth))
                for move in ordered
            ]
            facts = evidence(root, selected, alternatives=remainder, branches=tree[selected])
            child_notes = []
            for move in ordered[:2]:
                event = max(outcomes(root, move), key=lambda option: option.probability)
                child = successor(root, move, event)
                reply = next((item["reply"] for item in tree[move]
                              if (item["flipped"], item["captured"]) == (event.flipped, event.captured)), None)
                if reply:
                    child_facts = evidence(child, reply)
                    detail = student.explain(child, child_facts, max_new_tokens=152)
                    if detail["result"]:
                        child_notes.append({"move": move, "reply": reply, "analysis": detail["result"]["commentary"]})
                        # Give the consolidating teacher a verified reply and
                        # the student's note as an interpretation to check.
                        if move == selected:
                            facts["S1"] = (
                                f"对已列出的翻子分支，程序确认对方候选 {reply}。"
                                f"学生解读供核对：{detail['result']['commentary']}"
                            )
            example = {
                **row, "source": "verified_public_bellman", "candidates": latest, "facts": facts,
                "branch_values": tree, "student_proposals": proposals, "student_children": child_notes,
                "verifier": [asdict(item) for item in verified],
            }
            write_jsonl([example], shard)
            output.append(example)
            if (index + 1) % 25 == 0 or index == len(rows) - 1:
                print(f"[distill] {index + 1}/{len(rows)} positions, {len(output)} verified", flush=True)
    write_jsonl(output, out / "mined.jsonl")
    return output
