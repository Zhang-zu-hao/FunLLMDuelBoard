"""Mine legal search improvements and build evidence for consolidation."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from grounded.board.experts import Candidate, ExpertConfig
from grounded.board.games import play
from grounded.board.language import Student, evidence
from grounded.board.search import Search, reply_values
from grounded.core.data import load_rows, write_jsonl


def mine(expert: ExpertConfig, rows: list[dict], student: Student, search: Search, out: Path, *,
         simulations: int, time_ms: int) -> list[dict]:
    spec = expert.spec
    output = []
    with expert.open() as verifier:
        for index, row in enumerate(rows):
            shard = out / "positions" / f"{index:06d}.jsonl"
            if shard.is_file():
                output.extend(load_rows(shard))
                continue
            root = spec.restore(row)
            proposals, _ = student.proposed_moves(root)
            ranked = search.rank(root, simulations=simulations, proposed=proposals)
            by_move = {choice.move: choice for choice in ranked}
            roots = list(dict.fromkeys(
                [row["candidates"][0]["move"]] + [choice.move for choice in ranked[:3]]
                + [move for move in proposals if move in by_move][:2]
            ))[:6]
            verifier.reset()
            verified = verifier.rank(root, row["legal"], time_ms, len(roots), allowed=roots)
            baseline = row["candidates"][0]["move"]
            if baseline not in {item.move for item in verified}:
                write_jsonl([], shard)
                continue
            backed = reply_values(search.policy, root, [candidate.move for candidate in verified])
            scores = {}
            for candidate in verified:
                searched = by_move[candidate.move]
                branch = backed[candidate.move]
                leaf = branch["root_value"]
                tree = searched.value if searched.visits else leaf
                scores[candidate.move] = 0.7 * candidate.value + 0.15 * tree + 0.15 * leaf
                branch["visits"] = searched.visits
                branch["search_value"] = tree
            best_value = max(candidate.value for candidate in verified)
            acceptable = [candidate for candidate in verified if candidate.value >= best_value - 0.06]
            chosen = max(acceptable, key=lambda item: scores[item.move])
            alternatives = sorted((item for item in acceptable if item != chosen),
                                  key=lambda item: scores[item.move], reverse=True)[:2]
            ordered = [chosen, *alternatives]
            reply = chosen.pv[1] if len(chosen.pv) > 1 else backed[chosen.move]["reply"]
            facts = evidence(spec, root, chosen.move, alternatives=[item.move for item in alternatives], reply=reply)
            child_notes = []
            for candidate in ordered[:2]:
                child = root.copy()
                play(child, candidate.move, validate=False)
                response = candidate.pv[1] if len(candidate.pv) > 1 else backed[candidate.move]["reply"]
                if response:
                    child_facts = evidence(spec, child, response)
                    detail = student.explain(child, child_facts, max_new_tokens=152)
                    child_notes.append({"move": candidate.move, "reply": response, "explanation": detail})
                    if candidate == chosen:
                        facts["B2"] = f"若对方应 {spec.move_text(response)}，{child_facts['E2']}"
            item = {
                **row, "source": "verified_search", "facts": facts, "student_proposals": proposals,
                "successors": backed, "verifier": [asdict(candidate) for candidate in verified],
                "student_children": child_notes,
                "candidates": [asdict(Candidate(candidate.move, scores[candidate.move], candidate.pv, candidate.effort))
                               for candidate in ordered],
            }
            write_jsonl([item], shard)
            output.append(item)
            if (index + 1) % 25 == 0 or index + 1 == len(rows):
                print(f"[{spec.mode} distill] {index + 1}/{len(rows)} roots, {len(output)} verified", flush=True)
    write_jsonl(output, out / "mined.jsonl")
    return output
