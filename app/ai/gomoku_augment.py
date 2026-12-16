"""五子棋着法增强器：成五/挡五硬前置 + 编号候选 + 低温短输出。

历史背景见 app.ai.gomoku_assist 模块说明。本类只负责与模型的交互编排
（构造消息、调用注入的 generate、解析与兜底），棋理纯逻辑在 gomoku_assist /
train.game_ir.gomoku_board。

开关（保持与 v2 A/B 实验一致）：
- LLMDB_BASE_LLM_GOMOKU_PLAIN=1 或请求 extra["gomoku_plain"]=1：回退通用提示
- LLMDB_BASE_LLM_GOMOKU_NO_CHAT=1：跳过走子后的第二次聊天调用（arena 省时）
- LLMDB_BASE_LLM_GOMOKU_MAX_NEW：选点生成 token 上限，默认 48
"""
from __future__ import annotations

import logging
import os

from app.ai import gomoku_assist as gk
from app.ai.augment import AugmentContext, register_augmentor
from app.ai.base import MoveRequest, MoveResponse
from train.game_ir.gomoku_board import xy_to_move
from train.learner.parse import parse_reply

logger = logging.getLogger(__name__)


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


class GomokuAugmentor:
    id = "gomoku-tactics-v2"
    mode_prefixes = ("gomoku",)

    def enabled(self, req: MoveRequest) -> bool:
        if _env("LLMDB_BASE_LLM_GOMOKU_PLAIN"):
            return False
        return not bool((req.extra or {}).get("gomoku_plain"))

    def choose(self, req: MoveRequest, ctx: AugmentContext) -> MoveResponse | None:
        """返回 None 表示放弃专用路径，交给通用四棋提示。"""
        game = (req.extra or {}).get("game")
        if game is None:
            return None
        model_name = (req.extra or {}).get("base_model") or None
        try:
            g = gk.from_game(game)
            legal = list(req.legal_moves)
            legal_set = set(legal)

            # 己方成五 / 对手成五是强制着法，不询问模型
            forced = gk.forced_move(g)
            if forced is not None:
                (fx, fy), ftag = forced
                fmove = xy_to_move(fx, fy)
                if fmove in legal_set:
                    return MoveResponse(
                        move=fmove,
                        engine="base-llm",
                        comment=gk.tag_comment(req.side, fmove, ftag),
                        fallback=False,
                        raw=f"forced:{ftag}",
                    )

            # 候选收缩到战场并按战术分排序，模型只选编号
            ranked = gk.ranked_candidates(g)
            if not ranked:
                return None
            messages = [
                {"role": "system", "content": gk.GOMOKU_MOVE_SYSTEM_PROMPT},
                {"role": "user", "content": gk.move_prompt(g, ranked)},
            ]
            raw = ctx.generate(
                messages,
                max_new=int(_env("LLMDB_BASE_LLM_GOMOKU_MAX_NEW") or "48"),
                temperature=gk.move_temperature(req.level),
                model_name=model_name,
            )
            move, bad = gk.resolve_action(raw, ranked, legal)
            if move is None or move not in legal_set:
                # 非法输出兜底到教师最优候选，绝不落左下角 a0
                _score, tag, tx, ty = ranked[0]
                move = xy_to_move(tx, ty)
                fallback = True
            else:
                tag = next(
                    (t for _s, t, x, y in ranked if xy_to_move(x, y) == move),
                    "shape",
                )
                fallback = False
            if move not in legal_set:
                return None
            comment = self._chat(req, gk, g, move, tag, ctx, model_name)
            if fallback:
                comment += "（未给出候选编号，已按战术最优兜底）"
            return MoveResponse(
                move=move,
                engine="base-llm",
                comment=comment,
                fallback=fallback,
                raw=raw,
            )
        except Exception as exc:
            logger.warning("gomoku choose failed: %s", exc, exc_info=True)
            try:
                g = gk.from_game(game)
                picked = gk.teacher_fallback(g, list(req.legal_moves))
                if picked is not None:
                    tmove, ttag = picked
                    return MoveResponse(
                        move=tmove,
                        engine="base-llm",
                        comment=gk.tag_comment(req.side, tmove, ttag) + "（模型异常，战术兜底）",
                        fallback=True,
                        raw=f"error:{exc}",
                    )
            except Exception:
                logger.debug("gomoku teacher fallback also failed", exc_info=True)
            return None

    def _chat(self, req, gk_mod, g, move, tag, ctx: AugmentContext, model_name) -> str:
        """选点与聊天分离：选点只回短 JSON，聊天单独一次；失败用战术模板。"""
        if _env("LLMDB_BASE_LLM_GOMOKU_NO_CHAT"):
            return gk_mod.tag_comment(req.side, move, tag)
        try:
            messages = [
                {"role": "system", "content": gk_mod.GOMOKU_CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": gk_mod.chat_prompt(g, move, tag)},
            ]
            parsed = parse_reply(
                ctx.generate(messages, max_new=96, temperature=0.8, model_name=model_name)
            )
            if parsed.chat:
                return ctx.stamp_camp(parsed.chat, req)
        except Exception as exc:
            logger.debug("gomoku chat failed: %s", exc)
        return gk_mod.tag_comment(req.side, move, tag)


register_augmentor(GomokuAugmentor())
