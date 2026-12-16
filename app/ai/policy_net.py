from __future__ import annotations

from importlib.util import find_spec
import logging
import os
import re
from pathlib import Path

from app.config import CUSTOM_AI_URL, ENGINE_DIR

from .base import MoveRequest, MoveResponse
from .custom import HttpModelEngine

SELFTRAIN_URL = (os.environ.get("LLMDB_POLICY_NET_URL") or os.environ.get("LLMDB_ZZH_URL") or "").strip() or CUSTOM_AI_URL
_configured_dir = os.environ.get("LLMDB_POLICY_NET_DIR") or os.environ.get("LLMDB_ZZH_DIR")
SELFTRAIN_DIR = Path(_configured_dir or ENGINE_DIR / "policy_net").expanduser()
LEGACY_DIR = SELFTRAIN_DIR if _configured_dir else ENGINE_DIR / "zzh"
LOCAL_DIR = Path(os.environ.get("LLMDB_LOCAL_AI_DIR") or ENGINE_DIR / "local").expanduser()
SAFE_PT = re.compile(r"^[\w.\-]{1,80}\.(pt|pth)$", re.I)


class PolicyNetEngine:
    """自训练策略网络 / HTTP 模型。未接入时由上层回退内置搜索。"""

    id = "selftrain"
    name = "自训练模型"
    modes = {
        "xiangqi", "jieqi", "anqi", "zhencha", "manchu", "bawang", "wuhu",
        "chess", "go", "go9", "go13", "go19", "gomoku", "gomoku15", "gomoku19",
    }

    def __init__(self):
        self._http = HttpModelEngine(url=SELFTRAIN_URL or None, timeout=12.0) if SELFTRAIN_URL else None

    def available(self, mode: str | None = None) -> bool:
        if self._http and self._http.available():
            return True
        if find_spec("torch") is None:
            return False
        if mode:
            return _default_checkpoint(mode) is not None
        return next(_checkpoints(), None) is not None

    def close(self) -> None:
        return None

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        extra = req.extra or {}
        ckpt = extra.get("checkpoint")
        if ckpt:
            path = Path(str(ckpt))
            if path.is_file():
                return self._from_file(path, req)
            return MoveResponse(move="", engine=self.id, comment="指定权重不存在")
        if self._http and self._http.available():
            resp = self._http.choose_move(req)
            resp.engine = self.id
            resp.comment = "自训练 HTTP · " + (resp.comment or "自定义模型")
            return resp
        path = _default_checkpoint(req.mode)
        if path is not None:
            return self._from_file(path, req)
        return MoveResponse(move="", engine=self.id, comment="自训练权重未接入")

    def _from_file(self, ckpt: Path, req: MoveRequest) -> MoveResponse:
        try:
            mv = self._infer_torch(ckpt, req)
            if mv in req.legal_moves:
                return MoveResponse(move=mv, engine=self.id, comment=f"自训练权重 {ckpt.name}")
            return MoveResponse(move="", engine=self.id, comment=f"自训练着法不合法 {ckpt.name}")
        except Exception:
            logging.getLogger(__name__).exception("Policy inference failed for %s", ckpt.name)
            return MoveResponse(move="", engine=self.id, comment="自训练推理失败")

    def _infer_torch(self, ckpt: Path, req: MoveRequest) -> str:
        import torch
        from train.infer import policy_move, retain_checkpoint
        from app.ai.base_llm import release_runtime as release_base
        from app.ai.board_llm import release_runtime as release_board

        release_base()
        release_board()
        raw = ((os.environ.get("LLMDB_POLICY_NET_DEVICE") or os.environ.get("LLMDB_ZZH_DEVICE")) or os.environ.get("LLMDB_TEACHER_DEVICE") or "").strip()
        if raw:
            device = torch.device(raw)
        else:
            from app.ai.gpu_pick import preferred_device

            device = torch.device(preferred_device(min_free_mb=2048))
        move = policy_move(ckpt, req, device)
        retain_checkpoint(ckpt)
        try:
            from train.variant_net import retain_checkpoint as retain_variant

            retain_variant(ckpt)
        except Exception:
            pass
        return move


_CHINESE_MODES = ("xiangqi", "jieqi", "anqi", "zhencha", "manchu", "bawang", "wuhu")
_FAMILIES = {"gomoku": ("gomoku", "gomoku15", "gomoku19"), "go": ("go", "go9", "go13", "go19")}
_POLICY_ALIASES = {"policy_net", "policy-net", "zzh"}


def _folders():
    # Public IDs are independent of the configured directory names. A migrated
    # file takes precedence over its legacy copy with the same name.
    yield "policy_net", SELFTRAIN_DIR
    if LEGACY_DIR != SELFTRAIN_DIR:
        yield "policy_net", LEGACY_DIR
    yield "local", LOCAL_DIR


def _checkpoints():
    seen = set()
    for slot, directory in _folders():
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            key = (slot, path.name)
            if key in seen or not SAFE_PT.fullmatch(path.name) or path.is_symlink() or not path.is_file():
                continue
            seen.add(key)
            yield slot, path


def _default_checkpoint(mode: str) -> Path | None:
    key = mode.lower()
    names = [key]
    names.extend(family for family, modes in _FAMILIES.items() if key in modes and key != family)
    if key in _CHINESE_MODES:
        names.append("policy")
    candidates = [(names.index(path.stem.lower()), path) for _, path in _checkpoints()
                  if path.stem.lower() in names]
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def list_local_checkpoints() -> list[dict]:
    items = []
    has_torch = find_spec("torch") is not None
    for slot, path in _checkpoints():
        stem = path.stem.lower()
        modes = _FAMILIES.get(stem) or ([stem] if stem in PolicyNetEngine.modes else _CHINESE_MODES)
        rel = f"{slot}/{path.name}"
        local = slot == "local"
        items.append({
            "id": f"pt:{rel}",
            "name": f"{'本地' if local else '自训练'} {path.stem}",
            "path": rel,
            "kind": "local" if local else "selftrain",
            "available": has_torch,
            "modes": list(modes),
        })
    return items


def resolve_pt(engine_id: str) -> Path | None:
    prefix, _, suffix = (engine_id or "").strip().partition(":")
    slot, _, filename = suffix.replace("\\", "/").partition("/")
    if prefix.lower() != "pt" or not SAFE_PT.fullmatch(filename):
        return None
    slot = slot.lower()
    if slot in _POLICY_ALIASES:
        slot = "policy_net"
    for kind, directory in _folders():
        if kind == slot:
            path = directory / filename
            if not path.is_symlink() and path.is_file():
                return path
    return None


def save_uploaded_pt(filename: str, data: bytes) -> Path:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    name = Path(filename or "upload.pt").name
    if not SAFE_PT.fullmatch(name):
        raise ValueError("仅支持字母数字命名的 .pt / .pth 文件")
    dest = LOCAL_DIR / name
    if dest.is_symlink():
        raise ValueError("上传文件不能是符号链接")
    dest.write_bytes(data)
    return dest


ZzhEngine = PolicyNetEngine  # 旧类名兼容
