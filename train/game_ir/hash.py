from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def state_hash(*parts: Any) -> str:
    blob = canonical_dumps(list(parts)).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()
