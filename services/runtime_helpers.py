"""Small normalization helpers for the Dynamics Memory runtime."""

from __future__ import annotations

from typing import Any


def _parse_id_set(raw: Any) -> set[str]:
    if not raw:
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {str(x).strip() for x in raw if str(x).strip()}
    parts = str(raw).replace("，", ",").replace("；", ",").replace(";", ",").replace("\n", ",").split(",")
    return {p.strip() for p in parts if p.strip()}


def _clean_mentioned_ids(raw: Any) -> list[str]:
    if isinstance(raw, (list, tuple, set)):
        return list(dict.fromkeys(str(x).strip() for x in raw if str(x or "").strip()))
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return []
