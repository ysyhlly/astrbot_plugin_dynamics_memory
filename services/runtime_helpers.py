"""Small normalization helpers for the Dynamics Memory runtime."""

from __future__ import annotations

import re
from typing import Any


def message_body(text: str, mentions) -> str:
    """Remove only a host-rendered @name(id) backed by one structured mention."""
    text = text.strip()
    if not text.startswith("@") or not isinstance(mentions, (list, tuple)) or len(mentions) != 1:
        return text
    target = str(mentions[0])
    if not target.isdecimal():
        return text
    return re.sub(r"^@[^\r\n@]{0,64}?\(" + re.escape(target) + r"\)\s+", "", text, count=1)


def background_provider(config: dict[str, Any], *, feedback: bool = False) -> str:
    """Choose the same route at background admission and at model invocation."""
    return str(
        (feedback and config.get("feedback_eval_provider_id"))
        or config.get("provider_settings_background_llm_provider_id")
        or config.get("learning_analysis_provider")
        or config.get("provider_settings_llm_provider_id")
        or ""
    ).strip()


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
