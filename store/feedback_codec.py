"""Pure row/JSON codecs and field maps for utterance feedback records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
from typing import Any

from ..models import UtteranceFeedback

_HUMAN_REWARD = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
_JSON_DEFAULTS: dict[str, Any] = {
    "sent_segments": [], "platform_msg_ids": [], "reaction_window": [], "emoji_reactions": [],
    "evidence_ids": [], "reward_breakdown": {}, "tags": [], "injected_case_ids": [],
    "injected_lesson_ids": [], "history_messages": [], "examples": [], "source_feedback_ids": [],
}
_INT_LISTS = frozenset({"evidence_ids", "injected_case_ids", "injected_lesson_ids", "source_feedback_ids"})
_BOOLS = frozenset({"is_private", "is_direct", "is_ongoing", "is_cold_room", "human_verified", "pinned", "rl_excluded", "distilled"})
_INTS = frozenset({"id", "bot_evidence_id", "followup_count", "revision", "hit_count", "outcome_pos", "outcome_neu", "outcome_neg", "outcome_cold"})
_FLOATS = frozenset({"replied_at", "window_closed_at", "emoji_reaction_bonus", "confidence", "reward", "effectiveness_score", "last_injected_at", "created_at", "updated_at"})
_UF_FIELDS = tuple(f.name for f in fields(UtteranceFeedback) if f.name != "id")
_UF_COLS_SQL = ",".join(f"{n}_json" if n in _JSON_DEFAULTS else n for n in _UF_FIELDS)
_UF_PH_SQL = ",".join("?" for _ in _UF_FIELDS)


def _clean_ids(ids: Sequence[int]) -> list[int]:
    return [int(i) for i in dict.fromkeys(ids) if int(i) > 0]


def _effectiveness(pos: int, neu: int, neg: int, cold: int) -> float:
    total = max(0, pos) + max(0, neu) + max(0, neg)
    raw = (max(0, pos) + 0.5 * max(0, neu) + 2.0 - 0.25 * max(0, cold)) / (total + 4.0)
    return round(max(0.05, min(0.98, raw)), 4)


def _fts_text(*parts: Any) -> str:
    return " ".join(s.strip() for p in parts for s in ([" ".join(str(x) for x in p)] if isinstance(p, (list, tuple)) else [str(p or "")]) if s.strip())


def _build_where(base: list[str], filters: Sequence[tuple[bool, str, Any]]) -> tuple[str, list[Any]]:
    clauses, params = list(base), []
    for cond, sql, val in filters:
        if cond:
            clauses.append(sql)
            params.extend(val) if isinstance(val, tuple) else (params.append(val) if val is not None else None)
    return " AND ".join(clauses), params


def _decode(cls: type[Any], row: dict[str, Any], loads: Any) -> Any:
    kw: dict[str, Any] = {}
    for f in fields(cls):
        n = f.name
        if n in _JSON_DEFAULTS:
            v = loads(row.get(f"{n}_json"), _JSON_DEFAULTS[n])
            if n in _INT_LISTS:
                # The lineage checker always validates the raw JSON. Do not let
                # a broken historic reference abort the rest of a panel page.
                kw[n] = v if isinstance(v, list) and all(type(i) is int and 0 < i < 2**63 for i in v) else []
            else:
                kw[n] = v if isinstance(v, type(_JSON_DEFAULTS[n])) else _JSON_DEFAULTS[n].copy()
        else:
            kw[n] = bool(row.get(n)) if n in _BOOLS else int(row.get(n) or 0) if n in _INTS else float(row.get(n) or 0.0) if n in _FLOATS else str(row.get(n) or "")
    return cls(**kw)
