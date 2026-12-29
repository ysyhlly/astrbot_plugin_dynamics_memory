"""Zero-LLM decision-layer feedback context (`before_decision_context`, <500ms pure SQLite)."""

from __future__ import annotations

import asyncio
import logging
import time
from itertools import islice
from typing import Any

from ..defaults import IMPRESSION_TRAIT_KEY
from ..store import UnifiedMemoryStore, trait_sources
from ..store.feedback_candidates import visible_cases
from .feedback_utils import is_timing_miss

logger = logging.getLogger("dynamics_memory.decision_context")

_RECENT_WINDOW_SECONDS = 7.0 * 86400.0
_RECENT_EVAL_LIMIT = 20


def compute_speaker_familiarity(
    store: UnifiedMemoryStore,
    umo: str,
    member_id: str,
    *,
    persona_id: str = "",
) -> dict[str, Any]:
    """Compute fast zero-LLM speaker familiarity (`high` | `medium` | `low`, score 0..1, compact summary)."""
    mid = str(member_id or "").strip()
    if not umo or not mid:
        return {"level": "low", "score": 0.0, "summary": "", "message_count": 0, "has_impression": False}

    sm = store.fetchone(
        "SELECT member_name, message_count FROM social_members WHERE umo = ? AND member_id = ?",
        (umo, mid),
    )
    ev = store.fetchone(
        "SELECT COUNT(*) AS cnt FROM evidence WHERE umo = ? AND sender_id = ? AND role = 'user' AND hidden = 0",
        (umo, mid),
    )
    msg_cnt = max(int((sm or {}).get("member_name") and (sm or {}).get("message_count") or (sm or {}).get("message_count") or 0), int((ev or {}).get("cnt") or 0))
    rel = store.fetchone(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(hits), 0) AS total_hits FROM social_relations WHERE umo = ? AND (member_a = ? OR member_b = ?)",
        (umo, mid, mid),
    )
    rel_hits = int((rel or {}).get("total_hits") or 0)

    imp_row = store.fetchone(
        f"""
        SELECT * FROM learning_traits
        WHERE umo = ? AND member_id = ? AND category = 'impression' AND status = 'active'
          AND (? = '' OR persona_id = '' OR persona_id = ?)
          AND {trait_sources.VISIBLE}
        ORDER BY CASE WHEN trait_key = ? THEN 0 ELSE 1 END, updated_at DESC
        LIMIT 1
        """,
        (umo, mid, persona_id, persona_id, IMPRESSION_TRAIT_KEY),
    )
    has_imp = imp_row is not None
    imp_summary = ""
    if imp_row is not None:
        val = store.traits._row_to_trait(imp_row).value
        if isinstance(val, dict):
            imp_summary = str(val.get("summary") or "").strip()[:120]

    # Normalized score in [0.0, 1.0]: messages (up to 0.55), impression (0.25), social interaction hits (0.20)
    msg_score = min(0.55, (msg_cnt / 40.0) * 0.55)
    imp_score = 0.25 if has_imp else 0.0
    rel_score = min(0.20, (rel_hits / 15.0) * 0.20)
    score = round(min(1.0, msg_score + imp_score + rel_score), 4)
    level = (
        "high"
        if (score >= 0.70 or (has_imp and msg_cnt >= 20) or msg_cnt >= 45)
        else ("medium" if (score >= 0.30 or msg_cnt >= 8 or has_imp) else "low")
    )
    if level == "high" and score < 0.70:
        score = 0.72
    elif level == "medium" and score < 0.30:
        score = 0.35

    parts = [f"熟悉度:{level}({score:.2f},发言{msg_cnt}条)"]
    if imp_summary:
        parts.append(imp_summary)
    return {
        "level": level,
        "score": score,
        "summary": "；".join(parts)[:180],
        "message_count": msg_cnt,
        "has_impression": has_imp,
    }


def compute_recent_timing_stats(
    store: UnifiedMemoryStore,
    umo: str,
    *,
    persona_id: str = "",
    now: float | None = None,
    limit: int = _RECENT_EVAL_LIMIT,
) -> dict[str, Any]:
    """Compute recent timing_miss & cold-room rate for one UMO from evaluated utterance_feedback."""
    if not umo:
        return {"evaluated_count": 0, "timing_miss_count": 0, "cold_room_count": 0, "timing_miss_rate": 0.0, "cold_room_rate": 0.0}
    ref_now = time.time() if now is None else float(now)
    cutoff = ref_now - _RECENT_WINDOW_SECONDS
    params: list[Any] = [umo, cutoff]
    p_sql = ""
    if persona_id:
        p_sql = " AND (persona_id = '' OR persona_id = ?)"
        params.append(persona_id)
    rows = visible_cases(
        store, f"umo=? AND window_status='evaluated' AND status='active' AND replied_at>=?{p_sql}",
        params, descending=True,
    )
    cases = list(islice(rows, max(1, min(int(limit), 50))))
    ev_cnt = len(cases)
    cold_cnt = sum(f.is_cold_room for f in cases)
    tm_cnt = sum(is_timing_miss(f) for f in cases)
    return {
        "evaluated_count": ev_cnt,
        "timing_miss_count": tm_cnt,
        "cold_room_count": cold_cnt,
        "timing_miss_rate": round(tm_cnt / ev_cnt, 4) if ev_cnt else 0.0,
        "cold_room_rate": round(cold_cnt / ev_cnt, 4) if ev_cnt else 0.0,
    }


class DecisionContextService:
    """Injects compact memory/feedback signals into `before_decision_context` (zero LLM, pure SQLite)."""

    def __init__(self, store: UnifiedMemoryStore, config: dict[str, Any] | None = None) -> None:
        self.store = store
        self.config = config if config is not None else {}

    def build_signals(self, umo: str, *, user_id: str = "", persona_id: str = "", now: float | None = None) -> dict[str, Any]:
        timing = compute_recent_timing_stats(self.store, umo, persona_id=persona_id, now=now)
        member = user_id if self.config.get("learning_enabled", True) else ""
        familiarity = compute_speaker_familiarity(self.store, umo, member, persona_id=persona_id)
        summary_parts: list[str] = []
        if timing["evaluated_count"] > 0:
            summary_parts.append(
                f"近{timing['evaluated_count']}次发言误插话/冷场率 {timing['timing_miss_rate']:.0%} "
                f"({timing['timing_miss_count']}/{timing['evaluated_count']})"
            )
        if familiarity["summary"]:
            summary_parts.append(familiarity["summary"])
        return {
            "timing_miss_rate": timing["timing_miss_rate"],
            "timing_miss_count": timing["timing_miss_count"],
            "cold_room_rate": timing["cold_room_rate"],
            "evaluated_count": timing["evaluated_count"],
            "familiarity": familiarity,
            "summary": "｜".join(summary_parts)[:260],
        }

    def apply_to_decision_input(self, dec_input: Any, signals: dict[str, Any]) -> Any:
        """Populate `dec_input.extra` (and fallback `context_blocks`) per Core SDK Milestone 1 contract."""
        extra = getattr(dec_input, "extra", None)
        if isinstance(extra, dict):
            extra["timing_miss_rate"] = float(signals["timing_miss_rate"])
            extra["timing_miss_count"] = int(signals["timing_miss_count"])
            extra["cold_room_rate"] = float(signals["cold_room_rate"])
            extra["familiarity"] = dict(signals["familiarity"])
        blocks = getattr(dec_input, "context_blocks", None)
        if isinstance(blocks, dict):
            if signals.get("summary"):
                blocks["memory_signals"] = signals["summary"]
            if not isinstance(extra, dict):
                blocks["timing_miss_rate"] = float(signals["timing_miss_rate"])
                blocks["timing_miss_count"] = int(signals["timing_miss_count"])
                blocks["familiarity"] = dict(signals["familiarity"])
        return dec_input


async def timed_signals(service, umo, user_id, persona):
    """Distinguish thread-pool waits from database work on deadline cancellation."""
    start = time.monotonic()
    entered = None

    def query():
        nonlocal entered
        entered = time.monotonic()
        return service.build_signals(umo, user_id=user_id, persona_id=persona)

    outcome = "ok"
    try:
        return await service.store.arun(query)
    except (asyncio.CancelledError, Exception) as exc:
        outcome = type(exc).__name__
        raise
    finally:
        now = time.monotonic()
        if outcome != "ok" or now - start >= 0.25:
            logger.warning(
                "Memory decision timing outcome=%s phase=%s queue_ms=%.1f query_ms=%.1f",
                outcome, "query" if entered else "queue", ((entered or now) - start) * 1000,
                (now - (entered or now)) * 1000,
            )
