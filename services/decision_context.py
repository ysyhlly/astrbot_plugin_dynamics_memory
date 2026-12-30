"""Zero-LLM decision-layer feedback context (`before_decision_context`, <500ms pure SQLite)."""

from __future__ import annotations

import asyncio
import logging
import time
from itertools import islice
from typing import Any

from chat_dynamics.sdk.growth import group_scope

from ..defaults import IMPRESSION_TRAIT_KEY
from ..models import EvidenceTurn, UtteranceFeedback
from ..store import UnifiedMemoryStore, chronicle_sources, trait_sources
from ..store.feedback_candidates import visible_cases
from . import feedback_quality
from .feedback_utils import is_perfunctory_followup, is_timing_miss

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


def _empty_ambient() -> dict[str, int | float]:
    return {"samples": 0, "misses": 0, "engaged": 0, "age_seconds": 0.0}


def _ordinary_delivery(case: UtteranceFeedback, sources: dict[int, EvidenceTurn]) -> bool:
    # Older and proactive feedback rows also default to is_direct=False and
    # is_ongoing=False. Require explicit flags on the original delivery.
    sent = sources.get(case.bot_evidence_id)
    if (not sent or sent.role != "assistant" or sent.group_id != case.group_id
            or sent.timestamp != case.replied_at or sent.text.strip() != case.reply_text):
        return False
    meta = sent.metadata
    return (
        all(meta.get(key) is False for key in ("is_private", "is_direct", "is_ongoing"))
        and not any(meta.get(key) for key in ("proactive", "autonomy", "peek_mode", "postscript"))
        and meta.get("bot_msg_id") == case.bot_msg_id
        and meta.get("trigger_msg_id") == case.trigger_msg_id
        and meta.get("trigger_sender_id") == case.target_member_id
        and isinstance(meta.get("platform_msg_ids"), list) and meta["platform_msg_ids"][:16] == case.platform_msg_ids
        and all(eid in sources for eid in case.evidence_ids)
        and any(sources[eid].role == "user" and sources[eid].message_id == case.trigger_msg_id
                and sources[eid].sender_id == case.target_member_id for eid in case.evidence_ids)
    )


def _attributed_response(case: UtteranceFeedback, sources: dict[int, EvidenceTurn]) -> bool:
    # Before feedback_target was introduced, proximity alone could yield a
    # target label. Verify against the ingress anchor and current source text.
    for row in case.reaction_window:
        eid = row.get("evidence_id")
        if eid not in case.evidence_ids:
            continue
        turn = sources.get(eid)
        if (not turn or turn.role != "user" or turn.sender_id != row.get("sender_id")
                or turn.sender_id in ("", "bot", "system", "assistant") or turn.group_id != case.group_id
                or turn.text != row.get("text") or not case.replied_at <= turn.timestamp <= case.window_closed_at):
            continue
        target = turn.metadata.get("feedback_target")
        if not isinstance(target, dict) or target.get("kind") != row.get("attribution"):
            continue
        anchor = target.get("message_id")
        if target.get("kind") == "exact":
            if anchor not in (case.bot_msg_id, *case.platform_msg_ids) or turn.metadata.get("reply_to_id") != anchor:
                continue
        elif target.get("kind") != "target" or anchor != case.bot_msg_id or turn.sender_id != case.target_member_id:
            continue
        if turn.text.strip() and (case.effective_verdict != "positive" or not is_perfunctory_followup(row)):
            return True
    return False


def _ambient_feedback(store: UnifiedMemoryStore, umo: str, persona: str, now: float,
                      cases: list[UtteranceFeedback]) -> dict[str, int | float]:
    if not persona or not persona.strip() or persona == "[%None]" or not group_scope(umo):
        return _empty_ambient()
    candidates = [
        f for f in cases if f.umo == umo and f.persona_id == persona and f.group_id and group_scope(umo, f.group_id)
        and not (f.is_private or f.is_direct or f.is_ongoing or f.rl_excluded or f.eval_error)
        and f.bot_evidence_id and f.bot_msg_id and f.trigger_msg_id and f.target_member_id
        and 0 <= now - f.replied_at <= _RECENT_WINDOW_SECONDS and f.window_closed_at <= now
        and f.effective_verdict in ("positive", "neutral", "negative") and not feedback_quality.uncertain(f)
        and 0 < len(f.evidence_ids) <= 16 and len(f.reaction_window) <= 8
    ]
    if not candidates:
        return _empty_ambient()
    # Evaluation stores the trigger, bot, five preceding and up to eight
    # following turns. Fetch only this bounded window, in primary-key batches.
    ids = list({eid for f in candidates for eid in (f.bot_evidence_id, *f.evidence_ids)})
    sources = {}
    for offset in range(0, len(ids), 400):
        for turn in store.get_evidence_by_ids(umo, ids[offset:offset + 400]):
            if (turn.persona_id == persona and not chronicle_sources.revoked(turn.metadata)
                    and trait_sources.EDIT_KEY not in turn.metadata):
                sources[turn.id] = turn

    seen = set()
    misses = engaged = 0
    latest = 0.0
    for case in candidates:
        if case.bot_msg_id in seen or not _ordinary_delivery(case, sources):
            continue
        manual = case.reward_breakdown.get("manual_layer") if case.human_verdict else None
        if manual == "timing" and case.human_verified and is_timing_miss(case):
            misses += 1
        else:
            if not case.human_verdict and (not 0.75 <= case.confidence <= 1.0 or case.is_cold_room
                                           or case.signal_type in feedback_quality.WEAK):
                continue
            if case.human_verdict and not case.human_verified:
                continue
            if case.effective_verdict == "positive" and feedback_quality.soft_boundary(case.reaction_window):
                continue
            if not _attributed_response(case, sources):
                continue
            if not case.human_verdict and is_timing_miss(case):
                misses += 1
            elif case.effective_verdict == "positive":
                engaged += 1
            # A substantiated neutral response or content correction counts
            # as an observation, without turning it into a timing error.
        seen.add(case.bot_msg_id)
        latest = max(latest, case.replied_at)
    return {"samples": len(seen), "misses": misses, "engaged": engaged,
            "age_seconds": round(now - latest, 3) if seen else 0.0}


def compute_recent_timing_stats(
    store: UnifiedMemoryStore,
    umo: str,
    *,
    persona_id: str = "",
    now: float | None = None,
    limit: int = _RECENT_EVAL_LIMIT,
    include_ambient: bool = False,
) -> dict[str, Any]:
    """Compute recent timing_miss & cold-room rate for one UMO from evaluated utterance_feedback."""
    if not umo:
        return {"evaluated_count": 0, "timing_miss_count": 0, "cold_room_count": 0, "timing_miss_rate": 0.0,
                "cold_room_rate": 0.0, **({"ambient_feedback": _empty_ambient()} if include_ambient else {})}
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
        **({"ambient_feedback": _ambient_feedback(store, umo, persona_id, ref_now, cases)} if include_ambient else {}),
    }


class DecisionContextService:
    """Injects compact memory/feedback signals into `before_decision_context` (zero LLM, pure SQLite)."""

    def __init__(self, store: UnifiedMemoryStore, config: dict[str, Any] | None = None) -> None:
        self.store = store
        self.config = config if config is not None else {}

    def build_signals(self, umo: str, *, user_id: str = "", persona_id: str = "", now: float | None = None) -> dict[str, Any]:
        member = user_id if self.config.get("learning_enabled", True) else ""
        familiarity = compute_speaker_familiarity(self.store, umo, member, persona_id=persona_id)
        if self.config.get("feedback_learning_enabled", True) is False:
            return {"ambient_feedback": _empty_ambient(), "familiarity": familiarity, "summary": familiarity["summary"]}
        timing = compute_recent_timing_stats(self.store, umo, persona_id=persona_id, now=now, include_ambient=True)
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
            "ambient_feedback": timing["ambient_feedback"],
            "familiarity": familiarity,
            "summary": "｜".join(summary_parts)[:260],
        }

    def apply_to_decision_input(self, dec_input: Any, signals: dict[str, Any]) -> Any:
        """Populate `dec_input.extra` (and fallback `context_blocks`) per Core SDK Milestone 1 contract."""
        extra = getattr(dec_input, "extra", None)
        blocks = getattr(dec_input, "context_blocks", None)
        # The switch can change while the database worker is still running.
        enabled = self.config.get("feedback_learning_enabled", True) is not False and "timing_miss_rate" in signals
        if not enabled:
            for target in (extra, blocks):
                if isinstance(target, dict):
                    for key in ("timing_miss_rate", "timing_miss_count", "cold_room_rate", "ambient_feedback"):
                        target.pop(key, None)
        target = extra if isinstance(extra, dict) else blocks
        if isinstance(target, dict):
            target["familiarity"] = dict(signals["familiarity"])
            if enabled:
                target["timing_miss_rate"] = float(signals["timing_miss_rate"])
                target["timing_miss_count"] = int(signals["timing_miss_count"])
        if isinstance(extra, dict):
            if enabled:
                extra["cold_room_rate"] = float(signals["cold_room_rate"])
            ambient = signals.get("ambient_feedback") if enabled else None
            extra["ambient_feedback"] = dict(ambient) if ambient else _empty_ambient()
        if isinstance(blocks, dict):
            summary = signals.get("summary") if enabled else signals["familiarity"].get("summary")
            if summary:
                blocks["memory_signals"] = summary
            elif not enabled:
                blocks.pop("memory_signals", None)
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
