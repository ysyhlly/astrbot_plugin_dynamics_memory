"""Raw feedback inventory, visible interaction rates, and deduplicated export readiness."""

from __future__ import annotations

from .feedback_candidates import visible_cases
from .feedback_codec import _build_where


def feedback_stats(store, umo: str, persona_id: str, *, reviewed_only: bool):
    from ..services.feedback_export import FeedbackExportService
    from ..services.feedback_utils import is_timing_miss
    from .quote_links import late_count

    persona = (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id)
    where, params = _build_where(["1=1"], ((bool(umo), "umo=?", umo), persona))
    raw = store.fetchone(f"""
        SELECT COUNT(*) AS total, SUM(window_status='pending') AS pending, SUM(window_status='evaluated') AS evaluated,
               SUM(window_status='failed') AS failed, SUM(human_verified=1) AS human_verified,
               SUM(emoji_reactions_json!='[]') AS with_emoji
        FROM utterance_feedback WHERE {where}""", params)
    stats = {k: int(v or 0) for k, v in raw.items()}
    stats.update(eligible_evaluated=0, positive=0, neutral=0, negative=0, cold_room=0, timing_miss=0)
    # Select the exact default scan window, including records that might later fail
    # lineage checks, then share one visibility pass with the interaction rates.
    export_ids = {r["id"] for r in store.feedback._query_rl_rows(umo=umo, persona_id=persona_id, ids_only=True)}
    records = []
    for case in visible_cases(store, f"{where} AND window_status='evaluated' AND status='active'", params):
        if case.id in export_ids:
            records.append(case)
        stats["eligible_evaluated"] += 1
        if case.effective_verdict in ("positive", "neutral", "negative"):
            stats[case.effective_verdict] += 1
        stats["cold_room"] += int(case.is_cold_room)
        stats["timing_miss"] += int(is_timing_miss(case))
    eligible = stats["eligible_evaluated"]
    for key in ("timing_miss", "positive", "cold_room"):
        stats[key + "_rate"] = round(stats[key] / eligible, 4) if eligible else 0.0
    stats["late_quotes"] = late_count(store, umo, persona_id)
    scope, values = _build_where(["status='active'"], (
        (bool(umo), "((scope_type='group' AND umo=?) OR scope_type='persona_global')", umo), persona,
    ))
    lessons = store.fetchone(f"""SELECT SUM(scope_type='group') AS local, SUM(scope_type='persona_global') AS shared
                                  FROM expression_lessons WHERE {scope}""", values)
    local, shared = int(lessons["local"] or 0), int(lessons["shared"] or 0)
    stats.update(lessons_active=local + shared, lessons_group=local, lessons_global=shared)
    stats.update(FeedbackExportService(store).ready_counts(records, reviewed_only=reviewed_only))
    return stats
