"""Select one source-checked distillation group for both idle scheduling and execution."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..models import UtteranceFeedback
from ..store.feedback_candidates import VISIBLE_TARGET, visible_cases
from ..store.feedback_retry import ELIGIBLE
from .feedback_quality import uncertain
from .feedback_utils import is_timing_miss

BATCH_LIMIT = 30


@dataclass
class DistillBatch:
    content: list[UtteranceFeedback] = field(default_factory=list)
    skipped: list[UtteranceFeedback] = field(default_factory=list)


def select_batch(
    store, umo: str, persona_id: str, minimum: int, *, now: float | None = None,
    ready_only: bool = False, accept_umo: Callable[[str], bool] | None = None,
) -> DistillBatch:
    """Count through the threshold before imposing the prompt cap, never combining scopes."""
    when = time.time() if now is None else now
    where = f"{ELIGIBLE} AND {VISIBLE_TARGET}"
    params = [when]
    if umo:
        where += " AND umo=?"
        params.append(umo)
    if persona_id:
        where += " AND (persona_id='' OR persona_id=?)"
        params.append(persona_id)
    groups = store.fetchall(
        f"""SELECT umo,persona_id,is_private,COUNT(*) AS n FROM utterance_feedback WHERE {where}
            GROUP BY umo,persona_id,is_private HAVING COUNT(*)>=?
            ORDER BY MAX(replied_at) DESC, MIN(id)""",
        (*params, minimum if ready_only else 1),
    )
    best = DistillBatch()
    target = minimum if ready_only else max(minimum, BATCH_LIMIT)
    for group in groups:
        room = group["umo"]
        if accept_umo and not accept_umo(room):
            continue
        if best.content and group["n"] <= len(best.content):
            continue
        batch = DistillBatch()
        for case in visible_cases(
            store, f"{ELIGIBLE} AND umo=? AND persona_id=? AND is_private=?",
            (when, room, group["persona_id"], group["is_private"]),
        ):
            if store.feedback.allowed and not store.feedback.allowed(room, sender_id=case.target_member_id):
                continue
            if is_timing_miss(case) or uncertain(case):
                if len(batch.skipped) < BATCH_LIMIT:
                    batch.skipped.append(case)
                continue
            batch.content.append(case)
            if len(batch.content) >= target:
                return batch
        if len(batch.content) > len(best.content) or (not best.content and not best.skipped):
            best = batch
    return DistillBatch() if ready_only else best
