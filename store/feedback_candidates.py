"""Keyset scans for feedback whose full source graph must pass before the final limit."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from ..models import UtteranceFeedback

# A demonstration is reviewed training material, but is not a rating of the sent reply.
AUTO_RATABLE = "status='active' AND human_verdict='' AND (human_verified=0 OR TRIM(human_rewrite)!='')"
PENDING = f"window_status='pending' AND {AUTO_RATABLE}"
VISIBLE_TARGET = """NOT EXISTS (
    SELECT 1 FROM privacy_hides ph WHERE ph.umo=utterance_feedback.umo
    AND ph.target_type='member' AND ph.target_id=utterance_feedback.target_member_id)"""
_PAGE = 64


def decode_visible(store, rows, accept_umo: Callable[[str], bool] | None = None) -> Iterator[UtteranceFeedback]:
    """Require the complete source graph before interpreting any record, even on old databases."""
    from ..services.feedback_lineage import FeedbackLineage

    lineage = FeedbackLineage(store)
    for row in rows:
        if accept_umo is not None and not accept_umo(row["umo"]):
            continue
        if lineage.case_row(row):
            yield store.feedback._row_to_feedback(row)


def visible_cases(
    store, where: str, params: Sequence[Any], *, descending: bool = False,
    accept_umo: Callable[[str], bool] | None = None,
) -> Iterator[UtteranceFeedback]:
    """Read in stable order, skipping unusable sources without consuming a batch slot."""
    op, order = ("<", "DESC") if descending else (">", "ASC")
    cursor: tuple[float, int] | None = None
    while True:
        after = f"AND (replied_at,id) {op} (?,?)" if cursor else ""
        rows = store.fetchall(
            f"""SELECT * FROM utterance_feedback WHERE {where} AND {VISIBLE_TARGET} {after}
                ORDER BY replied_at {order}, id {order} LIMIT ?""",
            (*params, *(cursor or ()), _PAGE),
        )
        yield from decode_visible(store, rows, accept_umo)
        if len(rows) < _PAGE:
            return
        cursor = rows[-1]["replied_at"], rows[-1]["id"]
