"""Keep event moderation independent from membership and event privacy holds."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any

from .privacy_state import bump_revision

if TYPE_CHECKING:
    from ..models import ReviewItem
    from .chronicle_store import ChronicleStore


def visible_sources(repo: ChronicleStore, row: sqlite3.Row) -> bool:
    try:
        event = repo._row_to_event(dict(row))
    except ValueError:
        return False
    participants = [p.get("uid") for p in event.participants if isinstance(p, dict)]
    return not repo.withheld(event.umo, participants, event.evidence_ids, {}, expected=row["source_digest"])


def hide(conn: sqlite3.Connection, umo: str, tid: int) -> None:
    conn.execute("""
        UPDATE chronicle_events SET pre_hide_status=status, status='hidden'
        WHERE umo=? AND id=? AND status!='hidden'
    """, (umo, tid))


def restore(repo: ChronicleStore, conn: sqlite3.Connection, umo: str, tid: int) -> None:
    row = conn.execute(
        "SELECT * FROM chronicle_events WHERE umo=? AND id=? AND status='hidden'", (umo, tid)
    ).fetchone()
    if row is None:
        return
    status = row["pre_hide_status"]
    latest = conn.execute("""
        SELECT status FROM review_queue WHERE umo=? AND domain='chronicle'
            AND kind='chronicle_event' AND target_id=? ORDER BY updated_at DESC, id DESC LIMIT 1
    """, (umo, str(tid))).fetchone()
    # An old privacy row with no baseline is not an admission. A negative or
    # outstanding review can veto publication, never promote another state.
    if status not in {"admitted", "pending", "rejected", "archived"}:
        status = "hidden"
    if status in {"admitted", "hidden"} and latest and latest["status"] != "approved":
        status = "rejected" if latest["status"] == "rejected" else "pending"
    if status == "admitted" and not visible_sources(repo, row):
        status = "hidden"
    conn.execute(
        "UPDATE chronicle_events SET status=?,pre_hide_status=NULL WHERE umo=? AND id=?", (status, umo, tid)
    )


def decide(repo: ChronicleStore, review: ReviewItem, action: str, actor: str) -> dict[str, Any]:
    store = repo.store
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        current = store.get_review(review.id)
        expected = "approved" if action == "rolled_back" else "pending"
        if (not current or current.domain != "chronicle" or current.kind != "chronicle_event"
                or current.status != expected or current.umo != review.umo or current.target_id != review.target_id
                or current.persona_id != review.persona_id):
            raise ValueError("Event review conflict.")
        tid = int(current.target_id)
        row = conn.execute("SELECT * FROM chronicle_events WHERE id=? AND umo=?", (tid, current.umo)).fetchone()
        if not row:
            raise ValueError("Event review target changed.")
        hidden = row["status"] == "hidden" or repo.is_hidden(current.umo, "event", str(tid))
        if action == "approved":
            if hidden or row["status"] != "pending" or not visible_sources(repo, row):
                raise ValueError("Event hidden, changed or missing evidence.")
            status = "admitted"
        elif action == "rejected":
            status = "rejected"
        else:
            status = current.before.get("status", "pending") if isinstance(current.before, dict) else "pending"
            if status not in {"pending", "rejected", "archived"}:
                status = "pending"
        if hidden:
            conn.execute("UPDATE chronicle_events SET pre_hide_status=?,status='hidden' WHERE id=?", (status, tid))
        else:
            conn.execute("UPDATE chronicle_events SET status=? WHERE id=?", (status, tid))
            if row["status"] == "admitted" and status != "admitted":
                bump_revision(conn, current.umo)
        store.set_review_status(current.id, action, actor=actor)
        return {"review_id": current.id, "domain": current.domain, "target_id": tid, "status": action}
