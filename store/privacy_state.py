"""Effective evidence visibility and reversible member hides on the shared SQLite connection."""

from __future__ import annotations

import sqlite3
import time


def install(conn: sqlite3.Connection) -> None:
    # Existing hidden rows have unknown provenance. Never manufacture restore rights for them.
    for table, column, definition in (
        ("evidence", "hidden_by_member", "INTEGER NOT NULL DEFAULT 0"),
        ("memories", "member_hide_revision", "INTEGER"),
        ("learning_traits", "member_hide_stamp", "REAL"),
        ("expression_lessons", "member_hide_stamp", "REAL"),
        ("chronicle_events", "pre_hide_status", "TEXT"),
        ("chronicle_events", "source_digest", "TEXT"),
    ):
        if column not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            if table == "chronicle_events" and column == "source_digest":
                _expire_legacy_caches(conn)


def _expire_legacy_caches(conn: sqlite3.Connection) -> None:
    """Older evidence edits did not invalidate volumes or biographies. Run once on upgrade."""
    affected = conn.execute("""
        WITH cached AS (
            SELECT umo FROM chronicle_biographies UNION SELECT umo FROM chronicle_volumes
        )
        SELECT DISTINCT c.umo FROM cached c JOIN chronicle_events ev ON ev.umo=c.umo
        WHERE ev.status='admitted' AND CASE WHEN json_valid(ev.evidence_ids_json) THEN
            json_type(ev.evidence_ids_json)!='array' OR EXISTS (
                SELECT 1 FROM json_each(ev.evidence_ids_json) j
                LEFT JOIN evidence e ON e.id=j.value AND e.umo=ev.umo AND e.hidden=0
                WHERE j.type!='integer' OR e.id IS NULL OR EXISTS (
                    SELECT 1 FROM privacy_hides h WHERE h.umo=ev.umo AND h.target_type='member'
                        AND h.target_id=e.sender_id
                )
            ) ELSE 1 END
        UNION
        SELECT b.umo FROM chronicle_biographies b WHERE EXISTS (
            SELECT 1 FROM evidence e WHERE e.umo=b.umo AND e.sender_id=b.member_id AND e.hidden=1
        )
    """).fetchall()
    for row in affected:
        bump_revision(conn, row[0])


def bump_revision(conn: sqlite3.Connection, umo: str) -> int:
    conn.execute("""
        INSERT INTO privacy_meta(umo, revision, updated_at) VALUES (?, 1, ?)
        ON CONFLICT(umo) DO UPDATE SET revision=revision+1, updated_at=excluded.updated_at
    """, (umo, time.time()))
    return int(conn.execute("SELECT revision FROM privacy_meta WHERE umo=?", (umo,)).fetchone()[0])


def member_hidden(conn: sqlite3.Connection, umo: str, sender: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM privacy_hides WHERE umo=? AND target_type='member' AND target_id=?", (umo, sender)
    ).fetchone() is not None


def visible_sources(table: str) -> str:
    """All citations must still resolve within the row's scope. Manual records can have none."""
    return f"""({table}.evidence_ids_json='[]' OR CASE WHEN json_valid({table}.evidence_ids_json) THEN
        json_type({table}.evidence_ids_json)='array' AND NOT EXISTS (
            SELECT 1 FROM json_each({table}.evidence_ids_json) j
            LEFT JOIN evidence e ON e.id=j.value AND e.umo={table}.umo AND e.hidden=0
                AND (e.persona_id='' OR {table}.persona_id='' OR e.persona_id={table}.persona_id)
            WHERE j.type!='integer' OR e.id IS NULL OR EXISTS (
                SELECT 1 FROM privacy_hides h WHERE h.umo=e.umo AND h.target_type='member'
                    AND h.target_id=e.sender_id
            )
        ) ELSE 0 END)"""


def hide_member(conn: sqlite3.Connection, umo: str, member: str) -> None:
    conn.execute("""
        UPDATE evidence SET hidden=1, hidden_by_member=1 WHERE umo=? AND sender_id=? AND hidden=0
    """, (umo, member))
    # memory_review_revision increments on the status change. A subsequent explicit hide,
    # edit or replacement must cancel our right to re-activate the record.
    conn.execute("""
        UPDATE memories SET status='hidden', member_hide_revision=review_revision+1
        WHERE umo=? AND status='active' AND EXISTS (
            SELECT 1 FROM json_each(CASE WHEN json_valid(evidence_ids_json) THEN evidence_ids_json ELSE '[]' END) j
            JOIN evidence e ON e.id=j.value AND e.umo=memories.umo WHERE e.sender_id=?
        )
    """, (umo, member))
    for table in ("learning_traits", "expression_lessons"):
        conn.execute(f"""
            UPDATE {table} SET status='hidden', member_hide_stamp=updated_at
            WHERE umo=? AND member_id=? AND status='active'
        """, (umo, member))


def restore_memories(conn: sqlite3.Connection, umo: str, *, member: str = "", evidence_id: int = 0) -> None:
    # A shared record can be restored by the last participant to opt back in, or
    # by the later release of an individual hold. Only inspect that source's records.
    match = "e.id=?" if evidence_id else "e.sender_id=?"
    conn.execute(f"""
        UPDATE memories SET status=CASE WHEN EXISTS(
            SELECT 1 FROM memory_source_holds WHERE memory_id=memories.id
        ) THEN 'needs_review' ELSE 'active' END, member_hide_revision=NULL
        WHERE umo=? AND status='hidden' AND superseded_by IS NULL AND member_hide_revision=review_revision
          AND {visible_sources('memories')}
          AND EXISTS (
              SELECT 1 FROM json_each(memories.evidence_ids_json) j JOIN evidence e ON e.id=j.value
              WHERE e.umo=memories.umo AND {match}
          )
    """, (umo, evidence_id or member))


def restore_member(conn: sqlite3.Connection, umo: str, member: str) -> None:
    conn.execute("""
        UPDATE evidence SET hidden=0, hidden_by_member=0
        WHERE umo=? AND sender_id=? AND hidden_by_member=1
    """, (umo, member))
    restore_memories(conn, umo, member=member)
    for table in ("learning_traits", "expression_lessons"):
        conn.execute(f"""
            UPDATE {table} SET status='active', member_hide_stamp=NULL
            WHERE umo=? AND member_id=? AND status='hidden' AND member_hide_stamp=updated_at
        """, (umo, member))


def edit_visibility(conn: sqlite3.Connection, row: sqlite3.Row, hidden: bool) -> None:
    # hidden is the effective flag consumed by existing readers. A manual hide
    # takes precedence even when the effective flag was already set.
    by_member = not hidden and member_hidden(conn, row["umo"], row["sender_id"])
    conn.execute("UPDATE evidence SET hidden=?, hidden_by_member=? WHERE id=?",
                 (int(hidden or by_member), int(by_member), row["id"]))
    if row["hidden"] and not (hidden or by_member):
        restore_memories(conn, row["umo"], evidence_id=row["id"])
