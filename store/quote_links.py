"""Receipt-only quote ledger. Keep neither chat text nor platform IDs here."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from chat_dynamics.sdk.growth import group_id

from ..services.feedback_lineage import FeedbackLineage
from ..services.speaker_recall import is_group_umo


def install(conn) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback_quote_links (
        event_hash TEXT PRIMARY KEY,
        feedback_id INTEGER NOT NULL,
        evidence_id INTEGER NOT NULL UNIQUE,
        outside_window INTEGER NOT NULL
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_quote_feedback ON feedback_quote_links(feedback_id)")
    conn.execute("""CREATE TABLE IF NOT EXISTS member_address (
        umo TEXT NOT NULL, persona_id TEXT NOT NULL, member_id TEXT NOT NULL,
        evidence_id INTEGER NOT NULL UNIQUE, corrected_at REAL NOT NULL,
        PRIMARY KEY(umo,persona_id,member_id)
    )""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS drop_address_link AFTER DELETE ON feedback_quote_links
        BEGIN DELETE FROM member_address WHERE evidence_id=OLD.evidence_id; END""")
    for table, ref in (("evidence", "evidence_id"), ("utterance_feedback", "feedback_id")):
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS drop_quote_link_{table} AFTER DELETE ON {table}
            BEGIN DELETE FROM feedback_quote_links WHERE {ref}=OLD.id; END""")


def _match(meta, ref):
    target = meta.get("feedback_target")
    if (not isinstance(target, dict) or target.get("kind") != "exact" or not ref
            or target.get("message_id") != ref or meta.get("is_private")
            or any(meta.get(k) for k in ("deleted", "recalled", "hidden", "image_blocked"))):
        return False
    bot = str(meta.get("bot_id") or "")
    author = str(meta.get("reply_to_sender_id") or meta.get("reply_sender_id") or "")
    mentions = meta.get("mentioned_ids") or []
    return (isinstance(mentions, (list, tuple)) and all(str(m) == bot for m in mentions)
            and (not author or author == bot))


def record(store: Any, turn: Any, max_wait: float, *, config=None) -> bool:
    if (turn.role != "user" or turn.hidden or not turn.message_id or not turn.sender_id
            or not turn.group_id or not is_group_umo(turn.umo) or turn.group_id != group_id(turn.umo)):
        return False
    meta = turn.metadata
    ref = str(meta.get("reply_to_id") or "").strip()
    if not _match(meta, ref):
        return False
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        # No fallback to internal IDs, text similarity, elapsed time or another room.
        row = store.fetchone("SELECT feedback_id FROM feedback_platform_msgs WHERE umo=? AND platform_msg_id=?",
                             (turn.umo, ref))
        if not row:
            return False
        fb = store.feedback.get_feedback(row["feedback_id"])
        if (not fb or fb.is_private or fb.umo != turn.umo or fb.persona_id != turn.persona_id
                or fb.group_id != turn.group_id or not fb.bot_evidence_id or ref not in fb.platform_msg_ids
                or turn.timestamp < fb.replied_at):
            return False
        lineage = FeedbackLineage(store)
        if not lineage.case(fb) or not lineage.visibility.evidence(turn.umo, turn.persona_id, {turn.id}):
            return False
        key = hashlib.sha256(json.dumps([turn.umo, turn.persona_id, turn.message_id]).encode()).hexdigest()
        inserted = bool(conn.execute(
            "INSERT OR IGNORE INTO feedback_quote_links(event_hash,feedback_id,evidence_id,outside_window) VALUES(?,?,?,?)",
            (key, fb.id, turn.id, int(fb.window_status != "pending" or turn.timestamp > fb.replied_at + max_wait)),
        ).rowcount)
        if inserted and config is not None:
            from ..services.address_preferences import enabled, remember
            if enabled(config):
                remember(conn, turn, fb)
        return inserted


def late_count(store: Any, umo: str, persona_id: str) -> int:
    """Check visibility at read time too. A withdrawn quote must disappear from metrics."""
    rows = store.fetchall("""
        SELECT q.feedback_id,q.evidence_id,e.metadata_json
        FROM feedback_quote_links q JOIN utterance_feedback f ON q.feedback_id=f.id
        JOIN evidence e ON e.id=q.evidence_id AND e.umo=f.umo AND e.persona_id=f.persona_id
        AND e.group_id=f.group_id AND e.role='user' AND e.hidden=0
        WHERE f.status='active' AND f.is_private=0 AND (?='' OR f.umo=?) AND (?='' OR f.persona_id=?)
        AND (q.outside_window=1 OR (f.window_status='evaluated' AND NOT EXISTS (
            SELECT 1 FROM json_each(CASE WHEN json_valid(f.reaction_window_json)
                                  THEN f.reaction_window_json ELSE '[]' END) r
            WHERE CASE WHEN r.type='object' THEN json_extract(r.value,'$.evidence_id') END=q.evidence_id)))
    """, (umo, umo, persona_id, persona_id))
    lineage = FeedbackLineage(store)
    count = 0
    for row in rows:
        meta = store.loads_json(row["metadata_json"], {})
        if not isinstance(meta, dict):
            continue
        ref = str(meta.get("reply_to_id") or "").strip()
        fb = store.feedback.get_feedback(row["feedback_id"])
        if (fb and _match(meta, ref) and ref in fb.platform_msg_ids and lineage.case(fb)
                and lineage.visibility.evidence(fb.umo, fb.persona_id, {row["evidence_id"]})):
            count += 1
    return count
