"""Idempotent insert for indexed message evidence, shared by store and event ingress."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..models import EvidenceTurn
from .privacy_state import member_hidden

if TYPE_CHECKING:
    from .memory_store import UnifiedMemoryStore


def save_turn(store: UnifiedMemoryStore, turn: EvidenceTurn, indexed_tokens: str) -> tuple[EvidenceTurn, bool]:
    """Return the original record and False for a replay, including a hidden record.

    Do not deduplicate keyless imports or assistant messages. One reply can have
    multiple segments, and the delivery ledger owns its own deduplication rules.
    """
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if turn.role == "user" and turn.sender_id and str(turn.message_id or "").strip():
            turn.message_id = str(turn.message_id).strip()
            row = conn.execute(
                """SELECT * FROM evidence WHERE role='user' AND message_id<>''
                   AND umo=? AND persona_id=? AND sender_id=? AND message_id=? ORDER BY id LIMIT 1""",
                (turn.umo, turn.persona_id, turn.sender_id, turn.message_id),
            ).fetchone()
            if row is not None:
                return store._row_to_evidence(dict(row)), False
        # An explicit hold belongs to the evidence itself. Only visibility
        # inherited at insert time is released with the member-level hold.
        inherited = not turn.hidden and member_hidden(conn, turn.umo, turn.sender_id)
        if inherited:
            turn.hidden = True
        cur = conn.execute(
            """INSERT INTO evidence(
                umo, group_id, persona_id, sender_id, sender_name, role,
                text, message_id, timestamp, extracted, hidden, metadata_json, hidden_by_member
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                turn.umo, turn.group_id, turn.persona_id, turn.sender_id, turn.sender_name,
                turn.role, turn.text, turn.message_id, float(turn.timestamp),
                int(bool(turn.extracted)), int(bool(turn.hidden)), store.dumps_json(turn.metadata), int(inherited),
            ),
        )
        turn.id = int(cur.lastrowid or 0)
        fts_text = indexed_tokens or turn.text
        if fts_text.strip():
            conn.execute("INSERT INTO evidence_fts(evidence_id, content) VALUES (?, ?)", (turn.id, fts_text))
    return turn, True
