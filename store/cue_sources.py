"""Visibility predicate shared by reactive, proactive and autonomy reads."""

from __future__ import annotations

from .memory_conflicts import source_digest


def install_cue_sources(conn):
    """Add links without replacing old cue IDs, reservations or independent manual cues."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(followup_cues)")}
    for name, dtype in (("source_memory_id", "INTEGER"), ("source_memory_revision", "INTEGER"),
                        ("source_evidence_digest", "TEXT")):
        if name not in cols:
            conn.execute(f"ALTER TABLE followup_cues ADD COLUMN {name} {dtype}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cue_memory ON followup_cues(source_memory_id)")
    if "source_memory_id" not in cols:
        # Legacy extraction used exactly the stored summary and source list.
        # Do not guess from a shared author, nearby time or similar words.
        conn.execute("""
            UPDATE followup_cues AS f SET (source_memory_id, source_memory_revision) = (
                SELECT CASE WHEN count(*)=1 THEN min(m.id) WHEN count(*)>1 THEN -1 END,
                       min(m.review_revision) FROM memories m
                WHERE m.umo=f.umo AND m.persona_id=f.persona_id
                    AND m.evidence_ids_json=f.source_evidence_ids_json AND substr(trim(m.content),1,140)=f.summary
            ) WHERE f.status='pending' AND f.source_evidence_ids_json!='[]'
        """)
    # A new edit is a different source, even if the wording is later restored.
    # An extraction acknowledgement or a temporary privacy hide is not an edit.
    for verb, event in (("edit", "UPDATE OF text,umo,persona_id,sender_id,role,message_id,timestamp,group_id"),
                        ("delete", "DELETE")):
        conn.execute(f"""
            CREATE TRIGGER IF NOT EXISTS expire_cue_on_evidence_{verb} AFTER {event} ON evidence
            BEGIN
                UPDATE followup_cues SET status='expired', updated_at=strftime('%s','now')
                WHERE umo=OLD.umo AND status='pending' AND source_memory_id IS NOT NULL AND EXISTS (
                    SELECT 1 FROM json_each(CASE WHEN json_valid(source_evidence_ids_json)
                        THEN source_evidence_ids_json ELSE '[]' END) WHERE value=OLD.id
                );
            END
        """)
    # Read-time checks also protect already claimed cues at delivery. Do not
    # release a claim or change a completed receipt on a memory edit.
    for verb, event in (("edit", "UPDATE OF review_revision"), ("delete", "DELETE")):
        conn.execute(f"""
            CREATE TRIGGER IF NOT EXISTS expire_cue_on_memory_{verb} AFTER {event} ON memories
            BEGIN
                UPDATE followup_cues SET status='expired', updated_at=strftime('%s','now')
                WHERE source_memory_id=OLD.id AND status='pending';
            END
        """)


def cue_origin(store, umo, persona, ev_ids, memory_id, summary, anchor, ttl):
    """Bind a pending cue to the exact stored version inside the write transaction."""
    try:
        digest = source_digest(store, umo, persona, ev_ids) if ev_ids else None
    except ValueError:
        return None
    if not memory_id:
        return None, digest, anchor, ttl
    row = store.fetchone(
        """SELECT review_revision, content, evidence_ids_json, created_at, ttl_days, atom_type FROM memories
           WHERE id=? AND umo=? AND persona_id=? AND status='active' AND superseded_by IS NULL""",
        (memory_id, umo, persona),
    )
    if (not row or not ev_ids or row["content"].strip()[:140] != summary
            or store.loads_json(row["evidence_ids_json"], None) != ev_ids):
        return None
    anchor = min(anchor, row["created_at"])
    if row["atom_type"] == "planned":
        ttl = min(ttl, row["ttl_days"] * 24)
    return row["review_revision"], digest, anchor, ttl


VISIBLE_CUE = """
    ((f.source_memory_id IS NULL AND f.source_memory_revision IS NULL) OR EXISTS (
        SELECT 1 FROM memories m WHERE m.id=f.source_memory_id AND m.review_revision=f.source_memory_revision
        AND m.umo=f.umo AND m.persona_id=f.persona_id AND m.status='active' AND m.superseded_by IS NULL
        AND m.evidence_ids_json=f.source_evidence_ids_json AND substr(trim(m.content),1,140)=f.summary
    ))
    AND
    NOT EXISTS (SELECT 1 FROM privacy_hides h WHERE h.umo=f.umo AND h.target_type='member'
                AND h.target_id=f.member_id)
    AND
    CASE WHEN json_valid(f.source_evidence_ids_json) THEN
        json_type(f.source_evidence_ids_json)='array'
        AND (json_array_length(f.source_evidence_ids_json)=0 OR EXISTS (
            SELECT 1 FROM json_each(f.source_evidence_ids_json) src
            JOIN evidence e ON e.id=src.value WHERE e.sender_id=f.member_id AND e.role='user'
        ))
        AND NOT EXISTS (
            SELECT 1 FROM json_each(f.source_evidence_ids_json) src
            LEFT JOIN evidence e ON e.id=src.value AND e.umo=f.umo
                AND e.hidden=0 AND e.persona_id IN ('', f.persona_id)
            WHERE src.type!='integer' OR e.id IS NULL OR EXISTS (
                SELECT 1 FROM privacy_hides h WHERE h.umo=e.umo AND h.target_type='member'
                AND h.target_id=e.sender_id
            )
        )
    ELSE 0 END
"""
