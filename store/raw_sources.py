"""Visibility of unabridged group messages and the durable, per-text vector index."""
from __future__ import annotations

import json
import sqlite3

from chat_dynamics.sdk.growth import group_scope

from ..services.preference_access import contributors
from ..services.runtime_helpers import _clean_mentioned_ids


def group_matches(umo: str, group_id: str) -> bool:
    # Legacy imports stored the entire UMO in both columns. Keep the exact persona shard.
    return group_scope(umo, "" if group_id == umo else group_id)


def _mentions(metadata, uid):
    try:
        meta = json.loads(metadata)
        return not isinstance(meta, dict) or uid in contributors("", meta) or uid in _clean_mentioned_ids(meta.get("mentioned_ids"))
    except (ValueError, RecursionError):
        return True


def register(conn: sqlite3.Connection) -> None:
    conn.create_function("raw_mentions", 2, _mentions, deterministic=True)


def install(conn: sqlite3.Connection) -> None:
    register(conn)
    # The source itself is the mapping. Joining on the exact text keeps duplicate
    # speakers and dates independent and makes edits take effect in the same commit.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_evidence_raw_text ON evidence(umo, persona_id, text)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_evidence_raw_order ON evidence(umo, id)")
    conn.execute("""CREATE TABLE IF NOT EXISTS raw_inputs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, umo TEXT NOT NULL, persona_id TEXT NOT NULL,
        space TEXT NOT NULL, text TEXT NOT NULL, retry_at REAL NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        UNIQUE(umo,persona_id,space,text))""")
    if "attempts" not in {r[1] for r in conn.execute("PRAGMA table_info(raw_inputs)")}:
        conn.execute("ALTER TABLE raw_inputs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
        conn.execute("UPDATE raw_inputs SET attempts=1 WHERE retry_at>0")
    conn.execute("""CREATE TABLE IF NOT EXISTS raw_fresh_turn(
        umo TEXT NOT NULL, space TEXT NOT NULL, PRIMARY KEY(umo,space)) WITHOUT ROWID""")
    # Keep large BLOBs out of the covering keys used to find missing work.
    conn.execute("""CREATE TABLE IF NOT EXISTS raw_vectors(
        id INTEGER PRIMARY KEY REFERENCES raw_inputs(id) ON DELETE CASCADE,
        embedding BLOB NOT NULL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_raw_shard ON raw_inputs(umo,persona_id,space,id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_raw_retry ON raw_inputs(umo,space,retry_at) WHERE retry_at>0")
    conn.execute("""CREATE TABLE IF NOT EXISTS raw_suppressed(
        evidence_id INTEGER PRIMARY KEY REFERENCES evidence(id) ON DELETE CASCADE)""")
    for name, event in (("delete", "DELETE"), ("change", "UPDATE OF umo,persona_id,text,hidden,metadata_json")):
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS raw_detach_{name} AFTER {event} ON evidence
            WHEN EXISTS (SELECT 1 FROM raw_inputs WHERE umo=OLD.umo AND persona_id=OLD.persona_id)
            BEGIN
                DELETE FROM raw_inputs WHERE umo=OLD.umo AND persona_id=OLD.persona_id AND text=OLD.text
                    AND NOT EXISTS (SELECT 1 FROM evidence e WHERE e.umo=OLD.umo AND e.persona_id=OLD.persona_id
                        AND e.text=OLD.text AND e.hidden=0 AND e.id<>OLD.id);
            END""")


def suppress_deleted(conn: sqlite3.Connection, memory_id: int) -> None:
    """Keep a manual deletion effective even after its memory row ceases to exist."""
    conn.execute("""
        INSERT OR IGNORE INTO raw_suppressed(evidence_id)
        SELECT e.id FROM memories m, json_each(CASE WHEN json_valid(m.evidence_ids_json)
            THEN m.evidence_ids_json ELSE '[]' END) j JOIN evidence e ON e.id=j.value AND e.umo=m.umo
        WHERE m.id=? AND j.type='integer'
    """, (memory_id,))


def visible_sql(umo: str) -> tuple[str, list]:
    """SQL for the evidence alias e. Dynamic preferences are checked separately."""
    if umo and not group_scope(umo):
        return "0", []
    room = "umo=? AND " if umo else ""
    scope = "e.umo=?" if umo else "(e.umo LIKE '%groupmessage:%' OR e.umo LIKE '%group:%')"
    # The blocked list is uncorrelated: SQLite materializes it once, not once per message.
    condition = f"""{scope} AND e.hidden=0 AND e.hidden_by_member=0 AND trim(e.text)<>''
        AND e.id NOT IN (SELECT evidence_id FROM raw_suppressed)
        AND NOT EXISTS (SELECT 1 FROM privacy_hides h WHERE h.umo=e.umo AND h.target_type='member'
                        AND (h.target_id=e.sender_id OR raw_mentions(e.metadata_json,h.target_id)))
        AND e.id NOT IN (
           SELECT CAST(j.value AS INTEGER) FROM (
               SELECT evidence_ids_json AS ids FROM memories WHERE {room}status IN ('forgotten','hidden','deleted')
               UNION ALL
               SELECT evidence_ids_json FROM chronicle_events WHERE {room}(status IN ('hidden','deleted') OR risk>0)
               UNION ALL
               SELECT evidence_ids_json FROM chronicle_culture WHERE {room}(status IN ('hidden','deleted') OR risk>0)
           ) b, json_each(CASE WHEN json_valid(b.ids) THEN b.ids ELSE '[]' END) j WHERE j.value IS NOT NULL)
        AND CASE WHEN e.metadata_json='{{}}' THEN 1 WHEN json_valid(e.metadata_json) THEN
            json_type(e.metadata_json)='object' AND NOT EXISTS (
                SELECT 1 FROM json_each(e.metadata_json) f WHERE
                (f.key='status' AND f.value IN ('hidden','deleted','recalled','withdrawn')) OR
                (f.key IN ('hidden','deleted','recalled','withdrawn','is_hidden','is_deleted','is_recalled',
                          'is_withdrawn','deleted_at','recalled_at','no_learning','is_private','is_forward',
                          'is_forwarded','forwarded') AND f.value NOT IN (0,''))
            ) ELSE 0 END"""
    return condition, [umo] * 4 if umo else []
