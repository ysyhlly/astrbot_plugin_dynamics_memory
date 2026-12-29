"""Atomic old-record cleanup and exact, evidence-aware duplicate selection."""

from __future__ import annotations

import json
import time

from .memory_conflicts import source_digest


def sync_memory_index(store, conn, prior, status, content=None, indexed_tokens=""):
    """A dormant record must be searchable again after either restore operation."""
    dormant = (status or prior["status"]) == "dormant"
    restoring = prior["status"] == "dormant" and status == "active"
    if not dormant and not restoring and content is None:
        return
    conn.execute("DELETE FROM memories_fts WHERE memory_id=?", (prior["id"],))
    if dormant:
        return
    if content is None:
        from ..services.text_utils import index_text

        content = prior["content"]
        cfg = store.get_setting("plugin_config", {})
        indexed_tokens = index_text(content, tokenizer=cfg.get("tokenizer", "builtin") if isinstance(cfg, dict) else "builtin")
    text = indexed_tokens or content
    if text.strip():
        conn.execute("INSERT INTO memories_fts(memory_id, content) VALUES (?, ?)", (prior["id"], text))


def _evidence_key(raw):
    try:
        ids = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(ids, list) or any(type(i) is not int or not 0 < i < 2**63 for i in ids):
        return None
    return json.dumps(sorted(set(ids)))


def _deduplicate(store, conn, umo):
    # Rank *inside* each duplicate key before bounding work. A page of unique
    # high-importance rows must never displace a duplicate or split a pair.
    conn.create_function("memory_evidence_key", 1, _evidence_key, deterministic=True)
    conn.create_function("memory_text_key", 1, lambda s: " ".join(s.casefold().split()), deterministic=True)
    candidates = conn.execute("""
        WITH eligible AS (
            SELECT id, persona_id, atom_type, importance, metadata_json, entities_json,
                   memory_evidence_key(evidence_ids_json) AS sources, memory_text_key(content) AS norm
            FROM memories WHERE umo=? AND status='active' AND superseded_by IS NULL
        ), ranked AS (
            SELECT id, persona_id, sources, first_value(id) OVER (
                PARTITION BY persona_id, atom_type, norm, sources, metadata_json, entities_json
                ORDER BY importance DESC, id DESC
            ) AS winner FROM eligible WHERE sources IS NOT NULL AND norm<>''
        )
        SELECT id, persona_id, sources, winner FROM ranked WHERE winner<>id
    """, (umo,))
    changes = []
    for row in candidates:
        try:
            source_digest(store, umo, row["persona_id"], json.loads(row["sources"]))
        except ValueError:
            continue
        changes.append((row["winner"], row["id"]))
        if len(changes) == 400:
            break
    candidates.close()
    conn.executemany("UPDATE memories SET status='superseded', superseded_by=? WHERE id=?", changes)
    return len(changes)


def maintain_memories(store, config, umo):
    archived = deleted = deduped = 0
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if config.get("forgetting_agent_auto_cleanup_enabled", True):
            days = max(1.0, float(config.get("forgetting_agent_cleanup_days_threshold", 120) or 120))
            raw = config.get("forgetting_agent_cleanup_importance_threshold")
            threshold = max(0.0, 0.25 if raw is None or raw == "" else float(raw))
            params = (umo, time.time() - days * 86400, threshold)
            where = "umo=? AND status='active' AND created_at<? AND importance<?"
            if conn.execute(f"SELECT 1 FROM memories WHERE {where} LIMIT 1", params).fetchone():
                conn.execute(
                    f"DELETE FROM memories_fts WHERE memory_id IN (SELECT id FROM memories WHERE {where})", params,
                )
                if config.get("forgetting_agent_auto_archived_enabled", True):
                    archived = conn.execute(f"UPDATE memories SET status='dormant' WHERE {where}", params).rowcount
                else:
                    deleted = conn.execute(f"DELETE FROM memories WHERE {where}", params).rowcount
        if config.get("memory_dedup_enabled", True):
            deduped = _deduplicate(store, conn, umo)
        if archived or deleted or deduped:
            from .privacy_state import bump_revision

            bump_revision(conn, umo)
            store.bump_vector_version()
    return {"archived": archived, "deleted": deleted, "deduped": deduped}
