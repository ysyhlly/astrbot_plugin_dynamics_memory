"""Versioned memory review transitions and candidate-bound conflict lookup."""

from __future__ import annotations

import hashlib
import time

from .schema import CONFLICT_FILTER, NEW_MEMORY_ID


def memory_revision(store, mid):
    row = store.fetchone("SELECT review_revision FROM memories WHERE id=?", (mid,))
    return row["review_revision"] if row else None


def source_digest(store, umo, persona, ids):
    """Ignore extraction acknowledgements but detect edits, deletions and privacy changes."""
    if not ids:
        return ""
    sources = store.get_evidence_by_ids(umo, list(ids))
    if {e.id for e in sources} != set(ids) or any(e.persona_id not in ("", persona) for e in sources):
        raise ValueError("Missing or out-of-scope memory evidence")
    data = [(e.id, e.persona_id, e.sender_id, e.role, e.text, e.timestamp, e.message_id) for e in sources]
    return hashlib.sha256(store.dumps_json(data).encode()).hexdigest()


def _pair(store, item):
    old_id = item.payload.get("old_memory_id", item.target_id)
    new_id = item.payload.get("new_memory_id")
    if not all(str(i).isascii() and str(i).isdigit() and 0 < int(i) < 2**63 for i in (old_id, new_id)):
        raise ValueError("Invalid memory IDs")
    if item.domain != "memory" or (item.target_id and str(item.target_id) != str(old_id)):
        raise ValueError("Mismatched review target")
    pair = store.get_memories_by_ids([int(old_id), int(new_id)])
    if len(pair) != 2 or any(m.umo != item.umo or m.persona_id != item.persona_id for m in pair):
        raise ValueError("Missing or out-of-scope memory")
    return pair


def expired_plan(memory):
    return memory.atom_type == "planned" and memory.created_at + memory.ttl_days * 86400 <= time.time()


def _version(store, item, pair):
    ids = [*item.evidence_ids, *(eid for m in pair for eid in m.evidence_ids)]
    return [*(memory_revision(store, m.id) for m in pair), pair[0].id, pair[1].id,
            source_digest(store, item.umo, item.persona_id, ids)]


def snapshot_review(store, item):
    # Older producers may enqueue display-only rows. Keep them visible but never actionable.
    try:
        stamp = _version(store, item, _pair(store, item))
    except ValueError:
        stamp = None
    item.before = {**item.before, "memory_version": stamp}


def transition(store, review_id, action, actor):
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        item = store.get_review(review_id)
        rollback = action == "rolled_back"
        expected = "approved" if rollback else "pending"
        kinds = {"memory_conflict", "memory_self_correction"} if rollback else {"memory_conflict"}
        if item is None or item.kind not in kinds or item.status != expected or item.domain != "memory":
            raise ValueError("Memory review is no longer actionable")
        result = {"review_id": item.id, "domain": "memory", "status": action}
        draft = item.kind == "memory_conflict" and item.payload.get("ownership_unverified") is True
        if action == "rejected":
            if draft:
                # Stale reviews can be closed, but must not change a repurposed draft.
                baseline = item.before.get("memory_version") if isinstance(item.before, dict) else None
                if isinstance(baseline, list) and len(baseline) == 5 and baseline[3] == item.payload.get("new_memory_id"):
                    store.execute("""
                        UPDATE memories SET status='rejected' WHERE id=? AND review_revision=?
                          AND status='pending' AND umo=? AND persona_id=? AND superseded_by IS NULL
                    """, (baseline[3], baseline[1], item.umo, item.persona_id))
            store.set_review_status(review_id, action, actor=actor)
            return result

        old, new = pair = _pair(store, item)
        if any(expired_plan(m) for m in pair):
            raise ValueError("Expired plan in memory review")
        stamp = _version(store, item, pair)
        before = item.before
        if not isinstance(before, dict) or (rollback and "status" not in before):
            raise ValueError("Missing memory review baseline")
        if "memory_version" in before:
            if before["memory_version"] != stamp:
                raise ValueError("Stale memory review")
        elif stamp[:2] != [0, 0]:
            # Pre-upgrade records start at revision zero. Never guess after subsequent edits.
            raise ValueError("Legacy memory review has changed")
        if before.get("status", "active") != "active" or before.get("superseded_by") is not None:
            raise ValueError("Invalid memory review baseline")
        for key, mem in (("old_content", old), ("new_content", new)):
            if item.payload.get(key, mem.content) != mem.content:
                raise ValueError("Memory content changed")
        expected_status = "pending" if draft and not rollback else "active"
        if new.status != expected_status or new.superseded_by is not None:
            raise ValueError("Replacement status changed")
        if rollback:
            if old.status != "superseded" or old.superseded_by != new.id:
                raise ValueError("Replacement chain has changed")
            store.update_memory_status(old.id, "active", clear_superseded=True)
            if item.kind == "memory_self_correction" or draft:
                store.update_memory_status(new.id, "rolled_back")
            result["restored_memory_id"] = old.id
        else:
            if old.status != "active" or old.superseded_by is not None:
                raise ValueError("Original memory is no longer active")
            if draft:
                store.update_memory_status(new.id, "active")
            store.update_memory_status(old.id, "superseded", superseded_by=new.id)
            before = {**before, "status": old.status, "superseded_by": None,
                      "memory_version": _version(store, item, pair)}
            result["superseded_memory_id"] = old.id
        store.set_review_status(review_id, action, actor=actor, before=before)
        return result


def candidate_conflicts(store, umos, hits, records, persona_id):
    """Two partial-index seeks. Never page through unrelated pending reviews."""
    if not umos:
        return {}
    ids = list(dict.fromkeys(h.memory_id for h in hits))
    result = {}
    for start in range(0, len(ids), 400):
        batch = ids[start:start + 400]
        marks = ",".join("?" for _ in batch)
        scopes = ",".join("?" for _ in umos)
        for expression, index, keys in (
            ("target_id", "idx_conflict_old", [str(mid) for mid in batch]),
            (NEW_MEMORY_ID, "idx_conflict_new", batch),
        ):
            rows = store.fetchall(
                f"SELECT id,title,reason,umo,persona_id,{expression} AS mid FROM review_queue INDEXED BY {index} "
                f"WHERE {CONFLICT_FILTER} AND {expression} IN ({marks}) AND umo IN ({scopes})",
                (*keys, *umos),
            )
            for row in rows:
                mid = int(row["mid"])
                rec = records.get(mid) if records else None
                if rec and (rec.umo != row["umo"] or rec.persona_id != row["persona_id"]):
                    continue
                if not rec and persona_id and row["persona_id"] not in ("", persona_id):
                    continue
                result.setdefault(mid, {})[row["id"]] = {
                    "review_id": row["id"], "title": row["title"], "reason": row["reason"]
                }
    return {mid: list(items.values()) for mid, items in result.items()}
