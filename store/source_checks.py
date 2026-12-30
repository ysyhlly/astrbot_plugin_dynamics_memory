"""Track changed evidence without rewriting history or guessing who said what."""

from __future__ import annotations

import time

from . import privacy_state
from .memory_conflicts import expired_plan, source_digest

LABELS = {"linked": "可追溯", "legacy": "旧版迁入", "manual": "手工录入", "unknown": "证据待核"}


def install(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS memory_source_holds(
        memory_id INTEGER PRIMARY KEY, evidence_id INTEGER NOT NULL, changed_at REAL NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS memory_source_history(
        memory_id INTEGER NOT NULL, revision INTEGER NOT NULL, content TEXT NOT NULL,
        event TEXT NOT NULL, evidence_ids TEXT NOT NULL, recorded_at REAL NOT NULL,
        PRIMARY KEY(memory_id,revision))""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS forget_source_history AFTER DELETE ON memories BEGIN
        DELETE FROM memory_source_holds WHERE memory_id=OLD.id;
        DELETE FROM memory_source_history WHERE memory_id=OLD.id;
    END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS require_source_review BEFORE UPDATE OF status ON memories
        WHEN NEW.status='active' AND EXISTS (SELECT 1 FROM memory_source_holds WHERE memory_id=NEW.id)
        BEGIN SELECT RAISE(ABORT,'证据已变更，请在记忆库核验来源。'); END""")


def hold(conn, source):
    """Invalidate references even if the source is hidden or changed back before review."""
    ids = conn.execute("""
        SELECT id FROM memories WHERE umo=? AND status NOT IN ('forgotten','rejected','rolled_back')
        AND EXISTS (SELECT 1 FROM json_each(
            CASE WHEN json_valid(evidence_ids_json) THEN evidence_ids_json ELSE '[]' END
        ) WHERE value=?)
    """, (source["umo"], source["id"])).fetchall()
    if not ids:
        return
    now = time.time()
    conn.executemany("INSERT OR REPLACE INTO memory_source_holds VALUES(?,?,?)",
                     [(r[0], source["id"], now) for r in ids])
    conn.executemany("""UPDATE memories SET
        status=CASE WHEN status='active' THEN 'needs_review' ELSE status END, embedding=NULL, embedding_space=NULL,
        metadata_json=CASE WHEN json_valid(metadata_json) THEN json_remove(metadata_json,'$.member_confirmed_evidence')
                           ELSE metadata_json END,
        member_hide_revision=CASE WHEN status='hidden' AND member_hide_revision=review_revision
            THEN review_revision+1 ELSE NULL END WHERE id=?""", ids)
    conn.executemany("DELETE FROM memories_fts WHERE memory_id=?", ids)


def source_kind(metadata, ids, verified=True):
    if not verified:
        return "unknown"
    if ids:
        return "linked"
    if isinstance(metadata, dict):
        if metadata.get("v1_id") is not None:
            return "legacy"
        if metadata.get("source") == "manual":
            return "manual"
    return "unknown"


def classify(alias="memories"):
    # No inference from missing links. A valid linked record takes precedence
    # over an import marker, which remains in the item's metadata.
    meta = f"CASE WHEN json_valid({alias}.metadata_json) THEN {alias}.metadata_json ELSE '{{}}' END"
    return f"""CASE
        WHEN EXISTS(SELECT 1 FROM memory_source_holds h WHERE h.memory_id={alias}.id) THEN 'unknown'
        WHEN NOT {privacy_state.visible_sources(alias)} THEN 'unknown'
        WHEN json_array_length({alias}.evidence_ids_json)>0 THEN 'linked'
        WHEN json_extract({meta},'$.v1_id') IS NOT NULL THEN 'legacy'
        WHEN json_extract({meta},'$.source')='manual' THEN 'manual'
        ELSE 'unknown' END"""


def describe_page(store, where, params, limit, offset, category):
    if category and category not in LABELS:
        raise ValueError("请选择有效的来源类型。")
    expr = classify()
    clause = " AND ".join(where) or "1=1"
    query = f"SELECT {expr} AS kind, COUNT(*) AS n FROM memories WHERE {clause} GROUP BY kind"
    with store.transaction() as db:
        if not db.in_transaction:
            db.execute("BEGIN")
        counts = dict.fromkeys(LABELS, 0)
        counts.update({r["kind"]: r["n"] for r in store.fetchall(query, params)})
        if category:
            clause += f" AND ({expr})=?"
            params = [*params, category]
        page = store.paginate("memories", where=clause, params=params,
                              order_by="last_accessed_at DESC, id DESC", limit=limit, offset=offset)
        ids = [row["id"] for row in page["items"]]
        ph = ",".join("?" for _ in ids)
        details = store.fetchall(f"""SELECT id, {expr} AS source_kind,
            EXISTS (SELECT 1 FROM memory_source_holds WHERE memory_id=memories.id) AS held,
            EXISTS (SELECT 1 FROM memory_source_history WHERE memory_id=memories.id) AS history
            FROM memories WHERE id IN ({ph})""", ids) if ids else []
        by_id = {r["id"]: r for r in details}
        page["items"] = [
            {**store._row_to_memory(r).to_dict(), "review_revision": r["review_revision"], **by_id[r["id"]]}
            for r in page["items"]
        ]
        page["source_counts"] = counts
        return page


def _record(db, row, event):
    db.execute("""INSERT INTO memory_source_history(memory_id,revision,content,event,evidence_ids,recorded_at)
                  VALUES(?,?,?,?,?,?)""", (row["id"], row["review_revision"], row["content"],
                                            event, row["evidence_ids_json"], time.time()))


def _read(store, q):
    mid = q.get("memory_id")
    if type(mid) is not int or not 0 < mid < 2**63:
        raise ValueError("记忆编号无效。")
    row = store.fetchone(f"""SELECT *, {privacy_state.visible_sources('memories')} AS permitted
                             FROM memories WHERE id=?""", (mid,))
    if (not row or not row["permitted"] or row["umo"] != q.get("expected_umo")
            or row["persona_id"] != q.get("expected_persona") or row["status"] in ("hidden", "forgotten")
            or type(q.get("expected_revision")) is not int or row["review_revision"] != q["expected_revision"]):
        raise ValueError("记忆已变更、不可见或不在当前范围，请刷新。")
    rec = store._row_to_memory(row)
    digest = source_digest(store, rec.umo, rec.persona_id, rec.evidence_ids)
    return row, rec, digest


def inspect_sources(store, q):
    with store.transaction() as db:
        if not db.in_transaction:
            db.execute("BEGIN")
        row, rec, digest = _read(store, q)
        sources = store.get_evidence_by_ids(rec.umo, rec.evidence_ids)
        versions = store.fetchall("""SELECT revision,content,event,recorded_at,evidence_ids
            FROM memory_source_history WHERE memory_id=? ORDER BY revision DESC LIMIT 100""", (rec.id,))
        # Do not return old versions after any associated citation becomes inaccessible.
        history = [v for v in versions if v["evidence_ids"] in (row["evidence_ids_json"], "[]")]
        return {"source_digest": digest, "revision": row["review_revision"], "versions": history,
                "sources": [{"id": e.id, "text": e.text, "timestamp": e.timestamp} for e in sources]}


def precheck(store, q, content):
    with store.transaction() as db:
        row, rec, digest = _read(store, q)
        if (not content or not digest or digest != q.get("source_digest") or q.get("confirmed") is not True
                or rec.status not in {"needs_review", "dormant"} or expired_plan(rec)
                or rec.superseded_by or not db.execute("SELECT 1 FROM memory_source_holds WHERE memory_id=?",
                                                       (rec.id,)).fetchone()):
            raise ValueError("证据已变更或条目无法核验，请刷新。")
        return row, rec


def summary_fields(store, row, content, atom_type):
    """Rebind graded evidence in the same transaction as an edit or a source review."""
    changes = {}
    if content is not None:
        changes["content"] = content[:2000]
    if atom_type is not None:
        changes["atom_type"] = atom_type
    edited = any(row[key] != value for key, value in changes.items())
    revalidated = content is not None and row["status"] in ("needs_review", "dormant")
    if (edited or revalidated) and '"evidence_level"' in row["metadata_json"]:
        from ..services.memory_evidence import refresh_edit

        record = store._row_to_memory({**row, **changes})
        if refresh_edit(store, record):
            changes["metadata_json"] = store.dumps_json(record.metadata)
    return changes, edited or revalidated


def revalidate(store, q, content, tokens, embedding):
    with store.transaction() as db:
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        row, rec = precheck(store, q, content)
        _record(db, row, "revalidated")
        db.execute("DELETE FROM memory_source_holds WHERE memory_id=?", (rec.id,))
        result = store.update_memory(rec.id, content=content, indexed_tokens=tokens, embedding=embedding,
                                     clear_embedding=not embedding,
                                     status="active" if rec.status == "needs_review" else "dormant")
        return result.to_dict()


def confirm_own(store, umo, persona, member, mid, eid):
    """Explicit source confirmation. No free-form names, similar-text or cross-scope matches."""
    from ..services.preference_access import contributors

    with store.transaction() as db:
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        row = store.fetchone("SELECT * FROM memories WHERE id=? AND umo=? AND persona_id=? AND status='active'",
                             (mid, umo, persona))
        turn = store.get_evidence(eid)
        if (not member or not umo or not row or not turn or turn.umo != umo or turn.persona_id != persona
                or turn.sender_id != member or turn.role != "user" or turn.hidden or not isinstance(turn.metadata, dict)
                or contributors(member, turn.metadata) != {member} or turn.metadata.get("no_learning")
                or privacy_state.member_hidden(db, umo, member)):
            return False
        rec = store._row_to_memory(row)
        meta = rec.metadata if isinstance(rec.metadata, dict) else {}
        owners = {str(meta[k]) for k in ("owner_id", "subject_member_id", "corrected_by", "reported_by") if meta.get(k)}
        if meta.get("hearsay") or owners - {member} or rec.superseded_by or expired_plan(rec):
            return False
        if rec.evidence_ids:
            if eid not in rec.evidence_ids:
                return False
            sources = store.get_evidence_by_ids(umo, rec.evidence_ids)
            if len(sources) != len(set(rec.evidence_ids)) or any(
                e.persona_id != persona or e.sender_id != member or e.role != "user" or not isinstance(e.metadata, dict)
                or e.metadata.get("no_learning") or contributors(member, e.metadata) != {member} for e in sources
            ):
                return False
        elif owners != {member} or rec.content.strip() != turn.text.strip() or not turn.text.strip():
            return False
        if meta.get("member_confirmed_evidence") == eid:
            return True
        _record(db, row, "confirmed")
        db.execute("UPDATE memories SET evidence_ids_json=?,metadata_json=? WHERE id=?",
                   (store.dumps_json(rec.evidence_ids or [eid]),
                    store.dumps_json({**meta, "member_confirmed_evidence": eid}), mid))
        privacy_state.bump_revision(db, umo)
        store.bump_vector_version()
        return True
