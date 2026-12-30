"""Unified SQLite store for evidence, memories (FTS5 + vectors), review queue, and learning traits."""

from __future__ import annotations

import array
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chat_dynamics.sdk import SQLiteStore

from ..defaults import SCHEMA_VERSION
from ..models import EvidenceTurn, LearningTrait, MemoryRecord, ReviewItem, compute_ttl
from . import privacy_state, raw_sources, source_checks, trait_sources
from .feedback_store import FeedbackStore
from .maintenance import sync_memory_index
from .memory_conflicts import snapshot_review
from .relation_store import RelationStore
from .schema import apply_memory_extensions, apply_unified_schema
from .trait_store import TraitStore


def pack_vector(vec: list[float] | None) -> bytes | None:
    """Pack a float vector into compact float32 bytes without requiring numpy."""
    if not vec:
        return None
    return array.array("f", (float(x) for x in vec)).tobytes()


def unpack_vector(blob: bytes | None) -> list[float]:
    """Unpack compact float32 bytes back to a list of floats."""
    if not blob:
        return []
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


class UnifiedMemoryStore(SQLiteStore):
    """Single WAL SQLite store owning evidence, memories, review_queue, learning, and chronicle tables."""

    def __init__(self, db_path: str | Path) -> None:
        super().__init__(db_path, schema_version=SCHEMA_VERSION)
        self._vector_version: int = 0
        self.traits = TraitStore(self)
        self.relations = RelationStore(self)
        self.feedback = FeedbackStore(self)

    def init(self) -> None:
        with self._lock:
            if self._conn is not None:
                return
            super().init()
            try:
                with self.transaction() as conn:
                    if not conn.in_transaction:
                        conn.execute("BEGIN IMMEDIATE")
                    apply_memory_extensions(conn)
                    from . import feedback_retry, review_board
                    feedback_retry.install(conn)
                    review_board.install(conn)
            except BaseException:
                self.close()
                raise

    @property
    def vector_version(self) -> int:
        return self._vector_version

    def bump_vector_version(self) -> int:
        self._vector_version += 1
        return self._vector_version

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        cur = super().execute(sql, params)
        low = sql.lstrip().lower()
        if cur.rowcount and ("memories" in low or ("evidence" in low and "hidden" in low)):
            self._vector_version += 1
        return cur

    def get_privacy_revision(self, umo: str | Sequence[str]) -> int:
        umo_sql, umo_params = self._umo_clause(umo)
        if not umo_params:
            return 0
        row = self.fetchone(f"SELECT COALESCE(SUM(revision), 0) AS rev FROM privacy_meta WHERE {umo_sql}", umo_params)
        return int(row["rev"] or 0) if row else 0

    def _apply_schema(self, conn: sqlite3.Connection, current_version: int) -> None:
        _ = current_version
        apply_unified_schema(conn)

    def add_evidence(self, turn: EvidenceTurn, *, indexed_tokens: str = "") -> EvidenceTurn:
        from .evidence_ingress import save_turn

        return save_turn(self, turn, indexed_tokens)[0]

    def _umo_clause(self, umo: str | Sequence[str], col: str = "umo") -> tuple[str, list[Any]]:
        if isinstance(umo, str):
            return f"{col} = ?", [umo]
        clean = [str(u).strip() for u in dict.fromkeys(umo) if str(u).strip()]
        if not clean:
            return "1 = 0", []
        if len(clean) == 1:
            return f"{col} = ?", clean
        return f"{col} IN ({','.join('?' for _ in clean)})", clean

    def get_evidence_by_ids(
        self, umo: str | Sequence[str], ids: list[int], *, include_hidden: bool = False
    ) -> list[EvidenceTurn]:
        clean_ids = [int(i) for i in dict.fromkeys(ids) if int(i) > 0]
        if not clean_ids:
            return []
        umo_sql, umo_params = self._umo_clause(umo)
        if not umo_params:
            return []
        ph = ",".join("?" for _ in clean_ids)
        hidden_sql = "" if include_hidden else " AND hidden = 0"
        rows = self.fetchall(
            f"SELECT * FROM evidence WHERE {umo_sql} AND id IN ({ph}){hidden_sql} ORDER BY timestamp ASC, id ASC",
            (*umo_params, *clean_ids),
        )
        return [self._row_to_evidence(r) for r in rows]

    def list_evidence(
        self, umo: str = "", *, sender_id: str = "", query: str = "",
        include_hidden: bool = False, limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        clauses, params = [], []
        if umo:
            clauses.append("umo = ?")
            params.append(umo)
        if sender_id:
            clauses.append("sender_id = ?")
            params.append(sender_id)
        if not include_hidden:
            clauses.append("hidden = 0")
        if query:
            clauses.append("(text LIKE ? OR sender_name LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like])
        page = self.paginate("evidence", where=" AND ".join(clauses), params=params, order_by="timestamp DESC, id DESC", limit=limit, offset=offset)
        page["items"] = [self._row_to_evidence(r).to_dict() for r in page["items"]]
        return page

    def list_unextracted_evidence(self, umo: str, *, limit: int = 20) -> list[EvidenceTurn]:
        rows = self.fetchall(
            "SELECT * FROM evidence WHERE umo = ? AND extracted = 0 AND hidden = 0 ORDER BY timestamp ASC, id ASC LIMIT ?",
            (umo, max(1, int(limit))),
        )
        return [self._row_to_evidence(r) for r in rows]

    def mark_evidence_extracted(self, evidence_ids: list[int]) -> None:
        clean = [int(i) for i in dict.fromkeys(evidence_ids) if int(i) > 0]
        if not clean:
            return
        ph = ",".join("?" for _ in clean)
        self.execute(f"UPDATE evidence SET extracted = 1 WHERE id IN ({ph})", clean)

    def list_active_umos(self) -> list[str]:
        rows = self.fetchall(
            """
            SELECT DISTINCT umo FROM (
                SELECT umo FROM evidence WHERE hidden = 0
                UNION SELECT umo FROM memories WHERE status != 'hidden'
                UNION SELECT umo FROM learning_traits
                UNION SELECT umo FROM chronicle_events WHERE status != 'hidden'
                UNION SELECT umo FROM chronicle_culture WHERE status != 'hidden'
                UNION SELECT umo FROM chronicle_volumes
                UNION SELECT umo FROM chronicle_biographies
                UNION SELECT umo FROM privacy_hides
                UNION SELECT umo FROM social_relations
                UNION SELECT umo FROM utterance_feedback
                UNION SELECT umo FROM expression_lessons
            ) WHERE TRIM(umo) != '' ORDER BY umo ASC
            """
        )
        return [str(r["umo"]) for r in rows]

    def get_evidence(self, evidence_id: int) -> EvidenceTurn | None:
        row = self.fetchone("SELECT * FROM evidence WHERE id = ?", (int(evidence_id),))
        return self._row_to_evidence(row) if row else None

    def update_evidence(
        self, evidence_id: int, *, text: str | None = None, hidden: bool | None = None, indexed_tokens: str = "",
    ) -> EvidenceTurn | None:
        with self.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM evidence WHERE id = ?", (int(evidence_id),)).fetchone()
            if row is None:
                return None
            if hidden is not None:
                privacy_state.edit_visibility(conn, row, hidden)
            changed = text is not None and text[:4000] != row["text"]
            if changed:
                source_checks.hold(conn, row)
                # An edit followed by restoring the original words is still a new source version.
                conn.execute("""UPDATE evidence SET text=?, metadata_json=json_set(
                    metadata_json, ?, ?) WHERE id=?""",
                    (text[:4000], f"$.{trait_sources.EDIT_KEY}", time.time_ns(), int(evidence_id)))
                conn.execute("DELETE FROM evidence_fts WHERE evidence_id = ?", (int(evidence_id),))
                fts_text = indexed_tokens or text
                if fts_text.strip():
                    conn.execute("INSERT INTO evidence_fts(evidence_id, content) VALUES (?, ?)", (int(evidence_id), fts_text))
            updated = conn.execute("SELECT * FROM evidence WHERE id = ?", (int(evidence_id),)).fetchone()
            if updated["hidden"] != row["hidden"] or changed:
                privacy_state.bump_revision(conn, row["umo"])
        if hidden is not None or changed:
            self._vector_version += 1
        return self._row_to_evidence(dict(updated)) if updated else None

    def delete_evidence(self, evidence_id: int) -> bool:
        with self.transaction() as conn:
            conn.execute("DELETE FROM evidence_fts WHERE evidence_id = ?", (int(evidence_id),))
            row = conn.execute("SELECT id,umo FROM evidence WHERE id=?", (int(evidence_id),)).fetchone()
            if row:
                source_checks.hold(conn, row)
            cur = conn.execute("DELETE FROM evidence WHERE id = ?", (int(evidence_id),))
            deleted = bool(cur.rowcount)
            if deleted:
                privacy_state.bump_revision(conn, row["umo"])
        if deleted:
            self._vector_version += 1
        return deleted

    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.fetchone("SELECT value_json FROM memory_settings WHERE key = ?", (str(key),))
        return self.loads_json(row["value_json"], default) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT OR REPLACE INTO memory_settings(key, value_json, updated_at) VALUES (?, ?, ?)",
            (str(key), self.dumps_json(value), time.time()),
        )

    # ---- Memories (FTS5 + Vector BLOB) ------------------------------------

    def add_memory(
        self, record: MemoryRecord, *, indexed_tokens: str = "", embedding: list[float] | None = None,
    ) -> MemoryRecord:
        if record.ttl_days <= 0:
            record.ttl_days, decay = compute_ttl(record.atom_type, record.importance, record.reinforcement_count)
            record.decay_type = decay.value
        blob = pack_vector(embedding)
        space = getattr(embedding, "space", None)
        with self.transaction() as conn:
            record.stored_at = time.time()
            cur = conn.execute(
                """INSERT INTO memories(
                    umo, persona_id, atom_type, content, entities_json, evidence_ids_json,
                    importance, confidence, decay_type, ttl_days, reinforcement_count,
                    status, superseded_by, embedding, created_at, last_accessed_at, metadata_json, stored_at, embedding_space
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record.umo, record.persona_id, record.atom_type, record.content,
                    self.dumps_json(record.entities), self.dumps_json([int(i) for i in record.evidence_ids]),
                    float(record.importance), float(record.confidence), record.decay_type,
                    float(record.ttl_days), int(record.reinforcement_count), record.status,
                    record.superseded_by, blob, float(record.created_at), float(record.last_accessed_at),
                    self.dumps_json(record.metadata), record.stored_at, self.dumps_json(space) if blob and space else None,
                ),
            )
            record.id = int(cur.lastrowid or 0)
            fts_text = indexed_tokens or record.content
            if record.status != "dormant" and fts_text.strip():
                conn.execute("INSERT INTO memories_fts(memory_id, content) VALUES (?, ?)", (record.id, fts_text))
        self._vector_version += 1
        return record

    def get_memory(self, memory_id: int) -> MemoryRecord | None:
        row = self.fetchone("SELECT * FROM memories WHERE id = ?", (int(memory_id),))
        return self._row_to_memory(row) if row else None

    def get_memories_by_ids(self, ids: Sequence[int]) -> list[MemoryRecord]:
        clean = [int(i) for i in dict.fromkeys(ids) if int(i) > 0]
        if not clean:
            return []
        ph = ",".join("?" for _ in clean)
        rows = self.fetchall(f"SELECT * FROM memories WHERE id IN ({ph})", clean)
        by_id = {int(r["id"]): self._row_to_memory(r) for r in rows}
        return [by_id[i] for i in clean if i in by_id]

    def list_memories(
        self, umo: str = "", *, persona_id: str = "", status: str = "active",
        atom_type: str = "", query: str = "", limit: int = 50, offset: int = 0, source_kind: str = "", describe: bool = False,
    ) -> dict[str, Any]:
        clauses, params = [], []
        if umo:
            clauses.append("umo = ?")
            params.append(umo)
        if persona_id:
            clauses.append("persona_id = ?")
            params.append(persona_id)
        if status and str(status).strip().lower() != "all":
            clauses.append("status = ?")
            params.append(str(status).strip())
            if str(status).strip() == "active":
                clauses.append(privacy_state.visible_sources("memories"))
        if atom_type:
            clauses.append("atom_type = ?")
            params.append(atom_type)
        if query:
            clauses.append("(content LIKE ? OR entities_json LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like])
        if describe or source_kind:
            return source_checks.describe_page(self, clauses, params, limit, offset, source_kind)
        page = self.paginate("memories", where=" AND ".join(clauses), params=params, order_by="last_accessed_at DESC, id DESC", limit=limit, offset=offset)
        page["items"] = [self._row_to_memory(r).to_dict() for r in page["items"]]
        return page

    def update_memory(
        self, memory_id: int, *, content: str | None = None, atom_type: str | None = None,
        entities: list[str] | None = None, importance: float | None = None, confidence: float | None = None,
        status: str | None = None, indexed_tokens: str = "", embedding: list[float] | None = None,
        clear_embedding: bool = False,
    ) -> MemoryRecord | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (int(memory_id),)).fetchone()
            if row is None:
                return None
            if conn.execute("SELECT 1 FROM memory_source_holds WHERE memory_id=?", (memory_id,)).fetchone():
                raise ValueError("来源已变化，请先核验来源，或使用遗忘操作。")
            sets: list[str] = ["last_accessed_at = ?"]
            params: list[Any] = [time.time()]
            changes, edited = source_checks.summary_fields(self, row, content, atom_type)
            for column, value in changes.items():
                sets.append(f"{column} = ?")
                params.append(value)
            if entities is not None:
                sets.append("entities_json = ?")
                params.append(self.dumps_json(entities[:20]))
            if importance is not None:
                sets.append("importance = ?")
                params.append(max(0.0, min(1.0, float(importance))))
            if confidence is not None:
                sets.append("confidence = ?")
                params.append(max(0.0, min(1.0, float(confidence))))
            if status is not None:
                sets.append("status = ?")
                params.append(status)
            if embedding is not None:
                space = getattr(embedding, "space", None)
                sets.append("embedding = ?, embedding_space = ?")
                params.extend([pack_vector(embedding), self.dumps_json(space) if embedding and space else None])
            elif clear_embedding:
                sets.append("embedding = NULL, embedding_space = NULL")
            params.append(int(memory_id))
            conn.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", params)
            sync_memory_index(self, conn, row, status, content, indexed_tokens)
            if edited or (status is not None and status != row["status"]):
                privacy_state.bump_revision(conn, row["umo"])
            updated = conn.execute("SELECT * FROM memories WHERE id = ?", (int(memory_id),)).fetchone()
        self._vector_version += 1
        return self._row_to_memory(dict(updated)) if updated else None

    def delete_memory(self, memory_id: int) -> bool:
        with self.transaction() as conn:
            conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (int(memory_id),))
            raw_sources.suppress_deleted(conn, int(memory_id))
            row = conn.execute("SELECT umo FROM memories WHERE id=?", (int(memory_id),)).fetchone()
            deleted = bool(conn.execute("DELETE FROM memories WHERE id=?", (int(memory_id),)).rowcount)
            if deleted:
                privacy_state.bump_revision(conn, row["umo"])
        if deleted:
            self._vector_version += 1
        return deleted

    def update_memory_status(
        self, memory_id: int, status: str, *, superseded_by: int | None = None, clear_superseded: bool = False,
    ) -> None:
        with self.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT id,status,content,umo FROM memories WHERE id=?", (int(memory_id),)).fetchone()
            if row is None:
                return
            conn.execute(
                "UPDATE memories SET status=?, superseded_by=CASE WHEN ? THEN NULL ELSE COALESCE(?,superseded_by) END WHERE id=?",
                (status, clear_superseded, superseded_by, int(memory_id)),
            )
            sync_memory_index(self, conn, row, status)
            if status != row["status"]:
                privacy_state.bump_revision(conn, row["umo"])
        self._vector_version += 1

    def touch_memories(self, memory_ids: list[int], now: float | None = None, *, reinforce: bool = True) -> None:
        """Mark memories as accessed; optionally increment reinforcement_count (drives TTL)."""
        clean = [int(i) for i in dict.fromkeys(memory_ids) if int(i) > 0]
        if not clean:
            return
        ts = time.time() if now is None else now
        ph = ",".join("?" for _ in clean)
        if reinforce:
            super().execute(
                f"UPDATE memories SET last_accessed_at = ?, reinforcement_count = reinforcement_count + 1 WHERE id IN ({ph})",
                (ts, *clean),
            )
        else:
            super().execute(
                f"UPDATE memories SET last_accessed_at = ? WHERE id IN ({ph})",
                (ts, *clean),
            )

    def search_memories_fts(
        self,
        umo: str | Sequence[str],
        fts_query: str,
        *,
        persona_id: str = "",
        limit: int = 30,
    ) -> list[tuple[MemoryRecord, float]]:
        if not fts_query.strip():
            return []
        umo_sql, umo_params = self._umo_clause(umo, col="m.umo")
        if not umo_params:
            return []
        clauses = [umo_sql, "m.status = 'active'", privacy_state.visible_sources("m")]
        params: list[Any] = [fts_query, *umo_params]
        if persona_id:
            clauses.append("(m.persona_id = '' OR m.persona_id = ?)")
            params.append(persona_id)
        params.append(max(1, int(limit)))
        rows = self.fetchall(
            f"""
            SELECT m.*, bm25(memories_fts) AS bm25_raw
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.memory_id
            WHERE memories_fts MATCH ? AND {" AND ".join(clauses)}
            ORDER BY bm25_raw ASC
            LIMIT ?
            """,
            params,
        )
        return [(self._row_to_memory(r), float(r["bm25_raw"])) for r in rows]

    def _memory_vector_where(
        self, umo: str | Sequence[str], *, persona_id: str = "", limit: int | None = 20000, space=...
    ) -> tuple[str, list[Any]] | None:
        umo_sql, umo_params = self._umo_clause(umo)
        if not umo_params:
            return None
        clauses = [umo_sql, "status = 'active'", "embedding IS NOT NULL", privacy_state.visible_sources("memories")]
        params: list[Any] = [*umo_params]
        if space is not ...:
            clauses.append("embedding_space IS ?")
            params.append(self.dumps_json(space) if space else None)
        if persona_id:
            clauses.append("(persona_id = '' OR persona_id = ?)")
            params.append(persona_id)
        limit_sql = ""
        if limit is not None and int(limit) > 0:
            limit_sql = " LIMIT ?"
            params.append(int(limit))
        return f"WHERE {' AND '.join(clauses)} ORDER BY last_accessed_at DESC{limit_sql}", params

    def fetch_memory_vector_rows(
        self, umo: str | Sequence[str], *, persona_id: str = "", limit: int | None = 20000, space=...
    ) -> list[tuple[int, bytes]]:
        spec = self._memory_vector_where(umo, persona_id=persona_id, limit=limit, space=space)
        if spec is None:
            return []
        where_sql, params = spec
        with self._lock:
            rows = self._ensure().execute(f"SELECT id, embedding FROM memories {where_sql}", params).fetchall()
        return [(int(r[0]), bytes(r[1])) for r in rows if r[1]]

    def fetch_memories_with_vectors(
        self, umo: str | Sequence[str], *, persona_id: str = "", limit: int | None = 20000
    ) -> list[tuple[MemoryRecord, bytes]]:
        spec = self._memory_vector_where(umo, persona_id=persona_id, limit=limit)
        if spec is None:
            return []
        where_sql, params = spec
        rows = self.fetchall(f"SELECT * FROM memories {where_sql}", params)
        return [(self._row_to_memory(r), bytes(r["embedding"])) for r in rows if r["embedding"]]

    def enqueue_review(self, item: ReviewItem) -> ReviewItem:
        now = time.time()
        item.created_at = item.created_at or now
        item.updated_at = now
        with self.transaction() as conn:
            if item.kind in {"memory_conflict", "memory_self_correction"}:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                snapshot_review(self, item)
            cur = conn.execute(
                """
                INSERT INTO review_queue(
                    umo, persona_id, domain, kind, target_id, title, payload_json,
                    before_json, evidence_ids_json, reason, status, actor, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.umo, item.persona_id, item.domain, item.kind, str(item.target_id), item.title,
                    self.dumps_json(item.payload), self.dumps_json(item.before),
                    self.dumps_json([int(i) for i in item.evidence_ids]),
                    item.reason, item.status, item.actor, float(item.created_at), float(item.updated_at),
                ),
            )
            item.id = int(cur.lastrowid or 0)
            if item.kind == "memory_conflict" and item.status == "pending":
                privacy_state.bump_revision(conn, item.umo)
        return item

    def get_review(self, review_id: int) -> ReviewItem | None:
        row = self.fetchone("SELECT * FROM review_queue WHERE id = ?", (int(review_id),))
        return self._row_to_review(row) if row else None

    def list_reviews(
        self, umo: str = "", *, domain: str = "", status: str = "pending", persona_id: str = "",
        limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        filters = {"umo": umo, "domain": domain, "persona_id": persona_id,
                   "status": str(status).strip() if status and str(status).strip().lower() != "all" else ""}
        active = {k: v for k, v in filters.items() if v}
        page = self.paginate("review_queue", where=" AND ".join(f"{k} = ?" for k in active),
                             params=list(active.values()), order_by="created_at DESC, id DESC", limit=limit, offset=offset)
        page["items"] = [self._row_to_review(r).to_dict() for r in page["items"]]
        return page

    def set_review_status(
        self, review_id: int, status: str, *, actor: str = "admin",
        before: dict[str, Any] | None = None, target_id: str | None = None,
    ) -> None:
        sets = ["status = ?", "actor = ?", "updated_at = ?"]
        params: list[Any] = [status, actor, time.time()]
        if before is not None:
            sets.append("before_json = ?")
            params.append(self.dumps_json(before))
        if target_id is not None:
            sets.append("target_id = ?")
            params.append(str(target_id))
        params.append(int(review_id))
        super().execute(f"UPDATE review_queue SET {', '.join(sets)} WHERE id = ?", params)

    # ---- Learning Traits & Revisions (delegated to TraitStore) ------------

    def upsert_trait(
        self, trait: LearningTrait, *, reason: str = "", actor: str = "system", insert_only: bool = False,
    ) -> tuple[LearningTrait, dict[str, Any]]:
        return self.traits.upsert_trait(trait, reason=reason, actor=actor, insert_only=insert_only)

    def get_trait(self, trait_id: int) -> LearningTrait | None:
        return self.traits.get_trait(trait_id)

    def list_traits(
        self, umo: str = "", *, persona_id: str = "", member_id: str = "", category: str = "", status: str = "active"
    ) -> list[LearningTrait]:
        return self.traits.list_traits(umo, persona_id=persona_id, member_id=member_id, category=category, status=status)

    def rollback_trait(
        self, trait_id: int, *, target_revision: int | None = None, actor: str = "admin", **expected: Any,
    ) -> LearningTrait | None:
        return self.traits.rollback_trait(trait_id, target_revision=target_revision, actor=actor, **expected)

    def list_trait_revisions(self, trait_id: int) -> list[dict[str, Any]]:
        return self.traits.list_trait_revisions(trait_id)

    # ---- Row Decoders -----------------------------------------------------

    def _row_to_evidence(self, row: dict[str, Any]) -> EvidenceTurn:
        return EvidenceTurn(
            id=int(row["id"]), umo=str(row["umo"]), group_id=str(row["group_id"]),
            persona_id=str(row["persona_id"]), sender_id=str(row["sender_id"]),
            sender_name=str(row["sender_name"]), role=str(row["role"]),
            text=str(row["text"]), message_id=str(row["message_id"]),
            timestamp=float(row["timestamp"]), extracted=bool(row["extracted"]),
            hidden=bool(row["hidden"]), metadata=self.loads_json(row["metadata_json"], {}),
        )

    def _row_to_memory(self, row: dict[str, Any]) -> MemoryRecord:
        return MemoryRecord(
            id=int(row["id"]), umo=str(row["umo"]), persona_id=str(row["persona_id"]),
            atom_type=str(row["atom_type"]), content=str(row["content"]),
            entities=self.loads_json(row["entities_json"], []),
            evidence_ids=[int(i) for i in self.loads_json(row["evidence_ids_json"], [])],
            importance=float(row["importance"]), confidence=float(row["confidence"]),
            decay_type=str(row["decay_type"]), ttl_days=float(row["ttl_days"]),
            reinforcement_count=int(row["reinforcement_count"]), status=str(row["status"]),
            superseded_by=int(row["superseded_by"]) if row["superseded_by"] is not None else None,
            created_at=float(row["created_at"]), last_accessed_at=float(row["last_accessed_at"]),
            metadata=self.loads_json(row["metadata_json"], {}), stored_at=float(row.get("stored_at") or 0),
        )

    def _row_to_review(self, row: dict[str, Any]) -> ReviewItem:
        return ReviewItem(
            id=int(row["id"]), umo=str(row["umo"]), persona_id=str(row["persona_id"]),
            domain=str(row["domain"]), kind=str(row["kind"]), target_id=str(row["target_id"]),
            title=str(row["title"]), payload=self.loads_json(row["payload_json"], {}),
            before=self.loads_json(row["before_json"], {}),
            evidence_ids=[int(i) for i in self.loads_json(row["evidence_ids_json"], [])],
            reason=str(row["reason"]), status=str(row["status"]), actor=str(row["actor"]),
            created_at=float(row["created_at"]), updated_at=float(row["updated_at"]),
        )
