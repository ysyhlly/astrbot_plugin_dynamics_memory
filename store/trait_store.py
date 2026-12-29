"""Versioned learning trait & revision repository operating on UnifiedMemoryStore."""

from __future__ import annotations

import sqlite3
import time
from typing import TYPE_CHECKING, Any

from ..models import LearningTrait
from . import learning_pages, trait_sources

if TYPE_CHECKING:
    from .memory_store import UnifiedMemoryStore


def _write_row(
    conn: sqlite3.Connection, trait_id: int, expected_umo: str | None,
    expected_revision: int | None, expected_status: str | None,
) -> sqlite3.Row | None:
    # The SDK defers BEGIN until the first DML. Lock before reading the version,
    # including when another SQLite connection is writing to the same file.
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    row = conn.execute("SELECT * FROM learning_traits WHERE id = ?", (int(trait_id),)).fetchone()
    if expected_umo is None and expected_revision is None and expected_status is None:
        return row
    if (row is None or (expected_umo is not None and row["umo"] != expected_umo)
            or (expected_revision is not None and (type(expected_revision) is not int
                                                   or row["revision"] != expected_revision))
            or (expected_status is not None and row["status"] != expected_status)):
        raise ValueError("学习特质冲突：会话、版本或状态已变化，或特质已删除，请刷新后重试。")
    return row


class TraitStore:
    """Manages learning_traits and learning_trait_revisions on the shared SQLiteStore."""

    def __init__(self, store: UnifiedMemoryStore) -> None:
        self.store = store

    def upsert_trait(
        self,
        trait: LearningTrait,
        *,
        reason: str = "",
        actor: str = "system",
        insert_only: bool = False,
    ) -> tuple[LearningTrait, dict[str, Any]]:
        now = time.time()
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            value = trait_sources.public_value(dict(trait.value))
            if trait.evidence_ids:
                value[trait_sources.SOURCE_KEY] = trait_sources.check_sources(
                    self.store, trait.umo, trait.persona_id, trait.member_id, trait.evidence_ids, category=trait.category,
                )
                trait.evidence_ids = list(dict.fromkeys(trait.evidence_ids))
            stored_value = self.store.dumps_json(value)
            existing = conn.execute(
                """
                SELECT * FROM learning_traits
                WHERE umo = ? AND persona_id = ? AND member_id = ? AND category = ? AND trait_key = ?
                """,
                (trait.umo, trait.persona_id, trait.member_id, trait.category, trait.trait_key),
            ).fetchone()
            before: dict[str, Any] = {}
            if existing is not None:
                if insert_only:
                    raise ValueError("学习特质冲突：同一会话已有该特质，请刷新后编辑。")
                prev = self._row_to_trait(dict(existing), raw=True)
                before = prev.to_dict()
                new_rev = prev.revision + 1
                conn.execute(
                    """
                    UPDATE learning_traits
                    SET value_json = ?, evidence_ids_json = ?, revision = ?, status = 'active', updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        stored_value,
                        self.store.dumps_json([int(i) for i in trait.evidence_ids]),
                        new_rev,
                        now,
                        prev.id,
                    ),
                )
                trait.id, trait.revision, trait.status, trait.updated_at = prev.id, new_rev, "active", now
            else:
                cur = conn.execute(
                    """
                    INSERT INTO learning_traits(
                        umo, persona_id, member_id, category, trait_key,
                        value_json, evidence_ids_json, revision, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'active', ?)
                    """,
                    (
                        trait.umo,
                        trait.persona_id,
                        trait.member_id,
                        trait.category,
                        trait.trait_key,
                        stored_value,
                        self.store.dumps_json([int(i) for i in trait.evidence_ids]),
                        now,
                    ),
                )
                trait.id, trait.revision, trait.status, trait.updated_at = int(cur.lastrowid or 0), 1, "active", now
            conn.execute(
                """
                INSERT INTO learning_trait_revisions(
                    trait_id, revision, value_json, evidence_ids_json, reason, actor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trait.id,
                    trait.revision,
                    stored_value,
                    self.store.dumps_json([int(i) for i in trait.evidence_ids]),
                    reason,
                    actor,
                    now,
                ),
            )
        return trait, before

    def get_trait(self, trait_id: int) -> LearningTrait | None:
        row = self.store.fetchone("SELECT * FROM learning_traits WHERE id = ?", (int(trait_id),))
        return self._row_to_trait(row) if row else None

    def list_traits(
        self,
        umo: str = "",
        *,
        persona_id: str = "",
        member_id: str = "",
        category: str = "",
        status: str = "active",
        include_group: bool = False,
    ) -> list[LearningTrait]:
        clauses: list[str] = []
        params: list[Any] = []
        if umo:
            clauses.append("umo = ?")
            params.append(umo)
        if persona_id:
            clauses.append("(persona_id = '' OR persona_id = ?)")
            params.append(persona_id)
        if member_id:
            clauses.append("member_id IN ('', ?)" if include_group else "member_id = ?")
            params.append(member_id)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if status and str(status).strip().lower() != "all":
            clauses.append("status = ?")
            params.append(str(status).strip())
            if str(status).strip() == "active":
                clauses.append(trait_sources.VISIBLE)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.store.fetchall(f"SELECT * FROM learning_traits {where} ORDER BY updated_at DESC, id DESC", params)
        cache = {}
        return [self._row_to_trait(r, cache=cache) for r in rows]

    def rollback_trait(
        self, trait_id: int, *, target_revision: int | None = None, actor: str = "admin",
        expected_umo: str | None = None, expected_revision: int | None = None, expected_status: str | None = None,
    ) -> LearningTrait | None:
        now = time.time()
        with self.store.transaction() as conn:
            cur_row = _write_row(conn, trait_id, expected_umo, expected_revision, expected_status)
            if cur_row is None:
                return None
            current = self._row_to_trait(dict(cur_row))
            if target_revision is not None:
                if type(target_revision) is not int or not 0 < target_revision < 2**63:
                    raise ValueError("目标版本必须为正整数。")
                rev_row = conn.execute(
                    "SELECT * FROM learning_trait_revisions WHERE trait_id = ? AND revision = ?",
                    (current.id, int(target_revision)),
                ).fetchone()
            else:
                rev_row = conn.execute(
                    "SELECT * FROM learning_trait_revisions WHERE trait_id = ? AND revision < ? ORDER BY revision DESC LIMIT 1",
                    (current.id, current.revision),
                ).fetchone()
            if rev_row is None and target_revision is not None:
                rows = conn.execute(
                    "SELECT revision FROM learning_trait_revisions WHERE trait_id=? ORDER BY revision DESC LIMIT 20",
                    (current.id,),
                )
                available = "、".join(str(row[0]) for row in rows) or "无"
                raise ValueError(f"该条目没有第 {target_revision} 版，最近可用版本为 {available}。")
            if rev_row is None:
                conn.execute(
                    "UPDATE learning_traits SET status = 'rolled_back', updated_at = ? WHERE id = ?",
                    (now, current.id),
                )
                current.status = "rolled_back"
                current.updated_at = now
                return current
            new_rev = current.revision + 1
            conn.execute(
                """
                UPDATE learning_traits
                SET value_json = ?, evidence_ids_json = ?, revision = ?, status = 'active', updated_at = ?
                WHERE id = ?
                """,
                (rev_row["value_json"], rev_row["evidence_ids_json"], new_rev, now, current.id),
            )
            conn.execute(
                """
                INSERT INTO learning_trait_revisions(
                    trait_id, revision, value_json, evidence_ids_json, reason, actor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    current.id,
                    new_rev,
                    rev_row["value_json"],
                    rev_row["evidence_ids_json"],
                    f"rollback to r{rev_row['revision']}",
                    actor,
                    now,
                ),
            )
            updated = conn.execute("SELECT * FROM learning_traits WHERE id = ?", (current.id,)).fetchone()
            return self._row_to_trait(dict(updated)) if updated else None

    def update_trait(
        self,
        trait_id: int,
        *,
        value: dict[str, Any] | None = None,
        status: str | None = None,
        reason: str = "manual_edit",
        actor: str = "admin",
        expected_umo: str | None = None,
        expected_revision: int | None = None,
        expected_status: str | None = None,
    ) -> LearningTrait | None:
        now = time.time()
        with self.store.transaction() as conn:
            row = _write_row(conn, trait_id, expected_umo, expected_revision, expected_status)
            if row is None:
                return None
            cur = self._row_to_trait(dict(row), raw=True)
            stored_value = row["value_json"]
            if value is not None:
                prior = self.store.loads_json(stored_value, {})
                new_val = trait_sources.public_value(dict(value))
                if trait_sources.SOURCE_KEY in prior:
                    new_val[trait_sources.SOURCE_KEY] = prior[trait_sources.SOURCE_KEY]
                stored_value = self.store.dumps_json(new_val)
            new_status = cur.status if status is None else status
            new_rev = cur.revision + 1 if value is not None else cur.revision
            conn.execute(
                "UPDATE learning_traits SET value_json = ?, revision = ?, status = ?, updated_at = ? WHERE id = ?",
                (stored_value, new_rev, new_status, now, cur.id),
            )
            if value is not None:
                conn.execute(
                    """
                    INSERT INTO learning_trait_revisions(
                        trait_id, revision, value_json, evidence_ids_json, reason, actor, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cur.id,
                        new_rev,
                        stored_value,
                        self.store.dumps_json(cur.evidence_ids),
                        reason,
                        actor,
                        now,
                    ),
                )
            updated = conn.execute("SELECT * FROM learning_traits WHERE id = ?", (cur.id,)).fetchone()
            return self._row_to_trait(dict(updated)) if updated else None

    def delete_trait(
        self, trait_id: int, *, expected_umo: str | None = None, expected_revision: int | None = None,
        expected_status: str | None = None,
    ) -> bool:
        with self.store.transaction() as conn:
            row = _write_row(conn, trait_id, expected_umo, expected_revision, expected_status)
            if row is None:
                return False
            return bool(conn.execute("DELETE FROM learning_traits WHERE id = ?", (row["id"],)).rowcount)

    def list_trait_revisions(self, trait_id: int) -> list[dict[str, Any]]:
        rows = self.store.fetchall(
            "SELECT * FROM learning_trait_revisions WHERE trait_id = ? ORDER BY revision ASC",
            (int(trait_id),),
        )
        out: list[dict[str, Any]] = []
        prev_val: dict[str, Any] = {}
        for r in rows:
            val = trait_sources.public_value(self.store.loads_json(r["value_json"], {}))
            cur_val = val if isinstance(val, dict) else {"value": val}
            diff: dict[str, dict[str, Any]] = {}
            for k in sorted(set(prev_val) | set(cur_val)):
                if prev_val.get(k) != cur_val.get(k):
                    diff[k] = {"before": prev_val.get(k), "after": cur_val.get(k)}
            out.append(
                {
                    "id": int(r["id"]),
                    "trait_id": int(r["trait_id"]),
                    "revision": int(r["revision"]),
                    "value": cur_val,
                    "diff": diff,
                    "evidence_ids": self.store.loads_json(r["evidence_ids_json"], []),
                    "reason": str(r["reason"]),
                    "actor": str(r["actor"]),
                    "created_at": float(r["created_at"]),
                }
            )
            prev_val = cur_val
        out.reverse()
        return out

    def paginate_traits(
        self,
        umo: str = "",
        *,
        persona_id: str = "",
        member_id: str = "",
        category: str = "",
        status: str = "active",
        query: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        lim = max(1, min(int(limit), 200))
        off = max(0, int(offset))
        clauses: list[str] = []
        params: list[Any] = []
        if umo:
            clauses.append("umo = ?")
            params.append(umo)
        if persona_id:
            clauses.append("(persona_id = '' OR persona_id = ?)")
            params.append(persona_id)
        if member_id:
            clauses.append("member_id = ?")
            params.append(member_id)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if status and str(status).strip().lower() != "all":
            clauses.append("status = ?")
            params.append(str(status).strip())
            if str(status).strip() == "active":
                clauses.append(trait_sources.VISIBLE)
        if query:
            clauses.append("(trait_key LIKE ? OR value_json LIKE ? OR member_id LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like, like])
        rows = learning_pages.trait_rows(self.store, umo, clauses, params, lim, off)
        cache = {}
        items = [self._row_to_trait(r, cache=cache).to_dict() for r in rows if r["id"] is not None]
        return {"items": items, "total": rows[0]["total"], "limit": lim, "offset": off}

    def list_member_profiles(
        self, umo: str = "", *, limit: int = 50, offset: int = 0, include_traits: bool = True
    ) -> dict[str, Any]:
        """Paginated member profiles with traits, relations, and privacy flags (fast on large DBs)."""
        lim = max(1, min(int(limit), 200))
        off = max(0, int(offset))
        rows = learning_pages.member_rows(self.store, umo, lim, off, include_traits)
        cache = {}
        profiles: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            if r["member"] is None:
                continue
            key = (str(r["room"]), str(r["member"]))
            if key in profiles:
                continue
            prof: dict[str, Any] = {
                "umo": key[0],
                "member_id": key[1],
                "member_name": str(r["member_name"] or key[1]),
                "evidence_count": int(r["evidence_count"] or 0),
                "last_seen": float(r["last_seen"] or 0.0),
                "hidden": bool(r["hidden"]),
                "trait_count": int(r["trait_count"] or 0),
                "relations": [],
                "preferences": [],
                "typing_habits": [],
                "impression": None,
            }
            if include_traits:
                prof["traits"] = []
            profiles[key] = prof
        for r in rows:
            if r["id"] is None:
                continue
            t = self._row_to_trait(r, cache=cache)
            prof = profiles[(t.umo, t.member_id)]
            td = t.to_dict()
            if include_traits:
                prof["traits"].append(td)
            if t.category == "relationship":
                prof["relations"].append(td)
            elif t.category == "preference":
                prof["preferences"].append(td)
            elif t.category == "typing_habit":
                prof["typing_habits"].append(td)
            elif t.category == "impression" and prof["impression"] is None:
                val = t.value if isinstance(t.value, dict) else {}
                prof["impression"] = {
                    "trait_id": t.id,
                    "revision": t.revision,
                    "summary": str(val.get("summary") or ""),
                    "highlights": list(val.get("highlights") or [])[:5],
                    "aliases": list(val.get("aliases") or [])[:6],
                    "updated_at": float(val.get("updated_at") or t.updated_at or 0.0),
                }

        return {"items": list(profiles.values()), "total": rows[0]["total"], "limit": lim, "offset": off}

    def _row_to_trait(self, row: dict[str, Any], *, raw=False, cache=None) -> LearningTrait:
        trait = LearningTrait(
            id=int(row["id"]),
            umo=str(row["umo"]),
            persona_id=str(row["persona_id"]),
            member_id=str(row["member_id"]),
            category=str(row["category"]),
            trait_key=str(row["trait_key"]),
            value=trait_sources.public_value(self.store.loads_json(row["value_json"], {})),
            evidence_ids=[int(i) for i in self.store.loads_json(row["evidence_ids_json"], [])],
            revision=int(row["revision"]),
            status=str(row["status"]),
            updated_at=float(row["updated_at"]),
        )
        if not raw and trait.category == "impression" and isinstance(trait.value, dict):
            from ..services.member_identity import project_nicknames

            project_nicknames(self.store, trait, cache if cache is not None else {})
        return trait
