"""Versioned learning trait & revision repository operating on UnifiedMemoryStore."""

from __future__ import annotations

import sqlite3
import time
from typing import TYPE_CHECKING, Any

from ..models import LearningTrait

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
                        self.store.dumps_json(trait.value),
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
                        self.store.dumps_json(trait.value),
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
                    self.store.dumps_json(trait.value),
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
            clauses.append("member_id = ?")
            params.append(member_id)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if status and str(status).strip().lower() != "all":
            clauses.append("status = ?")
            params.append(str(status).strip())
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
            new_val = cur.value if value is None else value
            new_status = cur.status if status is None else status
            new_rev = cur.revision + 1 if value is not None else cur.revision
            conn.execute(
                "UPDATE learning_traits SET value_json = ?, revision = ?, status = ?, updated_at = ? WHERE id = ?",
                (self.store.dumps_json(new_val), new_rev, new_status, now, cur.id),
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
                        self.store.dumps_json(new_val),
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
            val = self.store.loads_json(r["value_json"], {})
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
        if query:
            clauses.append("(trait_key LIKE ? OR value_json LIKE ? OR member_id LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like, like])
        page = self.store.paginate(
            "learning_traits",
            where=" AND ".join(clauses),
            params=params,
            order_by="updated_at DESC, id DESC",
            limit=lim,
            offset=off,
        )
        cache = {}
        page["items"] = [self._row_to_trait(r, cache=cache).to_dict() for r in page["items"]]
        return page

    def list_member_profiles(
        self, umo: str = "", *, limit: int = 50, offset: int = 0, include_traits: bool = True
    ) -> dict[str, Any]:
        """Paginated member profiles with traits, relations, and privacy flags (fast on large DBs)."""
        lim = max(1, min(int(limit), 200))
        off = max(0, int(offset))
        ev_where = "umo = ? AND role = 'user'" if umo else "role = 'user'"
        tr_where = "umo = ? AND status = 'active' AND member_id != ''" if umo else "status = 'active' AND member_id != ''"
        base_params: tuple[Any, ...] = (umo, umo) if umo else ()

        cte = f"""
            WITH member_keys AS (
                SELECT umo, sender_id AS member_id, MAX(sender_name) AS member_name,
                       COUNT(*) AS evidence_count, MAX(timestamp) AS last_seen, 0 AS trait_count
                FROM evidence WHERE {ev_where} GROUP BY umo, sender_id
                UNION ALL
                SELECT umo, member_id, '' AS member_name,
                       0 AS evidence_count, MAX(updated_at) AS last_seen, COUNT(*) AS trait_count
                FROM learning_traits WHERE {tr_where} GROUP BY umo, member_id
            ),
            agg AS (
                SELECT umo, member_id,
                       MAX(CASE WHEN member_name != '' THEN member_name ELSE NULL END) AS member_name,
                       SUM(evidence_count) AS evidence_count,
                       MAX(last_seen) AS last_seen,
                       SUM(trait_count) AS trait_count
                FROM member_keys GROUP BY umo, member_id
            )
        """
        total_row = self.store.fetchone(f"{cte} SELECT COUNT(*) AS cnt FROM agg", base_params)
        total = int(total_row["cnt"]) if total_row else 0
        page_rows = self.store.fetchall(
            f"{cte} SELECT * FROM agg ORDER BY trait_count DESC, evidence_count DESC, member_id ASC LIMIT ? OFFSET ?",
            (*base_params, lim, off),
        )
        if not page_rows:
            return {"items": [], "total": total, "limit": lim, "offset": off}

        mids = list(dict.fromkeys(str(r["member_id"]) for r in page_rows))
        ph = ",".join("?" for _ in mids)
        hide_sql = (
            f"SELECT umo, target_id FROM privacy_hides WHERE target_type = 'member' AND target_id IN ({ph})"
            + (" AND umo = ?" if umo else "")
        )
        hide_params = (*mids, umo) if umo else tuple(mids)
        hides = {(str(r["umo"]), str(r["target_id"])) for r in self.store.fetchall(hide_sql, hide_params)}

        cat_clause = "" if include_traits else " AND category IN ('relationship', 'preference', 'typing_habit', 'impression')"
        tr_sql = (
            f"SELECT * FROM learning_traits WHERE status = 'active'{cat_clause} AND member_id IN ({ph})"
            + (" AND umo = ?" if umo else "")
            + " ORDER BY updated_at DESC, id DESC"
        )
        cache = {}
        tr_rows = [self._row_to_trait(r, cache=cache) for r in self.store.fetchall(tr_sql, hide_params)]

        profiles: dict[tuple[str, str], dict[str, Any]] = {}
        ordered_keys: list[tuple[str, str]] = []
        for r in page_rows:
            key = (str(r["umo"]), str(r["member_id"]))
            ordered_keys.append(key)
            prof: dict[str, Any] = {
                "umo": key[0],
                "member_id": key[1],
                "member_name": str(r["member_name"] or key[1]),
                "evidence_count": int(r["evidence_count"] or 0),
                "last_seen": float(r["last_seen"] or 0.0),
                "hidden": key in hides,
                "trait_count": int(r["trait_count"] or 0),
                "relations": [],
                "preferences": [],
                "typing_habits": [],
                "impression": None,
            }
            if include_traits:
                prof["traits"] = []
            profiles[key] = prof
        cat_cap = 0 if include_traits else 6
        for t in tr_rows:
            key = (t.umo, t.member_id)
            prof = profiles.get(key)
            if prof is None:
                continue
            td = t.to_dict()
            if include_traits:
                prof["traits"].append(td)
            if t.category == "relationship" and (not cat_cap or len(prof["relations"]) < cat_cap):
                prof["relations"].append(td)
            elif t.category == "preference" and (not cat_cap or len(prof["preferences"]) < cat_cap):
                prof["preferences"].append(td)
            elif t.category == "typing_habit" and (not cat_cap or len(prof["typing_habits"]) < cat_cap):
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

        return {"items": [profiles[k] for k in ordered_keys], "total": total, "limit": lim, "offset": off}

    def _row_to_trait(self, row: dict[str, Any], *, raw=False, cache=None) -> LearningTrait:
        trait = LearningTrait(
            id=int(row["id"]),
            umo=str(row["umo"]),
            persona_id=str(row["persona_id"]),
            member_id=str(row["member_id"]),
            category=str(row["category"]),
            trait_key=str(row["trait_key"]),
            value=self.store.loads_json(row["value_json"], {}),
            evidence_ids=[int(i) for i in self.store.loads_json(row["evidence_ids_json"], [])],
            revision=int(row["revision"]),
            status=str(row["status"]),
            updated_at=float(row["updated_at"]),
        )
        if not raw and trait.category == "impression" and isinstance(trait.value, dict):
            from ..services.member_identity import project_nicknames

            project_nicknames(self.store, trait, cache if cache is not None else {})
        return trait
