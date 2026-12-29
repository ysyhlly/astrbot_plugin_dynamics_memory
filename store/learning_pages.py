"""Read expensive panel aggregates without monopolizing the shared chat connection."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from typing import TYPE_CHECKING, TypeVar

from . import trait_sources

if TYPE_CHECKING:
    from .memory_store import UnifiedMemoryStore

T = TypeVar("T")


def read_page(store: UnifiedMemoryStore, room: str, load: Callable[[sqlite3.Connection], T]) -> T:
    # A private memory DB and in-flight writes must be read on the owning connection.
    with store.transaction() as db:
        if str(store.db_path) == ":memory:" or db.in_transaction:
            return load(db)

    uri = store.db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as reader:
        reader.row_factory = sqlite3.Row
        trait_sources.install(reader)
        # A hide or source edit can commit while the WAL snapshot is being read.
        # Discard that page. Ordinary new messages do not change privacy revisions.
        sql = "SELECT COALESCE(SUM(revision), 0) FROM privacy_meta" + (" WHERE umo=?" if room else "")
        params = (room,) if room else ()
        for _ in range(2):
            reader.execute("BEGIN")
            before = reader.execute(sql, params).fetchone()[0]
            page = load(reader)
            reader.rollback()
            if before == reader.execute(sql, params).fetchone()[0]:
                return page
    raise ValueError("学习来源已变更，请刷新后重试。")


def trait_rows(store, room, clauses, params, limit, offset):
    where = " AND ".join(clauses) or "1"
    # The two consumers share only compact keys. Keep the count row even when
    # the requested offset is beyond the last matching trait.
    sql = f"""
        WITH eligible AS (
            SELECT id, updated_at FROM learning_traits WHERE {where} LIMIT -1
        ), page AS (
            SELECT id FROM eligible ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?
        )
        SELECT totals.total, t.* FROM (SELECT COUNT(*) AS total FROM eligible) totals
        LEFT JOIN page ON 1 LEFT JOIN learning_traits t ON t.id=page.id
        ORDER BY t.updated_at DESC, t.id DESC
    """
    return read_page(store, room, lambda db: db.execute(sql, (*params, limit, offset)).fetchall())


def member_rows(store, room, limit, offset, include_traits):
    scope = "umo=? AND" if room else ""
    params = (room, room) if room else ()
    categories = "" if include_traits else "AND t.category IN ('relationship','preference','typing_habit','impression')"
    # Compute the visibility predicate once, before both counting and paging.
    # Reuse these IDs for profile details, always joining on both room and member.
    sql = f"""
        WITH eligible AS (
            SELECT id, umo, member_id, category, updated_at FROM learning_traits
            WHERE {scope} status='active' AND member_id!='' AND {trait_sources.VISIBLE} LIMIT -1
        ), member_keys AS (
            SELECT umo, sender_id AS member_id, MAX(sender_name) AS member_name,
                   COUNT(*) AS evidence_count, MAX(timestamp) AS last_seen, 0 AS trait_count
            FROM evidence WHERE {scope} role='user' GROUP BY umo, sender_id
            UNION ALL
            SELECT umo, member_id, '', 0, MAX(updated_at), COUNT(*) FROM eligible GROUP BY umo, member_id
        ), agg AS (
            SELECT umo, member_id, MAX(NULLIF(member_name,'')) AS member_name,
                   SUM(evidence_count) AS evidence_count, MAX(last_seen) AS last_seen, SUM(trait_count) AS trait_count
            FROM member_keys GROUP BY umo, member_id
        ), page AS (
            SELECT * FROM agg ORDER BY trait_count DESC, evidence_count DESC, member_id, umo LIMIT ? OFFSET ?
        ), details AS (
            SELECT t.id, t.umo, t.member_id, t.category,
                   ROW_NUMBER() OVER (PARTITION BY t.umo,t.member_id,t.category ORDER BY t.updated_at DESC,t.id DESC) AS pos
            FROM eligible t JOIN page p ON p.umo=t.umo AND p.member_id=t.member_id WHERE 1 {categories}
        )
        SELECT totals.total, p.umo AS room, p.member_id AS member, p.member_name,
               p.evidence_count, p.last_seen, p.trait_count, h.target_id IS NOT NULL AS hidden, tr.*
        FROM (SELECT COUNT(*) AS total FROM agg) totals LEFT JOIN page p ON 1
        LEFT JOIN privacy_hides h ON h.umo=p.umo AND h.target_type='member' AND h.target_id=p.member_id
        LEFT JOIN details d ON d.umo=p.umo AND d.member_id=p.member_id
            AND (? OR d.pos <= CASE WHEN d.category='impression' THEN 1 ELSE 6 END)
        LEFT JOIN learning_traits tr ON tr.id=d.id
        ORDER BY p.trait_count DESC, p.evidence_count DESC, p.member_id, p.umo, tr.updated_at DESC, tr.id DESC
    """
    args = (*params, limit, offset, int(include_traits))
    return read_page(store, room, lambda db: db.execute(sql, args).fetchall())
