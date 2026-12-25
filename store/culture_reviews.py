"""Atomic culture proposals and conservative handling of pre-snapshot reviews."""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..models import CultureEntry, EvidenceTurn, ReviewItem
from . import chronicle_sources

if TYPE_CHECKING:
    from .chronicle_store import ChronicleStore

# Older writers merged pending content into the live row. Even risk=0 cannot
# prove the row is clean. Ignore only legacy IDs already handled explicitly.
LEGACY_IDS = """
    SELECT c.id FROM review_queue r
    JOIN chronicle_culture c ON c.id = r.target_id AND c.umo = r.umo
    LEFT JOIN chronicle_culture_guard g ON g.culture_id = c.id
    WHERE r.kind = 'chronicle_culture' AND r.status = 'pending'
      AND r.id > COALESCE(g.legacy_through, 0)
      AND CASE WHEN json_valid(r.before_json)
               THEN json_extract(r.before_json, '$.culture_version') IS NOT 1 ELSE 1 END
"""


def initialize_guard(conn: sqlite3.Connection) -> None:
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chronicle_culture_guard (
            culture_id INTEGER PRIMARY KEY REFERENCES chronicle_culture(id) ON DELETE CASCADE,
            prior_status TEXT,
            legacy_through INTEGER NOT NULL DEFAULT 0,
            quarantined INTEGER NOT NULL DEFAULT 0,
            source_digest TEXT
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_culture_review_target
        ON review_queue(kind, status, umo, target_id)
    """)
    if "source_digest" not in {row[1] for row in conn.execute("PRAGMA table_info(chronicle_culture_guard)")}:
        conn.execute("ALTER TABLE chronicle_culture_guard ADD COLUMN source_digest TEXT")
    quarantine_legacy(conn)


def quarantine_legacy(conn: sqlite3.Connection) -> None:
    # Use the existing hidden state so SQL consumers outside ChronicleStore
    # also fail closed. Keep the row contents, privacy records and queue intact.
    conn.execute(f"""
        INSERT INTO chronicle_culture_guard(culture_id, quarantined, legacy_through)
        SELECT id, 1, (SELECT max(id) FROM review_queue)
        FROM chronicle_culture WHERE status IN ('approved', 'hidden') AND id IN ({LEGACY_IDS})
          AND NOT EXISTS (
              SELECT 1 FROM chronicle_culture_guard g WHERE g.culture_id=chronicle_culture.id
              AND g.prior_status IN ('pending', 'rejected')
          )
        ON CONFLICT(culture_id) DO UPDATE SET
            quarantined = 1, legacy_through = excluded.legacy_through
    """)
    conn.execute("""
        UPDATE chronicle_culture SET status = 'hidden'
        WHERE status = 'approved' AND id IN (
            SELECT culture_id FROM chronicle_culture_guard WHERE quarantined = 1
        )
    """)


def check_sources(repo: ChronicleStore, entry: CultureEntry, *, persona: str = "", expected: str | None = None) -> str:
    return chronicle_sources.checked_digest(repo, entry.umo, entry.evidence_ids, persona=persona, expected=expected)


def _saved_digest(conn: sqlite3.Connection, tid: int) -> str | None:
    row = conn.execute("SELECT source_digest FROM chronicle_culture_guard WHERE culture_id=?", (tid,)).fetchone()
    return row[0] if row else None


def set_privacy(repo: ChronicleStore, conn: sqlite3.Connection, umo: str, tid: int, *, hidden: bool) -> None:
    if hidden:
        conn.execute("""
            INSERT INTO chronicle_culture_guard(culture_id, prior_status)
            SELECT id, status FROM chronicle_culture WHERE umo = ? AND id = ? AND status != 'hidden'
            ON CONFLICT(culture_id) DO UPDATE SET prior_status = excluded.prior_status
        """, (umo, tid))
        conn.execute("UPDATE chronicle_culture SET status = 'hidden' WHERE umo = ? AND id = ?", (umo, tid))
    else:
        # Old databases may already have rejected the last proposal while hidden.
        # A saved prior status still takes precedence over unrelated review history.
        conn.execute("""
            INSERT INTO chronicle_culture_guard(culture_id, quarantined, legacy_through)
            SELECT id, 1, (SELECT max(id) FROM review_queue)
            FROM chronicle_culture WHERE umo=? AND id=? AND status='hidden'
              AND EXISTS (SELECT 1 FROM review_queue WHERE umo=? AND target_id=?
                          AND kind='chronicle_culture' AND (status='pending' OR (
                              status='rejected' AND CASE WHEN json_valid(before_json)
                                  THEN json_extract(before_json, '$.culture_version') IS NOT 1 ELSE 1 END
                          )))
            ON CONFLICT(culture_id) DO UPDATE SET quarantined=1
            WHERE prior_status IS NULL AND quarantined=0
        """, (umo, tid, umo, str(tid)))
        conn.execute("""
            UPDATE chronicle_culture SET status = COALESCE(
                (SELECT CASE WHEN quarantined=1 THEN 'hidden' ELSE prior_status END
                 FROM chronicle_culture_guard WHERE culture_id = ?), 'approved'
            ) WHERE umo = ? AND id = ? AND status = 'hidden'
        """, (tid, umo, tid))
        conn.execute("""
            UPDATE chronicle_culture_guard SET prior_status = NULL
            WHERE culture_id = ? AND EXISTS (SELECT 1 FROM chronicle_culture WHERE id = ? AND umo = ?)
        """, (tid, tid, umo))
        quarantine_legacy(conn)
        restored = repo.get_culture(tid)
        if restored and restored.umo == umo and restored.status == "approved":
            try:
                check_sources(repo, restored, expected=_saved_digest(conn, tid))
            except ValueError:
                # Remove the privacy flag but require a fresh, independently sourced proposal.
                conn.execute("""
                    INSERT INTO chronicle_culture_guard(culture_id, quarantined) VALUES (?, 1)
                    ON CONFLICT(culture_id) DO UPDATE SET quarantined=1
                """, (tid,))
                conn.execute("UPDATE chronicle_culture SET status='hidden' WHERE id=? AND umo=?", (tid, umo))


def _write(repo: ChronicleStore, conn: sqlite3.Connection, entry: CultureEntry, *,
           persona: str = "", expected: str | None = None) -> None:
    digest = check_sources(repo, entry, persona=persona, expected=expected) if entry.status == "approved" else None
    dump = repo.store.dumps_json
    values = (
        entry.kind, entry.meaning, entry.usage, dump(entry.aliases),
        dump(entry.origin) if entry.origin is not None else None, dump(entry.timeline),
        dump(entry.subjects), dump(entry.evidence_ids), entry.independent_count,
        int(entry.risk), entry.status, entry.updated_at, entry.umo, entry.name,
    )
    if entry.id:
        cur = conn.execute("""
            UPDATE chronicle_culture SET kind=?, meaning=?, usage=?, aliases_json=?, origin_json=?,
                timeline_json=?, subjects_json=?, evidence_ids_json=?, independent_count=?, risk=?, status=?,
                updated_at=? WHERE umo=? AND name=? AND id=?
        """, (*values, entry.id))
        if cur.rowcount != 1:
            raise ValueError("Culture target conflict.")
    else:
        cur = conn.execute("""
            INSERT INTO chronicle_culture(kind, meaning, usage, aliases_json, origin_json, timeline_json,
                subjects_json, evidence_ids_json, independent_count, risk, status, updated_at, umo, name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, values)
        entry.id = int(cur.lastrowid or 0)
    if digest is not None:
        conn.execute("""
            INSERT INTO chronicle_culture_guard(culture_id, source_digest) VALUES (?, ?)
            ON CONFLICT(culture_id) DO UPDATE SET source_digest=excluded.source_digest
        """, (entry.id, digest))
    else:
        conn.execute("UPDATE chronicle_culture_guard SET source_digest=NULL WHERE culture_id=?", (entry.id,))


def _locked_current(repo: ChronicleStore, conn: sqlite3.Connection, entry: CultureEntry) -> CultureEntry | None:
    # SDK transactions are deferred. Acquire the SQLite writer before reading
    # the base snapshot, including when another store opens the same database.
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    row = conn.execute("SELECT * FROM chronicle_culture WHERE umo=? AND name=?", (entry.umo, entry.name)).fetchone()
    return repo._row_to_culture(dict(row)) if row else None


def upsert(repo: ChronicleStore, entry: CultureEntry) -> CultureEntry:
    with repo.store.transaction() as conn:
        current = _locked_current(repo, conn, entry)
        if current:
            if current.status != "approved" or entry.status != "approved":
                return current
            entry.id = current.id
            entry.aliases = list(dict.fromkeys(current.aliases + entry.aliases))
            entry.subjects = list(dict.fromkeys(current.subjects + entry.subjects))
            entry.evidence_ids = list(dict.fromkeys(current.evidence_ids + entry.evidence_ids))
            entry.timeline = (current.timeline + entry.timeline)[-20:]
            entry.independent_count = max(current.independent_count, entry.independent_count)
            entry.risk = current.risk or entry.risk
            entry.usage = entry.usage or current.usage
            if entry.origin is None:
                entry.origin = current.origin
        else:
            entry.id = 0
        entry.updated_at = time.time()
        _write(repo, conn, entry)
        return entry


def _quarantined(conn: sqlite3.Connection, tid: int) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM chronicle_culture_guard WHERE culture_id=? AND quarantined=1", (tid,)
    ).fetchone())


def propose(repo: ChronicleStore, entry: CultureEntry, reason: str, turns: list[EvidenceTurn]) -> dict[str, Any]:
    with repo.store.transaction() as conn:
        current = _locked_current(repo, conn, entry)
        digest = chronicle_sources.digest(repo, turns)
        persona = next((t.persona_id for t in turns if t.persona_id), "")
        if current and current.status == "approved" and conn.execute(
            f"SELECT 1 WHERE ? IN ({LEGACY_IDS})", (current.id,)
        ).fetchone():
            quarantine_legacy(conn)
            current.status = "hidden"
        if current is None:
            _write(repo, conn, entry, expected=digest)
            if entry.status == "approved":
                return {"status": "approved", "culture": entry.to_dict()}
            current = entry
        elif current.status == "hidden" and not _quarantined(conn, current.id):
            raise ValueError("Culture target hidden.")
        if repo.is_hidden(entry.umo, "culture", str(current.id)):
            raise ValueError("Culture target hidden.")
        check_sources(repo, entry, expected=digest)
        entry.id, entry.status = current.id, "pending"
        review = repo.store.enqueue_review(ReviewItem(
            umo=entry.umo, persona_id=persona, domain="chronicle", kind="chronicle_culture", target_id=str(entry.id),
            title=f"[群文化/{entry.kind}] {entry.name}", payload=entry.to_dict(),
            before={"culture_version": 1, "base": current.to_dict(), "source_digest": digest,
                    "base_digest": _saved_digest(conn, current.id)},
            evidence_ids=entry.evidence_ids, reason=reason,
        ))
        return {"status": "pending_review", "culture": entry.to_dict(), "review": review.to_dict()}


def _snapshot(data: Any, current: CultureEntry) -> CultureEntry:
    if not isinstance(data, dict) or data.keys() != current.to_dict().keys():
        raise ValueError("Incomplete culture snapshot.")
    item = CultureEntry(**data)
    if (item.id, item.umo, item.name) != (current.id, current.umo, current.name):
        raise ValueError("Culture snapshot target conflict.")
    return item


def decide(repo: ChronicleStore, review: ReviewItem, status: str, actor: str) -> dict[str, Any]:
    store = repo.store
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        item = store.get_review(review.id)
        expected = "approved" if status == "rolled_back" else "pending"
        if (not item or item.kind != "chronicle_culture" or item.domain != "chronicle"
                or item.status != expected or item.umo != review.umo or item.target_id != review.target_id
                or item.persona_id != review.persona_id):
            raise ValueError("Culture review conflict.")
        tid = int(item.target_id)
        if not 0 < tid < 2**63:
            raise ValueError("Invalid culture target.")
        quarantine_legacy(conn)
        current = repo.get_culture(tid)
        if not current or current.umo != item.umo:
            raise ValueError("Culture target conflict.")
        before = item.before if isinstance(item.before, dict) else {}
        isolated = _quarantined(conn, tid)
        if status == "rejected":
            other = conn.execute("""
                SELECT 1 FROM review_queue WHERE umo=? AND kind='chronicle_culture'
                AND target_id=? AND status='pending' AND id != ? LIMIT 1
            """, (item.umo, str(tid), item.id)).fetchone()
            if current.status == "pending" and not other and before.get("base", item.payload) == current.to_dict():
                repo.set_culture_status(tid, "rejected")
        else:
            if repo.is_hidden(item.umo, "culture", str(tid)) or (current.status == "hidden" and not isolated):
                raise ValueError("Culture target hidden.")
            if before.get("culture_version") != 1:
                # A legacy pending insert can only be identified by exact equality.
                if current.status != "pending" or item.payload != current.to_dict() or status != "approved":
                    raise ValueError("Legacy culture conflict: submit a fresh proposal for review.")
                before = {"culture_version": 1, "base": current.to_dict()}
            stamp = max(time.time(), math.nextafter(current.updated_at, math.inf))
            if status == "approved":
                if current.to_dict() != before.get("base"):
                    raise ValueError("Stale culture proposal conflict.")
                candidate = _snapshot(item.payload, current)
                if candidate.status != "pending" or candidate.evidence_ids != item.evidence_ids:
                    raise ValueError("Culture proposal conflict.")
                source_digest = before.get("source_digest")
                result = replace(candidate, status="approved", updated_at=stamp)
                before.update(applied=result.to_dict(), quarantined=isolated)
                if isolated:
                    conn.execute("UPDATE chronicle_culture_guard SET quarantined=0 WHERE culture_id=?", (tid,))
            else:
                if current.to_dict() != before.get("applied"):
                    raise ValueError("Stale culture rollback conflict.")
                result = replace(_snapshot(before.get("base"), current), updated_at=stamp)
                source_digest = before.get("base_digest")
                if before.get("quarantined"):
                    conn.execute("UPDATE chronicle_culture_guard SET quarantined=1 WHERE culture_id=?", (tid,))
            _write(repo, conn, result, persona=item.persona_id, expected=source_digest)
        store.set_review_status(item.id, status, actor=actor, before=before)
        return {"review_id": item.id, "domain": item.domain, "target_id": tid, "status": status}


def repropose(repo: ChronicleStore, review_id: int, umo: str, actor: str) -> dict[str, Any]:
    """Revalidate one stale proposal and snapshot it again. Never approve implicitly."""
    store = repo.store
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        original = store.get_review(review_id)
        if (not original or not umo or original.umo != umo or original.kind != "chronicle_culture"
                or original.status != "pending" or original.domain != "chronicle"):
            raise ValueError("请选择一个本群待审核的群梗版本。")
        current = repo.get_culture(int(original.target_id))
        if not current or current.umo != umo or repo.is_hidden(umo, "culture", str(current.id)):
            raise ValueError("原词条不可用。")
        before = original.before or {}
        if before.get("culture_version") == 1 and before.get("base") == current.to_dict():
            raise ValueError("此版本已可单独审核。")
        entry = _snapshot(original.payload, current)
        if not entry.evidence_ids or entry.evidence_ids != original.evidence_ids:
            raise ValueError("原提案缺少可核对的证据。")
        check_sources(repo, entry, persona=original.persona_id, expected=before.get("source_digest"))
        turns = store.get_evidence_by_ids(umo, entry.evidence_ids)
        proposal = replace(entry, status="pending", updated_at=time.time())
        result = propose(repo, proposal, f"重新核对历史提案 #{review_id}", turns)
        store.set_review_status(review_id, "superseded", actor=actor)
        return {"ok": True, "status": "pending", "review_id": result["review"]["id"], "previous_id": review_id}


def annotate(repo: ChronicleStore, page: dict) -> None:
    for row in page["items"]:
        if row["kind"] != "chronicle_culture" or row["status"] != "pending":
            continue
        target = str(row["target_id"])
        current = repo.get_culture(int(target)) if target.isdigit() and len(target) <= 18 else None
        if not current or current.umo != row["umo"] or repo.is_hidden(row["umo"], "culture", target):
            row["review_state"] = "unavailable"
            continue
        guard = repo.store.fetchone(
            "SELECT quarantined FROM chronicle_culture_guard WHERE culture_id=?", (current.id,)
        )
        if current.status == "hidden" and not (guard and guard["quarantined"]):
            row["review_state"] = "unavailable"
            continue
        before = row["before"] or {}
        if before.get("culture_version") == 1:
            fresh = before.get("base") == current.to_dict()
        else:
            fresh = current.status == "pending" and row["payload"] == current.to_dict()
        row["review_state"] = "current" if fresh else "recheck"
        row["review_quarantined"] = bool(guard and guard["quarantined"])
        row["current_meaning"] = current.meaning if current.status == "approved" else ""
