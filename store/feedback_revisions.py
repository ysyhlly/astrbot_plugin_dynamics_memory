"""Immutable scope snapshots for expression lessons, including pre-extension databases."""

from __future__ import annotations

import sqlite3
import time


def install(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback_lesson_guard(
        lesson_id INTEGER PRIMARY KEY REFERENCES expression_lessons(id) ON DELETE CASCADE,
        quarantined INTEGER NOT NULL DEFAULT 0, universal_revision INTEGER NOT NULL DEFAULT 0,
        generation INTEGER NOT NULL, updated_at REAL NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback_guard_events(
        id INTEGER PRIMARY KEY, lesson_id INTEGER NOT NULL, revision INTEGER NOT NULL,
        generation INTEGER NOT NULL, umo TEXT NOT NULL, persona_id TEXT NOT NULL,
        action TEXT NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL)""")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(expression_lesson_revisions)")}
    # Persona was always immutable. Member binding, however, was erased by promotion.
    if "persona_id" not in cols:
        conn.execute("ALTER TABLE expression_lesson_revisions ADD COLUMN persona_id TEXT")
        conn.execute("""UPDATE expression_lesson_revisions SET persona_id=(
            SELECT persona_id FROM expression_lessons WHERE id=expression_lesson_revisions.lesson_id)""")
    if "member_id" not in cols:
        conn.execute("ALTER TABLE expression_lesson_revisions ADD COLUMN member_id TEXT")
        # The contiguous tail in the current group retained the same member. Leave
        # earlier group versions NULL (unknown), distinct from '' (all members).
        conn.execute("""UPDATE expression_lesson_revisions AS r SET member_id=CASE
            WHEN r.scope_type='persona_global' THEN ''
            ELSE (SELECT l.member_id FROM expression_lessons l
                  WHERE l.id=r.lesson_id AND l.scope_type=r.scope_type AND l.umo=r.umo
                    AND NOT EXISTS (SELECT 1 FROM expression_lesson_revisions later
                        WHERE later.lesson_id=r.lesson_id AND later.revision>r.revision
                          AND (later.scope_type!=r.scope_type OR later.umo!=r.umo))) END""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lesson_rev_lesson ON expression_lesson_revisions(lesson_id, revision DESC)")


def snapshot(conn: sqlite3.Connection, lesson_id: int, reason: str, actor: str) -> None:
    conn.execute("""INSERT INTO expression_lesson_revisions(
            lesson_id,revision,scope_type,umo,persona_id,member_id,kind,situation,guidance,
            examples_json,source_feedback_ids_json,confidence,reason,actor,created_at)
        SELECT id,revision,scope_type,umo,persona_id,member_id,kind,situation,guidance,
               examples_json,source_feedback_ids_json,confidence,?,?,updated_at
        FROM expression_lessons WHERE id=?""", (reason, actor, lesson_id))


def restore(store, lesson_id: int, target_revision: int | None, actor: str):
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        cur = store.feedback.get_lesson(lesson_id)
        if cur is None:
            return None
        rev = conn.execute(
            "SELECT * FROM expression_lesson_revisions WHERE lesson_id=? AND revision=?" if target_revision is not None
            else "SELECT * FROM expression_lesson_revisions WHERE lesson_id=? AND revision<? ORDER BY revision DESC LIMIT 1",
            (cur.id, int(target_revision) if target_revision is not None else cur.revision),
        ).fetchone()
        now = time.time()
        if rev is None:
            if target_revision is not None:
                raise ValueError("找不到指定策略版本")
            # Undo the first approval: there is no prior active version.
            conn.execute("UPDATE expression_lessons SET status='rolled_back',outcome_archived=0,updated_at=? WHERE id=?", (now, cur.id))
            return store.feedback.get_lesson(cur.id)

        member, persona, scope, room = rev["member_id"], rev["persona_id"], rev["scope_type"], rev["umo"]
        if member is None:
            raise ValueError("旧版本缺少原成员绑定，无法安全回滚")
        if (persona != cur.persona_id or scope not in ("group", "persona_global")
                or (scope == "group" and not room) or (scope == "persona_global" and (room or member))):
            raise ValueError("策略版本的会话或角色范围无效")
        if conn.execute("""SELECT 1 FROM expression_lessons WHERE scope_type=? AND umo=?
                         AND persona_id=? AND member_id=? AND lesson_key=? AND id!=?""",
                        (scope, room, persona, member, cur.lesson_key, cur.id)).fetchone():
            raise ValueError("原范围已经存在同名策略，无法回滚")
        conn.execute("""UPDATE expression_lessons SET scope_type=?,umo=?,persona_id=?,member_id=?,
            kind=?,situation=?,guidance=?,examples_json=?,source_feedback_ids_json=?,confidence=?,
            revision=revision+1,status='active',outcome_archived=0,updated_at=? WHERE id=?""", (
            scope, room, persona, member, rev["kind"], rev["situation"], rev["guidance"], rev["examples_json"],
            rev["source_feedback_ids_json"], rev["confidence"], now, cur.id,
        ))
        snapshot(conn, cur.id, f"rollback to r{rev['revision']}", actor)
        return store.feedback.get_lesson(cur.id)


def list_revisions(store, lesson_id: int):
    rows = store.fetchall(
        "SELECT * FROM expression_lesson_revisions WHERE lesson_id=? ORDER BY revision ASC", (int(lesson_id),)
    )
    out, prev = [], {}
    fields = ("scope_type", "umo", "persona_id", "member_id", "kind", "situation", "guidance", "confidence")
    for row in rows:
        snap = {key: row[key] for key in fields}
        out.append({
            "id": row["id"], "lesson_id": row["lesson_id"], "revision": row["revision"], **snap,
            "examples": store.loads_json(row["examples_json"], []),
            "source_feedback_ids": store.loads_json(row["source_feedback_ids_json"], []),
            "diff": {key: {"before": prev.get(key), "after": val} for key, val in snap.items() if prev.get(key) != val},
            "reason": row["reason"], "actor": row["actor"], "created_at": row["created_at"],
        })
        prev = snap
    return out[::-1]
