"""Persistent, case-scoped backoff. Store only case references and diagnostic codes."""

import time
import uuid


def install(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback_retry (
        case_id INTEGER PRIMARY KEY REFERENCES utterance_feedback(id) ON DELETE CASCADE,
        batch TEXT NOT NULL, attempts INTEGER NOT NULL, retry_at REAL NOT NULL,
        code TEXT NOT NULL, failed_at REAL NOT NULL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_retry_batch ON feedback_retry(batch)")


ELIGIBLE = """window_status='evaluated' AND distilled=0 AND status='active' AND rl_excluded=0
    AND NOT EXISTS (SELECT 1 FROM feedback_retry b WHERE b.case_id=utterance_feedback.id
                    AND (b.attempts>=4 OR b.retry_at>?))"""


def available(store, umo, persona, limit):
    rows = store.fetchall(
        """SELECT f.*, COALESCE(b.attempts,0) AS failures FROM utterance_feedback f
            LEFT JOIN feedback_retry b ON b.case_id=f.id
            WHERE f.umo=? AND (?='' OR f.persona_id='' OR f.persona_id=?)
            AND f.window_status='evaluated' AND f.distilled=0 AND f.status='active' AND f.rl_excluded=0
            AND (b.case_id IS NULL OR (b.attempts<4 AND b.retry_at<=?))
            ORDER BY f.replied_at,f.id LIMIT ?""", (umo, persona, persona, time.time(), limit))
    return [(store.feedback._row_to_feedback(r), r["failures"]) for r in rows]


def clear(conn, cases):
    conn.executemany("DELETE FROM feedback_retry WHERE case_id=?", [(c.id,) for c in cases])


def fail(store, cases, code):
    now = time.time()
    batches = {}
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        # Revisions or removals during the call must not penalize a replacement.
        same = [c for c in cases if store.feedback.get_feedback(c.id) == c]
        if not same:
            return {}
        records = []
        for case in same:
            old = conn.execute("SELECT attempts FROM feedback_retry WHERE case_id=?", (case.id,)).fetchone()
            attempt = old[0] + 1 if old else 1
            if attempt not in batches:
                batches[attempt] = uuid.uuid4().hex
            batch = batches[attempt]
            records.append((case.id, batch, attempt, 0 if attempt >= 4 else now + 300 * 2**(attempt - 1), code, now))
        conn.executemany("""INSERT INTO feedback_retry VALUES(?,?,?,?,?,?)
            ON CONFLICT(case_id) DO UPDATE SET batch=excluded.batch, attempts=excluded.attempts,
            retry_at=excluded.retry_at,
            code=excluded.code, failed_at=excluded.failed_at""",
            records)
        batch = batches[max(batches)]
        row = conn.execute("SELECT attempts,retry_at FROM feedback_retry WHERE batch=? ORDER BY attempts DESC LIMIT 1",
                           (batch,)).fetchone()
        return {"attempts": row[0], "retry_at": row[1], "quarantined": row[0] >= 4}


def status(store, umo):
    if not umo:
        raise ValueError("Select a conversation")
    rows = store.fetchall("""SELECT batch,attempts,retry_at,code,failed_at,COUNT(*) AS size
        FROM feedback_retry b JOIN utterance_feedback f ON f.id=b.case_id
        WHERE f.umo=? AND f.distilled=0 AND f.status='active' AND f.rl_excluded=0
        GROUP BY batch,attempts ORDER BY failed_at DESC LIMIT 50""", (umo,))
    return {"items": [dict(r) for r in rows]}


def resume(store, umo, batch):
    if not umo or not batch:
        raise ValueError("Select a conversation and batch")
    with store.transaction() as conn:
        count = conn.execute("""DELETE FROM feedback_retry WHERE batch=? AND case_id IN
            (SELECT id FROM utterance_feedback WHERE umo=? AND distilled=0)""", (batch, umo)).rowcount
        if not count:
            raise ValueError("Batch changed")
        return {"released": count}
