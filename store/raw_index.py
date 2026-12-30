"""Exact-input vector reuse and restartable indexing of visible group evidence."""
from __future__ import annotations

import array
import heapq
import math
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager

from chat_dynamics.sdk.growth import group_scope

from ..models import EvidenceTurn
from .memory_store import UnifiedMemoryStore
from .raw_sources import group_matches, register, visible_sql

Allowed = Callable[[EvidenceTurn], bool]
_MATCH = "r.umo=e.umo AND r.persona_id=e.persona_id AND r.text=e.text AND r.space=?"
_BLOCK = 1024
_MAX_BACKOFF = 6 * 3600


@contextmanager
def _reader(store: UnifiedMemoryStore) -> Iterator[sqlite3.Connection]:
    """Avoid holding the shared writer lock while a WAL snapshot is scanned."""
    if str(store.db_path) == ":memory:":
        with store.transaction() as conn:
            yield conn
        return
    store.init()
    uri = store.db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        register(db)
        db.execute("BEGIN")
        yield db


def _eligible(turn: EvidenceTurn, allowed: Allowed | None) -> bool:
    return bool(group_matches(turn.umo, turn.group_id) and turn.text.strip() and turn.sender_id
                and turn.role in ("user", "assistant") and (allowed is None or allowed(turn)))


def pending(store: UnifiedMemoryStore, umo: str, space: str, limit: int, *,
            allowed: Allowed | None = None) -> list[EvidenceTurn]:
    """Alternate due retries with new batches. Dropped jobs leave no lease."""
    if not space or limit <= 0:
        return []
    visible, params = visible_sql(umo)
    room = "e.umo=? AND " if umo else ""
    anchor = [umo] if umo else []
    with _reader(store) as db:
        due = db.execute(f"""
            SELECT e.* FROM raw_inputs r CROSS JOIN evidence e INDEXED BY idx_evidence_raw_text ON {_MATCH}
            WHERE r.retry_at>0 AND r.retry_at<=? AND {visible} ORDER BY r.retry_at,r.id,e.id DESC
        """, (space, time.time(), *params))
        # A previously failed text is always retried alone. A malformed input
        # must never poison a fresh batch or keep its former neighbours blocked.
        retry = _select(store, due, 1, allowed)
        # Visibility is expensive. Test the indexed exact-input key first, especially
        # when an idle tick finds a fully indexed room.
        fresh = db.execute(f"""
            SELECT e.* FROM evidence e LEFT JOIN raw_inputs r ON {_MATCH}
            WHERE {room} CASE WHEN r.id IS NULL THEN ({visible}) ELSE 0 END
            ORDER BY e.id DESC
        """, (space, *anchor, *params))
        batch = _select(store, fresh, limit, allowed)
    if not retry or not batch:
        return retry or batch
    # Persist the turn only when both lanes are ready. In a room that gets a
    # heartbeat less often than the backoff, even limit=1 must advance both.
    with store.transaction() as db:
        if db.execute("DELETE FROM raw_fresh_turn WHERE umo=? AND space=?", (umo, space)).rowcount:
            return batch
        db.execute("INSERT INTO raw_fresh_turn(umo,space) VALUES(?,?)", (umo, space))
        return retry


def _select(store, rows, limit, allowed):
    batch: dict[str, EvidenceTurn] = {}
    scope = None
    for row in rows:
        if scope and (row["umo"], row["persona_id"]) != scope:
            continue
        if row["text"] in batch:
            continue
        turn = store._row_to_evidence(row)
        if not _eligible(turn, allowed):
            continue
        scope = turn.umo, turn.persona_id
        batch[turn.text] = turn
        if len(batch) == limit:
            break
    return list(batch.values())


def _unit(vector: Sequence[float]) -> array.array:
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("invalid raw embedding")
    return array.array("f", (x / norm for x in vector))


def _current(store, db, turns, allowed):
    """Check the exact source again after any wait, including edits back to the original text."""
    visible, params = visible_sql(turns[0].umo)
    ids = [turn.id for turn in turns]
    marks = ",".join("?" for _ in ids)
    rows = db.execute(f"SELECT e.* FROM evidence e WHERE e.id IN ({marks}) AND {visible}", (*ids, *params))
    fresh = {r["id"]: store._row_to_evidence(r) for r in rows}
    for index, old in enumerate(turns):
        turn = fresh.get(old.id)
        if turn is None:
            continue
        # Extraction progress is independent of vector eligibility.
        turn.extracted = old.extracted
        if turn == old and _eligible(turn, allowed):
            yield index, turn


def current(store: UnifiedMemoryStore, turns: list[EvidenceTurn], *, allowed: Allowed | None = None) -> bool:
    """Recheck a snapshot just before sending a queued batch to the provider."""
    if not turns:
        return False
    with store.transaction() as db:
        return sum(1 for _ in _current(store, db, turns, allowed)) == len(turns)


def put(store: UnifiedMemoryStore, turns: list[EvidenceTurn], vectors: Sequence[Sequence[float]],
        space: str, *, allowed: Allowed | None = None) -> int:
    """Atomically publish normalized, newly computed vectors for the given model space."""
    if not space or len(turns) != len(vectors) or len({len(v) for v in vectors}) > 1:
        raise ValueError("invalid raw embedding batch")
    if not turns:
        return 0
    blobs = [_unit(v).tobytes() for v in vectors]
    written = 0
    with store.transaction() as db:
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        for i, turn in _current(store, db, turns, allowed):
            key = (turn.umo, turn.persona_id, space, turn.text)
            db.execute("""INSERT INTO raw_inputs(umo,persona_id,space,text) VALUES(?,?,?,?)
                ON CONFLICT(umo,persona_id,space,text) DO UPDATE SET retry_at=0,attempts=0 WHERE retry_at>0""", key)
            written += db.execute("""INSERT OR IGNORE INTO raw_vectors(id,embedding)
                SELECT id,? FROM raw_inputs WHERE umo=? AND persona_id=? AND space=? AND text=?""",
                                  (blobs[i], *key)).rowcount
    return written


def failed(store: UnifiedMemoryStore, turns: list[EvidenceTurn], space: str, *,
           retry_after: float = 60.0, allowed: Allowed | None = None) -> None:
    if not turns or not space:
        return
    now = time.time()
    delay = min(_MAX_BACKOFF, max(0.0, retry_after))
    with store.transaction() as db:
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        for _, turn in _current(store, db, turns, allowed):
            db.execute("""INSERT INTO raw_inputs(umo,persona_id,space,text,retry_at,attempts) VALUES(?,?,?,?,?,1)
                ON CONFLICT(umo,persona_id,space,text) DO UPDATE SET
                retry_at=? + min(?, ? * (1 << min(attempts, 20))), attempts=attempts+1 WHERE retry_at>0""",
                       (turn.umo, turn.persona_id, space, turn.text, now + delay, now, _MAX_BACKOFF, delay))


def resolve_dimension(db: sqlite3.Connection, provisional: str, actual: str) -> None:
    """Move only deferred work in the transaction that first learned the route's dimension."""
    if not provisional or not actual or provisional == actual:
        return
    db.execute("""INSERT INTO raw_inputs(umo,persona_id,space,text,retry_at,attempts)
        SELECT umo,persona_id,?,text,retry_at,attempts FROM raw_inputs WHERE space=? AND retry_at>0
        ON CONFLICT(umo,persona_id,space,text) DO UPDATE
        SET retry_at=max(raw_inputs.retry_at,excluded.retry_at), attempts=max(raw_inputs.attempts,excluded.attempts)
        WHERE raw_inputs.retry_at>0""",
               (actual, provisional))
    db.execute("DELETE FROM raw_inputs WHERE space=? AND retry_at>0", (provisional,))
    db.execute("INSERT OR IGNORE INTO raw_fresh_turn SELECT umo,? FROM raw_fresh_turn WHERE space=?",
               (actual, provisional))
    db.execute("DELETE FROM raw_fresh_turn WHERE space=?", (provisional,))


def counts(store: UnifiedMemoryStore, umo: str, space: str, *, allowed: Allowed | None = None) -> dict[str, int]:
    """Account for source occurrences, including those sharing an input. Not a polling primitive."""
    visible, params = visible_sql(umo)
    data = dict(total=0, indexed=0, pending=0, failed=0, excluded=0)
    if umo and not group_scope(umo):
        return data
    with _reader(store) as db:
        scope = "WHERE e.umo=?" if umo else "WHERE e.umo LIKE '%groupmessage:%' OR e.umo LIKE '%group:%'"
        rows = db.execute(f"""SELECT e.*, ({visible}) AS eligible, r.retry_at
            FROM evidence e LEFT JOIN raw_inputs r ON {_MATCH} {scope}""",
                          (*params, space, *([umo] if umo else [])))
        for row in rows:
            if not row["eligible"] or not _eligible(store._row_to_evidence(row), allowed):
                data["excluded"] += 1
                continue
            data["total"] += 1
            if row["retry_at"] is None:
                data["pending"] += 1
            elif row["retry_at"]:
                data["failed"] += 1
            else:
                data["indexed"] += 1
    return data


def _scores(rows, query):
    """Bound each scan to one chunk. The host may run without NumPy."""
    from ..services.vector_cache import _lazy_numpy

    np = _lazy_numpy()
    if np is not None:
        matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype=np.float32).reshape(len(rows), -1)
        return np.einsum("ij,j->i", matrix, np.asarray(query)).tolist()
    return [sum(a*b for a, b in zip(memoryview(row[1]).cast("f"), query, strict=True)) for row in rows]


def search(store: UnifiedMemoryStore, umo: str, persona_id: str, vector: Sequence[float], space: str,
           limit: int, *, allowed: Allowed | None = None, sender_id: str = "", start: float | None = None,
           end: float | None = None, distinct_text: bool = False) -> list[tuple[EvidenceTurn, float]]:
    """Exact group/persona search. Only authorized occurrences enter the global heap."""
    if not group_scope(umo) or not space or limit <= 0:
        return []
    try:
        query = _unit(vector)
    except (ValueError, TypeError, OverflowError):
        return []
    visible, params = visible_sql(umo)
    filters = ["e.umo=?", "e.persona_id=?"]
    values = [umo, persona_id]
    for condition, value in (("sender_id=?", sender_id or None), ("timestamp>=?", start), ("timestamp<?", end)):
        if value is not None:
            filters.append("e." + condition)
            values.append(value)
    source_scope = " AND ".join(filters)
    where = f"{source_scope} AND {visible}"
    prefilter = sender_id or (start is not None and start > 0)
    heap = []
    with _reader(store) as db:
        if prefilter:
            index = "idx_evidence_umo_sender" if sender_id else "idx_evidence_umo_ts"
            cursor = db.execute(f"""SELECT id,embedding FROM raw_vectors WHERE id IN (
                SELECT r.id FROM evidence e INDEXED BY {index} CROSS JOIN raw_inputs r ON {_MATCH}
                WHERE {source_scope} AND e.hidden=0) AND length(embedding)=?""", (space, *values, len(query)*4))
        else:
            cursor = db.execute("""SELECT r.id,v.embedding FROM raw_inputs r INDEXED BY idx_raw_shard
                JOIN raw_vectors v ON v.id=r.id WHERE r.umo=? AND r.persona_id=? AND r.space=?
                AND length(v.embedding)=? ORDER BY r.id""", (umo, persona_id, space, len(query)*4))
        while rows := cursor.fetchmany(_BLOCK):
            scores = _scores(rows, query)
            floor = heap[0][0] if len(heap) == limit else 0.0
            ranked = sorted(((score, row[0]) for row, score in zip(rows, scores, strict=True)
                             if score >= floor and score > 0 and math.isfinite(score)), reverse=True)
            # Fetch more sources if higher-scoring ones were withdrawn or disallowed.
            for offset in range(0, len(ranked), 64):
                if len(heap) == limit and ranked[offset][0] < heap[0][0]:
                    break
                candidates = {key: score for score, key in ranked[offset:offset + 64]}
                marks = ",".join("?" for _ in candidates)
                found = db.execute(f"""SELECT e.*, r.id AS input_id FROM raw_inputs r
                    CROSS JOIN evidence e INDEXED BY idx_evidence_raw_text
                    ON e.umo=r.umo AND e.persona_id=r.persona_id AND e.text=r.text
                    WHERE r.id IN ({marks}) AND {where} ORDER BY r.id DESC,e.id DESC""", (*candidates, *values, *params))
                # An input id belongs to exactly one block. Deduplicate after
                # permission checks so a withdrawn occurrence cannot hide a valid one.
                newest = {}
                for row in found:
                    key = (candidates[row["input_id"]], row["timestamp"], row["id"])
                    if len(heap) == limit and key <= heap[0][:3]:
                        continue
                    previous = newest.get(row["input_id"])
                    if previous and key <= previous[:3]:
                        continue
                    turn = store._row_to_evidence(row)
                    if not _eligible(turn, allowed):
                        continue
                    if distinct_text:
                        newest[row["input_id"]] = (*key, turn)
                    else:
                        _keep(heap, (*key, turn), limit)
                for hit in newest.values():
                    _keep(heap, hit, limit)
    if not heap:
        return []
    ordered = [item[3] for item in sorted(heap, reverse=True)]
    by_id = {turn.id: min(1.0, score) for score, _, _, turn in heap}
    # An edit or visibility change can commit while the read-only scan runs.
    with store.transaction() as db:
        return [(turn, by_id[turn.id]) for _, turn in _current(store, db, ordered, allowed)]


def _keep(heap, hit, limit):
    if len(heap) < limit:
        heapq.heappush(heap, hit)
    else:
        heapq.heappushpop(heap, hit)
