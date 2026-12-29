"""Cross-page ranking. Only the returned window needs full review objects."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from heapq import nsmallest
from types import SimpleNamespace

from .learning_signals import LearningVisibility


def _scan(store, room, persona, status):
    # Avoid materializing an unbounded list of full review payloads. Page over
    # compact projections and prefetch visibility for each page in one batch.
    clause = "AND persona_id=?" if persona is not None else ""
    args = (room, status, persona) if clause else (room, status)
    last = 0
    while True:
        rows = store.fetchall(f"""SELECT id,persona_id,kind,target_id,title,payload_json,
            before_json!='{{}}' AS prior,evidence_ids_json,reason,created_at
            FROM review_queue WHERE umo=? AND status=? AND domain='learning'
            {clause} AND id>? ORDER BY id LIMIT 512""", (*args, last))
        if not rows:
            return
        yield rows
        last = rows[-1]["id"]


def _references(row):
    try:
        ids = json.loads(row["evidence_ids_json"])
        if isinstance(ids, list) and len(ids) <= 64 and all(type(i) is int and 0 < i < 2**63 for i in ids):
            return ids
    except (TypeError, ValueError, RecursionError):
        pass
    return []


def _version(store, room, persona, day):
    with store.transaction() as conn:
        if conn.in_transaction:
            return None
        return room, persona, day, conn, conn.total_changes, conn.execute("PRAGMA data_version").fetchone()[0]


def rank(store, room, persona, now, day):
    # A single versioned page index. Cache IDs and counts only, never messages or proposal text.
    version = _version(store, room, persona, day)
    cached = getattr(store, "_review_order", None)
    if version and cached and cached[0] == version:
        return cached[1]
    result = _rank(store, room, persona, now, day)
    if version and _version(store, room, persona, day) == version:
        store._review_order = (version, result)
    return result


def _rank(store, room, persona, now, day):
    from .review_board import _manual, _normalized, _visible

    visibility = LearningVisibility(store)
    existing = {(r["persona_id"], r["category"], _normalized(r["trait_key"]))
                for r in store.fetchall("""SELECT persona_id,category,trait_key FROM learning_traits
                    WHERE umo=? AND member_id=''""", (room,))}
    values = {}
    conflicts = set(existing)
    entries = []
    sources = defaultdict(set)
    best = {}
    oldest = now
    for rows in _scan(store, room, persona, "pending"):
        refs = [_references(row) for row in rows]
        visibility.prefetch({i for ids in refs for i in ids})
        for row, ids in zip(rows, refs, strict=True):
            p = store.loads_json(row["payload_json"], {})
            p = p if isinstance(p, dict) else {}
            key = _normalized(str(p.get("trait_key") or ""))
            scope = (row["persona_id"], str(p.get("category")), key)
            if row["kind"] == "learning_trait" and not p.get("member_id") and key:
                value = p.get("value")
                if values.setdefault(scope, value) != value:
                    conflicts.add(scope)
            item = SimpleNamespace(**row, before=row["prior"], domain="learning", payload=p,
                                   evidence_ids=ids, umo=room)
            manual = _manual(store, item, visibility, structural_only=True)
            evidence = _visible(item, visibility) if manual else set(ids)
            if not manual:
                sources[scope].update(evidence)
                best[scope] = max(best.get(scope, (0, 0)), (len(evidence), item.id))
            entries.append((item.id, scope, manual, len(evidence), item.created_at))
            if item.created_at > 0:
                oldest = min(oldest, item.created_at)

    def priority(entry):
        rid, scope, manual, count, created = entry
        single = manual or scope in conflicts
        return (not single, -int(bool(count)), -(count if single else len(sources[scope])), -count, created, -rid)

    entries.sort(key=priority)
    ordered = [rid for rid, *_ in entries]
    singles = {rid for rid, scope, manual, *_ in entries if manual or scope in conflicts}
    picks = nsmallest(5, (s for s in sources if s not in conflicts and sources[s]),
                   key=lambda s: (-len(sources[s]), hashlib.sha256(f"{day}/{best[s][1]}".encode()).digest()))
    summary = dict(total=len(entries), individual=len(singles), oldest_days=int((now - oldest) / 86400),
                   daily=[best[s][1] for s in picks[:5]])
    return ordered, singles, summary
