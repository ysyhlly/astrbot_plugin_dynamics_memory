"""Select bounded chronological batches, including expedited updates and quiet group tails."""
from __future__ import annotations

import time

from ..store.raw_index import current
from ..store.raw_sources import visible_sql
from .extraction_commit import local_batch
from .extraction_lean import is_priority_turn
from .extraction_policy import TAIL_NEIGHBOR_SECONDS, TAIL_SECONDS, local_limit
from .memory_mode import source_allowed

_NEARBY_SECONDS = 120


def _same_scope(first, other):
    return (first.umo == other.umo and first.persona_id == other.persona_id
            and bool(first.metadata.get("social_learning_disabled")) == bool(other.metadata.get("social_learning_disabled")))


def select_priority(turns, target_id, limit):
    """Keep the trigger even behind a long backlog. Neighbours give short answers context."""
    target = next((t for t in turns if (not target_id or t.id == target_id) and is_priority_turn(t)), None)
    if not target or limit < 1:
        return []
    nearby = [t for t in turns if _same_scope(target, t) and not t.extracted and not t.hidden
              and abs(t.timestamp - target.timestamp) <= _NEARBY_SECONDS]
    nearby.sort(key=lambda t: (t.id != target.id, not is_priority_turn(t), abs(t.timestamp - target.timestamp)))
    return sorted(nearby[:limit], key=lambda t: (t.timestamp, t.id))


def select_tail(turns, tail_before, limit):
    if not turns or turns[0].timestamp > tail_before:
        return []
    cutoff = tail_before + TAIL_SECONDS - TAIL_NEIGHBOR_SECONDS
    selected = []
    for turn in turns[:limit]:
        if turn.timestamp > cutoff or not _same_scope(turns[0], turn):
            break
        selected.append(turn)
    return selected


def _priority_batch(service, umo, target_id, limit):
    if target_id:
        anchor = service.store.get_evidence(target_id)
        if not anchor or anchor.umo != umo or not is_priority_turn(anchor):
            return []
        visible, params = visible_sql(umo)
        rows = service.store.fetchall(f"""
            SELECT e.* FROM evidence e WHERE {visible} AND persona_id=? AND extracted=0
                AND timestamp BETWEEN ? AND ? ORDER BY id=? DESC, abs(timestamp-?), id LIMIT ?
        """, (*params, anchor.persona_id, anchor.timestamp - _NEARBY_SECONDS, anchor.timestamp + _NEARBY_SECONDS,
              target_id, anchor.timestamp, 3 * limit))
        turns = [service.store._row_to_evidence(r) for r in rows]
    else:
        turns = local_batch(service, umo, limit, lean=True)
    now = time.monotonic()
    allowed = [t for t in turns if service._deferred_until.get(t.id, 0) <= now and
               source_allowed(service.handle.hub, service.config, t, store=service.store)]
    return select_priority(allowed, target_id, limit)


def choose_batch(service, umo, limit, threshold, *, local, lean, priority, priority_id, tail_before):
    if priority:
        if not lean or local:
            return [], "priority_disabled"
        turns = _priority_batch(service, umo, priority_id, limit)
        if not turns:
            return [], "priority_no_longer_due"
    else:
        prefetch = max(limit, threshold, min(64, 2 * threshold) if local else 0)
        turns = local_batch(service, umo, prefetch, lean=lean)
    if tail_before is not None:
        if not (local or lean) or not turns or turns[0].timestamp > tail_before:
            return turns, "tail_no_longer_due"
        turns = select_tail(turns, tail_before, min(7, limit) if local else limit)
    if len(turns) < threshold:
        return turns, "below_min_turns"
    if local and tail_before is None:
        limit = min(limit, local_limit(turns, threshold, limit))
    turns = turns[:limit]
    for i, turn in enumerate(turns[1:], 1):
        if not _same_scope(turns[0], turn) or (local and turn.timestamp - turns[i-1].timestamp > 3600):
            turns = turns[:i]
            break
    while len(turns) > 1 and tuple(t.id for t in turns) in service._poison_counts:
        split = len(turns) // 2
        if priority and priority_id and any(t.id == priority_id for t in turns[split:]):
            turns = turns[split:]
        else:
            turns = turns[:split]
    return turns, ""


def eligible_batch(service, turns):
    return current(service.store, turns, allowed=lambda t: source_allowed(
        service.handle.hub, service.config, t, store=service.store,
    ))
