"""Atomic extraction and bounded local-model batch selection."""
from __future__ import annotations

import math
import time

from chat_dynamics.sdk.followup import matches_topic

from ..store.raw_sources import visible_sql
from .cue_context import event_window
from .memory_mode import source_allowed


def source_time(turns, atom_type, content):
    """Anchor age to the cited statement, never the extraction run or a model timestamp."""
    now = time.time()
    authors = [t for t in turns if t.role == "user"] or turns
    if any(not math.isfinite(t.timestamp) or t.timestamp <= 0 for t in authors):
        raise ValueError("Invalid source time")
    topical = [t for t in authors if matches_topic(content, t.text)] or authors
    if atom_type == "planned":
        # A later acknowledgement can share a topic but supplies no new date.
        dated = [t for t in topical if event_window(t.text, min(t.timestamp, now), now)[1]]
        topical = dated or topical
    source = max(topical, key=lambda t: (t.timestamp, t.id))
    anchor = min(source.timestamp, now)
    metadata = {}
    if atom_type == "planned":
        _, day = event_window(source.text, anchor, now)
        if day:
            metadata["event_day"] = day
    # add_memory records insertion separately. Later touches change neither
    # the statement timestamp nor the event date.
    return anchor, metadata


def validate_local_payload(extracted, turns, *, local=True):
    """A malformed empty answer must never acknowledge the original batch."""
    if not isinstance(extracted, dict) or not isinstance(extracted.get("memories"), list):
        raise ValueError("Missing memory array")
    valid_ids = {t.id for t in turns if t.id > 0}
    if extracted.get("error") or str(extracted.get("result", "")).lower() == "error":
        raise ValueError("Extraction returned an error")
    for name in ("memories", "traits", "events", "culture"):
        rows = extracted.get(name, [])
        if not isinstance(rows, list) or (local and len(rows) > (4 if name == "memories" else 1)):
            raise ValueError(f"Invalid local extraction list: {name}")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Invalid extraction item")
            ids = row.get("evidence_ids")
            if name == "culture" and row.get("sources"):
                if not isinstance(row["sources"], list) or (ids is not None and (
                    not isinstance(ids, list) or any(type(i) is not int or i not in valid_ids for i in ids)
                )):
                    raise ValueError("Invalid culture references")
                ids = [s.get("evidence_id", s.get("id")) if isinstance(s, dict) else None for s in row["sources"]]
            if not isinstance(ids, list) or not ids:
                raise ValueError("Missing extraction evidence")
            if any(type(eid) is not int or eid not in valid_ids for eid in ids):
                raise ValueError("Invalid extraction evidence")
            if name == "memories" and (not isinstance(row.get("content"), str) or not row["content"].strip()):
                raise ValueError("Missing memory content")


def local_profile(enabled):
    if not enabled:
        return "", {}
    return (
        "\n本轮按长期价值筛选。只提取有明确主体的稳定偏好、本人明确陈述的个人事实（含宠物名字）、"
        "已发生的重要事件、承诺、安排或更正，保留否定、条件和时间。不要把提问、附和、图片占位、一次调侃或转述推断成个人事实。"
        "纠正旧事时以本人最新表述为准。每条只写一个事实，带发言人称呼，避免跨人归因。不为每句话凑一条记忆。"
        "最多4条记忆，单项不超过60字。学习特征、群史事件、群文化各至多1条，只保留多次独立佐证的稳定特征、"
        "明确重要事件或已有共识的群梗。没有就用空数组。四个数组都要输出。",
        {"group_sampling": "memory_extract"},
    )


def allowed_sources(service, turns):
    if not service.allowed:
        return True
    from .preference_access import contributors

    for turn in turns:
        if not service.allowed(turn.umo, sender_id=turn.sender_id):
            return False
        if service.config.get("access_control_whitelist_enabled") or service.config.get("access_control_disabled_ids"):
            authors = contributors(turn.sender_id, turn.metadata) - {"bot", "self", str(turn.metadata.get("bot_id"))}
            if any(not service.allowed(turn.umo, sender_id=uid) for uid in authors):
                return False
    return True


def local_batch(service, umo, limit, *, lean=False):
    now = time.monotonic()
    for eid, until in service._deferred_until.copy().items():
        if until <= now:
            service._deferred_until.pop(eid, None)
    deferred = set(service._deferred_until)
    if lean or (service.allowed and (service.config.get("access_control_whitelist_enabled")
                                     or service.config.get("access_control_disabled_ids"))):
        # Formerly authorized rows stay pending. They cannot crowd eligible authors out of this page.
        selected = []
        cursor = None
        where, args = visible_sql(umo) if lean else ("e.umo=? AND e.hidden=0", [umo])
        while len(selected) < limit:
            after = "AND (timestamp,id)>(?,?)" if cursor else ""
            rows = service.store.fetchall(f"""SELECT e.* FROM evidence e WHERE {where} AND e.extracted=0
                    {after} ORDER BY timestamp,id LIMIT 128""", (*args, *(cursor or ())))
            for row in rows:
                turn = service.store._row_to_evidence(row)
                if lean and not source_allowed(service.handle.hub, service.config, turn, store=service.store):
                    continue
                if turn.id not in deferred and allowed_sources(service, [turn]):
                    selected.append(turn)
                    if len(selected) == limit:
                        break
            if len(rows) < 128:
                break
            cursor = rows[-1]["timestamp"], rows[-1]["id"]
        return selected
    turns = service.store.list_unextracted_evidence(umo, limit=limit + len(deferred))
    return [t for t in turns if t.id not in deferred][:limit]


def commit_batch(store, umo, turns, persist):
    """Re-check visibility, scope, content and acknowledgements after the network calls."""
    ids = [t.id for t in turns]
    with store.transaction() as conn:
        # The outer transaction must begin before the first nested SQLite savepoint.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if not ids or any(t.extracted or t.hidden or t.umo != umo or t.persona_id != turns[0].persona_id for t in turns) or store.get_evidence_by_ids(umo, ids) != turns:
            raise ValueError("Evidence changed during extraction")
        result = persist()
        store.mark_evidence_extracted(ids)
        return result
