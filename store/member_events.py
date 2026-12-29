"""Collect the latest visible biography events once per room for a member page."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import chronicle_sources, learning_pages

if TYPE_CHECKING:
    from ..models import ChronicleEvent
    from .chronicle_store import ChronicleStore


def _batch_sources(repo, db, room, batch):
    ids = list({eid for event, _, _ in batch for eid in event.evidence_ids})
    turns = {}
    for offset in range(0, len(ids), 400):
        chunk = ids[offset:offset+400]
        marks = ",".join("?" for _ in chunk)
        rows = db.execute(f"SELECT * FROM evidence WHERE umo=? AND hidden=0 AND id IN ({marks})", (room, *chunk))
        turns.update((r["id"], repo.store._row_to_evidence(r)) for r in rows)
    return turns


def _load(repo, db, room, members, limit):
    hidden_events = set()
    hidden_members = set()
    for kind, target in db.execute("SELECT target_type, target_id FROM privacy_hides WHERE umo=?", (room,)):
        if kind == "event":
            hidden_events.add(target)
        elif kind == "member":
            hidden_members.add(target)
    excluded = {r[0] for r in db.execute("SELECT member FROM chronicle_exclusions WHERE umo=?", (room,))}
    blocked = excluded | hidden_members
    result = {uid: [] for uid in members}
    pending = members - blocked
    cursor = db.execute("""SELECT * FROM chronicle_events WHERE umo=? AND status='admitted'
                           ORDER BY event_at DESC, id DESC""", (room,))
    while pending and (rows := cursor.fetchmany(256)):
        batch = []
        for row in rows:
            if str(row["id"]) in hidden_events:
                continue
            try:
                event = repo._row_to_event(row)
            except ValueError:
                continue
            parts = [p for p in event.participants if isinstance(p, dict)]
            if excluded.intersection(str(p.get("uid")) for p in parts):
                continue
            event.participants = [p for p in parts if str(p.get("uid", "")) not in hidden_members]
            targets = pending.intersection(str(p.get("uid", "")) for p in event.participants)
            if targets:
                batch.append((event, row["source_digest"], targets))

        sources = _batch_sources(repo, db, room, batch)
        for event, expected, targets in batch:
            turns = [sources[i] for i in dict.fromkeys(event.evidence_ids) if i in sources]
            try:
                chronicle_sources.validate_turns(repo, room, event.evidence_ids, turns, blocked=blocked, expected=expected)
            except ValueError:
                continue
            # Match list_events: the limit precedes positive/dispute filtering.
            for uid in targets & pending:
                result[uid].append(event)
                if len(result[uid]) == limit:
                    pending.remove(uid)
    return result


def for_page(
    repo: ChronicleStore, rooms: dict[str, set[str]], limit: int,
) -> dict[tuple[str, str], list[ChronicleEvent]]:
    if not rooms:
        return {}

    def collect(db):
        result = {}
        for room, members in rooms.items():
            events = _load(repo, db, room, members, limit)
            for uid, items in events.items():
                result[room, uid] = items
        return result

    scope = next(iter(rooms)) if len(rooms) == 1 else ""
    return learning_pages.read_page(repo.store, scope, collect)
