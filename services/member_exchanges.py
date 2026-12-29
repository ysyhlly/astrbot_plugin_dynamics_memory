"""Bounded member evidence, with replies linked by Core message IDs instead of arrival time."""

from __future__ import annotations

from typing import Any

from chat_dynamics.sdk.growth import group_id, group_scope

from ..store.chronicle_sources import revoked


def member_turns(store: Any, umo: str, uid: str, persona: str, names: set[str]) -> list[dict]:
    # Legacy records without any group or persona attribution can only supply
    # the member's own text in this UMO, never a guessed answer from another turn.
    gid = group_id(umo) if group_scope(umo) else ""
    args = (umo, persona, gid)
    scope = ("umo=? AND hidden=0 AND ((persona_id=? AND (group_id=? OR group_id='')) "
             "OR (persona_id='' AND group_id=''))")
    turns = store.fetchall(
        f"SELECT id,message_id,text,timestamp,metadata_json,persona_id FROM evidence WHERE {scope} "
        "AND sender_id=? AND role='user' ORDER BY timestamp DESC,id DESC LIMIT 120", (*args, uid))
    answers = store.fetchall(
        "SELECT id,text,timestamp,persona_id,metadata_json,json_extract(metadata_json,'$.trigger_msg_id') AS ref,"
        f"json_extract(metadata_json,'$.trigger_sender_id') AS target FROM evidence WHERE {scope} "
        "AND role='assistant' AND json_valid(metadata_json) ORDER BY timestamp DESC,id DESC LIMIT 200", args)
    by_ref = {}
    for answer in answers:
        if answer["ref"] and str(answer["target"] or "") == uid:
            meta = store.loads_json(answer["metadata_json"], {})
            if revoked(meta) or meta.get("social_learning_disabled") or (gid and meta.get("is_private")):
                continue
            by_ref[(answer["persona_id"], str(answer["ref"]))] = answer
    result = []
    for row in turns:
        meta = store.loads_json(row.pop("metadata_json"), {})
        if (revoked(meta) or meta.get("social_learning_disabled")
                or (gid and (meta.get("is_private") or meta.get("scope_kind") == "private"))):
            continue
        answer = by_ref.get((row["persona_id"], row["message_id"]))
        row["answer"] = (answer["text"] if answer and 0 <= answer["timestamp"] - row["timestamp"] <= 180 else "")
        target = meta.get("feedback_target")
        if isinstance(target, dict):
            addressed = target.get("kind") in ("direct", "target", "exact")
        else:
            addressed = bool(meta.get("mentions_bot") or meta.get("reply_to_bot")
                             or any(len(n) >= 2 and n in row["text"].casefold() for n in names))
        # A bot can interject after the speaker addressed another human. Even a
        # correctly linked bot reply does not change whom that sentence addressed.
        dest = str(meta.get("reply_to_sender_id") or meta.get("reply_sender_id") or meta.get("quoted_author_id") or "")
        bot = str(meta.get("bot_id") or meta.get("self_id") or "")
        peers = {str(v) for v in meta.get("mentioned_ids", [])} if isinstance(meta.get("mentioned_ids"), list) else set()
        if dest and not (meta.get("reply_to_bot") and not bot):
            peers.add(dest)
        peers.difference_update({"", "bot", "self", bot, uid})
        peer_directed = bool(peers or (isinstance(target, dict) and target.get("kind") == "other"))
        if peer_directed:
            row["answer"] = ""
        row["answer_id"] = answer["id"] if row["answer"] else None
        row["to_peer"] = peer_directed
        row["interaction"] = not peer_directed and bool(row["answer"] or addressed)
        result.append(row)
    return result


def filter_memories(store: Any, umo: str, persona: str, rows: list[dict]) -> list[dict]:
    """Reject missing, hidden or different-persona source IDs after FTS and SQL retrieval."""
    if not persona or not rows:
        return rows
    gid = group_id(umo) if group_scope(umo) else ""
    refs = [set(store.loads_json(r["evidence_ids_json"], [])) for r in rows]
    ids = list(set().union(*refs))
    valid = set()
    for start in range(0, len(ids), 400):
        part = ids[start:start + 400]
        valid.update(row["id"] for row in store.fetchall(
            "SELECT id FROM evidence WHERE umo=? AND hidden=0 AND json_valid(metadata_json) "
            "AND coalesce(json_extract(metadata_json,'$.social_learning_disabled'),0)=0 AND "
            "((persona_id=? AND group_id=?) OR (persona_id='' AND group_id='')) "
            f"AND id IN ({','.join('?' for _ in part)})", (umo, persona, gid, *part)))
    return [r for r, linked in zip(rows, refs, strict=True) if linked <= valid]
