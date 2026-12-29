"""Keep learning proposals and their active revisions tied to the same visible evidence."""

from __future__ import annotations

import hashlib
import json

from ..services.preference_access import contributors
from .chronicle_sources import revoked

SOURCE_KEY = "_learning_sources"
EDIT_KEY = "_learning_edit"


def _fingerprint(eid, persona, sender, role, text, timestamp, message_id, metadata):
    data = [eid, persona, sender, role, text, float(timestamp), message_id, metadata.get(EDIT_KEY)]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def snapshot(turns):
    return {str(t.id): _fingerprint(t.id, t.persona_id, t.sender_id, t.role, t.text, t.timestamp,
                                   t.message_id, t.metadata) for t in turns}


def check_sources(store, room, persona, member, ids, *, expected=None, category="", legacy=False):
    if not isinstance(ids, list) or any(type(i) is not int or not 0 < i < 2**63 for i in ids):
        raise ValueError("学习候选引用无效")
    hidden = {r["target_id"] for r in store.fetchall(
        "SELECT target_id FROM privacy_hides WHERE umo=? AND target_type='member'", (room,)
    )}
    turns = store.get_evidence_by_ids(room, ids)
    if member in hidden or len(turns) != len(set(ids)):
        raise ValueError("学习候选成员或证据不可用")
    for turn in turns:
        if (((persona or category != "impression") and turn.persona_id not in ("", persona)) or revoked(turn.metadata)
                or (legacy and EDIT_KEY in turn.metadata)
                or turn.metadata.get("social_learning_disabled") or hidden & contributors(turn.sender_id, turn.metadata)):
            raise ValueError("学习候选证据已失效")
    if turns and category in {"typing_habit", "preference"} and not any(
        t.role == "user" and t.sender_id == member for t in turns
    ):
        raise ValueError("需要该成员本人的发言证据")
    actual = snapshot(turns)
    if expected is not None and expected != actual:
        raise ValueError("学习候选原文已变更，请重新提取")
    return actual


def public_value(value):
    if isinstance(value, dict):
        value.pop(SOURCE_KEY, None)
    return value


def _visible(expected, eid, persona, sender, role, text, timestamp, message_id, raw, hidden):
    # A pure SQLite scalar: never issue a nested query from an evidence row.
    try:
        meta = json.loads(raw)
        if revoked(meta) or meta.get("social_learning_disabled"):
            return False
        if hidden != "[]" and contributors(sender, meta).intersection(json.loads(hidden)):
            return False
        if expected is None:
            return EDIT_KEY not in meta
        return expected == _fingerprint(eid, persona, sender, role, text, timestamp, message_id, meta)
    except (TypeError, ValueError, RecursionError):
        return False


def install(conn):
    conn.create_function("learning_source_visible", 10, _visible, deterministic=True)


# Apply before pagination. Only cited primary keys are looked up. Legacy rows have
# no snapshot, so an explicit edit after upgrade invalidates their old citations.
VISIBLE = f"""NOT EXISTS (
    SELECT 1 FROM privacy_hides h WHERE h.umo=learning_traits.umo
        AND h.target_type='member' AND h.target_id=learning_traits.member_id
) AND CASE WHEN json_valid(evidence_ids_json) AND json_valid(value_json) THEN
    json_type(evidence_ids_json)='array' AND (
        category NOT IN ('preference','typing_habit') OR json_array_length(evidence_ids_json)=0 OR EXISTS (
            SELECT 1 FROM json_each(learning_traits.evidence_ids_json) author
            JOIN evidence voice ON voice.id=author.value
            WHERE voice.role='user' AND voice.sender_id=learning_traits.member_id AND trim(voice.sender_id)!=''
        )
    ) AND (
        json_type(value_json,'$.{SOURCE_KEY}') IS NULL OR
        (json_type(value_json,'$.{SOURCE_KEY}')='object' AND
         (SELECT count(*) FROM json_each(value_json,'$.{SOURCE_KEY}'))=json_array_length(evidence_ids_json))
    ) AND NOT EXISTS (
        SELECT 1 FROM json_each(learning_traits.evidence_ids_json) j
        LEFT JOIN evidence e ON e.id=j.value AND e.umo=learning_traits.umo AND e.hidden=0
            AND (e.persona_id='' OR e.persona_id=learning_traits.persona_id OR
                 (learning_traits.category='impression' AND learning_traits.persona_id=''))
        WHERE j.type!='integer' OR e.id IS NULL OR NOT learning_source_visible(
            CASE WHEN json_type(learning_traits.value_json,'$.{SOURCE_KEY}') IS NOT NULL THEN
                coalesce(json_extract(learning_traits.value_json,'$.{SOURCE_KEY}."'||e.id||'"'),'') END,
            e.id,e.persona_id,e.sender_id,e.role,e.text,e.timestamp,e.message_id,e.metadata_json,
            (SELECT json_group_array(h.target_id) FROM privacy_hides h WHERE h.umo=e.umo AND h.target_type='member'))
    ) ELSE 0 END"""
