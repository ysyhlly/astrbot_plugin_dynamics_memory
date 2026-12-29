"""Recover at most one fresh plan from the actual turns sampled for an impression."""
from __future__ import annotations

import re

from chat_dynamics.sdk.growth import group_scope

from . import continuation
from .cue_context import inspect_cue, invalidated
from .followup_queue import _TIME_BOUND_RE, _build_cue_key, _match_cue_category
from .preference_access import contributors, proactive_allowed
from .speaker_recall import is_private_umo

_PERSONAL_PLAN = re.compile(
    r"^(?:我(?:明天|明早|明晚|今晚|后天|下周|周末|周[一二三四五六日天]|准备|打算|要去|过两天|这几天|今天)|"
    r"(?:明天|明早|明晚|今晚|后天|周末|下周|周[一二三四五六日天])(?:我|要去|准备去|打算去|去))"
)
_AMBIGUOUS = re.compile(r"你|提醒|别催|不想|不要|不去|不再|不打算|据说|有人|我(?:妈|爸|家|弟|妹|哥|姐)|体检|病历|医院|陪同|代替|帮忙")


def _own_plan(turn, member, persona, private):
    text, meta = turn.text.strip(), turn.metadata
    if (turn.role != "user" or turn.sender_id != member or turn.persona_id != persona
            or not continuation.safe_text(text) or invalidated(text) or continuation.source_ok(turn)
            or not _TIME_BOUND_RE.search(text) or not _PERSONAL_PLAN.match(text) or _AMBIGUOUS.search(text)
            or not continuation.addressed(meta, required=False, private=private)):
        return False
    if private:
        if turn.group_id or meta.get("scope_kind") == "group":
            return False
    elif not turn.group_id or not group_scope(turn.umo, turn.group_id) or meta.get("scope_kind") == "private":
        return False
    return contributors(member, meta) == {member}


def capture(queue, umo, member, name, materials, persona, now):
    if (not member or not persona or materials.get("umo") != umo or materials.get("member_id") != member
            or queue.config.get("learning_enabled") is False
            or queue.config.get("followup_queue_enabled") is False or queue._is_hidden(umo, member)):
        return 0
    private = is_private_umo(umo)
    if private:
        _, kind, peer = umo.split(":", 2)
        if kind.lower() == "friendmessage" and peer != member:
            return 0
    samples = materials.get("cue_turns") or {}
    ids = [eid for eid in samples if type(eid) is int and eid in materials.get("evidence_ids", ())]
    if not ids:
        return 0
    store = queue.store
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        for turn in reversed(store.get_evidence_by_ids(umo, ids)):
            text = turn.text.strip()
            category = _match_cue_category(text)
            if (not category or samples[turn.id] != turn.text or not _own_plan(turn, member, persona, private)
                    or continuation.existing_cue(store, umo, member, persona, [turn.id])):
                continue
            # enqueue_cue returns an existing ID for a repeat, including the same statement
            # posted twice with different message IDs. A repeat is not a fresh capture.
            if store.fetchone("""SELECT 1 FROM followup_cues WHERE umo=? AND member_id=? AND persona_id=?
                    AND COALESCE(series_key,cue_key)=? AND expires_at>? LIMIT 1""",
                    (umo, member, persona, _build_cue_key(category, text), now)):
                continue
            # Reuse the same source and later cancellation checks as the autonomy feed.
            candidate = dict(umo=umo, member_id=member, persona_id=persona, is_private=private, category=category,
                             summary=text, injected_at=0, created_at=turn.timestamp, expires_at=turn.timestamp + 72 * 3600,
                             source_evidence_ids_json=store.dumps_json([turn.id]))
            if not proactive_allowed(queue._hub, store, candidate):
                continue
            facts = inspect_cue(store, candidate, now, proactive=True, persona_id=persona)
            if not facts or facts["phase"] == "past":
                continue
            cid = queue.enqueue_cue(umo=umo, group_id=turn.group_id, member_id=member, member_name=name, summary=text,
                                    category=category, persona_id=persona, source_evidence_ids=[turn.id], now=now)
            if cid:
                return 1
    return 0
