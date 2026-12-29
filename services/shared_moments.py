"""Project a verified public exchange into the current group turn."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from chat_dynamics.sdk.agency import connects
from chat_dynamics.sdk.growth import group_scope, plain

from ..store.chronicle_sources import revoked
from ..store.trait_sources import EDIT_KEY
from .growth_sources import _SENSITIVE, _visible
from .preference_access import contributors

_STOP = re.compile(r"别再|不要再|别提|别拿我|不许提|别再叫|别玩梗|别开玩笑|别闹|不想聊|别烦|不喜欢这样|不好笑|别这么叫")
_REPAIR = re.compile(r"误会|搞错|我说的是|更正|我指的是|不是这个|说反了|弄错")
_RELAX = re.compile(r"哈哈|笑死|好耶|乐死|玩梗|嘿嘿|绷不住")
_SHARE = re.compile(r"我画|我做|写了|刚做|画了|做完|写完|搭好|完工|更新|改完")
_DEBATE = re.compile(r"不同意|我倒觉得|反而|我的看法|未必|不赞成|我不觉得")
_LISTEN = re.compile(r"吐槽|听我说|不需要建议|不用建议|说说而已")


async def attach_shared_moment(runtime, ctx, persona):
    """Add one optional exchange to a direct group reply; retain no conversational history here."""
    from .shared_exchange import lookup, request

    try:
        if ctx.extra.get("shared_moment_evidence_ids") or not request(runtime, ctx, persona):
            return
        moment = await runtime.store.arun(lambda: lookup(runtime, ctx, persona))
    except Exception:
        logging.getLogger(__name__).warning("Shared conversation unavailable", exc_info=True)
        return
    if moment is None:
        return
    ctx.add_block("shared_moment", moment.block)
    ctx.extra["shared_moment_evidence_ids"] = list(moment.evidence_ids)
    ctx.extra["shared_moment_event_id"] = moment.event_id
    ctx.extra["_memory_sources"] = sorted(set(ctx.extra.get("_memory_sources") or ()) | set(moment.members))
    if hasattr(ctx, "prefetch_valid"):
        previous = ctx.prefetch_valid
        identity = ctx.umo, ctx.group_id, ctx.persona_id, ctx.sender_id, ctx.trigger_text

        def current():
            return ((not previous or previous()) and not runtime.handle.disposed
                    and identity == (ctx.umo, ctx.group_id, ctx.persona_id, ctx.sender_id, ctx.trigger_text)
                    and lookup(runtime, ctx, persona) == moment)

        ctx.prefetch_valid = current


def shared_moments(store: Any, pid: str, umo: str, gid: str, allowed: Any, params: dict) -> dict:
    uid, text = str(params.get("member_id") or ""), plain(params.get("text"), 200)
    empty = {"ok": True, "items": []}
    if (not uid or uid == "bot" or not text or not group_scope(umo, gid) or not pid
            or (allowed and not allowed(umo, gid, sender_id=uid)) or _SENSITIVE.search(text) or _STOP.search(text)):
        return empty
    blocked = {row["member"] for row in store.fetchall("""
        SELECT member FROM chronicle_exclusions WHERE umo=?
        UNION SELECT target_id FROM privacy_hides WHERE umo=? AND target_type='member'
    """, (umo, umo))}
    if uid in blocked:
        return empty

    def available(meta):
        return (not revoked(meta) and not meta.get("social_learning_disabled") and EDIT_KEY not in meta
                and not meta.get("is_private") and meta.get("scope_kind") != "private"
                and not meta.get("multi_speaker_ambient") and not meta.get("shared_moment_evidence_ids")
                and not (blocked and blocked & contributors(uid, meta)))

    now = time.time()
    # A delivered answer with an explicit recipient and the matching user message is required.
    # Never associate adjacent turns or material belonging to a different speaker.
    pairs = store.fetchall(
        "SELECT timestamp,metadata_json FROM evidence WHERE persona_id=? AND umo=? AND group_id=? "
        "AND role='assistant' AND sender_id='bot' AND hidden=0 AND timestamp BETWEEN ? AND ? "
        "AND json_valid(metadata_json) AND json_extract(metadata_json,'$.trigger_sender_id')=? "
        "ORDER BY timestamp DESC,id DESC LIMIT 24", (pid, umo, gid, now-14*86400, now, uid))
    if not pairs:
        return empty
    refs = _visible(store, pid, umo, gid, allowed, participant=uid, include_identity=True)
    originals = {turn.id: turn for turn in store.get_evidence_by_ids(umo, [int(m["ref"].split(":")[1]) for m in refs])}
    messages = {}
    for m in refs:
        original = originals.get(int(m["ref"].split(":")[1]))
        if (original and original.persona_id == pid and original.group_id == gid and original.sender_id == uid
                and original.message_id and available(original.metadata)
                and (original.metadata.get("feedback_target") or {}).get("kind") != "other"):
            messages[original.message_id] = m
    evidence, styles, seen = [], {}, set()
    for pair in pairs:
        meta = store.loads_json(pair["metadata_json"])
        if not available(meta):
            continue
        mid = str(meta.get("trigger_msg_id") or "")
        turn = messages.get(mid)
        if (not turn or mid in seen or not (meta.get("is_direct") or meta.get("is_ongoing"))
                or not 0 <= pair["timestamp"]-turn["at"] <= 300
                or turn["text"] != plain(meta.get("trigger_text"), 145)):
            continue
        seen.add(mid)
        t = turn["text"]
        if _STOP.search(t):
            break
        if connects(text, [], t) and len(evidence) < 1:
            evidence.append({"ref": turn["ref"], "text": t[:70], "correction": bool(_REPAIR.search(t))})
        for pattern, style in ((_REPAIR, "之前有过澄清，先听清这回指什么"), (_LISTEN, "过去有时只想倾诉，先看这次的需要"),
                               (_SHARE, "交流过作品，能确认变化才谈具体差别"), (_DEBATE, "有过不同看法，可以保留分歧"),
                               (_RELAX, "彼此轻松接过话，不代表这回也想被打趣")):
            if pattern.search(t):
                days = styles.setdefault(style, set())
                days.add(int(turn["at"]//86400))
                break
    stable = [k for k, days in styles.items() if len(days) >= 2]
    return {"ok": True, "items": evidence, "style": stable[0] if stable else ""}
