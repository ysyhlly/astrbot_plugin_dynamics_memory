"""Only an authenticated speaker can confirm an exact source for their own record."""

from __future__ import annotations

import re
import weakref

from ..store.source_checks import confirm_own
from .command_helpers import event_sender, event_umo, extract_after_cmd, resolve_event_persona
from .preference_access import get_preferences
from .speaker_recall import resolve_recall_umos


def capture(runtime, umo, persona):
    scopes = resolve_recall_umos(umo, persona_id=persona, config=runtime.config)
    reference = weakref.ref(runtime)
    baseline = runtime.store.get_privacy_revision(scopes)

    def current():
        rt = reference()
        return bool(rt and not rt.handle.disposed and rt.store.get_privacy_revision(scopes) == baseline)

    return current


def bind_originals(runtime, ctx, persona, hits, ids, guard):
    """Carry only rendered original IDs to delivery and recheck membership after budget waits."""
    from .raw_recall import is_raw, revalidate

    selected = [h for h in hits if h.memory_id in ctx.extra["memory_injected_ids"]
                or (is_raw(h) and h.evidence_ids[0] in ids)]
    owners = {e["sender_id"] for h in selected for e in h.evidence if e.get("sender_id")}
    ctx.extra["memory_injected_evidence_ids"] = ids
    ctx.extra["_memory_sources"] = sorted(owners.union(ctx.extra.get("_memory_sources", ())))
    room, sender = ctx.umo, ctx.sender_id
    reference = weakref.ref(runtime)

    def current():
        rt = reference()
        if not rt or not guard():
            return False
        revision = rt.store.get_privacy_revision(room)
        return revalidate(rt.recall_service, room, persona, sender, selected, revision) and guard()

    ctx.memory_valid = current


async def confirm(plugin, event, query):
    raw = extract_after_cmd(event, query)
    match = re.fullmatch(r"#?([1-9][0-9]{0,17})\s+#?([1-9][0-9]{0,17})", raw)
    if not match:
        return "用法：/确认记忆 记忆编号 本人证据编号。仅限当前会话和角色中有明确本人依据的条目。"
    mid, eid = map(int, match.groups())
    umo, member = event_umo(event), event_sender(event)[0]
    persona = await resolve_event_persona(plugin.context, event, plugin.config)
    rt = plugin.runtime

    def check():
        return (member not in {"", "None", "bot", "system"} and rt._is_umo_allowed(umo, sender_id=member)
                and get_preferences(umo, member, hub=rt.handle.hub)["remember"] is True
                and confirm_own(rt.store, umo, persona, member, mid, eid))

    if await rt.store.arun(check):
        return f"已确认本会话记忆 #{mid} 的本人来源。"
    return "无法核实为当前会话和角色下的本人来源，未更改记忆。"
