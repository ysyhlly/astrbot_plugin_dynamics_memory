"""Bind a read-only digest to a routed core turn. Never offer quotes to the model."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import replace

from chat_dynamics.sdk.growth import group_scope

from .catchup import DENIED, natural_request, parse_command, summarize
from .command_helpers import (
    event_at_target,
    event_sender,
    event_umo,
    extract_after_cmd,
    normalize_persona_id,
    resolve_event_persona,
)

log = logging.getLogger(__name__)


async def _session(runtime, umo, gid):
    if not gid or not group_scope(umo, gid):
        return None
    try:
        session = await runtime.handle.panel.dispatch("GET", "/api/dynamics/core/session", umo=umo)
    except KeyError:
        return None
    if (session.get("umo") == umo and session.get("group_id") == gid and session.get("is_private") is False
            and session.get("takeover_enabled") is True and session.get("shadow_mode") is False
            and not session.get("cooldown_remaining")):
        return session
    return None


async def query(runtime, request, *, umo, gid, pid, sender, session=None):
    session = session or await _session(runtime, umo, gid)
    if not session or pid != normalize_persona_id(session.get("persona_id"), runtime.config):
        return DENIED
    recent = session.get("recent_nodes") or []
    try:
        graph = await runtime.handle.panel.dispatch("GET", "/api/dynamics/core/graph", umo=umo)
        if graph.get("umo") == umo and graph.get("group_id") == gid:
            recent = graph.get("nodes") or recent
    except KeyError:
        pass
    nodes = {n["msg_id"]: {k: n.get(k) for k in ("user_id", "timestamp", "topic_id", "reply_to_id")}
             for n in recent if n.get("msg_id") and not n.get("is_bot") and n.get("timestamp")}
    return await runtime.store.arun(lambda: summarize(
        runtime, request, umo=umo, gid=gid, pid=pid, sender=sender, nodes=nodes,
    ))


async def command(runtime, context, event, raw, *, timeline):
    umo, sender = event_umo(event), event_sender(event)[0]
    get_gid = getattr(event, "get_group_id", None)
    gid = str((get_gid() if callable(get_gid) else getattr(event, "group_id", "")) or "")
    if callable(getattr(event, "is_stopped", None)) and event.is_stopped():
        return None
    if event_at_target(event) or not sender or not runtime._is_umo_allowed(umo, gid, sender_id=sender):
        return None
    try:
        session = await _session(runtime, umo, gid)
        if not session:
            return None
        pid = await resolve_event_persona(context, event, {**runtime.config, "filtering_settings_use_persona_filtering": True})
        try:
            request = parse_command(extract_after_cmd(event, raw), timeline=timeline)
        except ValueError as exc:
            return str(exc)
        return await query(runtime, request, umo=umo, gid=gid, pid=pid, sender=sender, session=session)
    except Exception:
        log.warning("Group digest unavailable")
        return None


def addressed_request(ctx):
    extra = ctx.extra
    route = extra.get("routing") or {}
    if (not ctx.group_id or not ctx.sender_id or not group_scope(ctx.umo, ctx.group_id)
            or any(extra.get(k) for k in ("is_private", "multi_speaker_ambient", "image_attachments",
                                          "reply_image_attachments", "allow_ambient_skip", "_vision_ambient"))
            or len(extra.get("mentioned_ids") or []) > 1 or not route.get("bot_is_addressee") or len(route.get("addressee_ids") or []) > 1
            or not any(route.get(k) for k in ("explicit_mention", "vocative_mention", "explicit_reply_to_bot"))
            or (extra.get("reply_to_id") and not route.get("explicit_reply_to_bot"))):
        return None
    text = ctx.trigger_text.strip()
    if route.get("explicit_mention"):
        text = re.sub(r"^(?:@\S+\s+|\[At:[^\]]+\]\s*)", "", text)
    request = natural_request(text, route.get("topic_id", ""))
    if not request and route.get("vocative_mention"):
        parts = re.split(r"[，,、\s]+", text, maxsplit=1)
        if len(parts) == 2 and len(parts[0]) <= 10:
            request = natural_request(parts[1], route.get("topic_id", ""))
    return request


class CatchupBinding:
    def __init__(self, runtime):
        self.runtime = runtime
        self.pending = {}
        runtime.handle.use("finalize_reply_context", self.bind, priority=18)
        runtime.handle.use("after_reply_draft", self.finish, priority=95)

    def bind(self, ctx):
        request = addressed_request(ctx)
        if not request:
            return ctx
        event = ctx.extra.get("event")
        mid = str(ctx.extra.get("trigger_msg_id") or getattr(getattr(event, "message_obj", None), "message_id", "")
                  or getattr(event, "message_id", "") or "").strip()
        if event and ((event_umo(event) and event_umo(event) != ctx.umo)
                      or event_sender(event)[0] not in ("", ctx.sender_id) or event_at_target(event)):
            return ctx
        if not mid:
            ctx.add_block("catchup", "缺少消息编号，无法核对。仅提示群友用 /补课，不要推测结果。")
            return ctx
        request = replace(request, trigger_id=mid)
        if request.mode == "决定":
            route = ctx.extra["routing"]
            anchor = str(ctx.extra.get("reply_to_id") or "")
            if anchor or route.get("explicit_reply_to_bot"):
                topic = str(route.get("topic_id") or "")
                if topic == mid:
                    topic = ""
                request = replace(request, anchor_id=anchor, topic=topic or ("" if anchor else mid))
            elif request.topic == mid or (not request.topic and request.seconds == 3600):
                # The rules router assigns a fresh discussion the trigger's
                # own id. A missing old topic must never broaden the search.
                request = replace(request, seconds=3600, recent_choices=True)
        ctx.extra["suppress_optional_media"] = True
        ctx.extra["_local_catchup"] = True
        ctx.extra["no_learning"] = True
        ctx.add_block("catchup", "本轮由本地群记录核对。仅回复“我查一下群记录”，不要调用工具、补写事实或推测结果。")
        now = time.monotonic()
        self.pending = {k: v for k, v in self.pending.items() if v[0] > now}
        if len(self.pending) >= 256:
            self.pending.pop(next(iter(self.pending)))
        key = (ctx.umo, ctx.group_id, ctx.persona_id, mid)
        existing = self.pending.get(key)
        if existing and existing[1:] != (ctx.sender_id, request):
            self.pending[key] = (now + 180, "", None)
        else:
            self.pending[key] = (now + 180, ctx.sender_id, request)
        return ctx

    async def finish(self, draft):
        mid = str(draft.metadata.get("trigger_msg_id") or "")
        key = (draft.umo, draft.group_id, draft.persona_id, mid)
        entry = self.pending.pop(key, None)
        if not entry or draft.suppress or not draft.text.strip() or "[SKIP]" in draft.text.upper():
            return draft
        draft.text = DENIED
        draft.attachments.clear()
        expires, sender, request = entry
        if not sender or not request or expires <= time.monotonic():
            draft.suppress = True
            return draft
        session = await _session(self.runtime, draft.umo, draft.group_id)
        if not session or not self.runtime._is_umo_allowed(draft.umo, draft.group_id, sender_id=sender):
            draft.suppress = True
        else:
            pid = normalize_persona_id(draft.persona_id, self.runtime.config)
            draft.text = await query(self.runtime, request, umo=draft.umo, gid=draft.group_id, pid=pid, sender=sender, session=session)
        return draft
