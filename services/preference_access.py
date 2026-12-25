"""Use the SDK preferences when available, including hosts with a two-argument getter."""

from __future__ import annotations

import inspect
from functools import lru_cache


@lru_cache(maxsize=8)
def _takes_hub(getter):
    return "hub" in inspect.signature(getter).parameters


def _sdk():
    try:
        import chat_dynamics.sdk.member_preferences as sdk
    except ModuleNotFoundError as exc:
        if exc.name != "chat_dynamics.sdk.member_preferences":
            raise
        return None
    return sdk


def get_preferences(umo, uid, *, hub):
    sdk = _sdk()
    if sdk is None:
        return {"remember": True, "chronicle": True, "proactive": True}
    getter = sdk.get_preferences
    values = getter(umo, uid, hub=hub) if _takes_hub(getter) else getter(umo, uid)
    return {"remember": True, "chronicle": True, "proactive": True, **values}


def bind_controls(runtime):
    if hasattr(_sdk(), "bind_chronicle"):
        from .member_controls import bind
        bind(runtime)


def contributors(sender, meta):
    """Collect structured attribution only, including both legacy and canonical quotes."""
    ids = {str(sender or "").strip()}
    if not isinstance(meta, dict):
        return ids - {""}
    for key in ("reply_sender_id", "reply_to_sender_id", "quoted_author_id", "trigger_sender_id",
                "sender_id", "user_id"):
        ids.add(str(meta.get(key) or "").strip())
    for key in ("speaker_ids", "source_sender_ids", "participant_ids", "_memory_sources"):
        if isinstance(values := meta.get(key), (list, tuple, set)):
            ids.update(str(v).strip() for v in values)
    for key in ("rl_rollout", "_rl_rollout", "quote", "reply", "metadata"):
        if isinstance(nested := meta.get(key), dict):
            ids.update(contributors("", nested))
    if isinstance(rows := meta.get("history"), (list, tuple)):
        for row in rows:
            if isinstance(row, dict):
                ids.update(contributors("", row))
    return ids - {""}


def learnable(hub, umo, sender, meta):
    if (meta.get("reply_to_id") or meta.get("reply_text") or meta.get("reply_to_text")) and not any(
        meta.get(k) for k in ("reply_sender_id", "reply_to_sender_id", "quoted_author_id", "reply_to_bot")
    ):
        blocked = getattr(_sdk(), "excluded_users", None)
        if blocked and blocked(umo, hub=hub):
            return False
    return not meta.get("no_learning") and all(
        get_preferences(umo, uid, hub=hub)["remember"] is True for uid in contributors(sender, meta)
    )


def prepare_context(hub, ctx):
    ctx.extra["_memory_sources"] = sorted(contributors(ctx.sender_id, {"history": ctx.history}))
    if not learnable(hub, ctx.umo, ctx.sender_id, ctx.extra):
        ctx.extra["no_learning"] = True
        return False
    return True


def tool_allowed(hub, umo, sender, event):
    if not umo or not sender or sender == "None":
        return False
    registry = getattr(hub, "_turn_staging", None)
    turn = registry.resolve(umo) if registry else None
    extra = (turn.ctx_extra or {}) if turn else {}
    meta = dict(getattr(event, "metadata", None) or {})
    for component in getattr(getattr(event, "message_obj", None), "message", None) or ():
        if type(component).__name__.lower() == "reply":
            meta.setdefault("source_sender_ids", [])
            meta["source_sender_ids"] = [*meta["source_sender_ids"], getattr(component, "sender_id", "")]
    return learnable(hub, umo, sender, meta) and learnable(hub, umo, sender, extra)


def proactive_allowed(hub, store, row):
    umo = row["umo"]
    members = {row["member_id"]}
    ids = store.loads_json(row["source_evidence_ids_json"], [])
    if not isinstance(ids, list) or len(ids) > 128 or any(type(i) is not int or not 0 < i < 2**63 for i in ids):
        return False
    if ids:
        for turn in store.get_evidence_by_ids(umo, ids):
            members.update(contributors(turn.sender_id, turn.metadata))
    for uid in members:
        pref = get_preferences(umo, uid, hub=hub)
        if pref["remember"] is not True or pref["proactive"] is not True:
            return False
    return True
