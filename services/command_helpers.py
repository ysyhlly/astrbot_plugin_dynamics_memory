"""AstrBot host shims, event extractors, and persona helpers for dynamics_memory commands."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from ..defaults import DEFAULT_CONFIG, PLUGIN_ID

try:
    from astrbot.api.event import AstrMessageEvent, filter  # type: ignore[import-not-found]
    from astrbot.api.star import Context, Star, StarTools, register  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - test/headless runtime without AstrBot
    AstrMessageEvent = Any  # type: ignore[misc,assignment]
    Context = Any  # type: ignore[misc,assignment]
    StarTools = None  # type: ignore[assignment]

    class Star:  # type: ignore[no-redef]
        def __init__(self, context: Any = None) -> None:
            self.context = context

    class _FallbackFilter:
        class PermissionType:
            ADMIN = "admin"

        class EventMessageType:
            ALL = "all"

        command = staticmethod(lambda *_a, **_kw: (lambda fn: fn))
        llm_tool = staticmethod(lambda *_a, **_kw: (lambda fn: fn))
        permission_type = staticmethod(lambda *_a, **_kw: (lambda fn: fn))
        event_message_type = staticmethod(lambda *_a, **_kw: (lambda fn: fn))

    filter = _FallbackFilter()  # type: ignore[assignment]

    def register(*_args: Any, **_kwargs: Any) -> Any:  # type: ignore[no-redef]
        return lambda cls: cls


ASTRBOT_PLUGIN_NAME = "astrbot_plugin_dynamics_memory"

_STYLE_ALIASES: dict[str, str] = {
    "official": "official", "正史": "official",
    "gossip": "gossip", "八卦": "gossip",
    "classical": "classical", "文言": "classical",
}


def resolve_db_path(
    config: dict[str, Any], data_dir: str | Path | None = None, *, star_tools: Any = None
) -> Path:
    tools = star_tools if star_tools is not None else StarTools
    base = Path(data_dir) if data_dir is not None else (
        Path(tools.get_data_dir(ASTRBOT_PLUGIN_NAME))
        if tools is not None
        else Path.cwd() / "data" / PLUGIN_ID
    )
    base.mkdir(parents=True, exist_ok=True)
    return base / str(config.get("db_filename", DEFAULT_CONFIG["db_filename"]))


def parse_chronicle_style(raw: str) -> str:
    return _STYLE_ALIASES.get(str(raw or "").strip().lower(), "")


def extract_after_cmd(event: Any, fallback: str = "") -> str:
    """Extract the full trailing argument text after the command token so multi-word queries aren't truncated."""
    raw = str(getattr(event, "message_str", "") or "").strip()
    if raw:
        parts = raw.split(None, 1)
        if len(parts) > 1:
            return parts[1].strip()
    return str(fallback or "").strip()


def event_umo(event: Any) -> str:
    return str(getattr(event, "unified_msg_origin", "") or "")


def event_sender(event: Any) -> tuple[str, str]:
    sid_fn, name_fn = getattr(event, "get_sender_id", None), getattr(event, "get_sender_name", None)
    sid = str(sid_fn() if callable(sid_fn) else getattr(event, "sender_id", "") or "")
    sname = str(name_fn() if callable(name_fn) else getattr(event, "sender_name", "") or sid)
    return sid, sname


def event_is_admin(event: Any) -> bool:
    if callable(fn := getattr(event, "is_admin", None)):
        return bool(fn())
    return str(getattr(event, "role", "admin")).lower() == "admin" if hasattr(event, "role") else True


def event_at_target(event: Any) -> str:
    msg_obj = getattr(event, "message_obj", None)
    get_self = getattr(event, "get_self_id", None)
    bot_id = str(getattr(msg_obj, "self_id", "") or (get_self() if callable(get_self) else "") or "").strip()
    for seg in getattr(msg_obj, "message", None) or ():
        if type(seg).__name__.lower() == "at" and (
            uid := str(getattr(seg, "qq", "") or getattr(seg, "target_id", "") or "").strip()
        ) and uid not in {"all", bot_id}:
            return uid
    return ""


def suppress_llm(event: Any) -> None:
    if callable(fn := getattr(event, "should_call_llm", None)):
        fn(True)
    elif hasattr(event, "call_llm"):
        event.call_llm = True


def stop_event(event: Any) -> None:
    suppress_llm(event)
    if callable(stop := getattr(event, "stop_event", None)):
        stop()


def cmd_plain(event: Any, text: str) -> Any:
    suppress_llm(event)
    return event.plain_result(text)


def build_image_chain(event: Any, image_path: str, caption: str) -> Any:
    suppress_llm(event)
    try:
        from astrbot.api.message_components import Image, Plain  # type: ignore[import-not-found]
        return event.chain_result([Image.fromFileSystem(image_path), Plain(f"\n{caption}")])
    except Exception:
        return event.plain_result(f"{caption}\n[图片: {image_path}]")


def check_tool_access_denied(runtime: Any, event: Any) -> dict[str, Any] | None:
    umo = event_umo(event)
    sid, _ = event_sender(event)
    gid = str(getattr(event, "group_id", "") or "")
    if not gid and callable(get_gid := getattr(event, "get_group_id", None)):
        try:
            gid = str(get_gid() or "")
        except Exception:
            gid = ""
    if umo and not runtime._is_umo_allowed(umo, gid, sender_id=sid):
        return {"ok": False, "error": "当前会话或成员未在记忆访问控制允许范围内。"}
    return None


def _parse_persona_aliases(raw: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            ks, vs = str(k or "").strip(), str(v or "").strip()
            if ks and vs:
                out[ks] = vs
        return out
    for chunk in str(raw or "").replace("，", ",").replace("\n", ",").split(","):
        if "=" in chunk:
            k, v = chunk.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


async def _maybe_await(val: Any) -> Any:
    return await val if inspect.isawaitable(val) else val


def normalize_persona_id(persona_id: Any, config: dict[str, Any] | None = None) -> str:
    """Normalize persona_id by stripping AstrBot's `[%None]` sentinel and applying configured aliases."""
    pid = str(persona_id or "").strip()
    if not pid or pid == "[%None]":
        return ""
    if config:
        aliases = _parse_persona_aliases(config.get("filtering_settings_persona_aliases"))
        pid = aliases.get(pid, pid)
    return pid


def _is_valid_host_persona(persona_mgr: Any, pid: str) -> bool:
    if not pid or pid == "[%None]":
        return False
    if persona_mgr is None:
        return True
    if callable(getter := getattr(persona_mgr, "get_persona_v3_by_id", None)):
        try:
            return getter(pid) is not None
        except Exception:
            pass
    v3_list = getattr(persona_mgr, "personas_v3", None)
    if isinstance(v3_list, list) and v3_list:
        return any(isinstance(p, dict) and str(p.get("name") or "") == pid for p in v3_list)
    p_list = getattr(persona_mgr, "personas", None)
    if isinstance(p_list, list) and p_list:
        return any(str(getattr(p, "persona_id", "") or "") == pid for p in p_list)
    return True


async def resolve_event_persona(context: Any, event: Any, config: dict[str, Any]) -> str:
    """Resolve active persona_id from AstrBot conversation/persona managers (fallback to event attributes)."""
    if not config.get("filtering_settings_use_persona_filtering", True):
        return ""
    pid = next((v for a in ("persona_id", "active_persona_id") if (v := str(getattr(event, a, "") or "").strip())), "")
    if pid == "[%None]":
        pid = ""
    umo = str(getattr(event, "unified_msg_origin", "") or "").strip()
    if not pid and context is not None:
        persona_mgr = getattr(context, "persona_manager", None)
        conv_mgr = getattr(context, "conversation_manager", None)
        if conv_mgr is not None and umo:
            try:
                get_cid = getattr(conv_mgr, "get_curr_conversation_id", None)
                get_conv = getattr(conv_mgr, "get_conversation", None)
                if callable(get_cid) and callable(get_conv):
                    cid = await _maybe_await(get_cid(umo))
                    if cid:
                        conv = await _maybe_await(get_conv(umo, cid))
                        if conv is not None:
                            cand = str(getattr(conv, "persona_id", "") or "").strip()
                            if _is_valid_host_persona(persona_mgr, cand):
                                pid = cand
            except Exception:
                pass
        if not pid and persona_mgr is not None:
            try:
                if callable(get_def := getattr(persona_mgr, "get_default_persona_v3", None)):
                    dp = await _maybe_await(get_def(umo=umo))
                    if isinstance(dp, dict):
                        pid = str(dp.get("name") or dp.get("persona_id") or "").strip()
            except Exception:
                pass
        if not pid:
            prov_mgr = getattr(context, "provider_manager", None)
            sel = getattr(prov_mgr, "selected_default_persona", None)
            if isinstance(sel, dict):
                pid = str(sel.get("name") or sel.get("persona_id") or "").strip()
    return normalize_persona_id(pid, config)


async def recall_arguments(context, event, config):
    from .memory_mode import raw_enabled, trigger_message_id

    if not raw_enabled(config, event_umo(event)):
        return {"persona_id": await resolve_event_persona(context, event, config)}
    persona = await resolve_event_persona(context, event, {**config, "filtering_settings_use_persona_filtering": True})
    return {"persona_id": persona if config.get("filtering_settings_use_persona_filtering", True) else "",
            "raw_persona_id": persona, "trigger_id": trigger_message_id(event)}
