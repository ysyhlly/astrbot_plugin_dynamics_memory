"""Group rollout, live source permissions and provenance for raw recall."""
from __future__ import annotations

import json

from chat_dynamics.sdk.growth import group_id as actual_group_id
from chat_dynamics.sdk.growth import group_scope

from ..store.chronicle_sources import revoked
from ..store.raw_sources import group_matches
from ..store.trait_sources import snapshot
from .preference_access import contributors, learnable
from .runtime_helpers import _clean_mentioned_ids, _parse_id_set


def _selected(groups, umo):
    return bool(groups and group_scope(umo) and _parse_id_set(groups) & {"*", umo, actual_group_id(umo)})


def raw_enabled(config, umo):
    return _selected(config.get("raw_memory_groups"), umo)


def lean_enabled(config, umo):
    return raw_enabled(config, umo) and _selected(config.get("lean_extraction_groups"), umo)


def scope_allowed(config, umo, group_id="", *, sender_id=""):
    clean_umo = str(umo or "").strip()
    eff_gid = str(group_id or "").strip() or (clean_umo.rsplit(":", 1)[-1].strip() if ":" in clean_umo else "")
    platform = clean_umo.split(":", 1)[0].strip() if ":" in clean_umo else ""
    sid = str(sender_id or "").strip()
    candidates = {x for x in (clean_umo, eff_gid, sid, f"{platform}:{sid}" if platform and sid else "") if x}
    if group_scope(clean_umo):
        candidates.add(actual_group_id(clean_umo))
    if candidates & _parse_id_set(config.get("access_control_disabled_ids")):
        return False
    return not config.get("access_control_whitelist_enabled") or bool(
        candidates & _parse_id_set(config.get("access_control_allowed_ids"))
    )


def source_allowed(hub, config, turn, *, store=None, depth=0, require_raw=True):
    """Apply current policy to historical rows as well as newly ingested messages."""
    meta = turn.metadata
    if (turn.hidden or not turn.sender_id or turn.role not in ("user", "assistant")
            or (require_raw and not raw_enabled(config, turn.umo)) or not group_matches(turn.umo, turn.group_id)
            or revoked(meta) or meta.get("is_private") or meta.get("peek_mode")
            or not scope_allowed(config, turn.umo, turn.group_id, sender_id=turn.sender_id)):
        return False
    mentions = _clean_mentioned_ids(meta.get("mentioned_ids"))
    authors = contributors(turn.sender_id, meta) | set(mentions)
    authors.difference_update({"bot", "self", str(meta.get("bot_id") or "")})
    if any(not scope_allowed(config, turn.umo, turn.group_id, sender_id=uid) for uid in authors):
        return False
    if not learnable(hub, turn.umo, turn.sender_id, {**meta, "_memory_sources": list(authors)}):
        return False
    if turn.role == "assistant" and meta.get("memory_injected_evidence_ids"):
        versions = meta.get("raw_source_versions")
        return bool(store and versions and depth < 8
                    and reply_dependencies(store, hub, config, turn, depth=depth) == versions)
    return True


def reply_dependencies(store, hub, config, turn, *, depth=0):
    """Recheck the exact parents of a quoted reply, rejecting cycles and stale sources."""
    from ..store.raw_index import current

    ids = turn.metadata.get("memory_injected_evidence_ids")
    if (not isinstance(ids, list) or not 0 < len(ids) <= 3
            or any(type(i) is not int or i <= 0 or i >= 2**63 for i in ids)):
        return {}
    parents = store.get_evidence_by_ids(turn.umo, ids)
    if len(parents) != len(ids) or any(p.persona_id != turn.persona_id for p in parents):
        return {}
    if not current(store, parents):
        return {}
    for parent in parents:
        if (turn.id and parent.id >= turn.id) or not source_allowed(hub, config, parent, store=store, depth=depth+1):
            return {}
    return snapshot(parents)


def index_space(signature):
    # The version also identifies the input format. It is currently the exact original text.
    return json.dumps(["raw-v1", *signature], separators=(",", ":"), ensure_ascii=False)


def raw_space(vector, provider_id=""):
    signature = getattr(vector, "space", None) or (provider_id, "", "sdk", len(vector))
    return index_space(signature)


def trigger_message_id(event):
    return str(getattr(getattr(event, "message_obj", None), "message_id", "")
               or getattr(event, "message_id", "") or "").strip()
