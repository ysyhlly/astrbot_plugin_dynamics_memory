"""Manage local overrides separately from the Core's live model selections."""
from __future__ import annotations

from typing import Any

from .defaults import DIFF_VERSION, DIFF_VERSION_KEY, migrate_memory_overrides, normalize_memory_overrides


def config_handlers(handle, store, base, configs, args, as_bool, manager, schema, validate):
    _base_cfg = base

    def activate(values):
        for cfg in configs:
            if isinstance(cfg, dict):
                cfg.update(values)

    routes = getattr(getattr(handle, "hub", None), "model_routes", None)
    def indexed():
        return store.fetchone("SELECT 1 FROM memories WHERE embedding IS NOT NULL LIMIT 1")

    binding = routes.bind(handle, lambda: configs[0], activate, indexed) if routes is not None else None

    async def get_config(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        _ = args(params, **kwargs)
        mgr = manager()
        saved = await store.arun(lambda: store.get_setting("plugin_config", {}) or {})
        migrated, was_migrated = migrate_memory_overrides(mgr, _base_cfg, saved)
        if was_migrated:
            await store.arun(lambda: store.set_setting("plugin_config", migrated))
        current = normalize_memory_overrides(mgr, _base_cfg, migrated)
        if binding:
            current = binding.effective(current)
        return {**mgr.to_api_payload(current), "schema": schema()}

    async def update_config(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(body=body, **kwargs)
        mgr = manager()
        saved = await store.arun(lambda: store.get_setting("plugin_config", {}) or {})
        saved_overrides, _ = migrate_memory_overrides(mgr, _base_cfg, saved)
        current = normalize_memory_overrides(mgr, _base_cfg, saved_overrides)
        defs = mgr.defaults()
        if as_bool(q.get("reset"), False):
            gid = str(q.get("group_id") or "").strip() or None
            if binding:
                binding.protect({}, reset_keys=(it["key"] for g in mgr.groups if not gid or g["id"] == gid for it in g["items"]))
            new_cfg = mgr.reset_group(current, gid)
            if not gid:
                new_overrides: dict[str, Any] = {DIFF_VERSION_KEY: DIFF_VERSION}
                for k in mgr.items_by_key:
                    if new_cfg.get(k) != _base_cfg.get(k, defs.get(k)):
                        new_overrides[k] = new_cfg[k]
            else:
                grp_keys = {it["key"] for g in mgr.groups if g["id"] == gid for it in g["items"]}
                new_overrides = {k: v for k, v in saved_overrides.items() if k not in grp_keys}
                new_overrides[DIFF_VERSION_KEY] = DIFF_VERSION
                for k in grp_keys:
                    if new_cfg.get(k) != _base_cfg.get(k, defs.get(k)):
                        new_overrides[k] = new_cfg[k]
        else:
            raw_updates = dict(q.get("config") if isinstance(q.get("config"), dict) else q)
            if binding:
                raw_updates = binding.protect(raw_updates)
            clear_keys: set[str] = set()
            for k in list(raw_updates.keys()):
                if k.endswith("__clear"):
                    if as_bool(raw_updates.pop(k), False):
                        clear_keys.add(k[:-7])
            validate(raw_updates, mgr)
            new_cfg = mgr.merge_patch(current, raw_updates)
            for ck in clear_keys:
                if ck in mgr.items_by_key:
                    new_cfg[ck] = ""
            window = {"followup_min_delay_hours", "followup_ttl_hours"}
            if window.intersection(clear_keys) or (
                window.intersection(raw_updates) and new_cfg["followup_ttl_hours"] < new_cfg["followup_min_delay_hours"] + 1
            ):
                raise ValueError("回访线索有效期须比生效延迟至少长 1 小时。请同时检查两项设置。")
            # Persist only explicitly modified diff keys against AstrBot base_config
            new_overrides = dict(saved_overrides)
            new_overrides[DIFF_VERSION_KEY] = DIFF_VERSION
            for k in (*raw_updates.keys(), *clear_keys):
                if k not in mgr.items_by_key:
                    continue
                if new_cfg[k] == _base_cfg.get(k, defs.get(k)):
                    new_overrides.pop(k, None)
                else:
                    new_overrides[k] = new_cfg[k]
        await store.arun(lambda: store.set_setting("plugin_config", new_overrides))
        if binding:
            new_cfg = binding.effective(new_cfg)
        activate(new_cfg)
        return {**mgr.to_api_payload(new_cfg), "schema": schema()}

    return get_config, update_config
