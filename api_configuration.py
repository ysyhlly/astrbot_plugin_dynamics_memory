"""Manage local overrides separately from the Core's live model selections."""
from __future__ import annotations

from threading import Lock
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
        return (store.fetchone("SELECT 1 FROM memories WHERE embedding IS NOT NULL LIMIT 1")
                or store.fetchone("SELECT 1 FROM raw_vectors LIMIT 1"))

    binding = routes.bind(handle, lambda: configs[0], activate, indexed) if routes is not None else None

    lock = Lock()

    def ordered_access(q=None):
        with lock:
            return access(q)

    def load(mgr):
        saved = store.get_setting("plugin_config", {}) or {}
        migrated, changed = migrate_memory_overrides(mgr, _base_cfg, saved)
        if changed:
            store.set_setting("plugin_config", migrated)
        return migrated

    def access(q=None):
        mgr = manager()
        with store.transaction() as db:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            saved = load(mgr)
            revision = store.get_setting("config_revision", 0)
            if q is None:
                current = normalize_memory_overrides(mgr, _base_cfg, saved)
            else:
                expected = q.get("expected_revision", revision)
                field_bases = q.get("expected_field_revisions", {})
                versions = store.get_setting("config_field_revisions", {})
                current, new_overrides, touched = merge(mgr, saved, q)
                if (type(expected) is not int or not 0 <= expected <= revision
                        or not isinstance(field_bases, dict)
                        or any(type(v) is not int or not 0 <= v <= expected for v in field_bases.values())
                        or any(versions.get(k, 0) > field_bases.get(k, expected) for k in touched)):
                    raise ValueError("记忆配置已更新，请刷新后重新核对更改。")
                if new_overrides != saved:
                    revision += 1
                    versions.update({k: revision for k in touched if new_overrides.get(k) != saved.get(k)})
                    store.set_setting("plugin_config", new_overrides)
                    store.set_setting("config_revision", revision)
                    store.set_setting("config_field_revisions", versions)
        # A cancelled HTTP request must not interrupt activation after a successful commit.
        if binding:
            current = binding.effective(current)
        if q is not None:
            activate(current)
        return {**mgr.to_api_payload(current), "schema": schema(), "config_revision": revision}

    async def get_config(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        return await store.arun(ordered_access)

    async def update_config(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(body=body, **kwargs)
        return await store.arun(lambda: ordered_access(q))

    def merge(mgr, saved, q):
        saved_overrides = saved
        current = normalize_memory_overrides(mgr, _base_cfg, saved_overrides)
        defs = mgr.defaults()
        if as_bool(q.get("reset"), False):
            gid = str(q.get("group_id") or "").strip() or None
            if binding:
                binding.protect({}, reset_keys=(it["key"] for g in mgr.groups if not gid or g["id"] == gid for it in g["items"]))
            new_cfg = mgr.reset_group(current, gid)
            if not gid:
                touched = set(mgr.items_by_key)
                new_overrides: dict[str, Any] = {DIFF_VERSION_KEY: DIFF_VERSION}
                for k in mgr.items_by_key:
                    if new_cfg.get(k) != _base_cfg.get(k, defs.get(k)):
                        new_overrides[k] = new_cfg[k]
            else:
                grp_keys = {it["key"] for g in mgr.groups if g["id"] == gid for it in g["items"]}
                touched = grp_keys
                new_overrides = {k: v for k, v in saved_overrides.items() if k not in grp_keys}
                new_overrides[DIFF_VERSION_KEY] = DIFF_VERSION
                for k in grp_keys:
                    if new_cfg.get(k) != _base_cfg.get(k, defs.get(k)):
                        new_overrides[k] = new_cfg[k]
        else:
            raw_updates = dict(q.get("config") if isinstance(q.get("config"), dict) else q)
            raw_updates.pop("expected_revision", None)
            raw_updates.pop("expected_field_revisions", None)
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
            touched = (raw_updates.keys() | clear_keys) & mgr.items_by_key.keys()
            for k in touched:
                if new_cfg[k] == _base_cfg.get(k, defs.get(k)):
                    new_overrides.pop(k, None)
                else:
                    new_overrides[k] = new_cfg[k]
        return new_cfg, new_overrides, touched

    return get_config, update_config
