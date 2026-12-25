"""Read-only candidate feed for the Core autonomy loop (Memory side)."""

from __future__ import annotations

import time
from typing import Any

from .defaults import API_PREFIX
from .services.command_helpers import normalize_persona_id
from .services.cue_context import inspect_cue
from .services.preference_access import proactive_allowed
from .services.speaker_recall import is_group_umo
from .store.cue_sources import VISIBLE_CUE


def register_autonomy_candidates_api(handle: Any, store: Any, *, args: Any, as_int: Any,
                                     allowed: Any = None, config: dict | None = None) -> None:
    async def list_autonomy_candidates(params: dict[str, Any] | None = None, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        host_persona = str(q.get("persona_id", "") or "").strip()
        persona_id = normalize_persona_id(host_persona, config)
        limit = max(1, min(20, as_int(q.get("limit"), 8)))
        raw_id = q.get("cue_id")
        if "cue_id" in q and (type(raw_id) not in (int, str) or not str(raw_id).isascii() or not str(raw_id).isdigit()):
            return {"items": [], "umo": umo, "count": 0}
        cue_id = as_int(raw_id, 0)
        ref_now = time.time()

        def _query() -> list[dict[str, Any]]:
            if (config or {}).get("followup_queue_enabled") is False or (umo and not is_group_umo(umo)):
                return []
            if not 0 <= cue_id < 2**63 or ("cue_id" in q and not cue_id):
                return []
            sql = (
                "SELECT f.* FROM followup_cues f WHERE f.is_private = 0 AND f.status = 'pending' "
                f"AND f.due_at <= ? AND f.expires_at > ? AND {VISIBLE_CUE}"
            )
            sql_args: list[Any] = [ref_now, ref_now]
            if cue_id > 0:
                sql += " AND f.id = ?"
                sql_args.append(cue_id)
            if umo:
                sql += " AND f.umo = ?"
                sql_args.append(umo)
            sql += " AND (f.persona_id = '' OR f.persona_id = ?)"
            sql_args.append(persona_id)
            sql += " ORDER BY f.due_at ASC, f.id ASC LIMIT ? OFFSET ?"
            out: list[dict[str, Any]] = []
            for row, facts in _eligible(store, sql, sql_args, allowed, limit, ref_now, persona_id, getattr(handle, "hub", None)):
                out.append({
                    "cue_id": int(row.get("id") or 0), "umo": str(row.get("umo") or ""),
                    "persona_id": host_persona if row.get("persona_id") else "", "member_id": str(row.get("member_id") or ""),
                    "member_name": str(row.get("member_name") or ""), "category": str(row.get("category") or "event"),
                    "summary": str(row.get("summary") or "")[:300],
                    "source_ref": f"followup:{int(row.get('id') or 0)}",
                    "due_at": float(row.get("due_at") or 0.0), "expires_at": facts["valid_until"],
                    "event": facts,
                })
            return out

        items = await store.arun(_query)
        return {"items": items, "umo": umo, "count": len(items)}

    handle.register_api("GET", f"{API_PREFIX}/autonomy/candidates", list_autonomy_candidates,
                        summary="读取可用于自主表达的未完成话题候选（只读）")


def _eligible(store, sql, params, allowed, limit, now, persona_id, hub):
    """Filter inaccessible candidates before the caller's limit, without a full queue copy."""
    offset = 0
    while limit:
        rows = store.fetchall(sql, [*params, 50, offset])
        for row in rows:
            if not is_group_umo(row["umo"]):
                continue
            if not proactive_allowed(hub, store, row):
                continue
            if allowed is not None and not allowed(row["umo"], sender_id=row["member_id"]):
                continue
            facts = inspect_cue(store, row, now, proactive=True, persona_id=persona_id)
            if not facts:
                continue
            yield row, facts
            limit -= 1
            if not limit:
                return
        if len(rows) < 50:
            return
        offset += len(rows)
