"""Group Chronicle REST routes for dynamics_memory (split from api_extra.py to stay <= 600L)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from chat_dynamics.sdk import ExtensionHandle

from .api_write_guards import check_privacy, expectations, scope
from .defaults import API_PREFIX, CHRONICLE_EVENT_KINDS, CULTURE_KINDS
from .models import BiographyResult, ChronicleEvent, CultureEntry
from .services import ChronicleService
from .store import ChronicleStore, UnifiedMemoryStore
from .store.chronicle_sources import citations


def _citations(q: dict[str, Any]) -> list[int]:
    ids = q.get("evidence_ids")
    if ids is None:
        return []
    if not isinstance(ids, list):
        raise ValueError("'evidence_ids' must be a list.")
    # Preserve older clients that send decimal strings. Never drop an invalid
    # reference and accidentally turn a sourced item into an uncited one.
    return citations([int(i) if isinstance(i, str) and i.isascii() and i.isdigit() and len(i) <= 19 else i
                      for i in ids])


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "" or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def register_chronicle_api(
    handle: ExtensionHandle,
    store: UnifiedMemoryStore,
    chronicle_store: ChronicleStore,
    chronicle: ChronicleService,
    *,
    extract_args: Callable[..., dict[str, Any]],
    as_bool: Callable[[Any, bool], bool],
    as_int: Callable[[Any, int], int],
) -> None:
    """Register all Chronicle (events, volumes, biographies, culture, privacy, export) routes."""

    def _req_id(q: dict[str, Any], key: str) -> int:
        val = as_int(q.get(key), 0)
        if val <= 0:
            raise ValueError(f"{key} (>0) is required.")
        return val

    async def list_chronicle_events(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        items = await store.arun(
            lambda: chronicle_store.list_events(
                str(q.get("umo", "")).strip(),
                status=str(q.get("status", "admitted")).strip(),
                member_id=str(q.get("member_id", "")).strip(),
                limit=as_int(q.get("limit"), 100),
            )
        )
        return {"items": [e.to_dict() for e in items]}

    async def create_chronicle_event(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        title = str(q.get("title", "")).strip()[:80]
        detail = str(q.get("detail", "")).strip()[:1000]
        if not umo or not title or not detail:
            raise ValueError("'umo', 'title', and 'detail' are required.")
        kind = str(q.get("kind", "activity")).strip()
        if kind not in CHRONICLE_EVENT_KINDS:
            kind = "activity"
        raw_parts = q.get("participants") if isinstance(q.get("participants"), list) else []
        norm_parts: list[dict[str, Any]] = []
        for p in raw_parts:
            if isinstance(p, dict) and str(p.get("uid") or "").strip():
                norm_parts.append({"uid": str(p["uid"]).strip(), "role": max(1, min(3, as_int(p.get("role"), 1)))})
            elif isinstance(p, (str, int)) and not isinstance(p, bool) and str(p).strip():
                norm_parts.append({"uid": str(p).strip(), "role": 1})
        ev = ChronicleEvent(
            umo=umo,
            kind=kind,
            title=title,
            detail=detail,
            importance=max(1, min(3, as_int(q.get("importance"), 1))),
            positive=as_bool(q.get("positive"), True),
            risk=as_bool(q.get("risk"), False),
            corroborated=as_bool(q.get("corroborated"), True),
            participants=norm_parts,
            evidence_ids=_citations(q),
            status=str(q.get("status", "admitted")).strip() or "admitted",
        )
        saved = await store.arun(lambda: chronicle_store.add_event(ev))
        return {"event": saved.to_dict()}

    async def update_chronicle_event(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        event_id = _req_id(q, "event_id")
        imp = (
            max(1, min(3, as_int(q["importance"], 1)))
            if (q.get("importance") is not None and str(q.get("importance")).strip() != "")
            else None
        )
        pos = as_bool(q["positive"], True) if q.get("positive") is not None else None
        risk = as_bool(q["risk"], False) if q.get("risk") is not None else None
        corroborated = as_bool(q["corroborated"], False) if q.get("corroborated") is not None else None
        updated = await store.arun(
            lambda: chronicle_store.update_event(
                event_id, kind=q.get("kind"), title=q.get("title"), detail=q.get("detail"),
                importance=imp, positive=pos, risk=risk, corroborated=corroborated, status=q.get("status"),
            )
        )
        if updated is None:
            raise KeyError(f"Chronicle event {event_id} not found.")
        return {"event": updated.to_dict()}

    async def delete_chronicle_event(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        event_id = _req_id(extract_args(body=body, **kwargs), "event_id")
        return {"deleted": await store.arun(lambda: chronicle_store.delete_event(event_id)), "event_id": event_id}

    async def list_chronicle_volumes(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        vols = await store.arun(lambda: chronicle_store.list_volumes(str(q.get("umo", "")).strip(), limit=as_int(q.get("limit"), 20)))
        return {"items": [v.to_dict() for v in vols]}

    async def compile_volume(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        if not umo:
            raise ValueError("'umo' is required.")
        vol = await chronicle.compile_volume(
            umo, title=str(q.get("title", "")).strip(), since=_as_float(q.get("since"), 0.0),
            style=str(q.get("style", "official")).strip() or "official",
        )
        return {"volume": vol.to_dict()}

    async def update_volume(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        volume_id = _req_id(q, "volume_id")
        updated = await store.arun(
            lambda: chronicle_store.update_volume(
                volume_id, title=str(q["title"]) if q.get("title") is not None else None,
                content=str(q["content"]) if q.get("content") is not None else None,
                style=str(q["style"]) if q.get("style") is not None else None,
            )
        )
        if updated is None:
            raise KeyError(f"Chronicle volume {volume_id} not found.")
        return {"volume": updated.to_dict()}

    async def delete_volume(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        volume_id = _req_id(extract_args(body=body, **kwargs), "volume_id")
        return {"deleted": await store.arun(lambda: chronicle_store.delete_volume(volume_id)), "volume_id": volume_id}

    async def list_biographies(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        rows = await store.arun(lambda: chronicle_store.list_biographies(str(q.get("umo", "")).strip()))
        return {"items": rows}

    async def compile_biography(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        member_id = str(q.get("member_id", "")).strip()
        if not umo or not member_id:
            raise ValueError("'umo' and 'member_id' are required.")
        bio = await chronicle.compile_biography(
            umo,
            member_id,
            member_name=str(q.get("member_name", "")).strip(),
            style=str(q.get("style", "official")).strip() or "official",
            force=as_bool(q.get("force"), False),
        )
        return {"biography": bio.to_dict()}

    async def update_biography(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        member_id = str(q.get("member_id", "")).strip()
        content = str(q.get("content", "")).strip()
        if not umo or not member_id or not content:
            raise ValueError("'umo', 'member_id', and 'content' are required.")
        style = str(q.get("style", "official")).strip() or "official"
        key = "biography_id" if "biography_id" in q else "id"
        biography_id = _req_id(q, key) if key in q else None
        original_style = str(q.get("original_style") or "").strip()
        if "original_style" in q and not original_style:
            raise ValueError("请指定原传记文风。")
        updated_at = _as_float(q["updated_at"], -1) if "updated_at" in q else None
        rev = (as_int(q["privacy_revision"], -1) if "privacy_revision" in q
               else await store.arun(lambda: chronicle_store.privacy_revision(umo)))
        grade = await store.arun(lambda: chronicle.evaluate_member_tier(umo, member_id))
        bio = BiographyResult(
            umo=umo,
            member_id=member_id,
            member_name=str(q.get("member_name") or member_id).strip(),
            tier=str(q.get("tier") or grade["tier"]).strip(),
            points=int(grade["points"]),
            event_count=int(grade["event_count"]),
            span_days=float(grade["span_days"]),
            style=style,
            content=content[:3000],
            hidden=False,
            privacy_revision=rev,
        )
        saved = await store.arun(lambda: chronicle_store.edit_biography(
            bio, biography_id=biography_id, original_style=original_style, updated_at=updated_at,
        ))
        return {"biography": {**saved, "hidden": False}}

    async def list_culture(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        items = await store.arun(
            lambda: chronicle_store.list_culture(
                str(q.get("umo", "")).strip(),
                status=str(q.get("status", "approved")).strip(),
                kind=str(q.get("kind", "")).strip(),
                limit=as_int(q.get("limit"), 100),
            )
        )
        return {"items": [c.to_dict() for c in items]}

    async def create_culture(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        name = str(q.get("name", "")).strip()[:80]
        meaning = str(q.get("meaning", "")).strip()[:400]
        if not umo or not name or not meaning:
            raise ValueError("'umo', 'name', and 'meaning' are required.")
        kind = str(q.get("kind", "slang")).strip()
        if kind not in CULTURE_KINDS:
            kind = "slang"
        entry = CultureEntry(
            umo=umo,
            name=name,
            kind=kind,
            meaning=meaning,
            usage=str(q.get("usage", "")).strip()[:200],
            aliases=[str(a).strip() for a in (q.get("aliases") or []) if str(a).strip()][:10],
            subjects=[str(s).strip() for s in (q.get("subjects") or []) if str(s).strip()][:20],
            evidence_ids=_citations(q),
            risk=as_bool(q.get("risk"), False),
            status=str(q.get("status", "approved")).strip() or "approved",
        )
        saved = await store.arun(lambda: chronicle_store.upsert_culture(entry))
        return {"culture": saved.to_dict()}

    async def update_culture(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        culture_id = _req_id(q, "culture_id")
        raw_aliases = q.get("aliases")
        if raw_aliases is not None and not isinstance(raw_aliases, list):
            raise ValueError("'aliases' must be a list of strings.")
        raw_subjects = q.get("subjects")
        if raw_subjects is not None and not isinstance(raw_subjects, list):
            raise ValueError("'subjects' must be a list of strings.")
        risk_val = as_bool(q["risk"], False) if q.get("risk") is not None else None
        updated = await store.arun(
            lambda: chronicle_store.update_culture(
                culture_id, name=q.get("name"), kind=q.get("kind"), meaning=q.get("meaning"), usage=q.get("usage"),
                aliases=raw_aliases, subjects=raw_subjects, risk=risk_val, status=q.get("status"),
            )
        )
        if updated is None:
            raise KeyError(f"Culture entry {culture_id} not found.")
        return {"culture": updated.to_dict()}

    async def delete_culture(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        culture_id = _req_id(extract_args(body=body, **kwargs), "culture_id")
        return {"deleted": await store.arun(lambda: chronicle_store.delete_culture(culture_id)), "culture_id": culture_id}

    async def list_privacy(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        umo = str(q.get("umo", "")).strip()

        def _snapshot():
            with store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN")
                items = chronicle_store.list_privacy_hides(umo)
                rev = chronicle_store.privacy_revision(umo) if umo else 0
                return {"umo": umo, "privacy_revision": rev, "items": items}

        return await store.arun(_snapshot)

    async def update_privacy(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = scope(q.get("umo"))
        guard = expectations(q, minimum=0)
        target_type = str(q.get("target_type", "")).strip()
        target_id = str(q.get("target_id") or "").strip()
        if not umo or not target_type or not target_id:
            raise ValueError("'umo', 'target_type', and 'target_id' are required.")
        hidden = as_bool(q.get("hidden"), True)

        def _write():
            with store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                if "expected_revision" in guard:
                    check_privacy(conn, chronicle_store, umo, target_type, target_id, hidden, guard["expected_revision"])
                if hidden:
                    return chronicle.hide_privacy_target(
                        umo, target_type, target_id, actor=str(q.get("actor", "admin")), note=str(q.get("note", ""))
                    )
                return chronicle.unhide_privacy_target(umo, target_type, target_id)

        return await store.arun(_write)

    async def export_chronicle(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        umo = str(q.get("umo", "")).strip()
        kind = str(q.get("kind", "volume")).strip().lower()
        target_id = str(q.get("id", "")).strip()
        if kind not in {"volume", "biography"}:
            raise ValueError("kind must be 'volume' or 'biography'.")

        def _build() -> dict[str, Any]:
            if kind == "volume":
                vol = chronicle_store.get_volume(as_int(target_id, 0)) if target_id.isdigit() else None
                if vol is not None and umo and vol.umo != umo:
                    vol = None
                if vol is None:
                    vols = chronicle_store.list_volumes(umo, limit=1)
                    vol = vols[0] if vols else None
                if vol is None:
                    raise KeyError("Chronicle volume not found.")
                md = (
                    f"# {vol.title}\n\n"
                    f"> 卷号：第 {vol.volume_no} 卷 · 文风：{vol.style} · 收录事件：{len(vol.event_ids)} 件\n\n"
                    f"{vol.content}\n"
                )
                return {
                    "filename": f"chronicle_volume_{vol.volume_no}.md",
                    "markdown": md,
                    "kind": "volume",
                    "id": vol.id,
                    "title": vol.title,
                }

            member_q = str(q.get("member_id", "")).strip()
            style_q = str(q.get("style", "")).strip()

            def _fetch_bio_by_member(mid_val: str) -> dict[str, Any] | None:
                cl = ["member_id = ?"]
                ps: list[Any] = [mid_val]
                if umo:
                    cl.append("umo = ?")
                    ps.append(umo)
                if style_q:
                    cl.append("style = ?")
                    ps.append(style_q)
                return store.fetchone(
                    f"SELECT * FROM chronicle_biographies WHERE {' AND '.join(cl)} ORDER BY updated_at DESC LIMIT 1",
                    ps,
                )

            row = _fetch_bio_by_member(member_q) if member_q else None
            if row is None and target_id:
                if target_id.isdigit():
                    cl, ps = ["id = ?"], [int(target_id)]
                    if umo:
                        cl.append("umo = ?")
                        ps.append(umo)
                    if style_q:
                        cl.append("style = ?")
                        ps.append(style_q)
                    row = store.fetchone(f"SELECT * FROM chronicle_biographies WHERE {' AND '.join(cl)}", ps)
                if row is None:
                    row = _fetch_bio_by_member(target_id)
            if row is None:
                bios = chronicle_store.list_biographies(umo)
                row = bios[0] if bios else None
            if row is None:
                raise KeyError("Chronicle biography not found.")
            row_umo, m_id = str(row["umo"]), str(row["member_id"])
            if not chronicle_store.biography_visible(row_umo, m_id, row["privacy_revision"]):
                raise KeyError("Chronicle biography is hidden.")
            m_name, tier = str(row["member_name"] or m_id), str(row["tier"])
            md = (
                f"# {m_name} · {tier}\n\n"
                f"> 成员：{m_id} · 贡献分：{row['points']} · 正式事件：{row['event_count']} 件 · 跨度：{row['span_days']} 天\n\n"
                f"{row['content']}\n"
            )
            return {
                "filename": f"biography_{m_id}.md",
                "markdown": md,
                "kind": "biography",
                "id": int(row["id"]),
                "title": f"{m_name} · {tier}",
            }

        return await store.arun(_build)

    routes = (
        ("GET", f"{API_PREFIX}/chronicle/events", list_chronicle_events, "查询群史记事件列表"),
        ("POST", f"{API_PREFIX}/chronicle/events/create", create_chronicle_event, "手动登记群史事件"),
        ("POST", f"{API_PREFIX}/chronicle/events/update", update_chronicle_event, "编辑、收录、驳回或归档群史事件"),
        ("POST", f"{API_PREFIX}/chronicle/events/delete", delete_chronicle_event, "删除群史事件"),
        ("GET", f"{API_PREFIX}/chronicle/volumes", list_chronicle_volumes, "查询已编纂群史卷宗"),
        ("POST", f"{API_PREFIX}/chronicle/volumes/compile", compile_volume, "编纂新的群史卷宗"),
        ("POST", f"{API_PREFIX}/chronicle/volumes/update", update_volume, "编辑群史卷宗标题与正文"),
        ("POST", f"{API_PREFIX}/chronicle/volumes/delete", delete_volume, "删除群史卷宗"),
        ("GET", f"{API_PREFIX}/chronicle/biographies", list_biographies, "查询已缓存成员传记"),
        ("POST", f"{API_PREFIX}/chronicle/biographies/compile", compile_biography, "编纂成员传记（小记/小传/列传）"),
        ("POST", f"{API_PREFIX}/chronicle/biographies/update", update_biography, "编辑保存成员传记正文"),
        ("GET", f"{API_PREFIX}/chronicle/export", export_chronicle, "导出群史卷宗或成员传记为 Markdown"),
        ("GET", f"{API_PREFIX}/chronicle/culture", list_culture, "查询群文化与梗词典"),
        ("POST", f"{API_PREFIX}/chronicle/culture/create", create_culture, "新增群文化或黑话词条"),
        ("POST", f"{API_PREFIX}/chronicle/culture/update", update_culture, "编辑、通过或驳回群文化词条"),
        ("POST", f"{API_PREFIX}/chronicle/culture/delete", delete_culture, "删除群文化词条"),
        ("GET", f"{API_PREFIX}/chronicle/privacy", list_privacy, "查询隐私隐藏名单"),
        ("POST", f"{API_PREFIX}/chronicle/privacy", update_privacy, "即时隐藏或恢复群史隐私对象"),
    )
    for method, path, fn, summary in routes:
        handle.register_api(method, path, fn, summary=summary)
