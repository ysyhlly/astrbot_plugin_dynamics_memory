"""REST handlers for M5 persona growth (stances / reflections / reviewed revisions)."""

from __future__ import annotations

import asyncio
from typing import Any

from chat_dynamics.sdk.growth import SCHEDULER_RECEIPT

from .defaults import API_PREFIX
from .services import persona_growth as pg
from .services import scoped_opinions
from .services.command_helpers import normalize_persona_id
from .services.growth_sources import anchored, observations


def register_persona_growth_api(handle: Any, store: Any, *, args: Any, allowed: Any = None, config: dict | None = None) -> None:
    reflecting: set[str] = set()

    async def materials(params=None, body=None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        pid, umo, gid = (str(q.get(k) or "").strip() for k in ("persona_id", "umo", "group_id"))
        pid = normalize_persona_id(pid, config)
        if q.get("mode") in {"response", "lookup", "shared", "recall"}:
            if kwargs.get("receipt") is not SCHEDULER_RECEIPT:
                return {"ok": False}
            return await store.arun(lambda: anchored(store, pid, umo, gid, allowed, q))
        refs = q.get("refs")
        if refs is not None and (not isinstance(refs, list) or any(not isinstance(r, str) for r in refs)):
            return {"ok": False, "valid": []}
        return await store.arun(lambda: observations(store, pid, umo, gid, allowed, requested=refs))

    async def scoped(params=None, body=None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        host = str(q.get("persona_id") or "").strip()
        pid, umo = normalize_persona_id(host, config), str(q.get("umo") or "")
        if not pid:
            raise ValueError("persona_id is required")
        if umo and allowed and not allowed(umo):
            return {"ok": False, "reason": "scope_disabled"}
        if q.get("operation") in {"opinion", "reflect"}:
            if kwargs.get("receipt") is not SCHEDULER_RECEIPT:
                return {"ok": False, "reason": "scheduler_receipt_required"}
            notes = [r for r in q.get("refs", []) if isinstance(r, str) and r.startswith("note:")]
            if notes:
                result = await handle.panel.dispatch("GET", "/api/dynamics/world/autonomy/goals",
                    params={"persona_id": host, "umo": umo, "view": "validate", "refs": notes})
                if not result.get("ok") or set(result["valid"]) != set(notes):
                    return {"ok": False, "reason": "note_unavailable"}
            try:
                if q["operation"] == "opinion":
                    return scoped_opinions.propose(store, pid, umo, q, allowed=allowed, host_persona=host)
                return scoped_opinions.record_reflection(store, pid, umo, q, allowed)
            except ValueError as exc:
                return {"ok": False, "reason": str(exc)}
        def collect() -> dict:
            rows = [s for s in pg.list_stances(store, pid, limit=30) if s["scope_umo"] == umo and s["autonomous"]]
            reflections = [s for s in pg.list_reflections(store, pid, limit=24) if s["scope_umo"] == umo and s["autonomous"]]
            # Core checks each record against the originating host persona.
            for row in (*rows, *reflections):
                row["persona_id"] = host
            return {"ok": True, "stances": rows, "reflections": reflections[:3]}
        return await store.arun(collect)

    async def read_scoped(params=None, body=None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        return await scoped(params={"persona_id": q.get("persona_id"), "umo": q.get("umo")})

    async def reflect(params=None, body=None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        pid = normalize_persona_id(q.get("persona_id"), config)
        if not pid:
            raise ValueError("persona_id is required")
        if pid in reflecting:
            return {"ok": False, "reason": "reflection_inflight"}

        async def chat(prompt: str, system: str) -> str:
            return await handle.llm.chat(prompt, system=system, provider_id=str(q.get("provider_id") or ""),
                                         timeout=35, call_type="autonomy", umo="")

        reflecting.add(pid)
        try:
            return await pg.generate_reflection(store, pid, chat=chat, force=False)
        except (TimeoutError, asyncio.TimeoutError):
            return {"ok": False, "reason": "reflection_timeout"}
        finally:
            reflecting.discard(pid)

    async def overview(params: dict[str, Any] | None = None, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        host = str(q.get("persona_id") or q.get("persona") or q.get("umo") or "").strip()
        pid = normalize_persona_id(host, config)

        def collect() -> dict[str, Any]:
            def reviews(status):
                if not pid:
                    return []
                return store.list_reviews(domain=pg.REVIEW_DOMAIN, persona_id=pid, status=status, limit=50)["items"]

            return {
                "persona_id": host,
                "stances": pg.list_stances(store, pid, status="active", limit=50),
                "reflections": pg.list_reflections(store, pid, limit=20),
                "pending_reviews": reviews("pending"),
                "approved_reviews": reviews("approved"),
            }

        return await store.arun(collect)

    async def stance_detail(params: dict[str, Any] | None = None, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        sid = str(q.get("stance_id") or "").strip()
        st = pg.get_stance(store, sid)
        if st is None:
            raise ValueError(f"stance not found: {sid}")
        return {"stance": st, "revisions": pg.list_stance_revisions(store, sid)}

    async def create_stance(params: dict[str, Any] | None = None, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        pid = normalize_persona_id(q.get("persona_id"), config)
        if not pid:
            raise ValueError("persona_id is required")
        evidence = q.get("evidence_refs") if isinstance(q.get("evidence_refs"), list) else []
        st = pg.create_stance(store, pid, topic=str(q.get("topic") or ""), position=str(q.get("position") or ""),
                              confidence=float(q.get("confidence") or 0.6), evidence_refs=evidence)
        return {"stance": st}

    async def propose_update(params: dict[str, Any] | None = None, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        evidence = q.get("evidence_refs") if isinstance(q.get("evidence_refs"), list) else []
        item = pg.propose_stance_update(
            store, stance_id=str(q.get("stance_id") or ""), new_position=str(q.get("new_position") or ""),
            confidence=(float(q["confidence"]) if q.get("confidence") is not None else None),
            reason=str(q.get("reason") or ""), evidence_refs=evidence, umo=str(q.get("umo") or ""),
        )
        return {"review": item, "status": "pending"}

    async def add_reflection(params: dict[str, Any] | None = None, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = args(params, body, **kwargs)
        pid = normalize_persona_id(q.get("persona_id"), config)
        if not pid:
            raise ValueError("persona_id is required")
        evidence = q.get("evidence_refs") if isinstance(q.get("evidence_refs"), list) else []
        item = pg.add_reflection(store, pid, summary=str(q.get("summary") or ""), evidence_refs=evidence)
        return {"reflection": item}

    handle.register_api("GET", f"{API_PREFIX}/persona_growth/scoped", read_scoped, summary="按群读取已审观点和反思")
    handle.register_api("POST", f"{API_PREFIX}/persona_growth/scoped", scoped, summary="提交有依据的观点提案或反思")
    handle.register_api("GET", f"{API_PREFIX}/autonomy/materials", materials, summary="限本群可见的自主观察与证据复核")
    handle.register_api("POST", f"{API_PREFIX}/persona_growth/reflect", reflect, summary="根据可信角色材料低频反思")
    handle.register_api("GET", f"{API_PREFIX}/persona_growth/overview", overview, summary="读取长期人格：立场、反思与待审提案")
    handle.register_api("GET", f"{API_PREFIX}/persona_growth/stance", stance_detail, summary="读取立场及版本历史")
    handle.register_api("POST", f"{API_PREFIX}/persona_growth/stance", create_stance, summary="创建一条立场（第一版）")
    handle.register_api("POST", f"{API_PREFIX}/persona_growth/propose", propose_update, summary="提出立场修订，进入人工审阅队列")
    handle.register_api("POST", f"{API_PREFIX}/persona_growth/reflection", add_reflection, summary="记录一次自我反思")
