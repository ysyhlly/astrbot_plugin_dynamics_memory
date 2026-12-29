"""Learning & Social Relations REST routes for dynamics_memory (delegates Chronicle to api_chronicle.py)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from chat_dynamics.sdk import ExtensionHandle

from .api_chronicle import _as_float, register_chronicle_api
from .api_write_guards import expectations, integer
from .defaults import API_PREFIX
from .services import (
    ChronicleService,
    LearningService,
    MemoryCommandSuite,
    build_social_graph,
    encode_avatar_data_urls,
    fetch_qq_avatars,
)
from .services.impression import ImpressionService
from .store import ChronicleStore, UnifiedMemoryStore


def register_learning_chronicle_api(
    handle: ExtensionHandle,
    store: UnifiedMemoryStore,
    chronicle_store: ChronicleStore,
    learning: LearningService,
    chronicle: ChronicleService,
    *,
    extract_args: Callable[..., dict[str, Any]],
    as_bool: Callable[[Any, bool], bool],
    as_int: Callable[[Any, int], int],
) -> None:
    """Register all Learning (traits/revisions/members/redlines) & Chronicle (CRUD/privacy) routes."""
    impression_svc = getattr(learning, "impression_service", None) or ImpressionService(
        store, learning, handle, chronicle.config
    )

    # ---- Learning: Traits, Revisions, Members, Redlines -------------------

    async def list_traits(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        return await store.arun(
            lambda: store.traits.paginate_traits(
                umo=str(q.get("umo", "")).strip(),
                persona_id=str(q.get("persona_id", "")).strip(),
                member_id=str(q.get("member_id", "")).strip(),
                category=str(q.get("category", "")).strip(),
                status=str(q.get("status", "active")).strip(),
                query=str(q.get("q", q.get("query", ""))).strip(),
                limit=max(1, min(as_int(q.get("limit"), 50), 200)),
                offset=max(0, as_int(q.get("offset"), 0)),
            )
        )

    async def create_trait(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        guard = expectations(q, minimum=0)
        if guard.get("expected_revision", 0) != 0:
            raise ValueError("新增特质的 expected_revision 必须为 0。")
        umo = str(q.get("umo", "")).strip()
        category = str(q.get("category", "")).strip()
        trait_key = str(q.get("trait_key", "")).strip()
        if not umo or not category or not trait_key:
            raise ValueError("'umo', 'category', and 'trait_key' are required.")
        raw_val = q.get("value")
        value = raw_val if isinstance(raw_val, dict) else {"text": str(raw_val or "")}
        raw_eids = q.get("evidence_ids") if isinstance(q.get("evidence_ids"), list) else []
        eids = [as_int(i, 0) for i in raw_eids if as_int(i, 0) > 0]
        return await store.arun(
            lambda: learning.create_manual_trait(
                umo=umo,
                persona_id=str(q.get("persona_id", "")).strip(),
                category=category,
                trait_key=trait_key,
                value=value,
                member_id=str(q.get("member_id", "")).strip(),
                evidence_ids=eids,
                reason=str(q.get("reason", "admin_manual")).strip() or "admin_manual",
                auto_approve=as_bool(q.get("auto_approve"), True),
                insert_only="expected_revision" in guard,
                actor=str(q.get("actor", "admin")).strip() or "admin",
            )
        )

    async def update_trait(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        guard = expectations(q)
        trait_id = integer(q.get("trait_id"), "trait_id")
        raw_val = q.get("value")
        value = raw_val if isinstance(raw_val, dict) else ({"text": str(raw_val)} if raw_val is not None else None)
        status = str(q["status"]).strip() if q.get("status") is not None else None
        reason = str(q.get("reason", "manual_edit")).strip() or "manual_edit"
        actor = str(q.get("actor", "admin")).strip() or "admin"
        return await store.arun(lambda: learning.update_trait(
            trait_id, value=value, status=status, reason=reason, actor=actor, **guard,
        ))

    async def delete_trait(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        guard = expectations(q)
        trait_id = integer(q.get("trait_id"), "trait_id")
        return {"deleted": await store.arun(lambda: store.traits.delete_trait(trait_id, **guard)), "trait_id": trait_id}

    async def list_trait_revisions(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        trait_id = integer(q.get("trait_id"), "trait_id")

        def _history():
            with store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN")
                trait = store.get_trait(trait_id)
                if "umo" in q and (not trait or trait.umo != q["umo"]):
                    raise ValueError("特质会话冲突，请刷新后重试。")
                return {"trait": trait.to_dict() if trait else None, "revisions": store.list_trait_revisions(trait_id)}

        return await store.arun(_history)

    async def rollback_trait(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        guard = expectations(q)
        trait_id = integer(q.get("trait_id"), "trait_id")
        parsed_rev = integer(q["target_revision"], "target_revision") if "target_revision" in q else None
        actor = str(q.get("actor", "admin")).strip() or "admin"
        trait = await store.arun(lambda: learning.rollback_trait(trait_id, target_revision=parsed_rev, actor=actor, **guard))
        return {"trait": trait, "revisions": await store.arun(lambda: store.list_trait_revisions(trait_id))}

    async def get_impressions(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        umo, mid, pid = str(q.get("umo", "")).strip(), str(q.get("member_id", "")).strip(), str(q.get("persona_id", "")).strip()
        if umo and mid:
            def _single() -> dict[str, Any]:
                tr = impression_svc.get_member_impression(umo, mid, persona_id=pid, include_hidden=as_bool(q.get("include_hidden"), True))
                revs = store.list_trait_revisions(tr.id) if tr is not None else []
                elig = impression_svc.check_member_eligibility(umo, mid, persona_id=pid)
                return {"impression": tr.to_dict() if tr else None, "revisions": revs, "eligibility": elig}

            return await store.arun(_single)
        return await store.arun(
            lambda: store.traits.paginate_traits(
                umo=umo, persona_id=pid, member_id=mid, category="impression",
                status=str(q.get("status", "active")).strip(), query=str(q.get("q", q.get("query", ""))).strip(),
                limit=max(1, min(as_int(q.get("limit"), 50), 200)), offset=max(0, as_int(q.get("offset"), 0)),
            )
        )

    async def update_impression(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo, mid = str(q.get("umo", "")).strip(), str(q.get("member_id", "")).strip()
        if not umo or not mid:
            raise ValueError("'umo' and 'member_id' are required.")
        pid = str(q.get("persona_id", "")).strip()
        raw_val = q.get("value") if isinstance(q.get("value"), dict) else {}
        merged = {k: q[k] for k in ("highlights", "summary", "aliases", "member_name") if q.get(k) is not None}
        payload = {**raw_val, **merged}
        reason = str(q.get("reason", "manual_edit")).strip() or "manual_edit"
        actor = str(q.get("actor", "admin")).strip() or "admin"

        def _save() -> dict[str, Any]:
            cur = impression_svc._find_impression_in_umo(umo, mid, persona_id=pid, include_inactive=True)
            if cur is not None and isinstance(cur.value, dict):
                for meta_k in ("member_name", "evidence_count", "source_msg_count", "last_msg_count_at_refresh"):
                    if meta_k not in payload and cur.value.get(meta_k) is not None:
                        payload[meta_k] = cur.value[meta_k]
            saved = impression_svc.save_impression(umo, mid, payload, persona_id=pid, reason=reason, actor=actor)
            return {"trait": saved.to_dict(), "revisions": store.list_trait_revisions(saved.id)}

        return await store.arun(_save)

    async def refresh_impression(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo, mid = str(q.get("umo", "")).strip(), str(q.get("member_id", "")).strip()
        if not umo or not mid:
            raise ValueError("'umo' and 'member_id' are required.")
        pid = str(q.get("persona_id", "")).strip()
        actor = str(q.get("actor", "admin")).strip() or "admin"
        if as_bool(q.get("reset"), False):
            def _reset() -> dict[str, Any]:
                cur = impression_svc._find_impression_in_umo(umo, mid, persona_id=pid)
                if cur is None:
                    return {"ok": True, "reset": False, "trait": None}
                upd = store.traits.update_trait(cur.id, status="inactive", reason="manual_reset", actor=actor)
                return {"ok": True, "reset": True, "trait": upd.to_dict() if upd else None}

            return await store.arun(_reset)
        return await impression_svc.refresh_member_impression(
            umo, mid, persona_id=pid, member_name=str(q.get("member_name", "")).strip(),
            force=as_bool(q.get("force"), True), dry_run=as_bool(q.get("dry_run"), False),
            reason=str(q.get("reason", "manual_refresh")).strip() or "manual_refresh", actor=actor,
        )

    async def list_members(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        umo = str(q.get("umo", "")).strip()
        lim = max(1, min(as_int(q.get("limit"), 50), 200))
        off = max(0, as_int(q.get("offset"), 0))
        include_traits = as_bool(q.get("include_traits"), False)

        def _query() -> dict[str, Any]:
            # A hide during grading must invalidate the earlier trait projection too.
            def revision() -> int:
                if umo:
                    return store.get_privacy_revision(umo)
                return store.fetchone("SELECT COALESCE(SUM(revision), 0) AS rev FROM privacy_meta")["rev"]

            for _ in range(2):
                before = revision()
                page = store.traits.list_member_profiles(umo, limit=lim, offset=off, include_traits=include_traits)
                chronicle.grade_member_page(page["items"])
                if before == revision():
                    return page
            raise ValueError("成员来源已变更，请刷新后重试。")

        return await store.arun(_query)

    async def list_relations(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        page = await store.arun(
            lambda: store.relations.paginate_relations(
                umo=str(q.get("umo", "")).strip(),
                member_id=str(q.get("member_id", "")).strip(),
                member_a=str(q.get("member_a") or "").strip(), member_b=str(q.get("member_b") or "").strip(),
                query=str(q.get("q", q.get("query", ""))).strip(),
                limit=max(1, min(as_int(q.get("limit"), 50), 200)),
                offset=max(0, as_int(q.get("offset"), 0)),
            )
        )
        return {**page, "partial_update": True}

    async def get_relations_graph(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        return await store.arun(
            lambda: build_social_graph(
                store, umo=str(q.get("umo", "")).strip(), mode=str(q.get("mode", "group")).strip().lower(),
                center_id=str(q.get("center_id", "")).strip(), hops=2 if as_int(q.get("hops"), 1) == 2 else 1,
                top_n=max(10, min(as_int(q.get("top_n"), 36), 100)), min_score=max(0.0, _as_float(q.get("min_score"), 0.0)),
                tone=str(q.get("tone", "all")).strip() or "all",
            )
        )

    async def upsert_relation(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        if as_bool(q.get("read_only"), False) or as_bool(q.get("aggregated"), False):
            raise ValueError("全部会话的合计关系只读，请选择具体会话后重新加载。")
        umo, member_a, member_b = (str(q.get(key) or "").strip() for key in ("umo", "member_a", "member_b"))
        if not umo or not member_a or not member_b:
            raise ValueError("'umo', 'member_a', and 'member_b' are required.")
        changes = {k: _as_float(q[k]) for k in ("score", "friendly_score", "hostile_score") if q.get(k) is not None}
        changes.update({k: as_int(q[k], 0) for k in ("hits", "directed_hits", "reply_hits", "at_hits", "active_days")
                        if q.get(k) is not None})
        rel = await store.arun(
            lambda: store.relations.upsert_relation(
                umo, member_a, member_b, **changes, reasons=q.get("reasons"),
                update_only=as_bool(q.get("update_only"), False),
            )
        )
        return {"relation": rel}

    async def get_redlines(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        _ = extract_args(params, **kwargs)
        return await store.arun(learning.get_redlines)

    async def update_redlines(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        policy = str(q["policy"]) if q.get("policy") is not None else None
        custom = q.get("custom_phrases") if isinstance(q.get("custom_phrases"), list) else None
        return await store.arun(lambda: learning.update_redlines(policy=policy, custom_phrases=custom))

    async def fetch_relation_avatars(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        raw_ids = q.get("member_ids")
        ids = [str(x).strip() for x in raw_ids] if isinstance(raw_ids, list) else []
        cache_dir = Path(store.db_path).parent / "avatar_cache"
        raw = await fetch_qq_avatars(cache_dir, ids[:100], umo=str(q.get("umo", "")).strip())
        return {"avatars": encode_avatar_data_urls(raw)}

    async def list_commands(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        _ = extract_args(params, **kwargs)
        return {"items": MemoryCommandSuite.command_catalog()}

    routes = (
        ("GET", f"{API_PREFIX}/commands", list_commands, "查询记忆插件已注册聊天指令与 LLM 工具一览"),
        ("GET", f"{API_PREFIX}/traits", list_traits, "查询生效中的学习特征"),
        ("POST", f"{API_PREFIX}/traits/create", create_trait, "手动新增或提议学习特征（含人格红线校验）"),
        ("POST", f"{API_PREFIX}/traits/update", update_trait, "编辑学习特征并记录新版本"),
        ("POST", f"{API_PREFIX}/traits/delete", delete_trait, "删除学习特征"),
        ("GET", f"{API_PREFIX}/traits/revisions", list_trait_revisions, "查看学习特征版本历史与字段差异"),
        ("POST", f"{API_PREFIX}/traits/rollback", rollback_trait, "按版本回滚学习特征"),
        ("GET", f"{API_PREFIX}/impressions", get_impressions, "查询成员核心印象卡列表或单人详情与版本历史"),
        ("POST", f"{API_PREFIX}/impressions/update", update_impression, "手动微调成员核心印象卡并记录可回滚版本"),
        ("POST", f"{API_PREFIX}/impressions/refresh", refresh_impression, "触发单个成员核心印象卡刷新或重置"),
        ("GET", f"{API_PREFIX}/members", list_members, "查询成员画像、社交关系与传记等级卡片"),
        ("GET", f"{API_PREFIX}/relations", list_relations, "查询群成员社交关系与亲密度榜单"),
        ("GET", f"{API_PREFIX}/relations/graph", get_relations_graph, "生成群核心圈层或个人星图关系图谱数据"),
        ("POST", f"{API_PREFIX}/relations/avatars", fetch_relation_avatars, "批量获取并缓存群成员 QQ 头像（Base64 Data URL）"),
        ("POST", f"{API_PREFIX}/relations/upsert", upsert_relation, "手动新增或更新成员社交关系分值"),
        ("GET", f"{API_PREFIX}/redlines", get_redlines, "获取人格红线规则与禁用指令词"),
        ("POST", f"{API_PREFIX}/redlines", update_redlines, "更新自定义人格红线规则"),
    )
    for method, path, fn, summary in routes:
        handle.register_api(method, path, fn, summary=summary)

    register_chronicle_api(
        handle, store, chronicle_store, chronicle,
        extract_args=extract_args, as_bool=as_bool, as_int=as_int,
    )
