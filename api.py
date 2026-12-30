"""JSON REST API & official SPA tab registration for dynamics_memory via SDK v2 PanelRouter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chat_dynamics.sdk import ConfigSchemaManager, ExtensionHandle

from .api_autonomy import register_autonomy_candidates_api
from .api_configuration import config_handlers
from .api_extra import register_learning_chronicle_api
from .api_feedback import register_feedback_api, resolve_feedback_services
from .api_growth import register_persona_growth_api
from .api_review_batch import batch_scopes, decide_batch, record_batch, review_subset
from .api_sources import bind_sources
from .api_write_guards import integer
from .defaults import API_PREFIX
from .models import MemoryRecord, compute_ttl
from .services import (
    ChronicleService,
    HybridRecallService,
    LearningService,
    UnifiedExtractionService,
    estimate_tokens,
    index_text,
)
from .services.feedback_health import review_data
from .services.memory_mode import raw_enabled
from .services.scoped_opinions import check_sources_before_approval
from .store import ChronicleStore, UnifiedMemoryStore, culture_reviews, review_board

_SCHEMA_PATH = Path(__file__).resolve().parent / "_conf_schema.json"
_GROUPED_SCHEMA_PATH = Path(__file__).resolve().parent / "config_schema.json"
_CONFIG_MANAGER: ConfigSchemaManager | None = None


def get_config_manager() -> ConfigSchemaManager:
    """Return cached ConfigSchemaManager loaded from packages/dynamics_memory/config_schema.json."""
    global _CONFIG_MANAGER
    if _CONFIG_MANAGER is None:
        _CONFIG_MANAGER = ConfigSchemaManager.from_file(_GROUPED_SCHEMA_PATH)
    return _CONFIG_MANAGER


def _load_conf_schema() -> dict[str, Any]:
    try:
        data = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _validate_select_options(patch: dict[str, Any], mgr: ConfigSchemaManager) -> None:
    for key, val in patch.items():
        meta = mgr.items_by_key.get(key)
        if not meta:
            continue
        opts = meta.get("options")
        if isinstance(opts, list) and opts and val is not None:
            valid = [str(o) for o in opts]
            if str(val) not in valid:
                raise ValueError(f"Invalid value '{val}' for '{key}'; expected one of {valid}.")


def _args(
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
    *,
    query: dict[str, Any] | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Normalize query params (`params=` or CoreWebHost `query=`), JSON body, and direct kwargs."""
    merged: dict[str, Any] = {}
    if isinstance(params, dict):
        merged.update(params)
    if isinstance(query, dict):
        merged.update(query)
    elif query is not None:
        merged["query"] = query
    if isinstance(body, dict):
        merged.update(body)
    merged.update(kwargs)
    return merged


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(val: Any, default: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _as_opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def register_memory_api(
    handle: ExtensionHandle,
    store: UnifiedMemoryStore,
    chronicle_store: ChronicleStore,
    recall: HybridRecallService,
    learning: LearningService,
    chronicle: ChronicleService,
    extraction: UnifiedExtractionService,
    *,
    runtime_config: dict[str, Any] | None = None,
    base_config: dict[str, Any] | None = None,
    feedback_eval: Any = None,
    feedback_distill: Any = None,
    feedback_export: Any = None,
    growth_access: Any = None,
    raw_index: Any = None,
) -> None:
    """Register the official 'memory' SPA tab and all `/api/dynamics/memory/*` routes."""
    _base_cfg = dict(base_config) if isinstance(base_config, dict) else dict(recall.config)
    fb_eval, fb_distill, fb_export = resolve_feedback_services(
        handle, store, learning, recall.config,
        feedback_eval=feedback_eval, feedback_distill=feedback_distill, feedback_export=feedback_export,
    )
    handle.register_official_tab(
        tab_id="memory",
        title="群间记忆",
        icon="brain",
        order=20,
        api_prefix=API_PREFIX,
    )

    async def get_stats(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(params, **kwargs)
        umo = str(q.get("umo", "")).strip()

        def _query() -> dict[str, Any]:
            where_umo = " WHERE umo = ?" if umo else ""
            and_umo = " AND umo = ?" if umo else ""
            umo_params = (umo,) if umo else ()
            cnt = lambda sql: int((store.fetchone(sql, umo_params) or {}).get("cnt", 0))  # noqa: E731
            by_type_rows = store.fetchall(
                f"SELECT atom_type, COUNT(*) AS cnt FROM memories WHERE status = 'active'{and_umo} GROUP BY atom_type",
                umo_params,
            )
            by_status_rows = store.fetchall(
                f"SELECT status, COUNT(*) AS cnt FROM memories{where_umo} GROUP BY status",
                umo_params,
            )
            return {
                "umos": store.list_active_umos(),
                "evidence_total": cnt(f"SELECT COUNT(*) AS cnt FROM evidence{where_umo}"),
                "memories_active": cnt(f"SELECT COUNT(*) AS cnt FROM memories WHERE status = 'active'{and_umo}"),
                "reviews_pending": cnt(f"SELECT COUNT(*) AS cnt FROM review_queue WHERE status = 'pending'{and_umo}"),
                "traits_active": cnt(f"SELECT COUNT(*) AS cnt FROM learning_traits WHERE status = 'active'{and_umo}"),
                "events_admitted": cnt(f"SELECT COUNT(*) AS cnt FROM chronicle_events WHERE status = 'admitted'{and_umo}"),
                "culture_approved": cnt(f"SELECT COUNT(*) AS cnt FROM chronicle_culture WHERE status = 'approved'{and_umo}"),
                "volumes_total": cnt(f"SELECT COUNT(*) AS cnt FROM chronicle_volumes{where_umo}"),
                "biographies_total": cnt(f"SELECT COUNT(*) AS cnt FROM chronicle_biographies{where_umo}"),
                "hidden_targets_total": cnt(f"SELECT COUNT(*) AS cnt FROM privacy_hides{where_umo}"),
                "relations_total": cnt(f"SELECT COUNT(*) AS cnt FROM social_relations{where_umo}"),
                "feedback_evaluated_total": cnt(f"SELECT COUNT(*) AS cnt FROM utterance_feedback WHERE window_status = 'evaluated'{and_umo}"),
                "feedback_pending_total": cnt(f"SELECT COUNT(*) AS cnt FROM utterance_feedback WHERE window_status = 'pending'{and_umo}"),
                "lessons_active": cnt(
                    "SELECT COUNT(*) AS cnt FROM expression_lessons WHERE status = 'active'"
                    + (" AND ((scope_type = 'group' AND umo = ?) OR scope_type = 'persona_global')" if umo else "")
                ),
                "by_atom_type": {str(r["atom_type"]): int(r["cnt"]) for r in by_type_rows},
                "by_status": {str(r["status"]): int(r["cnt"]) for r in by_status_rows},
                "active_retriever": handle.slots.get_active("memory.retriever"),
                "active_reranker": handle.slots.get_active("memory.reranker"),
                "extraction_batches_since_start": extraction.batch_stats.summary() if not umo else {},
                "last_extraction_error": extraction.last_error,
                "last_extraction_error_at": extraction.last_error_at,
            }

        stats = await store.arun(_query)
        if raw_index is not None and umo and _as_bool(q.get("include_raw_index")):
            stats["raw_index"] = await raw_index.status(umo)
        return stats

    async def list_evidence(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(params, **kwargs)
        return await store.arun(
            lambda: store.list_evidence(
                umo=str(q.get("umo", "")).strip(),
                sender_id=str(q.get("sender_id", "")).strip(),
                query=str(q.get("q", q.get("query", ""))).strip(),
                include_hidden=_as_bool(q.get("include_hidden"), False),
                limit=_as_int(q.get("limit"), 50),
                offset=_as_int(q.get("offset"), 0),
            )
        )

    async def update_evidence(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        evidence_id = _as_int(q.get("evidence_id"), 0)
        if evidence_id <= 0:
            raise ValueError("evidence_id (>0) is required.")
        text = str(q["text"]) if q.get("text") is not None else None
        hidden = _as_bool(q["hidden"], False) if q.get("hidden") is not None else None
        tok = str(recall.config.get("tokenizer", "builtin"))
        updated = await store.arun(
            lambda: store.update_evidence(
                evidence_id,
                text=text,
                hidden=hidden,
                indexed_tokens=index_text(text, tokenizer=tok) if text is not None else "",
            )
        )
        if updated is None:
            raise KeyError(f"Evidence {evidence_id} not found.")
        return {"evidence": updated.to_dict()}

    async def delete_evidence(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        evidence_id = _as_int(q.get("evidence_id"), 0)
        if evidence_id <= 0:
            raise ValueError("evidence_id (>0) is required.")
        deleted = await store.arun(lambda: store.delete_evidence(evidence_id))
        return {"deleted": deleted, "evidence_id": evidence_id}

    async def list_memories(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(params, **kwargs)
        return await store.arun(
            lambda: store.list_memories(
                umo=str(q.get("umo", "")).strip(),
                persona_id=str(q.get("persona_id", "")).strip(),
                status=str(q.get("status", "active")).strip(),
                atom_type=str(q.get("atom_type", "")).strip(),
                source_kind=str(q.get("source_kind", "")).strip(), describe=True,
                query=str(q.get("q", q.get("query", ""))).strip(),
                limit=_as_int(q.get("limit"), 50),
                offset=_as_int(q.get("offset"), 0),
            )
        )

    async def create_memory(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        content = str(q.get("content", "")).strip()[:2000]
        if not umo or not content:
            raise ValueError("'umo' and 'content' are required.")
        atom_type = str(q.get("atom_type", "factual")).strip().lower() or "factual"
        imp_opt = _as_opt_float(q.get("importance"))
        conf_opt = _as_opt_float(q.get("confidence"))
        importance = max(0.0, min(1.0, 0.6 if imp_opt is None else imp_opt))
        confidence = max(0.0, min(1.0, 0.85 if conf_opt is None else conf_opt))
        ttl_days, decay_type = compute_ttl(atom_type, importance)
        raw_entities = q.get("entities") if isinstance(q.get("entities"), list) else []
        raw_eids = q.get("evidence_ids") if isinstance(q.get("evidence_ids"), list) else []
        rec = MemoryRecord(
            umo=umo,
            persona_id=str(q.get("persona_id", "")).strip(),
            atom_type=atom_type,
            content=content,
            metadata={"source": "manual"},
            entities=[str(e).strip() for e in raw_entities if str(e).strip()][:20],
            evidence_ids=[_as_int(i, 0) for i in raw_eids if _as_int(i, 0) > 0],
            importance=importance,
            confidence=confidence,
            decay_type=decay_type.value,
            ttl_days=ttl_days,
        )
        tok = str(recall.config.get("tokenizer", "builtin"))
        if rec.evidence_ids:
            from .store.memory_conflicts import source_digest

            digest = await store.arun(lambda: source_digest(store, rec.umo, rec.persona_id, rec.evidence_ids))
        emb: list[float] | None = None
        if recall.config.get("enable_vectors", True):
            try:
                vecs = await handle.llm.embed([content], provider_id=str(recall.config.get("embedding_provider_id", "")).strip())
                emb = vecs[0] if vecs else None
            except Exception:
                emb = None
        def add_checked():
            with store.transaction() as db:
                if not db.in_transaction:
                    db.execute("BEGIN IMMEDIATE")
                if rec.evidence_ids:
                    from .store.memory_conflicts import source_digest

                    if digest != source_digest(store, rec.umo, rec.persona_id, rec.evidence_ids):
                        raise ValueError("来源已变更，请重新核对。")
                return store.add_memory(rec, indexed_tokens=index_text(content, tokenizer=tok), embedding=emb)

        saved = await store.arun(add_checked)
        return {"memory": saved.to_dict()}

    async def update_memory(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        memory_id = _as_int(q.get("memory_id"), 0)
        if memory_id <= 0:
            raise ValueError("memory_id (>0) is required.")
        content = str(q["content"]).strip() if q.get("content") is not None else None
        tok = str(recall.config.get("tokenizer", "builtin"))
        new_emb: list[float] | None = None
        clear_emb = False
        if content is not None:
            clear_emb = True
            if content and recall.config.get("enable_vectors", True):
                try:
                    vecs = await handle.llm.embed([content], provider_id=str(recall.config.get("embedding_provider_id", "")).strip())
                    if vecs and vecs[0]:
                        new_emb = vecs[0]
                        clear_emb = False
                except Exception:
                    pass
        updated = await store.arun(
            lambda: store.update_memory(
                memory_id,
                content=content,
                atom_type=str(q["atom_type"]).strip() if q.get("atom_type") is not None else None,
                entities=[str(e).strip() for e in q["entities"] if str(e).strip()] if isinstance(q.get("entities"), list) else None,
                importance=_as_opt_float(q.get("importance")),
                confidence=_as_opt_float(q.get("confidence")),
                status=str(q["status"]).strip() if q.get("status") is not None else None,
                indexed_tokens=index_text(content, tokenizer=tok) if content is not None else "",
                embedding=new_emb,
                clear_embedding=clear_emb,
            )
        )
        if updated is None:
            raise KeyError(f"Memory {memory_id} not found.")
        return {"memory": updated.to_dict()}

    async def delete_memory(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        memory_id = _as_int(q.get("memory_id"), 0)
        if memory_id <= 0:
            raise ValueError("memory_id (>0) is required.")
        deleted = await store.arun(lambda: store.delete_memory(memory_id))
        return {"deleted": deleted, "memory_id": memory_id}

    async def test_recall(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        query = str(q.get("query", "")).strip()
        if not query:
            raise ValueError("'query' is required for recall.")
        if not umo:
            def _fallback_umo() -> str:
                row = store.fetchone("SELECT umo FROM memories WHERE status = 'active' ORDER BY last_accessed_at DESC LIMIT 1")
                if row and row.get("umo"):
                    return str(row["umo"])
                umos = store.list_active_umos()
                return umos[0] if umos else ""

            umo = await store.arun(_fallback_umo)
        draft = q.get("draft_config") if isinstance(q.get("draft_config"), dict) else {}
        top_k = _as_int(draft.get("recall_top_k", q.get("top_k")), int(recall.config.get("recall_top_k", 8)))
        bm25_w = _as_opt_float(draft.get("bm25_weight", q.get("bm25_weight")))
        vec_w = _as_opt_float(draft.get("vector_weight", q.get("vector_weight")))
        agree_b = _as_opt_float(draft.get("agreement_bonus", q.get("agreement_bonus")))
        temp_w = _as_opt_float(draft.get("temporal_weight", q.get("temporal_weight")))
        half_life = _as_opt_float(draft.get("decay_half_life_days", q.get("decay_half_life_days")))
        raw_use_vec = draft.get("enable_vectors", q.get("use_vector"))
        raw_use_rerank = draft.get("enable_rerank", q.get("use_rerank"))
        use_vector = _as_bool(raw_use_vec, True) if raw_use_vec is not None else None
        use_rerank = _as_bool(raw_use_rerank, True) if raw_use_rerank is not None else None
        rerank_status = {"executed": False, "reason": "no_scope"}
        raw_options = {}
        if q.get("umo") and q.get("sender_id") and raw_enabled(recall.config, umo):
            raw_options = dict(include_raw=True, raw_persona_id=str(q.get("persona_id") or "").strip())
        hits = (
            await recall.recall(
                umo,
                query,
                persona_id=str(q.get("persona_id", "")).strip(),
                sender_id=str(q.get("sender_id", "")).strip(),
                sender_name=str(q.get("sender_name", "")).strip(),
                top_k=max(1, min(top_k, 50)),
                touch=False,
                bm25_weight=bm25_w,
                vector_weight=vec_w,
                agreement_bonus=agree_b,
                temporal_weight=temp_w,
                decay_half_life_days=half_life,
                use_vector=use_vector,
                use_rerank=use_rerank, rerank_status=rerank_status, **raw_options,
            )
            if umo
            else []
        )
        rendered = recall.format_context_block(hits)
        return {
            "umo": umo,
            "query": query,
            "hits": [h.to_dict() for h in hits],
            "total_chars": len(rendered),
            "est_tokens": estimate_tokens(rendered),
            "applied_config": {
                "recall_top_k": max(1, min(top_k, 50)),
                "bm25_weight": float(recall.config.get("bm25_weight", 0.5) if bm25_w is None else bm25_w),
                "vector_weight": float(recall.config.get("vector_weight", 0.5) if vec_w is None else vec_w),
                "agreement_bonus": float(recall.config.get("agreement_bonus", 0.15) if agree_b is None else agree_b),
                "temporal_weight": float(recall.config.get("temporal_weight", 0.12) if temp_w is None else temp_w),
                "decay_half_life_days": half_life,
                "enable_vectors": bool(recall.config.get("enable_vectors", True) if use_vector is None else use_vector),
                "enable_rerank": bool(recall.config.get("enable_rerank", True) if use_rerank is None else use_rerank),
            },
            "rerank_status": rerank_status,
            "active_retriever": handle.slots.get_active("memory.retriever"),
            "active_reranker": handle.slots.get_active("memory.reranker"),
        }

    async def trigger_extract(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        if not umo:
            raise ValueError("'umo' is required.")
        return await extraction.extract_pending_turns(
            umo,
            persona_id=str(q.get("persona_id", "")).strip(),
            batch_size=_as_int(q.get("batch_size"), 12),
            min_turns=_as_int(q.get("min_turns"), 1),
        )

    async def list_reviews(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(params, **kwargs)

        def _query() -> dict[str, Any]:
            scope = str(q.get("umo", "")).strip()
            if q.get("review_id"):
                return review_board.inspect(store, scope, int(q["review_id"]))
            if _as_bool(q.get("quarantined"), False):
                where = ("kind='chronicle_culture' AND status='pending' AND EXISTS "
                         "(SELECT 1 FROM chronicle_culture_guard g JOIN chronicle_culture c ON c.id=g.culture_id "
                         "WHERE g.quarantined=1 AND g.culture_id=review_queue.target_id AND c.umo=review_queue.umo)")
                page = store.paginate("review_queue", where=where + (" AND umo=?" if scope else ""),
                    params=(scope,) if scope else (), order_by="id DESC", limit=_as_int(q.get("limit"), 50),
                    offset=_as_int(q.get("offset"), 0))
                page["items"] = [store._row_to_review(r).to_dict() for r in page["items"]]
                culture_reviews.annotate(chronicle_store, page)
                return page
            limit, offset = _as_int(q.get("limit"), 50), _as_int(q.get("offset"), 0)
            if "review_ids" in q:
                page = review_subset(store, scope, q["review_ids"], limit, offset)
            else:
                page = store.list_reviews(
                    umo=scope, domain=str(q.get("domain", "")).strip(),
                    status=str(q.get("status", "pending")).strip(), limit=limit, offset=offset,
                )
            review_board.annotate_manual(store, page["items"], chronicle_store)
            culture_reviews.annotate(chronicle_store, page)
            for item in page["items"]:
                review_data(store, item)
                if item.get("kind") == "memory_conflict":
                    old_id = _as_int((item.get("payload") or {}).get("old_memory_id"), 0)
                    old_mem = store.get_memory(old_id) if old_id > 0 else None
                    if old_mem is not None:
                        item["old_memory_content"] = old_mem.content
            return page

        return await store.arun(_query)

    async def review_action(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        review_id = _as_int(q.get("review_id"), 0)
        action = str(q.get("action", "")).strip().lower()
        actor = str(q.get("actor", "admin")).strip() or "admin"
        if review_id > 0 and action == "repropose":
            return await store.arun(lambda: culture_reviews.repropose(
                chronicle_store, review_id, str(q.get("umo") or "").strip(), actor))
        if review_id <= 0 or action not in {"approve", "reject", "rollback"}:
            raise ValueError("review_id (>0) and action ('approve'|'reject'|'rollback') are required.")
        if action == "approve":
            await check_sources_before_approval(handle, store, review_id, growth_access, config=runtime_config)
            return await store.arun(lambda: extraction.approve_review(review_id, actor=actor))
        if action == "reject":
            return await store.arun(lambda: extraction.reject_review(review_id, actor=actor))
        return await store.arun(lambda: extraction.rollback_review(review_id, actor=actor))

    get_config, update_config = config_handlers(
        handle, store, _base_cfg,
        [recall.config, runtime_config, extraction.config, chronicle.config,
         getattr(fb_eval, "config", None), getattr(fb_distill, "config", None)],
        _args, _as_bool, get_config_manager, _load_conf_schema, _validate_select_options,
    )

    async def batch_review_action(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = _args(body=body, **kwargs)
        raw_ids = q.get("review_ids")
        action = str(q.get("action", "")).strip().lower()
        actor = str(q.get("actor", "admin")).strip() or "admin"
        if not isinstance(raw_ids, list) or not raw_ids or action not in {"approve", "reject"}:
            raise ValueError("review_ids (non-empty list) and action ('approve'|'reject') are required.")
        if len(raw_ids) > 100:
            raise ValueError("一次最多审核 100 条记录。")
        rooms = batch_scopes(q, [integer(i, "review_id") for i in raw_ids])

        invalid: dict[int, str] = {}
        if action == "approve":
            for rid in rooms:
                try:
                    await check_sources_before_approval(handle, store, rid, growth_access, config=runtime_config)
                except Exception as exc:
                    invalid[rid] = str(exc)

        result = await store.arun(lambda: decide_batch(store, extraction, action, actor, rooms, invalid))
        result["audit_recorded"] = await record_batch(handle, actor, result)
        return result

    routes = (
        ("GET", f"{API_PREFIX}/stats", get_stats, "记忆、学习与群史记总览统计"),
        ("GET", f"{API_PREFIX}/config", get_config, "读取记忆插件配置与配置项 Schema"),
        ("POST", f"{API_PREFIX}/config", update_config, "更新或重置记忆插件配置"),
        ("GET", f"{API_PREFIX}/evidence", list_evidence, "浏览按会话隔离的统一原文证据"),
        ("POST", f"{API_PREFIX}/evidence/update", update_evidence, "编辑或隐藏单条原文证据"),
        ("POST", f"{API_PREFIX}/evidence/delete", delete_evidence, "删除单条原文证据"),
        ("GET", f"{API_PREFIX}/memories", list_memories, "查询结构化记忆条目"),
        ("POST", f"{API_PREFIX}/memories/create", create_memory, "手动新增结构化记忆"),
        ("POST", f"{API_PREFIX}/memories/update", update_memory, "编辑、归档或恢复结构化记忆"),
        ("POST", f"{API_PREFIX}/memories/delete", delete_memory, "删除结构化记忆"),
        ("POST", f"{API_PREFIX}/recall", test_recall, "执行可调参数的混合召回测试"),
        ("POST", f"{API_PREFIX}/extract", trigger_extract, "手动触发单次统一轮次抽取"),
        ("GET", f"{API_PREFIX}/reviews", list_reviews, "查询统一审阅与回滚队列"),
        ("POST", f"{API_PREFIX}/reviews/action", review_action, "批准、驳回或回滚审阅项"),
        ("POST", f"{API_PREFIX}/reviews/batch", batch_review_action, "批量批准或驳回审阅项"),
    )
    for method, path, fn, summary in routes:
        handle.register_api(method, path, fn, summary=summary)
    bind_sources(handle, store, recall)
    register_autonomy_candidates_api(handle, store, args=_args, as_int=_as_int, allowed=growth_access, config=runtime_config)
    register_persona_growth_api(handle, store, args=_args, allowed=growth_access, config=runtime_config)

    register_learning_chronicle_api(
        handle, store, chronicle_store, learning, chronicle,
        extract_args=_args, as_bool=_as_bool, as_int=_as_int,
    )
    register_feedback_api(
        handle, store, learning,
        feedback_eval=fb_eval, feedback_distill=fb_distill, feedback_export=fb_export,
        extract_args=_args, as_bool=_as_bool, as_int=_as_int, as_opt_float=_as_opt_float,
    )
