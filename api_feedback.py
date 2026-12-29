"""Utterance feedback, expression lessons, and RL export REST routes for dynamics_memory."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from chat_dynamics.sdk import ExtensionHandle

from .defaults import (
    API_PREFIX,
    FEEDBACK_VERDICTS,
    LESSON_KINDS,
    LESSON_SCOPE_TYPES,
    PERSONA_REDLINE_FORBIDDEN_PHRASES,
)
from .services import LearningService, PersonaRedlineError, feedback_health
from .services.feedback_export import FeedbackExportService
from .store import UnifiedMemoryStore

_CASE_STATUSES = frozenset({"active", "disabled"})
_LESSON_STATUSES = frozenset({"active", "pending_review", "disabled", "rolled_back", "archived"})


def resolve_feedback_services(
    handle: ExtensionHandle,
    store: UnifiedMemoryStore,
    learning: LearningService,
    config: dict[str, Any],
    *,
    feedback_eval: Any = None,
    feedback_distill: Any = None,
    feedback_export: Any = None,
) -> tuple[Any, Any, Any]:
    """Return `(feedback_eval, feedback_distill, feedback_export)`, lazily building fallbacks when omitted."""
    fb_export = feedback_export or FeedbackExportService(store)
    fb_eval, fb_distill = feedback_eval, feedback_distill
    if fb_eval is None:
        try:
            from .services.feedback_eval import FeedbackEvalService

            fb_eval = FeedbackEvalService(store, learning, handle, config)
        except ImportError:
            fb_eval = None
    if fb_distill is None:
        try:
            from .services.feedback_distill import FeedbackDistillService

            fb_distill = FeedbackDistillService(store, learning, handle, config)
        except ImportError:
            fb_distill = None
    return fb_eval, fb_distill, fb_export


def register_feedback_api(
    handle: ExtensionHandle,
    store: UnifiedMemoryStore,
    learning: LearningService,
    *,
    feedback_eval: Any = None,
    feedback_distill: Any = None,
    feedback_export: Any = None,
    extract_args: Callable[..., dict[str, Any]],
    as_bool: Callable[[Any, bool], bool],
    as_int: Callable[[Any, int], int],
    as_opt_float: Callable[[Any], float | None],
) -> None:
    """Register review operations and `/api/dynamics/memory/feedback/*` routes."""
    exporter = feedback_export or FeedbackExportService(store)
    config = getattr(feedback_eval, "config", {}) or {}

    def forbidden():
        return learning.get_redlines().get("forbidden_phrases") or PERSONA_REDLINE_FORBIDDEN_PHRASES

    async def lesson_health(params=None, **kwargs):
        q = extract_args(params, **kwargs)
        return await store.arun(lambda: feedback_health.health(store, q, config, forbidden()))

    async def lesson_guard(body=None, **kwargs):
        q = extract_args(body=body, **kwargs)
        return await store.arun(lambda: feedback_health.change(store, q, feedback_distill, config, forbidden()))

    def _req_id(q: dict[str, Any], key: str) -> int:
        val = as_int(q.get(key), 0)
        if val <= 0:
            raise ValueError(f"{key} (>0) is required.")
        return val

    def _opt_bool(q: dict[str, Any], key: str) -> bool | None:
        raw = q.get(key)
        return None if (raw is None or (isinstance(raw, str) and not raw.strip())) else as_bool(raw, False)

    def _check_redlines(text: str, field_name: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        low = clean.casefold()
        phrases = learning.get_redlines().get("forbidden_phrases") or PERSONA_REDLINE_FORBIDDEN_PHRASES
        for phrase in phrases:
            p = str(phrase or "").strip()
            if p and p.casefold() in low:
                raise PersonaRedlineError(f"{field_name} violates persona redline: forbidden directive '{p}'.")

    # ---- Stats & Utterance Cases ------------------------------------------

    async def get_feedback_stats(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        return await store.arun(
            lambda: store.feedback.get_stats(
                str(q.get("umo", "")).strip(), persona_id=str(q.get("persona_id", "")).strip(), reviewed_only=True,
            )
        )

    async def list_feedback_cases(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        return await store.arun(
            lambda: feedback_health.case_page(store, store.feedback.paginate_cases(
                umo=str(q.get("umo", "")).strip(),
                persona_id=str(q.get("persona_id", "")).strip(),
                verdict=str(q.get("verdict", "")).strip(),
                is_cold_room=_opt_bool(q, "is_cold_room"),
                window_status=str(q.get("window_status", "")).strip(),
                pinned=_opt_bool(q, "pinned"),
                human_verified=_opt_bool(q, "human_verified"),
                has_emoji=_opt_bool(q, "has_emoji"),
                query=str(q.get("q", q.get("query", ""))).strip(),
                limit=max(1, min(as_int(q.get("limit"), 30), 200)),
                offset=max(0, as_int(q.get("offset"), 0)),
            ))
        )

    async def override_feedback_case(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        feedback_id = _req_id(q, "feedback_id")
        hv = str(q["human_verdict"]).strip().lower() if ("human_verdict" in q and q.get("human_verdict") is not None) else None
        if hv and hv not in FEEDBACK_VERDICTS:
            raise ValueError(f"Invalid human_verdict '{hv}'; expected one of {sorted(FEEDBACK_VERDICTS)} or empty.")
        hr = str(q["human_rewrite"]).strip() if ("human_rewrite" in q and q.get("human_rewrite") is not None) else None
        note = str(q["human_note"]).strip() if ("human_note" in q and q.get("human_note") is not None) else None
        pinned = as_bool(q["pinned"], False) if ("pinned" in q and q.get("pinned") is not None) else None
        rl_excluded = as_bool(q["rl_excluded"], False) if ("rl_excluded" in q and q.get("rl_excluded") is not None) else None
        status = str(q["status"]).strip().lower() if ("status" in q and q.get("status") is not None) else None
        if status is not None and status not in _CASE_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {sorted(_CASE_STATUSES)}.")

        def _apply() -> dict[str, Any]:
            if hr:
                _check_redlines(hr, "human_rewrite")
            layer = q.get("manual_layer")
            review = None if layer is None else {
                "relation": str(q.get("relation") or "")[:100],
                "selected": [str(x)[:600] for x in (q.get("selected") or [])[:4]],
                "provider": str(q.get("provider") or "")[:120],
            }
            updated = store.feedback.manual_override(
                feedback_id, human_verdict=hv, human_rewrite=hr, human_note=note,
                pinned=pinned, status=status, rl_excluded=rl_excluded, manual_layer=layer,
                review=review, config=getattr(feedback_eval, "config", None),
            )
            if updated is None:
                raise KeyError(f"Feedback case {feedback_id} not found.")
            data = feedback_health.case_data(store, updated)
            return {"item": data, "case": data}

        return await store.arun(_apply)

    async def delete_feedback_case(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        feedback_id = _req_id(extract_args(body=body, **kwargs), "feedback_id")
        return {"deleted": await store.arun(lambda: store.feedback.delete_case(feedback_id)), "feedback_id": feedback_id}

    async def run_feedback_evaluate(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        if feedback_eval is None:
            raise RuntimeError("Feedback evaluation service is not configured.")
        raw_lim = q.get("limit")
        limit = max(1, min(as_int(raw_lim, 10), 100)) if raw_lim is not None and str(raw_lim).strip() != "" else None
        result = await feedback_eval.evaluate_matured_batch(
            str(q.get("umo", "")).strip(),
            persona_id=str(q.get("persona_id", "")).strip(),
            force_all=as_bool(q.get("force_all"), False),
            retry_failed=as_bool(q.get("retry_failed"), False),
            limit=limit,
        )
        if result.get("results"):
            result["results"] = await store.arun(
                lambda: feedback_health.case_page(store, {"items": result["results"]})["items"]
            )
        return result

    # ---- Expression Lessons & Revisions -----------------------------------

    async def list_feedback_lessons(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(params, **kwargs)
        return await store.arun(
            lambda: feedback_health.lesson_page(store, store.feedback.paginate_lessons(
                umo=str(q.get("umo", "")).strip(),
                persona_id=str(q.get("persona_id", "")).strip(),
                scope_type=str(q.get("scope_type", "all")).strip() or "all",
                status=str(q.get("status", "all")).strip() or "all",
                query=str(q.get("q", q.get("query", ""))).strip(),
                limit=max(1, min(as_int(q.get("limit"), 50), 200)),
                offset=max(0, as_int(q.get("offset"), 0)),
            ), config, forbidden())
        )

    async def update_feedback_lesson(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        lesson_id = _req_id(q, "lesson_id")
        guidance = str(q["guidance"]).strip() if ("guidance" in q and q.get("guidance") is not None) else None
        situation = str(q["situation"]).strip() if ("situation" in q and q.get("situation") is not None) else None
        if guidance is not None and not guidance:
            raise ValueError("'guidance' cannot be empty.")
        kind = str(q["kind"]).strip().lower() if ("kind" in q and q.get("kind") is not None) else None
        if kind is not None and kind not in LESSON_KINDS:
            raise ValueError(f"Invalid kind '{kind}'; expected one of {sorted(LESSON_KINDS)}.")
        scope_type = str(q["scope_type"]).strip().lower() if ("scope_type" in q and q.get("scope_type") is not None) else None
        if scope_type is not None and scope_type not in LESSON_SCOPE_TYPES:
            raise ValueError(f"Invalid scope_type '{scope_type}'; expected one of {sorted(LESSON_SCOPE_TYPES)}.")
        status = str(q["status"]).strip().lower() if ("status" in q and q.get("status") is not None) else None
        if status is not None and status not in _LESSON_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {sorted(_LESSON_STATUSES)}.")
        reason = str(q.get("reason", "manual_edit")).strip() or "manual_edit"
        actor = str(q.get("actor", "admin")).strip() or "admin"

        def _save() -> dict[str, Any]:
            cur = store.feedback.get_lesson(lesson_id)
            if cur is None:
                raise KeyError(f"Expression lesson {lesson_id} not found.")
            feedback_health.require_readable(store, cur)
            if guidance is not None:
                _check_redlines(guidance, "guidance")
            if situation is not None:
                _check_redlines(situation, "situation")
            target_scope = scope_type or cur.scope_type
            if target_scope == "persona_global" and any(x is not None for x in (guidance, situation, scope_type)):
                combined = f"{cur.situation if situation is None else situation} {cur.guidance if guidance is None else guidance}".strip()
                if feedback_distill is not None and callable(getattr(feedback_distill, "_validate_desensitized_lesson", None)):
                    src_umo = cur.umo
                    if not src_umo and cur.source_feedback_ids:
                        src_fb = store.feedback.get_feedback(cur.source_feedback_ids[0])
                        src_umo = src_fb.umo if src_fb else ""
                    names, slang = feedback_distill._collect_desensitize_terms(src_umo, []) if src_umo else (set(), set())
                    if not feedback_distill._validate_desensitized_lesson(combined, umo=src_umo, member_names=names, group_slang=slang):
                        raise ValueError("persona_global lesson must be desensitized (no PII, UMO/group IDs, member names, or group slang).")
            umo_arg = str(q["umo"]).strip() if ("umo" in q and q.get("umo") is not None) else None
            updated = store.feedback.update_lesson(
                lesson_id,
                guidance=guidance, situation=situation, kind=kind, scope_type=scope_type,
                umo=umo_arg, status=status, reason=reason, actor=actor,
            )
            if updated is None:
                raise KeyError(f"Expression lesson {lesson_id} not found.")
            return {"lesson": updated.to_dict(), "revisions": store.feedback.list_lesson_revisions(lesson_id)}

        return await store.arun(_save)

    async def list_lesson_revisions(params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        lesson_id = _req_id(extract_args(params, **kwargs), "lesson_id")

        def _query() -> dict[str, Any]:
            lesson = store.feedback.get_lesson(lesson_id)
            feedback_health.require_readable(store, lesson)
            return {"lesson": lesson.to_dict() if lesson else None, "revisions": store.feedback.list_lesson_revisions(lesson_id)}

        return await store.arun(_query)

    async def rollback_feedback_lesson(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        lesson_id = _req_id(q, "lesson_id")
        raw_rev = q.get("target_revision")
        target_rev = as_int(raw_rev, 0) if raw_rev is not None and str(raw_rev).strip() != "" else None
        actor = str(q.get("actor", "admin")).strip() or "admin"

        def _run() -> dict[str, Any]:
            feedback_health.require_readable(store, store.feedback.get_lesson(lesson_id))
            rolled = store.feedback.rollback_lesson(lesson_id, target_revision=target_rev, actor=actor)
            if rolled is None:
                raise KeyError(f"Expression lesson {lesson_id} not found.")
            return {"lesson": rolled.to_dict(), "revisions": store.feedback.list_lesson_revisions(lesson_id)}

        return await store.arun(_run)

    async def delete_feedback_lesson(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        lesson_id = _req_id(extract_args(body=body, **kwargs), "lesson_id")
        return {"deleted": await store.arun(lambda: store.feedback.delete_lesson(lesson_id)), "lesson_id": lesson_id}

    async def run_feedback_distill(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        umo = str(q.get("umo", "")).strip()
        if not umo:
            raise ValueError("'umo' is required.")
        if feedback_distill is None:
            raise RuntimeError("Feedback distillation service is not configured.")
        return await feedback_distill.distill_lessons(
            umo, persona_id=str(q.get("persona_id", "")).strip(), force=as_bool(q.get("force"), False)
        )

    # ---- RL Dataset Export ------------------------------------------------

    async def export_feedback_dataset(body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        q = extract_args(body=body, **kwargs)
        fmt = str(q.get("format", q.get("fmt", "dpo"))).strip().lower() or "dpo"
        min_conf, since_ts, until_ts = as_opt_float(q.get("min_confidence")), as_opt_float(q.get("since_ts")), as_opt_float(q.get("until_ts"))
        return await store.arun(
            lambda: exporter.export_dataset(
                fmt=fmt,
                umo=str(q.get("umo", "")).strip(),
                persona_id=str(q.get("persona_id", "")).strip(),
                min_confidence=0.55 if min_conf is None else max(0.0, min(1.0, min_conf)),
                include_cold_room=as_bool(q.get("include_cold_room"), True),
                human_verified_only=as_bool(q.get("human_verified_only"), False),
                human_signal_only=as_bool(q.get("human_signal_only"), False),
                allow_synthetic_rewrite=as_bool(q.get("allow_synthetic_rewrite"), False),
                reviewed_only=as_bool(q.get("reviewed_only"), True),
                split=str(q.get("split") or "all"),
                include_private=as_bool(q.get("include_private"),False),
                anonymize=as_bool(q.get("anonymize"), True),
                dedup=as_bool(q.get("dedup"), True),
                since_ts=0.0 if since_ts is None else max(0.0, since_ts),
                until_ts=0.0 if until_ts is None else max(0.0, until_ts),
                limit=max(1, min(as_int(q.get("limit"), 5000), 20000)),
            )
        )

    from .services.feedback_review import queue, replay

    async def review_queue(params=None, **kwargs):
        q = extract_args(params, **kwargs)
        return await store.arun(lambda: queue(store, str(q.get("umo") or ""), q.get("cursor")))

    async def review_replay(body=None, **kwargs):
        q = extract_args(body=body, **kwargs)
        return await replay(store, feedback_eval, _req_id(q,"feedback_id"),
                            str(q.get("provider") or "").strip(),str(q.get("instruction") or ""))

    from .store import feedback_retry, learning_signals, review_board

    operations = review_board.ReviewOperations(store)

    async def signal_status(params=None, **kwargs):
        q = extract_args(params, **kwargs)
        return await store.arun(lambda: learning_signals.status(store, q))

    async def signal_submit(body=None, **kwargs):
        q = extract_args(body=body, **kwargs)
        return await store.arun(lambda: learning_signals.submit(store, q))

    async def review_workbench(params=None, **kwargs):
        q = extract_args(params, **kwargs)
        return await store.arun(lambda: review_board.board(store, q))

    async def review_change(body=None, **kwargs):
        q = extract_args(body=body, **kwargs)
        return await store.arun(lambda: operations.change(q))

    async def retry_status(params=None, **kwargs):
        q = extract_args(params, **kwargs)
        return await store.arun(lambda: feedback_retry.status(store, str(q.get("umo") or "").strip()))

    async def retry_resume(body=None, **kwargs):
        q = extract_args(body=body, **kwargs)
        if q.get("confirm") is not True:
            raise ValueError("请确认解除隔离")
        return await store.arun(lambda: feedback_retry.resume(
            store, str(q.get("umo") or "").strip(), str(q.get("batch") or "")))

    routes = (
        ("GET", f"{API_PREFIX}/reviews/signals", signal_status, "群内学习候选聚合状态"),
        ("POST", f"{API_PREFIX}/reviews/signals/submit", signal_submit, "逐条提交人工复核"),
        ("GET", f"{API_PREFIX}/feedback/health", lesson_health, "只读策略来源检查"),
        ("POST", f"{API_PREFIX}/feedback/guard", lesson_guard, "逐条隔离、解除或调整本群策略适用范围"),
        ("GET", f"{API_PREFIX}/reviews/board", review_workbench, "学习审核工作台"),
        ("POST", f"{API_PREFIX}/reviews/change", review_change, "预览或确认归档与恢复"),
        ("GET", f"{API_PREFIX}/feedback/retries", retry_status, "提炼失败批次"),
        ("POST", f"{API_PREFIX}/feedback/resume", retry_resume, "解除提炼隔离"),
        ("GET", f"{API_PREFIX}/feedback/queue", review_queue, "优先审核"),
        ("POST", f"{API_PREFIX}/feedback/replay", review_replay, "生成盲测候选"),
        ("GET", f"{API_PREFIX}/feedback/stats", get_feedback_stats, "查询发言效果反馈与 RL 可导出素材统计"),
        ("GET", f"{API_PREFIX}/feedback/cases", list_feedback_cases, "分页查询发言效果评估案例"),
        ("POST", f"{API_PREFIX}/feedback/cases/override", override_feedback_case, "人工改判发言效果、完善改进示范或调整 RL/置顶状态"),
        ("POST", f"{API_PREFIX}/feedback/cases/delete", delete_feedback_case, "删除单条发言效果案例"),
        ("POST", f"{API_PREFIX}/feedback/evaluate", run_feedback_evaluate, "手动触发成熟观察窗口发言的批量效果评估"),
        ("GET", f"{API_PREFIX}/feedback/lessons", list_feedback_lessons, "查询本群专属与跨群角色通用表达策略"),
        ("POST", f"{API_PREFIX}/feedback/lessons/update", update_feedback_lesson, "编辑、启停或调整表达策略作用域（含人格红线校验）"),
        ("GET", f"{API_PREFIX}/feedback/lessons/revisions", list_lesson_revisions, "查看表达策略版本历史与差异"),
        ("POST", f"{API_PREFIX}/feedback/lessons/rollback", rollback_feedback_lesson, "按版本回滚表达策略"),
        ("POST", f"{API_PREFIX}/feedback/lessons/delete", delete_feedback_lesson, "删除表达策略及其版本历史"),
        ("POST", f"{API_PREFIX}/feedback/distill", run_feedback_distill, "手动触发本群与跨群表达策略提炼"),
        ("POST", f"{API_PREFIX}/feedback/export", export_feedback_dataset, "一键脱敏导出 DPO/KTO/SFT/RL Trajectory JSONL 数据集"),
    )
    for method, path, fn, summary in routes:
        handle.register_api(method, path, fn, summary=summary)
