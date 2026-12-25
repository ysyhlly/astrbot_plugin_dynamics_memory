"""Expression lesson distillation, cross-group desensitization, and review/rollback governance."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

from chat_dynamics.sdk import ExtensionHandle
from chat_dynamics.sdk.model_profiles import supports as supports_local

from ..defaults import (
    DEFAULT_CONFIG,
    FEEDBACK_DISTILL_SYSTEM_PROMPT,
    LESSON_KINDS,
    PERSONA_REDLINE_FORBIDDEN_PHRASES,
)
from ..models import ExpressionLesson, ReviewItem, UtteranceFeedback
from ..store import UnifiedMemoryStore, feedback_retry
from .feedback_audience import check_existing, recipient, support
from .feedback_batches import BATCH_LIMIT, select_batch
from .feedback_eval import _cfg_float, _cfg_int, find_redline_violation
from .feedback_lineage import FeedbackLineage, is_group_umo, source_ids
from .feedback_utils import find_duplicate_lesson
from .feedback_verdict import effective_signal
from .learning import LearningService, PersonaRedlineError, _clip
from .text_utils import parse_json_object

logger = logging.getLogger("dynamics_memory.feedback_distill")

_DISTILL_CHAT_TIMEOUT_S = 90.0
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_QQ_ID_RE = re.compile(r"(?<!\d)[1-9]\d{5,11}(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_GENERIC_STOP = frozenset({
    "bot", "assistant", "system", "user", "admin", "default", "group", "private", "qq",
    "aiocqhttp", "onebot", "groupmessage", "friendmessage", "群友", "大家", "群主", "管理员",
})


def _normalize_lesson_key(raw: str, fallback: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", str(raw or "").strip().lower()).strip("_")
    return (clean or fallback)[:64]


def _extract_umo_tokens(umo: str) -> set[str]:
    raw = str(umo or "").strip()
    if not raw:
        return set()
    tokens: set[str] = {raw}
    parts = [p.strip() for p in re.split(r"[:/|]+", raw) if p.strip()]
    for idx, part in enumerate(parts):
        if part.casefold() in _GENERIC_STOP:
            continue
        if len(part) >= 4 or (idx == len(parts) - 1 and len(part) >= 2):
            tokens.add(part)
    return tokens


_LOCAL_RULES = (
    "\n每个数组最多1条，lesson_key 最多24字符，situation 最多24字，guidance 最多40字，引用最多4个不同编号，优先返回有多条证据支持的规律。"
    "禁止复述原话、个人信息或根据单一群友偏好推断跨群规则。跨群条目至少引用两条来自不同成员的记录。"
    "source_feedback_ids 必须从 cases 的 id 里选择，按升序排列，每个编号只写一次。不能用行号、成员编号或示例编号。"
    "若 member_id 非空，至少一个引用案例的 target_member_id 必须与之相同。两个数组都要返回。没有可泛化的规律时可全部留空。"
)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate feedback field")
    return fields


def _failure_reason(exc):
    if isinstance(exc, json.JSONDecodeError):
        return "json_syntax"
    return {
        "Unexpected fields": "fields", "Duplicate feedback field": "duplicate_field",
        "Invalid lesson list": "bucket_size", "Missing or invalid lesson sources": "sources",
        "Invalid lesson content": "content", "Unexpected lesson fields": "lesson_fields",
        "Oversized lesson": "length", "Invalid lesson kind": "kind",
        "Unexpected lesson recipient": "recipient", "Too many lessons": "count",
    }.get(str(exc), "other")


def _local_output(parsed, cases, compact=False):
    if not isinstance(parsed, dict) or set(parsed) != {"group_lessons", "persona_global_lessons"}:
        raise ValueError("Unexpected fields")
    lookup = {str(c.id): c for c in cases}
    for key in ("group_lessons", "persona_global_lessons"):
        rows = parsed.get(key)
        if not isinstance(rows, list) or len(rows) > 1:
            raise ValueError("Invalid lesson list")
        for row in rows:
            ids = row.get("source_feedback_ids") if isinstance(row, dict) else None
            if (not isinstance(ids, list) or not 1 <= len(ids) <= 4
                    or any(type(i) is not int or str(i) not in lookup for i in ids) or len(set(ids)) != len(ids)):
                raise ValueError("Missing or invalid lesson sources")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("guidance", "lesson_key", "situation")):
                raise ValueError("Invalid lesson content")
            fields = {"lesson_key", "guidance", "situation", "source_feedback_ids", "member_id", "kind", "confidence"}
            confidence = row.get("confidence", .75)
            if set(row) - fields or type(confidence) not in (int, float) or not 0 <= confidence <= 1:
                raise ValueError("Unexpected lesson fields")
            limits = (("guidance", 16 if compact else 40), ("situation", 16 if compact else 24), ("lesson_key", 24))
            if any(len(row[k]) > n for k, n in limits):
                raise ValueError("Oversized lesson")
            if row.get("kind") not in LESSON_KINDS:
                raise ValueError("Invalid lesson kind")
            if (member := str(row.get("member_id") or "").strip()) and member not in {lookup[str(i)].target_member_id for i in ids}:
                raise ValueError("Unexpected lesson recipient")


class FeedbackDistillService:
    """Distills evaluated utterance cases into group-local and desensitized persona-global lessons."""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        learning: LearningService,
        handle: ExtensionHandle,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.learning = learning
        self.handle = handle
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)
        self.last_error: str = ""
        self.last_error_at: float = 0.0
        self._umo_locks: dict[str, asyncio.Lock] = {}

    def _get_umo_lock(self, key: str) -> asyncio.Lock:
        if len(self._umo_locks) > 512:
            self._umo_locks = {k: v for k, v in self._umo_locks.items() if v.locked()}
        lock = self._umo_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._umo_locks[key] = lock
        return lock

    def _select_provider_id(self) -> str:
        return str(
            self.config.get("feedback_eval_provider_id")
            or self.config.get("provider_settings_background_llm_provider_id")
            or self.config.get("learning_analysis_provider")
            or self.config.get("provider_settings_llm_provider_id")
            or ""
        ).strip()

    def _forbidden_phrases(self) -> list[str]:
        try:
            return list(self.learning.get_redlines().get("forbidden_phrases") or ())
        except Exception:
            return list(PERSONA_REDLINE_FORBIDDEN_PHRASES)

    def _collect_desensitize_terms(self, umo: str, cases: list[UtteranceFeedback]) -> tuple[set[str], set[str]]:
        names: set[str] = {c.target_member_name.strip() for c in cases if len(c.target_member_name.strip()) >= 2}
        for sql in (
            "SELECT DISTINCT sender_name AS n FROM evidence WHERE umo = ? AND role = 'user' AND hidden = 0 LIMIT 200",
            "SELECT DISTINCT member_name AS n FROM social_members WHERE umo = ? LIMIT 200",
        ):
            for r in self.store.fetchall(sql, (umo,)):
                nm = str(r["n"] or "").strip()
                if len(nm) >= 2 and nm.casefold() not in _GENERIC_STOP:
                    names.add(nm)

        slang: set[str] = set()
        for r in self.store.fetchall(
            "SELECT trait_key FROM learning_traits WHERE umo = ? AND category IN ('slang', 'jargon') AND status = 'active'",
            (umo,),
        ):
            if len(t := str(r["trait_key"] or "").strip()) >= 2:
                slang.add(t)
        for r in self.store.fetchall(
            "SELECT name, aliases_json FROM chronicle_culture WHERE umo = ? AND status IN ('approved', 'active')",
            (umo,),
        ):
            if len(nm := str(r["name"] or "").strip()) >= 2:
                slang.add(nm)
            aliases = self.store.loads_json(r["aliases_json"], [])
            if isinstance(aliases, list):
                slang.update(s for a in aliases if len(s := str(a or "").strip()) >= 2)
        return names, slang

    def _validate_desensitized_lesson(
        self, text: str, *, umo: str, member_names: set[str], group_slang: set[str]
    ) -> bool:
        """Return True iff text contains no PII, UMO/group IDs, member names, or group-only slang."""
        raw = str(text or "").strip()
        if not raw or _PHONE_RE.search(raw) or _QQ_ID_RE.search(raw) or _EMAIL_RE.search(raw) or _URL_RE.search(raw):
            return False
        lower = raw.casefold()
        if any(tok.casefold() in lower for tok in _extract_umo_tokens(umo) if tok):
            return False
        if any(
            clean.casefold() in lower
            for name in member_names
            if len(clean := str(name or "").strip()) >= 2 and clean.casefold() not in _GENERIC_STOP
        ):
            return False
        return not any(clean.casefold() in lower for term in group_slang if len(clean := str(term or "").strip()) >= 2)

    def _build_distill_prompt(
        self, cases: list[UtteranceFeedback], existing: list[ExpressionLesson], *,
        output_limits: dict[str, bool] | None = None,
    ) -> str:
        payload = {
            "existing_lessons": [
                {
                    "scope_type": ls.scope_type, "lesson_key": ls.lesson_key, "kind": ls.kind,
                    "member_id": ls.member_id, "situation": _clip(ls.situation, 140),
                    "guidance": _clip(ls.guidance, 200), "effectiveness_score": ls.effectiveness_score,
                }
                for ls in existing[:24]
            ],
            "cases": [
                {
                    "id": c.id, "verdict": c.effective_verdict, "signal_type": effective_signal(c),
                    "is_cold_room": bool(c.is_cold_room), "confidence": c.confidence, "reward": c.reward,
                    "human_verified": bool(c.human_verified), "target_member_id": c.target_member_id,
                    "trigger_text": _clip(c.trigger_text, 220), "reply_text": _clip(c.reply_text, 260),
                    "diagnosis": _clip(c.diagnosis, 220), "rewrite": _clip(c.effective_rewrite, 220), "tags": c.tags[:6],
                }
                for c in cases
            ],
        }
        if output_limits is not None:
            payload["output_limits"] = output_limits
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    async def distill_lessons(self, umo: str, *, persona_id: str = "", force: bool = False) -> dict[str, Any]:
        """Distill undistilled evaluated feedback cases into group and persona-global lessons."""
        async with self._get_umo_lock(umo or "__all__"):
            return await self._distill_lessons_unlocked(umo, persona_id=persona_id, force=force)

    async def _distill_lessons_unlocked(self, umo: str, *, persona_id: str = "", force: bool = False) -> dict[str, Any]:
        def _empty(reason: str, **extra: Any) -> dict[str, Any]:
            return {"distilled_cases": 0, "group_lessons": 0, "global_lessons": 0, "queued_reviews": 0, "skipped_reason": reason, **extra}

        if not umo:
            return _empty("empty_umo")
        if not force and self.config.get("feedback_learning_enabled", True) is False:
            return _empty("disabled")

        min_cases = max(1, _cfg_int(self.config, "feedback_distill_min_cases", 10))
        pid = self._select_provider_id()
        local = supports_local(pid, "structured")

        batch = await self.store.arun(lambda: select_batch(self.store, umo, persona_id, min_cases))
        timing_cases, cases = batch.skipped, batch.content
        if timing_cases:
            def mark_timing():
                with self.store.transaction() as conn:
                    if not conn.in_transaction:
                        conn.execute("BEGIN IMMEDIATE")
                    lineage = FeedbackLineage(self.store)
                    safe = [c for c in timing_cases if self.store.feedback.get_feedback(c.id) == c and lineage.case(c)]
                    self.store.feedback.mark_cases_distilled([c.id for c in safe])
                    feedback_retry.clear(conn, safe)
            await self.store.arun(mark_timing)
        if not cases:
            return _empty("only_timing_miss" if timing_cases else "below_min_cases", timing_miss_skipped=len(timing_cases))
        if not force and len(cases) < min_cases:
            return _empty("below_min_cases", timing_miss_skipped=len(timing_cases))

        cases = cases[:BATCH_LIMIT]
        attempt = 0
        if local:
            selected = [c.id for c in cases[:max(12, min_cases)]]
            placeholders = ",".join("?" for _ in selected)
            retry = await self.store.arun(lambda: self.store.fetchone(
                f"SELECT MAX(attempts) AS n FROM feedback_retry WHERE case_id IN ({placeholders})", selected,
            ))
            attempt = int(retry["n"] or 0)
            # Shrink only on a later scheduled pass. Never acknowledge the tail.
            cases = cases[:max(min_cases, 12 >> attempt)]
        private = not is_group_umo(umo) or any(c.is_private for c in cases)
        eff_persona = persona_id or next((c.persona_id for c in reversed(cases) if c.persona_id), "")

        audience = support(cases)
        member = audience.sole if not audience.unknown else ""

        def _load_ctx() -> tuple[list[ExpressionLesson], set[str], set[str], list[str]]:
            existing = self.store.feedback.list_active_lessons(umo, persona_id=eff_persona, member_id=member, include_global=bool(self.config.get("feedback_cross_group_lessons_enabled", True)))
            names, slang = self._collect_desensitize_terms(umo, cases)
            return existing, names, slang, self._forbidden_phrases()

        existing_lessons, member_names, group_slang, forbidden = await self.store.arun(_load_ctx)
        allow_global = (not private and bool(self.config.get("feedback_cross_group_lessons_enabled", True))
                        and audience.general)
        prompt = self._build_distill_prompt(
            cases, existing_lessons[:8] if local else existing_lessons,
            output_limits={"compact": bool(attempt), "allow_global": allow_global} if local else None,
        )
        rules = (_LOCAL_RULES if local else "") + (
            "\n按实际引用案例判断适用对象。仅一人时保留给本人。跨人规则需至少两位已知成员、相隔一小时的支持。"
        )
        if local and attempt:
            rules += "\n两数组合计最多一条，场景和建议各不超过16字。"
        if private:
            rules += "\n私聊只可形成本会话内的建议，persona_global_lessons 必须为空。"
        elif not allow_global:
            rules += "\n本批仅可形成本群建议，persona_global_lessons 必须为空。"
        options = {"group_sampling": "feedback_distill", "call_type": "feedback_distill"} if local else {}
        valid_ids = {c.id for c in cases}
        received = False
        try:
            raw_reply = await self.handle.llm.chat(
                prompt, system=FEEDBACK_DISTILL_SYSTEM_PROMPT + rules, provider_id=pid,
                timeout=_DISTILL_CHAT_TIMEOUT_S, umo=umo, **options,
            )
            received = True
            parsed = json.loads(raw_reply, object_pairs_hook=_unique_fields) if local else parse_json_object(raw_reply)
            if not local:
                # Only omission qualifies for compatibility with old providers. Never
                # replace explicit bad references with examples from another source.
                for field in ("group_lessons", "persona_global_lessons"):
                    rows = parsed.get(field)
                    for row in rows if isinstance(rows, list) else ():
                        if isinstance(row, dict) and "source_feedback_ids" in row:
                            refs = source_ids(row["source_feedback_ids"])
                            if not refs or not refs <= valid_ids:
                                raise ValueError("Invalid feedback sources")
                        if isinstance(row, dict) and row.get("member_id"):
                            ids = row.get("source_feedback_ids", [c.id for c in cases])
                            recipient(umo, str(row["member_id"]).strip(), support([c for c in cases if c.id in ids]))
            if local:
                _local_output(parsed, cases, compact=bool(attempt))
                if attempt and sum(map(len, parsed.values())) > 1:
                    raise ValueError("Too many lessons")
        except Exception as exc:
            code = "truncated" if "truncat" in str(exc).lower() else (
                "timeout" if isinstance(exc, TimeoutError) else "invalid_output" if received else "provider")
            self.last_error, self.last_error_at = code, time.time()
            # Never log model content, provider exceptions, member identifiers or raw prompts.
            reason = _failure_reason(exc) if received else "request"
            logger.warning("Feedback distillation failed (%s, %s)", code, reason)
            state = await self.store.arun(lambda: feedback_retry.fail(self.store, cases, code))
            return _empty("llm_error", error=code, **state)

        self.last_error, self.last_error_at = "", 0.0
        fallback_ids = [c.id for c in cases]
        cross_enabled = not private and bool(self.config.get("feedback_cross_group_lessons_enabled", True))
        review_mode = str(self.config.get("feedback_lesson_review_mode", "auto") or "auto").strip().lower()

        candidates: list[ExpressionLesson] = []
        downgraded = set()
        dedup_merged = 0
        dedup_skipped = 0
        pool_for_dedup: list[ExpressionLesson] = list(existing_lessons)
        for bucket_key, target_scope in (("group_lessons", "group"), ("persona_global_lessons", "persona_global")):
            raw_list = parsed.get(bucket_key)
            if not isinstance(raw_list, list):
                continue
            for idx, entry in enumerate(raw_list):
                if not isinstance(entry, dict):
                    continue
                guidance = str(entry.get("guidance") or "").strip()[:1000]
                situation = str(entry.get("situation") or "").strip()[:500]
                if not guidance:
                    continue
                kind = str(entry.get("kind") or "do").strip().lower()
                kind = kind if kind in LESSON_KINDS else "do"
                key = _normalize_lesson_key(str(entry.get("lesson_key") or ""), f"{target_scope}_{kind}_{idx + 1}")
                if find_redline_violation(f"{key} {situation} {guidance}", forbidden):
                    logger.debug("Dropped redline-violating lesson '%s' in %s", key, umo)
                    continue

                src_ids = entry.get("source_feedback_ids", fallback_ids)
                scope = target_scope
                lesson_umo = "" if scope == "persona_global" else umo
                cited = support([c for c in cases if c.id in src_ids])
                member_id = recipient(umo, str(entry.get("member_id") or "").strip(), cited)

                if scope == "persona_global":
                    ok = self._validate_desensitized_lesson(f"{key} {situation} {guidance}", umo=umo, member_names=member_names, group_slang=group_slang)
                    if not (cross_enabled and ok and cited.general and not member_id and "source_feedback_ids" in entry):
                        # Never sidestep quarantine by silently changing an existing global key.
                        downgraded.add(key)
                        scope, lesson_umo = "group", umo

                cand = ExpressionLesson(
                    scope_type=scope, umo=lesson_umo, persona_id=eff_persona, member_id=member_id,
                    lesson_key=key, kind=kind, situation=situation, guidance=guidance,
                    source_feedback_ids=list(dict.fromkeys(src_ids)),
                    confidence=max(0.0, min(1.0, _cfg_float(entry, "confidence", 0.75))),
                    # The old auto setting may retain a personal/local rule. It
                    # must never approve a proposal for use with other members.
                    status="pending_review" if review_mode != "auto" or (not private and not member_id) else "active",
                )
                dup = find_duplicate_lesson(cand, pool_for_dedup)
                if dup is not None:
                    if dup.id <= 0:
                        # Duplicate inside the same distillation batch -> merge source_feedback_ids and skip duplicate.
                        dup.source_feedback_ids = list(dict.fromkeys([*dup.source_feedback_ids, *cand.source_feedback_ids]))[:50]
                        dedup_skipped += 1
                        continue
                    # Near-duplicate of an existing active lesson -> update in-place under the existing key.
                    cand.lesson_key = dup.lesson_key
                    dedup_merged += 1
                candidates.append(cand)
                pool_for_dedup.append(cand)

        case_ev_map = {c.id: list(c.evidence_ids) for c in cases}
        max_avoid = max(1, _cfg_int(self.config, "feedback_max_active_avoid_lessons", 6))

        def _commit() -> tuple[int, int, int, int]:
            g_cnt, gl_cnt, q_cnt = 0, 0, 0
            for ls in candidates:
                if ls.lesson_key in downgraded:
                    previous = self.store.fetchone("""SELECT id FROM expression_lessons WHERE scope_type='persona_global'
                        AND persona_id=? AND lesson_key=?""", (ls.persona_id, ls.lesson_key))
                    if previous and not FeedbackLineage(self.store).lesson(previous, umo):
                        raise ValueError("Lesson has unavailable sources")
                if ls.status == "pending_review":
                    resolved_ev_ids = list(
                        dict.fromkeys(
                            eid
                            for fid in ls.source_feedback_ids
                            for eid in case_ev_map.get(fid, ())
                            if int(eid) > 0
                        )
                    )[:20]
                    self.store.enqueue_review(ReviewItem(
                        umo=umo, persona_id=eff_persona, domain="learning", kind="expression_lesson",
                        title=f"[{ls.scope_type}/{ls.kind}] {ls.lesson_key}", payload=ls.to_dict(),
                        evidence_ids=resolved_ev_ids, reason=f"发言效果提炼策略（{ls.scope_type}）",
                    ))
                    q_cnt += 1
                else:
                    check_existing(self.store, ls, automatic=True)
                    saved, _ = self.store.feedback.upsert_lesson(ls, reason="feedback_distill", actor="system")
                    if not FeedbackLineage(self.store).lesson(saved.to_dict(), umo):
                        raise ValueError("Lesson has unavailable sources")
                    if saved.scope_type == "persona_global":
                        gl_cnt += 1
                    else:
                        g_cnt += 1
            archived_avoid = self.store.feedback.enforce_avoid_lesson_cap(
                umo, persona_id=eff_persona, max_avoid=max_avoid
            ) if g_cnt or gl_cnt else 0
            self.store.feedback.mark_cases_distilled([c.id for c in cases])
            return g_cnt, gl_cnt, q_cnt, archived_avoid

        def _checked_commit():
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                lineage = FeedbackLineage(self.store)
                for case in cases:
                    saved = self.store.feedback.get_feedback(case.id)
                    if saved != case or saved.distilled or not lineage.case(saved):
                        raise ValueError("Feedback changed during distillation")
                for lesson in existing_lessons[:8 if local else 24]:
                    if not lineage.lesson(lesson.to_dict(), umo, member_id=member) or self.store.feedback.get_lesson(lesson.id) != lesson:
                        raise ValueError("Lesson changed during distillation")
                result = _commit()
                feedback_retry.clear(conn, cases)
                return result

        try:
            g_cnt, gl_cnt, q_cnt, archived_avoid = await self.store.arun(_checked_commit)
        except Exception as exc:
            self.last_error, self.last_error_at = type(exc).__name__, time.time()
            logger.warning("Feedback write rolled back (%s)", self.last_error)
            state = await self.store.arun(lambda: feedback_retry.fail(self.store, cases, "write"))
            return _empty("write_error", error=self.last_error, **state)
        return {
            "distilled_cases": len(cases),
            "timing_miss_skipped": len(timing_cases),
            "group_lessons": g_cnt,
            "global_lessons": gl_cnt,
            "queued_reviews": q_cnt,
            "dedup_merged": dedup_merged,
            "dedup_skipped": dedup_skipped,
            "archived_avoid_lessons": archived_avoid,
            "skipped_reason": "",
        }

    # ---- Unified Review Queue Approval & Rollback -------------------------

    def apply_review(self, review: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
        """Approve a queued expression_lesson review item after persona redline verification."""
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            original = self.store.get_review(review.id)
            if not original or original.status != "pending" or original != review:
                raise ValueError("Review changed or is no longer pending")
            return self._approve(original, actor)

    def _approve(self, review: ReviewItem, actor: str) -> dict[str, Any]:
        payload = review.payload if isinstance(review.payload, dict) else {}
        guidance = str(payload.get("guidance") or "").strip()[:1000]
        situation = str(payload.get("situation") or "").strip()[:500]
        key = _normalize_lesson_key(str(payload.get("lesson_key") or ""), f"lesson_{review.id}")
        if not guidance:
            raise ValueError("Expression lesson review payload requires non-empty guidance.")
        if viol := find_redline_violation(f"{key} {situation} {guidance}", self._forbidden_phrases()):
            raise PersonaRedlineError(f"Persona redline violated by forbidden directive '{viol}'.")

        scope = "persona_global" if str(payload.get("scope_type") or "") == "persona_global" else "group"
        kind = str(payload.get("kind") or "do").strip().lower()
        kind = kind if kind in LESSON_KINDS else "do"
        src_ids = sorted(source_ids(payload.get("source_feedback_ids")))
        if not src_ids or not review.umo or payload.get("umo") not in (None, "", review.umo):
            raise ValueError("Missing or conflicting lesson origin")
        lineage = FeedbackLineage(self.store)
        sources = [self.store.feedback.get_feedback(i) for i in src_ids]
        if (review.kind != "expression_lesson" or review.domain != "learning"
                or payload.get("persona_id", review.persona_id) != review.persona_id
                or any(not c or c.umo != review.umo or c.window_status != "evaluated"
                       or c.rl_excluded or c.persona_id not in ("", review.persona_id)
                       or not lineage.case(c) for c in sources)):
            raise ValueError("Unavailable lesson sources")
        cited = support(sources)
        member = recipient(review.umo, str(payload.get("member_id") or "").strip(), cited)
        if scope == "persona_global":
            if member or not cited.general or not is_group_umo(review.umo) or not self.config.get("feedback_cross_group_lessons_enabled", True):
                raise ValueError("Cannot promote this lesson")
            names, slang = self._collect_desensitize_terms(review.umo, sources)
            if not self._validate_desensitized_lesson(
                f"{key} {situation} {guidance}", umo=review.umo, member_names=names, group_slang=slang
            ):
                raise ValueError("Lesson is not desensitized")
        lesson = ExpressionLesson(
            scope_type=scope, umo="" if scope == "persona_global" else str(payload.get("umo") or review.umo),
            persona_id=review.persona_id, member_id=member,
            lesson_key=key, kind=kind, situation=situation, guidance=guidance,
            examples=list(payload.get("examples") or []) if isinstance(payload.get("examples"), list) else [],
            source_feedback_ids=src_ids, confidence=max(0.0, min(1.0, _cfg_float(payload, "confidence", 0.75))),
            status="active",
        )
        check_existing(self.store, lesson, automatic=False)
        saved, before = self.store.feedback.upsert_lesson(lesson, reason=review.reason or "review_approved", actor=actor)
        self.store.set_review_status(review.id, "approved", actor=actor, before=before, target_id=str(saved.id))
        if not FeedbackLineage(self.store).lesson(saved.to_dict(), review.umo):
            raise ValueError("Lesson has unavailable sources")
        return {"review_id": review.id, "domain": "learning", "status": "approved", "lesson": saved.to_dict()}

    def rollback_review(self, review: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
        """Roll back an approved expression_lesson review item to its previous revision."""
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            if (self.store.get_review(review.id) != review or review.status != "approved"
                    or review.kind != "expression_lesson" or not review.target_id.isdigit()):
                raise ValueError("策略审核状态已改变")
            lesson_id = int(review.target_id)
            current = self.store.feedback.get_lesson(lesson_id)
            prev_rev = review.before.get("revision", 0)
            if (not current or current.status != "active" or current.revision != prev_rev + 1
                    or current.persona_id != review.persona_id or current.umo not in ("", review.umo)
                    or current.updated_at > review.updated_at):
                raise ValueError("策略状态或版本已改变")
            rolled = self.store.feedback.rollback_lesson(lesson_id, target_revision=prev_rev or None, actor=actor)
            self.store.set_review_status(review.id, "rolled_back", actor=actor)
            return {"review_id": review.id, "domain": "learning", "status": "rolled_back", "lesson": rolled.to_dict()}
