"""Utterance feedback tracking, batched LLM evaluation, reward calculation, and reply injection."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from typing import Any

from chat_dynamics.sdk import ExtensionHandle, ReplySentEvent
from chat_dynamics.sdk.model_profiles import supports as supports_local

from ..defaults import (
    DEFAULT_CONFIG,
    FEEDBACK_EVAL_SYSTEM_PROMPT,
    FEEDBACK_SIGNAL_TYPES,
    FEEDBACK_VERDICTS,
    PERSONA_REDLINE_FORBIDDEN_PHRASES,
)
from ..models import UtteranceFeedback
from ..store import UnifiedMemoryStore
from . import feedback_quality as quality
from .commands import normalize_persona_id
from .feedback_emoji import compute_emoji_score_for_config
from .feedback_lineage import FeedbackLineage, is_private_umo
from .feedback_scoring import DOWNGRADE_NOTE, contribution, judge_input, score_reactions
from .feedback_utils import (
    SIGNAL_BASE_REWARD as _SIGNAL_BASE_REWARD,  # noqa: F401
)
from .feedback_utils import (
    SIGNAL_TO_VERDICT as _SIGNAL_TO_VERDICT,
)
from .feedback_utils import (
    cfg_float as _cfg_float,
)
from .feedback_utils import (
    cfg_int as _cfg_int,
)
from .feedback_utils import (
    coerce_int_list as _coerce_int_list,
)
from .feedback_utils import (
    compact_user_prompt,
    find_redline_violation,
    is_timing_miss,
)
from .feedback_utils import (
    compute_reward as compute_reward,
)
from .feedback_utils import (
    is_meta_advice_rewrite as _is_meta_advice_rewrite,
)
from .feedback_utils import (
    safe_int as _safe_int,
)
from .feedback_utils import (
    sanitize_history as _sanitize_history,
)
from .learning import LearningService, _clip
from .text_utils import build_fts_query, index_text, parse_json_object

logger = logging.getLogger("dynamics_memory.feedback_eval")

_EVAL_CHAT_TIMEOUT_S = 90.0
_FEEDBACK_GUARDRAIL_HEADER = (
    "以下为过往真实互动效果参考，仅用于拿捏表达节奏、分寸与避坑；"
    "严禁照抄复读原话，严禁为了迎合群友而改变自身人设、立场与核心喜恶。"
)
_COLD_SIGNALS = frozenset({"cold_room_ignored", "topic_shift"})


class FeedbackEvalService:
    """Tracks bot replies, evaluates matured reaction windows in batches, and injects expression feedback."""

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

    # ---- 1. Record Bot Reply ----------------------------------------------

    def find_sent_reply(self, event: ReplySentEvent) -> UtteranceFeedback | None:
        """Look up the delivery before taking any new feedback side effects."""
        meta = event.metadata if isinstance(event.metadata, dict) else {}
        for mid in (meta.get("platform_msg_ids") or [])[:16]:
            existing = self.store.feedback.find_by_platform_msg_id(event.umo, str(mid).strip())
            if existing:
                return existing
        bot_id = str(meta.get("bot_msg_id") or "").strip()[:120]
        if bot_id:
            row = self.store.fetchone(
                "SELECT id FROM utterance_feedback WHERE umo=? AND bot_msg_id=? LIMIT 1", (event.umo, bot_id)
            )
        else:
            row = self.store.fetchone(
                "SELECT id FROM utterance_feedback WHERE umo=? AND replied_at=? AND trigger_msg_id=? "
                "AND reply_text=? AND persona_id=? AND bot_msg_id='' AND platform_msg_ids_json='[]' LIMIT 1",
                (event.umo, event.timestamp, str(meta.get("trigger_msg_id") or "").strip()[:120],
                 event.reply_text.strip()[:4000], normalize_persona_id(event.persona_id, self.config)),
            )
        return self.store.feedback.get_feedback(row["id"]) if row else None

    def record_bot_reply(self, event: ReplySentEvent, bot_evidence_id: int) -> UtteranceFeedback | None:
        """Persist a newly sent bot reply as a pending utterance for window observation."""
        if self.config.get("feedback_learning_enabled", True) is False:
            return None
        reply_text = str(event.reply_text or "").strip()
        if not event.umo or not reply_text:
            return None

        meta = event.metadata if isinstance(event.metadata, dict) else {}
        bot_msg_id = str(meta.get("bot_msg_id") or "").strip()[:120]
        trigger_msg_id = str(meta.get("trigger_msg_id") or "").strip()[:120]
        target_id = str(meta.get("trigger_sender_id") or "").strip()[:120]
        target_name = str(meta.get("trigger_sender_name") or "").strip()[:120]
        trigger_text = str(meta.get("trigger_text") or "").strip()[:1000]

        trigger_ids = []
        if trigger_msg_id:
            row = self.store.fetchone(
                "SELECT id, sender_id, sender_name, text FROM evidence WHERE umo = ? AND message_id = ? ORDER BY id DESC LIMIT 1",
                (event.umo, trigger_msg_id),
            )
            if row:
                trigger_ids.append(row["id"])
                target_id = target_id or str(row["sender_id"] or "").strip()[:120]
                target_name = target_name or str(row["sender_name"] or "").strip()[:120]
                trigger_text = trigger_text or str(row["text"] or "").strip()[:1000]

        if target_id and self.store.fetchone(
            "SELECT 1 FROM privacy_hides WHERE umo = ? AND target_type = 'member' AND target_id = ?",
            (event.umo, target_id),
        ) is not None:
            return None

        rl = meta.get("rl_rollout") if isinstance(meta.get("rl_rollout"), dict) else {}
        p_prompt, s_prompt = str(rl.get("persona_prompt") or ""), str(rl.get("system_prompt") or "")
        persona_hash = self.store.feedback.put_prompt_snapshot("persona", p_prompt) if p_prompt else ""
        system_hash = self.store.feedback.put_prompt_snapshot("system", s_prompt) if s_prompt else ""
        hidden_members = {
            str(r["target_id"])
            for r in self.store.fetchall("SELECT target_id FROM privacy_hides WHERE umo = ? AND target_type = 'member'", (event.umo,))
        }
        history = [
            h for h in _sanitize_history(rl.get("history"))
            if not hidden_members or str(h.get("user_id") or "") not in hidden_members
        ]

        ctx_parts = [f"{h['sender_name'] or h['role']}: {_clip(h['text'], 80)}" for h in history[-3:]]
        ctx_summary = " | ".join(ctx_parts)[:500] if ctx_parts else _clip(trigger_text, 240)
        segments = [str(s).strip() for s in (event.segments or []) if str(s or "").strip()] or [reply_text]
        p_msg_ids = [str(x).strip() for x in (meta.get("platform_msg_ids") or []) if str(x).strip()][:16]

        item = UtteranceFeedback(
            umo=event.umo, group_id=str(event.group_id or ""),
            persona_id=normalize_persona_id(event.persona_id, self.config),
            is_private=is_private_umo(event.umo) or bool(meta.get("is_private", False)), bot_evidence_id=max(0, int(bot_evidence_id or 0)),
            bot_msg_id=bot_msg_id, trigger_msg_id=trigger_msg_id, evidence_ids=trigger_ids, target_member_id=target_id,
            target_member_name=target_name, context_summary=ctx_summary, trigger_text=trigger_text,
            reply_text=reply_text[:4000], draft_text=str(meta.get("draft_text") or "").strip()[:4000],
            sent_segments=segments, vibe_mode=str(meta.get("vibe_mode") or "").strip()[:64],
            is_direct=bool(meta.get("is_direct", False)), is_ongoing=bool(meta.get("is_ongoing", False)),
            replied_at=float(event.timestamp or time.time()), platform_msg_ids=p_msg_ids,
            injected_case_ids=_coerce_int_list(meta.get("feedback_injected_case_ids")),
            injected_lesson_ids=_coerce_int_list(meta.get("feedback_injected_lesson_ids")),
            provider_id=str(rl.get("provider_id") or "").strip()[:120],
            model_name=str(rl.get("model_name") or "").strip()[:120],
            persona_prompt_hash=persona_hash, system_prompt_hash=system_hash,
            user_prompt=compact_user_prompt(str(rl.get("user_prompt") or ""), max_chars=4000), history_messages=history,
        )
        tok = str(self.config.get("tokenizer", "builtin"))
        idx_src = " ".join(p for p in (trigger_text, reply_text, ctx_summary, target_name) if p)
        tokens = index_text(idx_src, tokenizer=tok)
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            if duplicate := self.find_sent_reply(event):
                return duplicate
            lineage = FeedbackLineage(self.store)
            cases = [
                i for i in item.injected_case_ids if (case := self.store.feedback.get_feedback(i))
                and case.umo == item.umo and case.target_member_id in ("", item.target_member_id) and case.window_status == "evaluated" and lineage.case(case, persona_id=item.persona_id)
            ]
            lessons = [i for i in item.injected_lesson_ids if lineage.lesson({"id": i}, item.umo, persona_id=item.persona_id, member_id=item.target_member_id)]
            self.store.feedback.record_injection(cases, lessons, now=item.replied_at)
            return self.store.feedback.create_pending_utterance(item, indexed_tokens=tokens)

    # ---- 2. Batched Window Evaluation & Closed-Loop Backprop --------------

    def _build_eval_prompt(self, candidates: list[dict[str, Any]], now: float) -> str:
        items: list[dict[str, Any]] = []
        for cand in candidates:
            fb: UtteranceFeedback = cand["feedback"]
            pre = [{"role": p["role"], "sender_name": p["sender_name"] or p["sender_id"], "text": _clip(str(p["text"]), 200)} for p in cand["pre_context"][-5:]]
            fups = [
                {
                    "attribution": f.get("attribution","background"),
                    "dt_seconds": f["dt_seconds"], "sender_name": f["sender_name"] or f["sender_id"],
                    "is_target_speaker": bool(f["is_target_speaker"]), "reply_to_bot": bool(f["reply_to_bot"]),
                    "mentions_bot": bool(f["mentions_bot"]), "text": _clip(str(f["text"]), 240),
                }
                for f in cand["followups"][:8]
            ]
            item_d: dict[str, Any] = {
                "feedback_id": fb.id, "is_private": bool(fb.is_private), "vibe_mode": fb.vibe_mode,
                "is_direct": bool(fb.is_direct), "is_ongoing": bool(fb.is_ongoing),
                "target_speaker": fb.target_member_name or fb.target_member_id,
                "pre_context": pre, "trigger_text": _clip(fb.trigger_text, 400),
                "reply_text": _clip(fb.reply_text, 600), "followups": fups,
                "followup_count": len(fups), "window_elapsed_seconds": round(max(0.0, now - fb.replied_at), 1),
            }
            if fb.emoji_reactions:
                es = compute_emoji_score_for_config(fb.emoji_reactions, self.config)
                item_d["emoji_reactions"] = {
                    "summary": es["summary"], "bonus": es["bonus"],
                    "items": [{"emoji": r.get("emoji_name") or r.get("emoji_id"), "polarity": r.get("polarity"), "trusted": bool(r.get("is_trusted"))} for r in fb.emoji_reactions[:12]],
                }
            items.append(item_d)
        return json.dumps({"items": items}, ensure_ascii=False, separators=(",", ":"))

    async def evaluate_matured_batch(
        self,
        umo: str = "",
        *,
        persona_id: str = "",
        force_all: bool = False,
        retry_failed: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate a batch of matured bot utterances via background LLM and backprop outcomes."""
        async with self._get_umo_lock(umo or "__all__"):
            return await self._evaluate_matured_batch_unlocked(
                umo, persona_id=persona_id, force_all=force_all, retry_failed=retry_failed, limit=limit
            )

    async def _evaluate_matured_batch_unlocked(
        self,
        umo: str = "",
        *,
        persona_id: str = "",
        force_all: bool = False,
        retry_failed: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        if retry_failed:
            await self.store.arun(lambda: self.store.feedback.reset_failed_for_retry(umo, persona_id=persona_id))
        min_w = max(0.0, _cfg_float(self.config, "feedback_window_min_seconds", 60.0))
        max_w = max(min_w, _cfg_float(self.config, "feedback_window_max_seconds", 300.0))
        fup_n = max(1, _cfg_int(self.config, "feedback_window_followup_count", 6))
        batch_lim = max(1, min(20, int(limit) if limit is not None else _cfg_int(self.config, "feedback_eval_batch_size", 5)))
        candidates = await self.store.arun(lambda: self.store.feedback.find_matured_pending(
            umo, persona_id=persona_id, now=now, min_wait_s=min_w, max_wait_s=max_w,
            followup_trigger_count=fup_n, limit=batch_lim, force_all=force_all,
        ))
        if not candidates:
            return {"evaluated": 0, "failed": 0, "skipped": 0, "results": []}

        pid = self._select_provider_id()
        custom_rubric = str(self.config.get("feedback_eval_custom_rubric") or "").strip()[:1200]
        sys_prompt = (
            f"{FEEDBACK_EVAL_SYSTEM_PROMPT}\n补充严格评判准则：\n{custom_rubric}"
            if custom_rubric else FEEDBACK_EVAL_SYSTEM_PROMPT
        )
        async def assess(batch, depth=0):
            expected = {c["feedback"].id for c in batch}
            found = {}
            try:
                raw_reply = await self.handle.llm.chat(
                    self._build_eval_prompt(batch, now), system=sys_prompt + quality.RUBRIC, provider_id=pid,
                    timeout=_EVAL_CHAT_TIMEOUT_S, umo=batch[0]["feedback"].umo,
                    **({"group_sampling": "feedback_eval", "call_type": "feedback_eval"}
                       if supports_local(pid, "structured") else {}),
                )
                obj = parse_json_object(raw_reply)
                entries = obj.get("evaluations", [obj])
                if isinstance(entries, list):
                    for item in entries:
                        if not isinstance(item,dict):
                            continue
                        fid = _safe_int(item.get("feedback_id"))
                        if fid in expected and (item.get("verdict") in FEEDBACK_VERDICTS
                                                or item.get("signal_type") in _SIGNAL_TO_VERDICT):
                            found[fid] = item
                error = "Missing or invalid evaluation"
            except (ValueError,TypeError) as exc:
                error = f"{type(exc).__name__}: {exc}"[:240]
            except Exception as exc:
                self.last_error, self.last_error_at = str(exc)[:200],time.time()
                logger.warning("Evaluation unavailable, retry next cycle: %s",type(exc).__name__)
                return []
            missing = [c for c in batch if c["feedback"].id not in found]
            results = list(found.values())
            if missing and depth < 3:
                n = max(1, len(missing)//2)
                for i in range(0,len(missing),n):
                    results.extend(await assess(missing[i:i+n],depth+1 if len(batch)>1 else 3))
            elif missing:
                self.last_error, self.last_error_at = error, time.time()
                for case in missing:
                    await self.store.arun(lambda i=case["feedback"].id: self.store.feedback.mark_eval_failed(i,error))
            return results

        self.last_error, self.last_error_at = "", 0.0
        raw_evals = []
        batches = {}
        for case in candidates:
            fb = case["feedback"]
            batches.setdefault((fb.umo,fb.persona_id),[]).append(case)
        for batch in batches.values():
            raw_evals.extend(await assess(batch))
        if not raw_evals:
            return {"evaluated":0,"failed":len(candidates),"skipped":0,"error":self.last_error,"results":[]}

        cand_map = {int(c["feedback"].id): c for c in candidates}
        forbidden = await self.store.arun(self._forbidden_phrases)
        tok = str(self.config.get("tokenizer", "builtin"))
        evaluated, failed, seen_ids, results = 0, len(candidates)-len(raw_evals), set(), []

        for entry in raw_evals:
            if not isinstance(entry, dict):
                continue
            fid = _safe_int(entry.get("feedback_id"))
            if fid is None or fid not in cand_map or fid in seen_ids:
                continue
            seen_ids.add(fid)
            cand = cand_map[fid]

            sig = str(entry.get("signal_type") or "").strip().lower()
            verdict = str(entry.get("verdict") or "").strip().lower()
            if verdict not in FEEDBACK_VERDICTS:
                verdict = _SIGNAL_TO_VERDICT.get(sig, "")
            if verdict not in FEEDBACK_VERDICTS:
                await self.store.arun(lambda i=fid: self.store.feedback.mark_eval_failed(i, "Invalid verdict in eval output"))
                failed += 1
                continue

            is_cold = (bool(entry.get("is_cold_room", False)) or sig in _COLD_SIGNALS) and verdict != "positive" and sig != "natural_closure"
            if sig not in FEEDBACK_SIGNAL_TYPES:
                sig = "continued_engagement" if verdict == "positive" else "natural_closure" if verdict == "neutral" else ("cold_room_ignored" if is_cold else "explicit_negative")

            conf = max(0.0, min(1.0, _cfg_float(entry, "confidence", 0.7)))
            raw_tags = entry.get("tags")
            tags = [str(t).strip()[:32] for t in raw_tags if str(t or "").strip()][:8] if isinstance(raw_tags, list) else []
            diagnosis = str(entry.get("diagnosis") or "").strip()[:1000]
            rewrite = str(entry.get("suggested_rewrite") or "").strip()[:2000]

            judge = judge_input(verdict, sig, is_cold, conf, entry)
            saved_fb = await self.store.arun(lambda c=cand, j=judge, t=tags, d=diagnosis, rw=rewrite:
                self._save_current(c, j, t, d, rw, forbidden, tok, pid, now))
            if saved_fb is not None:
                evaluated += 1
                results.append(saved_fb.to_dict())
            else:
                failed += 1

        return {"evaluated": evaluated, "failed": failed, "skipped": max(0, len(candidates) - evaluated - failed), "results": results}

    def _save_current(self, cand, judge, tags, diagnosis, rewrite, forbidden, tokenizer, provider, now):
        """Re-read reactions and recheck evidence under the same lock as the score and its outcomes."""
        original = cand["feedback"]
        followups = cand["followups"]
        ids = [original.bot_evidence_id, *(row["evidence_id"] for row in (*cand["pre_context"], *followups))]
        evidence = [i for i in ids if i > 0]
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            fb = self.store.feedback.get_feedback(original.id)
            lineage = FeedbackLineage(self.store)
            if (not fb or fb.window_status != "pending" or fb.human_verdict
                    or (fb.umo, fb.persona_id) != (original.umo, original.persona_id)
                    or not lineage.case(fb) or not lineage.visibility.evidence(fb.umo, fb.persona_id, set(evidence))):
                return None
            emoji = compute_emoji_score_for_config(fb.emoji_reactions, self.config)
            scored = score_reactions(replace(fb, tags=tags, reaction_window=followups), emoji, judge=judge)
            bd = scored.reward_breakdown
            if judge["verdict"] == "positive" and not followups and not emoji["has_clear_positive"]:
                if DOWNGRADE_NOTE not in diagnosis:
                    diagnosis = (diagnosis + DOWNGRADE_NOTE)[:1000]
            if bd.get("rating_conflict"):
                diagnosis, tags = "判词与原始信号矛盾，等待人工评级。", ["判词冲突"]
            if bd.get("soft_boundary"):
                diagnosis, tags = "对方要求收住当前表达，态度未确认，暂不参与正负学习。", ["边界待确认"]
            if (bd["insufficient"] or scored.signal_type == "natural_closure" or bd["is_timing_miss"]
                    or (scored.verdict == "negative" and _is_meta_advice_rewrite(rewrite))
                    or (rewrite and find_redline_violation(rewrite, forbidden))):
                rewrite = ""
            summary = (
                "；".join(f"+{f['dt_seconds']}s {f['sender_name'] or f['sender_id']}: {_clip(f['text'], 60)}"
                         for f in followups[:4])[:1000]
                if followups else ("无后续回复（冷场）" if scored.is_cold_room else "无后续回复（自然收尾）")
            )
            source = " ".join(p for p in (fb.trigger_text, fb.reply_text, fb.context_summary, diagnosis,
                                          " ".join(tags), fb.human_rewrite or rewrite, fb.target_member_name) if p)
            saved = self.store.feedback.save_evaluation(
                fb.id, verdict=scored.verdict, signal_type=scored.signal_type, is_cold_room=scored.is_cold_room,
                confidence=scored.confidence, reward=scored.reward, reward_breakdown=bd, tags=tags, diagnosis=diagnosis,
                suggested_rewrite=rewrite, eval_model=provider or "default", followup_count=len(followups),
                reaction_summary=summary, reaction_window=followups, evidence_ids=evidence, window_closed_at=now,
                indexed_tokens=index_text(source, tokenizer=tokenizer), emoji_reaction_bonus=scored.emoji_reaction_bonus,
            )
            verdict, cold = contribution(scored)
            if saved and verdict and (fb.injected_case_ids or fb.injected_lesson_ids):
                self.store.feedback.apply_closed_loop_outcome(
                    fb.injected_case_ids, fb.injected_lesson_ids, verdict=verdict, is_cold_room=cold,
                )
            return saved

    # ---- 3. Pre-Reply Zero-LLM Recall & Injection -------------------------

    def build_reply_feedback_block(
        self,
        umo: str,
        *,
        persona_id: str = "",
        sender_id: str = "",
        query: str = "",
        config: dict[str, Any] | None = None,
        consume: bool = True,
        address=None,
    ) -> tuple[str, list[int], list[int]]:
        """Recall relevant positive/negative cases and active lessons into a budgeted prompt block."""
        cfg = config if config is not None else self.config
        if not umo or cfg.get("feedback_learning_enabled", True) is False or cfg.get("feedback_inject_enabled", True) is False:
            return "", [], []

        budget = max(200, _cfg_int(cfg, "feedback_inject_budget", 1200))
        min_conf = max(0.0, min(1.0, _cfg_float(cfg, "feedback_inject_min_confidence", 0.55)))
        cooldown_s = max(0.0, _cfg_float(cfg, "feedback_inject_cooldown_minutes", 15.0)) * 60.0
        max_pos = max(0, _cfg_int(cfg, "feedback_inject_max_positive", 2))
        max_neg = max(0, _cfg_int(cfg, "feedback_inject_max_negative", 2))
        max_lessons = max(0, _cfg_int(cfg, "feedback_inject_max_lessons", 3))
        include_global = bool(cfg.get("feedback_cross_group_lessons_enabled", True))
        tok = str(cfg.get("tokenizer", "builtin"))

        fts_q = build_fts_query(query, tokenizer=tok, max_terms=10) if str(query or "").strip() else ""
        candidates = self.store.feedback.search_relevant_cases(
            umo, persona_id=persona_id, sender_id=sender_id, fts_query=fts_q,
            min_confidence=min_conf, cooldown_s=cooldown_s, limit=24,
        )
        lineage = FeedbackLineage(self.store)
        pos_cases, neg_cases = [], []
        for case in candidates:
            if len(pos_cases) >= max_pos and len(neg_cases) >= max_neg:
                break
            if quality.uncertain(case) or not (case.pinned or case.effectiveness_score > 0.25):
                continue
            if case.effective_verdict == "positive" and len(pos_cases) < max_pos:
                if lineage.case(case, persona_id=persona_id):
                    pos_cases.append(case)
            elif case.effective_verdict == "negative" and len(neg_cases) < max_neg and not is_timing_miss(case):
                if lineage.case(case, persona_id=persona_id):
                    neg_cases.append(case)

        forbidden = self._forbidden_phrases()
        lessons = self.store.feedback.list_active_lessons(
            umo, persona_id=persona_id, include_global=include_global, member_id=sender_id, lineage=lineage,
            take=max_lessons, accept=lambda ls: (
                not (ls.hit_count >= 3 and ls.effectiveness_score < 0.30)
                and not find_redline_violation(f"{ls.situation} {ls.guidance}", forbidden)
            ),
        )

        if not pos_cases and not neg_cases and not lessons:
            return "", [], []

        lines: list[str] = [_FEEDBACK_GUARDRAIL_HEADER]
        used_chars = len(_FEEDBACK_GUARDRAIL_HEADER) + 1
        used_case_ids: list[int] = []
        used_lesson_ids: list[int] = []

        def _try_add(line: str) -> bool:
            nonlocal used_chars
            if not line or used_chars + len(line) + 1 > budget or (address and not address.allows(line)):
                return False
            lines.append(line)
            used_chars += len(line) + 1
            return True

        for ls in lessons:
            scope_lbl = "本群" if ls.scope_type == "group" else "跨群通用"
            sit, guid = _clip(ls.situation, 60), _clip(ls.guidance, 140)
            line = f"- [策略/{scope_lbl}/{ls.kind}] {sit}：{guid}" if sit else f"- [策略/{scope_lbl}/{ls.kind}] {guid}"
            if _try_add(line):
                used_lesson_ids.append(ls.id)

        for c in pos_cases:
            trig, rep, diag = _clip(c.trigger_text or c.context_summary, 48), _clip(c.reply_text, 72), _clip(c.diagnosis, 60)
            line = f"- [正例] 语境「{trig}」→「{rep}」" + (f"（亮点：{diag}）" if diag else "")
            if _try_add(line):
                used_case_ids.append(c.id)

        for c in neg_cases:
            trig, rep, diag, rw = _clip(c.trigger_text or c.context_summary, 48), _clip(c.reply_text, 64), _clip(c.diagnosis, 68), _clip(c.effective_rewrite, 84)
            line = f"- [{'避坑·冷场' if c.is_cold_room else '避坑'}] 语境「{trig}」→欠佳「{rep}」"
            if diag:
                line += f"；原因：{diag}"
            if rw:
                line += f"；改法参考：{rw}"
            if _try_add(line):
                used_case_ids.append(c.id)

        if not used_case_ids and not used_lesson_ids:
            return "", [], []

        if consume:
            self.store.feedback.record_injection(used_case_ids, used_lesson_ids)
        return "\n".join(lines), used_case_ids, used_lesson_ids
