"""Unified Turn-Extraction Pipeline & Cross-Domain Review/Rollback Coordinator."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any

from chat_dynamics.sdk import ExtensionHandle
from chat_dynamics.sdk.model_profiles import supports as supports_local

from ..defaults import DEFAULT_CONFIG, UNIFIED_EXTRACTION_SYSTEM_PROMPT
from ..models import EvidenceTurn, MemoryRecord, ReviewItem, compute_ttl
from ..store import UnifiedMemoryStore
from ..store.maintenance import maintain_memories
from ..store.memory_conflicts import expired_plan, transition
from .chronicle import ChronicleService
from .extraction_batches import choose_batch, eligible_batch
from .extraction_commit import (
    allowed_sources,
    commit_batch,
    local_profile,
    source_time,
    validate_local_payload,
)
from .extraction_lean import (
    LEAN_SYSTEM,
    compact_evidence,
    existing_memories,
    keep_memory,
    needs_extraction,
    reply_context,
)
from .extraction_policy import BatchStats, text_evidence
from .learning import LearningService, PersonaRedlineError
from .memory_attribution import attribution_mismatch, source_fields
from .memory_evidence import assess, conflict_targets, corroborate
from .memory_mode import lean_enabled, source_allowed
from .memory_relation import proposals
from .runtime_helpers import background_provider
from .text_utils import has_substantive_signal, index_text, parse_json_object

logger = logging.getLogger("dynamics_memory.extraction")

_MAX_BATCH_POISON_RETRIES = 2
_EXTRACTION_CHAT_TIMEOUT_S = 90.0
_EXTRACTION_EMBED_TIMEOUT_S = 12.0


def _safe_float(value: Any, default: float, *, low: float = 0.0, high: float = 1.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(low, min(high, num))


def _valid_evidence_ids(raw_ids: Any, valid_ids: set[int]) -> list[int]:
    if not isinstance(raw_ids, list):
        return []
    if any(type(i) is not int or i <= 0 or i not in valid_ids for i in raw_ids):
        return []
    return list(dict.fromkeys(raw_ids))


class UnifiedExtractionService:
    """Single batched LLM pass extracting Memory facts, Learning traits, and Chronicle moments/culture."""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        learning: LearningService,
        chronicle: ChronicleService,
        handle: ExtensionHandle,
        config: dict[str, Any] | None = None,
        *,
        allowed=None,
        feedback_distill: Any = None,
        followup_queue: Any = None,
    ) -> None:
        self.store = store
        self.learning = learning
        self.chronicle = chronicle
        self.handle = handle
        self.allowed = allowed
        self.feedback_distill = feedback_distill
        self.followup_queue = followup_queue
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)
        self._deferred_until: dict[int, float] = {}
        self.batch_stats = BatchStats()
        self._embed_warned = False
        self._poison_counts: dict[tuple[int, ...], int] = {}
        self._umo_locks: dict[str, asyncio.Lock] = {}
        self.last_error: str = ""
        self.last_error_at: float = 0.0

    def _get_umo_lock(self, umo: str) -> asyncio.Lock:
        if len(self._umo_locks) > 512:
            self._umo_locks = {k: v for k, v in self._umo_locks.items() if v.locked()}
        lock = self._umo_locks.get(umo)
        if lock is None:
            lock = asyncio.Lock()
            self._umo_locks[umo] = lock
        return lock

    def _record_poison(self, batch_key: tuple[int, ...]) -> bool:
        """Increment failure count for a batch; return True once retry budget is exhausted."""
        if len(self._poison_counts) > 256:
            self._poison_counts.clear()
        count = self._poison_counts.get(batch_key, 0) + 1
        self._poison_counts[batch_key] = count
        return count >= _MAX_BATCH_POISON_RETRIES

    async def extract_pending_turns(
        self,
        umo: str,
        *,
        persona_id: str = "",
        batch_size: int | None = None,
        min_turns: int | None = None,
        tail_before: float | None = None,
        priority: bool = False, priority_id: int = 0,
    ) -> dict[str, Any]:
        """Run a single unified extraction pass over unextracted evidence turns for one UMO."""
        async with self._get_umo_lock(umo):
            started = time.monotonic()
            result = await self._extract_pending_turns_unlocked(
                umo, batch_size=batch_size, min_turns=min_turns, tail_before=tail_before,
                priority=priority, priority_id=priority_id,
            )
            self.batch_stats.note(result, time.monotonic() - started)
            return result

    async def _extract_pending_turns_unlocked(
        self,
        umo: str,
        *,
        batch_size: int | None = None,
        min_turns: int | None = None,
        tail_before: float | None = None,
        priority: bool = False, priority_id: int = 0,
    ) -> dict[str, Any]:
        limit = max(1, int(batch_size or self.config["extraction_batch_size"]))
        threshold = max(1, int(min_turns if min_turns is not None else self.config["extraction_min_turns"]))
        llm_pid = background_provider(self.config)
        local = supports_local(llm_pid, "structured")
        lean = lean_enabled(self.config, umo)
        turns, reason = await self.store.arun(lambda: choose_batch(
            self, umo, limit, threshold, local=local, lean=lean, priority=priority,
            priority_id=priority_id, tail_before=tail_before,
        ))
        if reason:
            return {"skipped": True, "reason": reason, "pending_turns": len(turns)}
        turn_ids = [t.id for t in turns]
        batch_key = tuple(turn_ids)
        submitted = text_evidence(turns)
        has_signal = needs_extraction(submitted) if lean else has_substantive_signal(submitted)
        if not has_signal:
            try:
                await self.apply_extraction_payload(umo, turns[0].persona_id, turns, {}, acknowledge=True, lean=lean)
            except Exception as exc:
                return {"error": type(exc).__name__, "processed_turns": 0, "batch_size": len(turn_ids)}
            self._poison_counts.pop(batch_key, None)
            return {"skipped": True, "reason": "no_substantive_signal", "processed_turns": len(turn_ids)}

        effective_persona = turns[0].persona_id
        tok = str(self.config.get("tokenizer", "builtin"))

        existing, replies = await self.store.arun(lambda: existing_memories(self, submitted, tok, lean=lean))
        if lean and not await self.store.arun(lambda: eligible_batch(self, submitted)):
            return {"skipped": True, "reason": "sources_changed", "processed_turns": 0}
        if not allowed_sources(self, turns) or (lean and not lean_enabled(self.config, umo)):
            return {"skipped": True, "reason": "scope_changed", "processed_turns": 0}
        # Local structured providers cache the original system prefix and expect the full evidence layout.
        compact = lean and not local
        prompt = self._build_batch_prompt(submitted, existing, compact=compact, replies=replies)

        prompt_suffix, options = local_profile(local)
        learn = self.config.get("learning_enabled", True) and not any(
            t.metadata.get("social_learning_disabled") for t in turns
        )
        system = LEAN_SYSTEM if compact else UNIFIED_EXTRACTION_SYSTEM_PROMPT + prompt_suffix
        if replies and compact:
            system += "\nreply_context 是被回复的旧原话，仅辅助理解当前约定，不能当作当前发言人的自述或新证据。"
        if not learn:
            system += '\n群间学习已关闭。只分析记忆、群史事件和文化，不分析社交学习特征，固定返回 "traits":[]。'
        try:
            raw_reply = await self.handle.llm.chat(
                prompt,
                system=system,
                call_type="memory_extract",
                **options,
                provider_id=llm_pid,
                timeout=_EXTRACTION_CHAT_TIMEOUT_S,
                umo=umo,
            )
            extracted = parse_json_object(raw_reply)
            if not learn or self.config.get("learning_enabled") is False:
                extracted.pop("traits", None)
            validate_local_payload(extracted, submitted, local=local)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            self.last_error = err_msg[:240]
            self.last_error_at = time.time()
            # Only poison-count deterministic JSON/payload parse errors; never silently drop turns on transient LLM outage.
            # Strata rejects invalid generated JSON before our parser receives it. Check the
            # structured code as well as the HTTP status. An ordinary 502 is a transport error.
            rejected_json = (local and getattr(exc, "status_code", None) == 502
                             and getattr(exc, "code", None) == "structured_output_failed")
            is_parse_err = rejected_json or isinstance(exc, (ValueError, json.JSONDecodeError, TypeError))
            poisoned = self._record_poison(batch_key) if is_parse_err else False
            deferred = poisoned and len(turn_ids) == 1
            if deferred:
                # Keep the evidence pending across restarts. Skip this row during the retry cooldown.
                self._deferred_until[turn_ids[0]] = time.monotonic() + 1800.0
                self._poison_counts.pop(batch_key, None)
            logger.warning("Unified extraction failed, retry pending (%s)", type(exc).__name__)
            return {
                "skipped": False,
                "error": err_msg, "batch_size": len(turn_ids),
                "poisoned": False, "deferred": deferred, "split": is_parse_err and len(turn_ids) > 1,
                "processed_turns": 0,
            }
        self.last_error = ""
        self.last_error_at = 0.0

        try:
            summary = await self.apply_extraction_payload(umo, effective_persona, turns, extracted, acknowledge=True,
                                                          offered={m["id"]: m for m in existing}, replies=replies, lean=lean)
        except Exception as exc:
            self.last_error, self.last_error_at = type(exc).__name__, time.time()
            logger.warning("Memory extraction rolled back (%s), evidence remains pending", type(exc).__name__)
            return {"error": type(exc).__name__, "processed_turns": 0, "batch_size": len(turn_ids)}
        for key in list(self._poison_counts):
            if key and key[0] == turn_ids[0]:
                self._poison_counts.pop(key, None)
        summary["processed_turns"] = len(turn_ids)
        return summary

    def _build_batch_prompt(
        self, turns: list[EvidenceTurn], existing_memories: list[dict[str, Any]], *, compact: bool = False,
        replies: dict[int, EvidenceTurn] | None = None,
    ) -> str:
        payload = {
            "existing_memories": [
                {"id": m["id"], "atom_type": m["atom_type"], "content": str(m["content"])[:200],
                 **({"level": m["level"]} if compact and m.get("level") else {})}
                for m in existing_memories[:10]
            ],
            "evidence": [
                {
                    "id": t.id,
                    "uid": t.sender_id,
                    "name": t.sender_name or t.sender_id,
                    "role": t.role,
                    "ts": round(t.timestamp, 1),
                    "text": t.text[:400],
                    **source_fields(t),
                }
                for t in turns
            ],
        }
        if compact:
            compact_evidence(payload["evidence"])
        if replies:
            for row in payload["evidence"]:
                parent = replies.get(row["id"])
                if parent:
                    # Never send the old evidence id as a new citation or trust quoted text from metadata.
                    row["reply_context"] = {"uid": parent.sender_id, "ts": round(parent.timestamp, 1),
                                            "text": parent.text[:160]}
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    async def apply_extraction_payload(
        self,
        umo: str,
        persona_id: str,
        turns: list[EvidenceTurn],
        extracted: dict[str, Any],
        *, acknowledge: bool = False, offered: dict[int, dict[str, Any]] | None = None,
        replies: dict[int, EvidenceTurn] | None = None, lean: bool = False,
    ) -> dict[str, Any]:
        """Persist validated memories, learning trait proposals, chronicle events, and culture items."""
        if any(t.umo != umo or t.persona_id != persona_id or t.hidden for t in turns):
            raise ValueError("Extraction scope changed")
        # 1. Memories + optional batch embedding + supersede conflict queueing
        raw_mem_list = extracted.get("memories")
        raw_memories = (
            [m for m in raw_mem_list if isinstance(m, dict) and str(m.get("content") or "").strip()]
            if isinstance(raw_mem_list, list)
            else []
        )
        evidence = text_evidence(turns) if acknowledge else turns
        candidate_count = len(raw_memories)
        if lean and raw_memories:
            if not await self.store.arun(lambda: eligible_batch(self, evidence)):
                raise ValueError("Source eligibility changed before embedding")
            sources = {t.id: t for t in evidence}
            valid_ids = set(sources)
            retained = []
            for item in raw_memories:
                ids = _valid_evidence_ids(item.get("evidence_ids"), valid_ids)
                if keep_memory(item, [sources[i] for i in ids], replies or {}):
                    retained.append(item)
            raw_memories = retained
        embeddings: list[list[float] | None] = [None] * len(raw_memories)
        if raw_memories and self.config.get("enable_vectors", True):
            embed_pid = str(self.config.get("embedding_provider_id", "")).strip()
            try:
                vecs = await self.handle.llm.embed(
                    [str(m["content"]).strip() for m in raw_memories],
                    provider_id=embed_pid,
                    timeout=_EXTRACTION_EMBED_TIMEOUT_S,
                    umo=umo,
                )
                if len(vecs) == len(raw_memories):
                    embeddings = vecs
            except Exception as exc:
                if not self._embed_warned:
                    self._embed_warned = True
                    logger.warning(
                        "Memory embedding unavailable during extraction (provider_id=%r): %s; storing BM25-only.",
                        embed_pid,
                        exc,
                    )

        # Recheck and acknowledge the whole original batch atomically. Only model-visible
        # rows may substantiate a memory, event, or learning proposal.
        def persist():
            def write():
                if not allowed_sources(self, turns) or (lean and not lean_enabled(self.config, umo)):
                    raise ValueError("Memory scope changed during extraction")
                if replies and replies != reply_context(self, evidence):
                    raise ValueError("Reply context changed during extraction")
                if lean and extracted and evidence and not eligible_batch(self, evidence):
                    raise ValueError("Evidence changed before commit")
                result = self._persist(umo, persona_id, evidence, extracted, raw_memories, embeddings, offered, replies, lean)
                result["items_skipped"] += candidate_count - len(raw_memories)
                return result
            if acknowledge:
                return commit_batch(self.store, umo, turns, write)
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                return write()
        return await self.store.arun(persist)

    def _persist(self, umo, persona_id, turns, extracted, raw_memories, embeddings, offered, replies, lean):
        def allowed(turn):
            return source_allowed(self.handle.hub, self.config, turn, store=self.store)

        valid_ids = {t.id for t in turns}
        tokenizer = str(self.config.get("tokenizer", "builtin"))
        stats = {
            "memories_added": 0,
            "conflicts_queued": 0,
            "relations": {},
            "traits_queued": 0, "traits_accumulating": 0,
            "traits_rejected_redline": 0,
            "events_admitted": 0,
            "events_queued": 0,
            "culture_approved": 0,
            "culture_queued": 0,
            "items_skipped": 0,
        }

        saved_memories: list[MemoryRecord] = []
        sources = {t.id: t for t in turns}
        for idx, item in enumerate(raw_memories):
            try:
                eids = _valid_evidence_ids(item.get("evidence_ids"), valid_ids)
                if not eids:
                    stats["items_skipped"] += 1
                    continue
                atom_type = str(item.get("atom_type") or "factual").strip().lower()
                if atom_type in {"epidodic", "epodic", "episoedic", "episodes"}:
                    atom_type = "episodic"
                importance = _safe_float(item.get("importance"), 0.5)
                confidence = _safe_float(item.get("confidence"), 0.7)
                ttl_days, decay_type = compute_ttl(atom_type, importance)
                content = str(item["content"]).strip()[:1000]
                cited = [sources[i] for i in eids]
                if attribution_mismatch(content, cited, turns):
                    stats["items_skipped"] += 1
                    continue
                raw_entities = item.get("entities")
                entities = (
                    [str(e).strip() for e in raw_entities if str(e or "").strip()][:12]
                    if isinstance(raw_entities, list)
                    else []
                )
                anchor, metadata = source_time(cited, atom_type, content)
                record = MemoryRecord(
                    umo=umo,
                    persona_id=persona_id,
                    atom_type=atom_type,
                    content=content,
                    entities=entities,
                    evidence_ids=eids,
                    importance=importance,
                    confidence=confidence,
                    decay_type=decay_type.value,
                    ttl_days=ttl_days,
                    created_at=anchor,
                    metadata=metadata,
                )
            except (ValueError, TypeError, OverflowError) as exc:
                logger.debug("Skipped malformed memory candidate: %s", exc)
                stats["items_skipped"] += 1
                continue
            targets = item.get("supersedes")
            if lean:
                targets = conflict_targets(self.store, record, cited, offered, targets, allowed=allowed)
            pending = [] if expired_plan(record) else proposals(self.store, record, targets, offered, stats)
            if replies:
                # Old quotes are dependencies for privacy, not new authors, dates or supersession claims.
                parents = {str(eid): replies[eid].id for eid in eids if eid in replies}
                if parents:
                    record.metadata["reply_context"] = parents
                    record.evidence_ids = list(dict.fromkeys([*eids, *parents.values()]))
            if lean and not assess(self.store, record, cited, offered, conflicts=pending, allowed=allowed):
                stats["items_skipped"] += 1
                continue
            saved = self.store.add_memory(record, indexed_tokens=index_text(content, tokenizer=tokenizer), embedding=embeddings[idx])
            if not lean or saved.metadata["evidence_level"] == "confirmed":
                saved_memories.append(saved)
            stats["memories_added"] += 1
            for old, relation in pending:
                self.store.enqueue_review(ReviewItem(
                    umo=umo, persona_id=persona_id, domain="memory", kind="memory_conflict", target_id=str(old.id),
                    title=f"记忆冲突取代 #{old.id} -> #{saved.id}",
                    payload={"old_memory_id": old.id, "new_memory_id": saved.id, "new_content": saved.content,
                             "relation": relation},
                    before={"status": old.status, "superseded_by": old.superseded_by}, evidence_ids=saved.evidence_ids,
                    reason="本人明确更正或取消，待人工确认" if relation != "possible_conflict" else "同一成员的描述可能冲突，需核对时间和原话",
                ))
                stats["conflicts_queued"] += 1

        if lean and offered:
            corroborate(self.store, turns, offered, raw_memories, allowed)

        # 2. Social & Expression Learning Traits (strictly redline-checked -> review_queue)
        raw_traits = extracted.get("traits") if self.config.get("learning_enabled", True) else []
        for item in raw_traits if isinstance(raw_traits, list) else []:
            if not isinstance(item, dict):
                stats["items_skipped"] += 1
                continue
            refs = item.get("evidence_ids")
            eids = _valid_evidence_ids(refs, valid_ids)
            if not eids or any(type(i) is not int or i not in valid_ids for i in refs):
                stats["items_skipped"] += 1
                continue
            if any(sources[i].metadata.get("social_learning_disabled") for i in eids):
                continue
            try:
                val = item.get("value") if isinstance(item.get("value"), dict) else {"text": str(item.get("value") or "")}
                proposal = self.learning.propose_trait(
                    umo=umo, persona_id=persona_id, category=str(item.get("category") or ""),
                    trait_key=str(item.get("trait_key") or ""), value=val, evidence_ids=eids,
                    member_id=str(item.get("member_id") or ""), reason=str(item.get("reason") or ""), auto_approve=False,
                )
                stats["traits_queued"] += proposal.get("queued", int(proposal.get("status") == "pending_review"))
                stats["traits_accumulating"] += int(proposal.get("status") == "accumulating")
            except (PersonaRedlineError, ValueError, TypeError) as exc:
                logger.debug("Dropped learning trait candidate: %s", exc)
                stats["traits_rejected_redline"] += 1

        # 3. Chronicle Events
        raw_events = extracted.get("events")
        for item in raw_events if isinstance(raw_events, list) else []:
            if not isinstance(item, dict):
                stats["items_skipped"] += 1
                continue
            try:
                res = self.chronicle.submit_event(umo, item, turns)
                if res["status"] == "admitted":
                    stats["events_admitted"] += 1
                else:
                    stats["events_queued"] += 1
            except (ValueError, TypeError) as exc:
                logger.debug("Dropped chronicle event candidate: %s", exc)
                stats["items_skipped"] += 1

        # 4. Chronicle Culture / Memes
        raw_culture = extracted.get("culture")
        for item in raw_culture if isinstance(raw_culture, list) else []:
            if not isinstance(item, dict):
                stats["items_skipped"] += 1
                continue
            try:
                res = self.chronicle.submit_culture(umo, item, turns)
                if res["status"] == "approved":
                    stats["culture_approved"] += 1
                else:
                    stats["culture_queued"] += 1
            except (ValueError, TypeError) as exc:
                logger.debug("Dropped chronicle culture candidate: %s", exc)
                stats["items_skipped"] += 1

        if saved_memories and self.followup_queue is not None:
            stats["followups_captured"] = self.followup_queue.capture_from_extraction(
                umo, turns, saved_memories, persona_id=persona_id
            )

        return stats

    # ---- Unified Review Queue Actions (Approve / Reject / Rollback) -------

    def approve_review(self, review_id: int, *, actor: str = "admin") -> dict[str, Any]:
        item = self.store.get_review(review_id)
        if item is None:
            raise KeyError(f"Review item {review_id} not found.")
        if item.status != "pending":
            raise ValueError(f"Review item {review_id} is '{item.status}', expected 'pending'.")

        if item.kind == "memory_conflict":
            return transition(self.store, review_id, "approved", actor)

        if item.kind == "learning_trait":
            trait = self.learning.apply_review(item, actor=actor)
            return {"review_id": item.id, "domain": "learning", "status": "approved", "trait": trait.to_dict()}

        if item.kind == "expression_lesson":
            if self.feedback_distill is None:
                raise ValueError("Expression lesson review handler is not configured.")
            return self.feedback_distill.apply_review(item, actor=actor)

        if item.kind in {"chronicle_event", "chronicle_culture"}:
            return self.chronicle.apply_review(item, actor=actor)

        if item.kind == "persona_growth":
            from .persona_growth import apply_review as _apply_growth_review
            return _apply_growth_review(self.store, item, actor=actor)

        raise ValueError(f"Unsupported review kind '{item.kind}'.")

    def reject_review(self, review_id: int, *, actor: str = "admin") -> dict[str, Any]:
        item = self.store.get_review(review_id)
        if item is None:
            raise KeyError(f"Review item {review_id} not found.")
        if item.status != "pending":
            raise ValueError(f"Review item {review_id} is '{item.status}', expected 'pending'.")
        if item.kind in {"chronicle_event", "chronicle_culture"}:
            return self.chronicle.reject_review(item, actor=actor)
        if item.kind == "memory_conflict":
            return transition(self.store, review_id, "rejected", actor)
        if item.kind in ("learning_trait", "expression_lesson"):
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                if self.store.get_review(item.id) != item:
                    raise ValueError("学习候选状态已变化")
                self.store.set_review_status(item.id, "rejected", actor=actor)
        else:
            self.store.set_review_status(item.id, "rejected", actor=actor)
        return {"review_id": item.id, "domain": item.domain, "status": "rejected"}

    def rollback_review(self, review_id: int, *, actor: str = "admin") -> dict[str, Any]:
        item = self.store.get_review(review_id)
        if item is None:
            raise KeyError(f"Review item {review_id} not found.")
        if item.status != "approved":
            raise ValueError(f"Only approved review items can be rolled back (got '{item.status}').")

        if item.kind in {"memory_conflict", "memory_self_correction"}:
            return transition(self.store, review_id, "rolled_back", actor)

        if item.kind == "learning_trait":
            return self.learning.rollback_review(item, actor=actor)

        if item.kind == "expression_lesson":
            if self.feedback_distill is None:
                raise ValueError("Expression lesson review handler is not configured.")
            return self.feedback_distill.rollback_review(item, actor=actor)

        if item.kind in {"chronicle_event", "chronicle_culture"}:
            return self.chronicle.rollback_review(item, actor=actor)

        if item.kind == "persona_growth":
            from .persona_growth import rollback_review as _rollback_growth_review
            return _rollback_growth_review(self.store, item, actor=actor)

        raise ValueError(f"Unsupported review kind '{item.kind}'.")

    def run_maintenance(self, umo: str) -> dict[str, int]:
        """Run periodic forgetting/archiving and exact-duplicate memory cleanup per runtime config."""
        return maintain_memories(self.store, self.config, umo)
