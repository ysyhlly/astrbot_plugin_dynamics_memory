"""Hybrid Recall Engine (BM25/FTS5 + Vector + Rerank + Evidence Traceability + Conflict Detection)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from chat_dynamics.sdk import BUILTIN_PROVIDER_ID, ExtensionHandle

from ..defaults import DEFAULT_CONFIG
from ..models import MemoryRecord, RecallHit
from ..store import UnifiedMemoryStore
from ..store.memory_conflicts import candidate_conflicts
from . import raw_recall, recall_rerank
from .evidence_recall import grade_label, graded_hits
from .memory_mode import raw_enabled
from .recall_utils import (
    _CJK_CHAR_RE,
    direct_self_match,
    explicit_preference_owner,
    fuse_scores,
    normalize_bm25_scores,
    pick_supporting_evidence,
    self_lookup_topic,
)
from .recall_utils import (
    estimate_tokens as estimate_tokens,
)
from .recall_utils import (
    passes_group_threshold as passes_group_threshold,
)
from .speaker_recall import (
    apply_protagonist_weighting,
    build_speaker_rerank_query,
    detect_speaker_recall_intent,
    extract_query_person_focus,
    is_group_umo,
    is_private_umo,
    merge_speaker_hits,
    resolve_mentioned_members,
    resolve_recall_umos,
    resolve_speaker_identities,
)
from .text_utils import (
    assemble_balanced_hits,
    build_fts_query,
    context_excerpt,
    format_memory_time_tag,
    has_negation_polarity,
    tokenize,
)
from .vector_cache import MemoryVectorCache

logger = logging.getLogger("dynamics_memory.recall")

_has_negation_polarity = has_negation_polarity


def grounded_hits(hits: list[RecallHit], query: str, sender_id: str) -> list[RecallHit]:
    """Only attributable evidence can enter group prompts or recall tools."""
    personal = bool(re.search(r"我(?!们)|本人|答应过?我", query))
    subject = self_lookup_topic(query) if personal else ""
    selected = []
    for hit in hits:
        if hit.conflicts:
            continue
        evidence = [e for e in hit.evidence if str(e.get("text") or "").strip()
                    and e.get("sender_id") and e.get("role", "user") == "user"
                    and e["sender_id"] != "bot" and not e.get("hidden")]
        if personal:
            evidence = [e for e in evidence if sender_id and str(e["sender_id"]) == str(sender_id)]
            if subject:
                # A strong nickname match cannot answer a question about a different subject.
                evidence = [e for e in evidence if subject.casefold() in str(e["text"]).casefold()]
        if not evidence:
            continue
        # Never attribute a combined narrative to just one participant.
        mixed = len({e.get("sender_id") for e in hit.evidence}) > 1
        content = hit.content
        if mixed or personal or hit.metadata.get("evidence_level") == "impression":
            best = HybridRecallService._pick_supporting_evidence(evidence, body=hit.content, query=query)
            content = str(best["text"])
            evidence = [best]
        selected.append(replace(hit, content=content, evidence=evidence,
                                evidence_ids=[e["id"] for e in evidence if e.get("id")]))
    return sorted(selected, key=lambda h: h.metadata.get("source") != "quoted_self_correction")


def group_hits(hits: list[RecallHit], query: str, sender_id: str) -> list[RecallHit]:
    """Reserve one of the three group slots for a high-confidence original."""
    originals = [h for h in hits if raw_recall.is_raw(h)]
    if originals and originals[0].metadata["direct_lookup"]:
        return originals[:3]
    eligible = [h for h in hits if not raw_recall.is_raw(h) and passes_group_threshold(h, query, sender_id)]
    summaries = grounded_hits(eligible, query, sender_id)
    return summaries[:2] + originals[:1] if originals else summaries[:3]


class HybridRecallService:
    """Provides builtin `memory.retriever` and `memory.reranker` slot handlers and SDK-routed recall."""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        handle: ExtensionHandle,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.handle = handle
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)
        self._embed_warned = False
        max_mb = float(self.config.get("memory_vector_cache_max_mb", 64) or 64)
        self.vector_cache = MemoryVectorCache(max_mb=max_mb)
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def close_background_tasks(self) -> None:
        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
        self._bg_tasks.clear()
        self.vector_cache.clear()

    def schedule_touch(self, ids: Sequence[int]) -> None:
        """Record access without treating retrieval as confirmation."""
        cleaned = [int(i) for i in ids if int(i) > 0]
        self._schedule_touch(cleaned)

    def _schedule_touch(self, ids: list[int]) -> None:
        if not ids or self.handle.disposed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _do_touch() -> None:
            try:
                if not self.handle.disposed:
                    await self.store.arun(lambda: self.store.touch_memories(ids, reinforce=False))
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("Background touch_memories skipped: %s", exc)

        task = loop.create_task(_do_touch(), name="dynamics-memory-touch")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def builtin_retrieve(
        self, umo: str, query: str, *, persona_id: str = "", top_k: int | None = None,
        use_vector: bool | None = None, bm25_weight: float | None = None, vector_weight: float | None = None,
        agreement_bonus: float | None = None, temporal_weight: float | None = None,
        decay_half_life_days: float | None = None,
    ) -> list[RecallHit]:
        """Builtin hybrid retriever combining FTS5/BM25, lazy-numpy Vector search, evidence & conflicts."""
        limit = max(1, int(top_k or self.config["recall_top_k"]))
        fetch_k = max(limit * 3, 36)
        umos = resolve_recall_umos(umo, persona_id=persona_id, config=self.config)
        if not umos:
            return []
        tokenizer = str(self.config.get("tokenizer", "builtin"))
        clean_q = str(query or "").strip()
        fts_q = build_fts_query(clean_q, tokenizer=tokenizer)

        async def _run_bm25() -> list[tuple[MemoryRecord, float]]:
            bm25_raw = (
                await self.store.arun(lambda: self.store.search_memories_fts(umos, fts_q, persona_id=persona_id, limit=fetch_k))
                if fts_q
                else []
            )
            if not bm25_raw and len(clean_q) == 1 and _CJK_CHAR_RE.fullmatch(clean_q):
                def _like_search() -> list[tuple[MemoryRecord, float]]:
                    umo_sql, umo_params = self.store._umo_clause(umos)
                    cl = [
                        umo_sql, "status = 'active'", "content LIKE ?",
                        "NOT EXISTS (SELECT 1 FROM json_each(memories.evidence_ids_json) je "
                        "JOIN evidence e ON e.id = CAST(je.value AS INTEGER) WHERE e.umo = memories.umo AND e.hidden = 1)",
                    ]
                    ps: list[Any] = [*umo_params, f"%{clean_q}%"]
                    if persona_id:
                        cl.append("(persona_id = '' OR persona_id = ?)")
                        ps.append(persona_id)
                    ps.append(fetch_k)
                    rows = self.store.fetchall(
                        f"SELECT * FROM memories WHERE {' AND '.join(cl)} ORDER BY last_accessed_at DESC LIMIT ?", ps
                    )
                    return [(self.store._row_to_memory(r), -1.0) for r in rows]

                bm25_raw = await self.store.arun(_like_search)
            return normalize_bm25_scores(bm25_raw)

        vectors_enabled = self.config.get("enable_vectors", True) if use_vector is None else bool(use_vector)

        async def _run_vec() -> list[tuple[MemoryRecord, float]]:
            if not (vectors_enabled and clean_q):
                return []
            return await self._vector_search(umos, clean_q, persona_id=persona_id, limit=fetch_k, request_umo=umo)

        bm25_hits, vec_hits = await asyncio.gather(_run_bm25(), _run_vec())

        raw_pth = self.config.get("importance_decay_protected_importance_threshold", 0.6)
        protected_th = 0.6 if raw_pth is None or raw_pth == "" else max(0.0, float(raw_pth))
        hits = fuse_scores(
            bm25_hits,
            vec_hits,
            top_k=max(limit * 2, 36),
            bm25_weight=float(self.config.get("bm25_weight", 0.5) if bm25_weight is None else bm25_weight),
            vector_weight=vector_weight if vector_weight is not None else self.config.get("vector_weight"),
            agreement_bonus=float(self.config.get("agreement_bonus", 0.15) if agreement_bonus is None else agreement_bonus),
            temporal_weight=float(self.config.get("temporal_weight", 0.12) if temporal_weight is None else temporal_weight),
            decay_half_life_days=decay_half_life_days,
            protected_importance_threshold=protected_th,
        )
        rec_map = {rec.id: rec for rec, _ in (*bm25_hits, *vec_hits)}
        if len(umos) > 1:
            for h in hits:
                rec = rec_map.get(h.memory_id)
                if rec is not None and rec.umo != umo:
                    h.metadata.setdefault("source_umo", rec.umo)
        # Apply runtime retrieval filters from config_schema.json
        min_imp = float(self.config.get("recall_engine_min_importance_for_retrieval", 0.0) or 0.0)
        type_filter = str(self.config.get("recall_engine_memory_type_filter", "all") or "all").strip().lower()
        if min_imp > 0 or (type_filter and type_filter != "all"):
            filtered: list[RecallHit] = []
            for h in hits:
                rec = rec_map.get(h.memory_id)
                if rec is not None and min_imp > 0 and rec.importance < min_imp:
                    continue
                if type_filter == "event_only":
                    if h.atom_type.lower() in {"preference", "relational"}:
                        continue
                elif type_filter and type_filter != "all" and h.atom_type.lower() != type_filter:
                    continue
                filtered.append(h)
            hits = filtered
        hits = hits[:limit]
        await self._attach_evidence_and_conflicts(umos, hits, records=rec_map, persona_id=persona_id)
        return hits

    async def _vector_search(
        self, umo: str | Sequence[str], query: str, *, persona_id: str = "", limit: int = 24, request_umo: str = "",
    ) -> list[tuple[MemoryRecord, float]]:
        self.vector_cache.configure(max_mb=self.config.get("memory_vector_cache_max_mb", 64))
        query_vec = await self._query_embedding(query, request_umo or (umo if isinstance(umo, str) else ""))
        if not query_vec:
            return []
        captured = raw_recall.query_vector.get()
        if captured is not None:
            captured.append(query_vec)
        raw_min_sim = self.config.get("recall_engine_min_similarity_for_retrieval", 0.05)
        min_sim = 0.05 if raw_min_sim is None or raw_min_sim == "" else float(raw_min_sim)
        return await self.store.arun(
            lambda: self.vector_cache.search(self.store, umo, query_vec, persona_id=persona_id, limit=limit, min_sim=min_sim)
        )

    async def _query_embedding(self, query: str, umo: str) -> list[float]:
        provider_id = str(self.config.get("embedding_provider_id", "")).strip()
        try:
            vectors = await self.handle.llm.embed([query], provider_id=provider_id, umo=umo)
            self._embed_warned = False
            return vectors[0] if vectors and vectors[0] else []
        except Exception as exc:
            if not self._embed_warned:
                self._embed_warned = True
                logger.warning("Vector recall unavailable (provider_id=%r): %s; falling back to BM25-only.", provider_id, exc)
            return []

    async def builtin_rerank(
        self, query: str, hits: list[RecallHit], *, top_k: int | None = None,
        fast_skip: bool = False, force_full: bool = False,
    ) -> list[RecallHit]:
        return await recall_rerank.rerank(self, query, hits, top_k=top_k, fast_skip=fast_skip, force_full=force_full)

    async def recall(
        self, umo: str, query: str, *, persona_id: str = "", sender_id: str = "", sender_name: str = "",
        top_k: int | None = None, touch: bool = True, bm25_weight: float | None = None,
        vector_weight: float | None = None, agreement_bonus: float | None = None,
        temporal_weight: float | None = None, decay_half_life_days: float | None = None,
        use_vector: bool | None = None, use_rerank: bool | None = None, fast_skip: bool | None = None,
        rerank_status: dict | None = None, include_raw: bool = False, raw_persona_id: str | None = None,
        trigger_id: str = "", tool: bool = False, lookup_status: dict | None = None,
    ) -> list[RecallHit]:
        """Run full slot-mediated hybrid recall: `memory.retriever` -> `memory.reranker` (with speaker augmentation)."""
        limit = max(1, int(top_k or self.config["recall_top_k"]))
        candidate_limit = min(max(limit * 3, 30), max(limit * 2, 48))
        ret_kwargs: dict[str, Any] = {"persona_id": persona_id, "top_k": candidate_limit}
        if bm25_weight is not None:
            ret_kwargs["bm25_weight"] = bm25_weight
        if vector_weight is not None:
            ret_kwargs["vector_weight"] = vector_weight
        if agreement_bonus is not None:
            ret_kwargs["agreement_bonus"] = agreement_bonus
        if temporal_weight is not None:
            ret_kwargs["temporal_weight"] = temporal_weight
        if decay_half_life_days is not None:
            ret_kwargs["decay_half_life_days"] = decay_half_life_days
        if use_vector is not None:
            ret_kwargs["use_vector"] = use_vector

        scopes = resolve_recall_umos(umo, persona_id=persona_id, config=self.config)
        start_revision = await self.store.arun(lambda: self.store.get_privacy_revision(scopes))
        original_request = None
        captured = None
        if include_raw and is_group_umo(umo) and raw_enabled(self.config, umo):
            if not raw_recall.requester_allowed(self, umo, sender_id):
                return []
            actual_persona = persona_id if raw_persona_id is None else raw_persona_id
            original_request = await self.store.arun(
                lambda: raw_recall.lookup(self.store, umo, actual_persona, query, sender_id, tool=tool, status=lookup_status)
            )
            if not original_request:
                return []
            if original_request.explicit:
                if rerank_status is not None:
                    rerank_status.update(executed=False, reason="direct_evidence")
                return await raw_recall.direct(self, umo, actual_persona, original_request, sender_id, query,
                                               trigger_id, limit, start_revision, use_vector)
            captured = []
        token = raw_recall.query_vector.set(captured)
        try:
            raw_hits = await self.handle.slots.invoke("memory.retriever", umo, query, **ret_kwargs)
        finally:
            raw_recall.query_vector.reset(token)
        hits = [h if isinstance(h, RecallHit) else RecallHit(**h) for h in (raw_hits or [])]
        rerank_query = query
        focus_terms: list[str] = []
        focus_sender_id = ""
        umos = scopes

        intent = detect_speaker_recall_intent(query, sender_id=sender_id, sender_name=sender_name)
        if intent != "none":
            identities = await self.store.arun(
                lambda: resolve_speaker_identities(
                    self.store, umos, sender_id=sender_id, sender_name=sender_name, config=self.config, persona_id=persona_id
                )
            )
            if intent == "check_alias":
                q_cf = str(query or "").casefold()
                matched_any = any(ident.casefold() in q_cf for ident in identities)
                has_extra = any(ident.casefold() not in q_cf for ident in identities)
                intent = "weak" if (matched_any and has_extra) else "none"
            if intent in {"strong", "weak"} and identities:
                spk_limit = candidate_limit if intent == "strong" else max(6, min(candidate_limit, candidate_limit // 2 + 2))
                spk_raw = await self.handle.slots.invoke(
                    "memory.retriever", umo, " ".join(identities), **{**ret_kwargs, "top_k": spk_limit}
                )
                spk_hits = [h if isinstance(h, RecallHit) else RecallHit(**h) for h in (spk_raw or [])]
                # Different searches may surface different sides of a contradiction.
                # Choosing the higher score must not discard a known conflict.
                conflicts: dict[int, list[dict[str, Any]]] = {}
                for item in (*hits, *spk_hits):
                    if item.conflicts:
                        saved = conflicts.setdefault(item.memory_id, [])
                        saved.extend(c for c in item.conflicts if c not in saved)
                hits = merge_speaker_hits(
                    hits, spk_hits, identities=identities, sender_id=sender_id, intent=intent, limit=limit
                )
                for hit in hits:
                    if hit.memory_id in conflicts:
                        hit.conflicts = conflicts[hit.memory_id]
                rerank_query = build_speaker_rerank_query(query, identities, intent=intent)
                focus_terms = list(identities)
                focus_sender_id = sender_id

        if intent == "none" and hits and umos and self.config.get("learning_enabled", True):
            mentioned = await self.store.arun(
                lambda: resolve_mentioned_members(
                    self.store, umos, query, exclude_member_ids=[sender_id] if sender_id else (), persona_id=persona_id
                )
            )
            if mentioned:
                for m in mentioned:
                    focus_terms.extend(m.get("aliases") or [])
                    if m.get("member_id"):
                        focus_terms.append(str(m["member_id"]))
                focus_terms = list(dict.fromkeys(focus_terms))
            else:
                focus_terms = extract_query_person_focus(query)
            if focus_terms:
                hits = apply_protagonist_weighting(hits, focus_terms, strength=1.0)

        if hits and original_request:
            hits = await self.store.arun(lambda: raw_recall.visible_hits(
                self, umo, actual_persona, hits, trigger_id=trigger_id, sender=sender_id,
            ))
        if hits and start_revision != await self.store.arun(lambda: self.store.get_privacy_revision(scopes)):
            if rerank_status is not None:
                rerank_status.update(executed=False, reason="sources_changed")
            return []
        if rerank_status is not None:
            rerank_status.update(executed=False, reason="disabled" if use_rerank is False else "no_candidates")
        if hits and (use_rerank is None or use_rerank):
            rerank_k = min(len(hits), candidate_limit)
            is_private = is_private_umo(umo)
            has_conflicts = any(bool(h.conflicts) for h in hits)
            force_full = is_private or (intent != "none") or has_conflicts
            eff_fast_skip = False if force_full else (
                bool(fast_skip) if fast_skip is not None else (not focus_terms and len(str(query or "").strip()) <= 24)
            )
            rerank_kw: dict[str, Any] = {"top_k": rerank_k}
            if self.handle.slots.get_active("memory.reranker") == BUILTIN_PROVIDER_ID:
                rerank_kw["fast_skip"] = eff_fast_skip
                rerank_kw["force_full"] = force_full
            # Preserve the external slot signature even when a custom reranker fails over to builtin.
            if rerank_status is not None:
                rerank_status.update(executed=True, reason="custom_slot")
            token = recall_rerank.request.set((umo, use_rerank, rerank_status))
            try:
                reranked = await self.handle.slots.invoke("memory.reranker", rerank_query, hits, **rerank_kw)
            finally:
                recall_rerank.request.reset(token)
            hits = [h if isinstance(h, RecallHit) else RecallHit(**h) for h in (reranked or hits)]
            if focus_terms:
                hits = apply_protagonist_weighting(hits, focus_terms, sender_id=focus_sender_id, strength=0.5)

        if sender_id and intent in {"strong", "weak"}:
            if is_private_umo(umo) and self_lookup_topic(query):
                # Shared group records are eligible in private chat, but only the
                # questioner's own quote can support an explicit personal lookup.
                hits = grounded_hits(hits, query, sender_id)
            elif is_group_umo(umo):
                # Preserve the speaker's verbatim match before near-duplicate suppression.
                hits.sort(key=lambda h: not direct_self_match(h, query, sender_id))
        hits = self._assemble_final_hits(hits, query=query, limit=limit)
        if original_request:
            summaries = grounded_hits(hits, query, sender_id) if tool else group_hits(hits, query, sender_id)
            originals = await raw_recall.originals(
                self, umo, actual_persona, original_request, sender_id, query, trigger_id,
                captured[0] if captured else None, summaries, limit if tool else 1,
                start_revision,
            )
            if originals:
                hits = [*hits[:limit - len(originals)], *originals]
        if hits and start_revision != await self.store.arun(lambda: self.store.get_privacy_revision(scopes)):
            return []
        if touch and hits:
            ids = [h.memory_id for h in hits[:limit] if h.memory_id > 0]
            self._schedule_touch(ids)
        return hits[:limit]

    def _assemble_final_hits(
        self, hits: list[RecallHit], *, query: str, limit: int, now: float | None = None
    ) -> list[RecallHit]:
        """Suppress recent short-term echoes, deduplicate near-duplicates, and enforce aged soft floor."""
        raw_win = self.config.get("recent_echo_suppress_seconds", 1800.0)
        echo_win = 1800.0 if raw_win is None or raw_win == "" else float(raw_win)
        return assemble_balanced_hits(hits, query=query, limit=limit, echo_window_seconds=echo_win, now=now)

    async def _attach_evidence_and_conflicts(
        self, umo: str | Sequence[str], hits: list[RecallHit], *,
        records: dict[int, MemoryRecord] | None = None, persona_id: str = "",
    ) -> None:
        if not hits:
            return
        umos = [umo] if isinstance(umo, str) else [str(u).strip() for u in dict.fromkeys(umo) if str(u).strip()]
        all_eids = [eid for h in hits for eid in h.evidence_ids]

        def _fetch_ev_and_conflicts():
            if records is not None:
                hits[:] = graded_hits(self, hits, records)
            return (self.store.get_evidence_by_ids(umos, all_eids),
                    candidate_conflicts(self.store, umos, hits, records, persona_id))

        ev_rows, conflict_by_target = await self.store.arun(_fetch_ev_and_conflicts)
        ev_map = {e.id: e for e in ev_rows}
        if records is not None:
            # A malformed evidence link must never cross its source or the requested persona.
            def valid_links(hit: RecallHit) -> bool:
                rec = records[hit.memory_id]
                for eid in hit.evidence_ids:
                    ev = ev_map.get(eid)
                    if ev is None or ev.umo != rec.umo:
                        return False
                    if ev.persona_id and (rec.persona_id or persona_id) and ev.persona_id != (rec.persona_id or persona_id):
                        return False
                return True

            hits[:] = [hit for hit in hits if valid_links(hit)]

        # Also detect inline polarity contradictions among recalled hits sharing significant lexical overlap
        hit_tokens = [
            {t for t in tokenize(h.content, remove_stopwords=True) if len(t) >= 2}
            for h in hits
        ]
        hit_neg = [_has_negation_polarity(h.content) for h in hits]

        for hit in hits:
            hit.evidence = [
                {
                    "id": ev_map[eid].id,
                    "sender_id": ev_map[eid].sender_id,
                    "sender_name": ev_map[eid].sender_name,
                    "role": str(ev_map[eid].role or "user"),
                    "text": ev_map[eid].text[:240],
                    "timestamp": ev_map[eid].timestamp,
                }
                for eid in hit.evidence_ids
                if eid in ev_map
            ]
        owners = [explicit_preference_owner(h) for h in hits] if len(umos) == 1 and is_group_umo(umos[0]) else []
        for idx, hit in enumerate(hits):
            conflicts = list(conflict_by_target.get(hit.memory_id, []))
            for j, other in enumerate(hits):
                if j == idx or hit_neg[idx] == hit_neg[j]:
                    continue
                if owners and owners[idx] and owners[j] and owners[idx] != owners[j]:
                    continue
                overlap = hit_tokens[idx] & hit_tokens[j]
                if len(overlap) >= 2:
                    conflicts.append(
                        {
                            "other_memory_id": other.memory_id,
                            "reason": "polarity_conflict",
                            "overlap": sorted(overlap)[:5],
                        }
                    )
            hit.conflicts = conflicts

    def format_context_block(
        self, hits: list[RecallHit], *, query: str = "", focus_terms: Sequence[str] = (),
        max_chars: int = 5400, now: float | None = None, header: str = "", rendered_ids: list[int] | None = None,
        rendered_evidence_ids: list[int] | None = None,
    ) -> str:
        """Render recalled memories with time labels, evidence grading & attribution, conflict warnings."""
        if not hits:
            return ""
        budget = max(200, int(max_chars or 5400))
        lines: list[str] = []
        used = 0
        if header:
            header_line = header.strip()
            if used + len(header_line) <= budget:
                lines.append(header_line)
                used += len(header_line) + 1
        for h in hits:
            if raw_recall.is_raw(h):
                line = raw_recall.format_line(h)
                if used + len(line) <= budget:
                    lines.append(line)
                    used += len(line) + 1
                    if rendered_evidence_ids is not None:
                        rendered_evidence_ids.extend(h.evidence_ids)
                continue
            t_label = format_memory_time_tag(h.created_at, now=now)
            t_tag = f" {t_label}" if t_label else ""
            body = (
                context_excerpt(h.content, query=query, focus_terms=focus_terms, max_chars=260)
                if len(h.content) > 260
                else h.content
            )
            ev_quote = ""
            if h.evidence:
                ev = self._pick_supporting_evidence(h.evidence, body=body, query=query)
                qtext = str(ev.get("text") or "").strip()
                if qtext:
                    if len(qtext) > 90:
                        qtext = qtext[:90].rstrip() + "…"
                    if body == str(ev.get("text") or "").strip():
                        body = ""
                    who = str(ev.get("sender_name") or ev.get("sender_id") or "").strip()
                    is_bot = str(ev.get("role") or "") == "assistant" or str(ev.get("sender_id") or "") == "bot"
                    if is_bot:
                        ev_quote = f" 原话[机器人自身发言]:「{qtext}」"
                    elif who:
                        ev_quote = f" 原话[{who}]:「{qtext}」"
                    else:
                        ev_quote = f" 原话:「{qtext}」"
            else:
                body = f"{body} [摘要·无原文]"
            ev_tag = f" [ev:{','.join(str(i) for i in h.evidence_ids[:3])}]" if h.evidence_ids else ""
            warn = " [存在待审冲突·不确定]" if h.conflicts else ""
            if h.metadata.get("evidence_level") == "impression" and ev_quote:
                body = ""
            line = f"- ({h.atom_type}){grade_label(h)}{t_tag} {body}{ev_quote}{ev_tag}{warn}"
            if used + len(line) > budget:
                if not lines:
                    lines.append(line[: max(1, budget - 1)].rstrip() + "…")
                break
            lines.append(line)
            if rendered_ids is not None and h.memory_id > 0:
                rendered_ids.append(h.memory_id)
            used += len(line) + 1
        return "\n".join(lines)

    _pick_supporting_evidence = staticmethod(pick_supporting_evidence)
