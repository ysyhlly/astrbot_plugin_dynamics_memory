"""Isolate request-specific rerank policy from the plugin's live settings."""
from __future__ import annotations

import logging
from contextvars import ContextVar

from ..models import RecallHit
from .text_utils import scoring_excerpt, tokenize

logger = logging.getLogger(__name__)
request = ContextVar("memory_rerank_request", default=("", None, None))


async def rerank(
    service, query: str, hits: list[RecallHit], *, top_k: int | None = None,
    fast_skip: bool = False, force_full: bool = False,
) -> list[RecallHit]:
    """Builtin reranker using SDK LLMGateway.rerank with smart fast-skip, tight timeout, and local fallback."""
    if not hits:
        return []
    limit = max(1, int(top_k or service.config["recall_top_k"]))
    umo, override, status = request.get()
    enabled = service.config.get("enable_rerank", True) if override is None else override
    if not enabled:
        if status is not None:
            status.update(executed=False, reason="disabled")
        return hits[:limit]
    excerpt_chars = max(120, int(service.config.get("recall_engine_rerank_excerpt_max_chars", 360) or 360))
    has_conflicts = any(bool(h.conflicts) for h in hits)
    fast_skip_enabled = bool(service.config.get("memory_rerank_fast_skip_enabled", True))
    can_fast_skip = (
        fast_skip_enabled
        and not force_full
        and not has_conflicts
        and (
            len(hits) <= 2
            or (fast_skip and (float(hits[0].score) - float(hits[1].score)) >= 0.12)
        )
    )
    if status is not None:
        status.update(executed=False, reason="single_candidate" if len(hits) < 2 else "fast_skip")
    if len(hits) > 1 and not can_fast_skip:
        if status is not None:
            status.update(executed=False, reason="local_fallback")
        docs = [scoring_excerpt(query, h.content, target_chars=excerpt_chars) for h in hits]
        rerank_pid = str(service.config.get("rerank_provider_id", "")).strip()
        try:
            ranked = await service.handle.llm.rerank(
                query, docs, top_n=min(limit, len(hits)), provider_id=rerank_pid, timeout=1.2, umo=umo
            )
            if isinstance(ranked, list) and ranked:
                reordered: list[RecallHit] = []
                seen: set[int] = set()
                for item in ranked:
                    idx = int(item.get("index", -1))
                    if 0 <= idx < len(hits) and idx not in seen:
                        seen.add(idx)
                        hit = hits[idx]
                        r_score = float(item.get("score", item.get("relevance_score", 0.0)))
                        hit.rerank_score = round(r_score, 6)
                        hit.score = round(0.65 * r_score + 0.35 * hit.score, 6)
                        reordered.append(hit)
                for idx, hit in enumerate(hits):
                    if idx not in seen:
                        reordered.append(hit)
                if status is not None and seen:
                    status.update(executed=True, reason="provider")
                return reordered[:limit]
        except RuntimeError:
            pass
        except Exception as exc:
            logger.debug("LLM rerank fallback to local scoring: %s", exc)

    # Deterministic local fallback: token coverage boost on qualifier-preserving excerpt
    q_terms = set(tokenize(query, remove_stopwords=True))
    if q_terms:
        for hit in hits:
            ex_low = scoring_excerpt(query, hit.content, target_chars=360).casefold()
            cov = sum(1 for t in q_terms if t in ex_low) / len(q_terms)
            hit.rerank_score = round(cov, 6)
            hit.score = round(0.75 * hit.score + 0.25 * cov, 6)
        hits.sort(key=lambda h: (-h.score, h.memory_id))
    return hits[:limit]
