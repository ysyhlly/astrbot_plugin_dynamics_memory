"""
混合检索器 - 结合BM25和向量检索的混合检索
实现并行检索、RRF融合和智能加权策略
"""

import asyncio
import copy
import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from astrbot.api import logger

from ..summary_source import AtomProjectionProof
from ..utils.json_utils import safe_json_dict
from ..utils.number_utils import clamp_float, safe_float
from .bm25_retriever import BM25Retriever
from .recall_diagnostics import record_route
from .rerank_text import build_rerank_document
from .route_execution import search_route
from .rrf_fusion import BM25Result, FusedResult, RRFFusion, VectorResult
from .vector_retriever import VectorRetriever

try:
    from ... import series_panels as _series_panels
except Exception:  # pragma: no cover - isolated import fallback
    try:
        import series_panels as _series_panels  # type: ignore
    except Exception:
        _series_panels = None

_LOCAL_RERANK_HOSTS = frozenset(
    {
        "127.0.0.1",
        "localhost",
        "::1",
        "host.docker.internal",
        "rerank-sidecar",
        "astrbot-rerank-sidecar",
    }
)


def is_local_rerank_provider(provider: Any, provider_id: str = "") -> bool:
    """Return True when the rerank provider points to a local sidecar rather than a cloud API."""
    candidates: list[str] = []
    if provider_id:
        candidates.append(str(provider_id))
    if provider is not None:
        for attr in ("id", "provider_id"):
            val = getattr(provider, attr, None)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())
        meta = getattr(provider, "meta", None)
        if callable(meta):
            try:
                meta = meta()
            except Exception:
                meta = None
        if meta is not None:
            for attr in ("id", "provider_id"):
                val = getattr(meta, attr, None)
                if isinstance(val, str) and val.strip():
                    candidates.append(val.strip())
        cfg = getattr(provider, "provider_config", None)
        if isinstance(cfg, dict):
            pid = cfg.get("id")
            if isinstance(pid, str) and pid.strip():
                candidates.append(pid.strip())
            for url_key in ("api_base", "base_url", "url", "endpoint"):
                raw_url = cfg.get(url_key)
                if isinstance(raw_url, str) and raw_url.strip():
                    host = (urlsplit(raw_url.strip()).hostname or "").strip().lower()
                    if host in _LOCAL_RERANK_HOSTS:
                        return True
        for url_attr in ("api_base", "base_url", "url", "endpoint"):
            raw_url = getattr(provider, url_attr, None)
            if isinstance(raw_url, str) and raw_url.strip():
                host = (urlsplit(raw_url.strip()).hostname or "").strip().lower()
                if host in _LOCAL_RERANK_HOSTS:
                    return True
    for ident in candidates:
        lowered = ident.strip().lower()
        if "sidecar" in lowered or "local" in lowered:
            return True
    return False


def resolve_effective_rerank_candidates(
    configured_candidates: int,
    *,
    provider: Any = None,
    provider_id: str = "",
    context: Any = None,
) -> int:
    """Cap remote cloud rerank candidate count in low-memory profiles while preserving standard & local sidecars."""
    base = max(2, int(configured_candidates))
    if _series_panels is None:
        return base
    getter = getattr(_series_panels, "get_series_resource_limits", None)
    if not callable(getter):
        return base
    try:
        limits = getter(context)
    except Exception:
        return base
    if (
        not isinstance(limits, dict)
        or str(limits.get("profile", "standard")) == "standard"
    ):
        return base
    if is_local_rerank_provider(provider, provider_id):
        return base
    cloud_cap = limits.get("memory_rerank_candidates_cloud")
    if cloud_cap is None:
        return base
    return min(base, max(2, int(cloud_cap)))


def resolve_rerank_cache_max_size(context: Any = None) -> int:
    """Resolve bounded _rerank_cache size from series resource limits (128/48/24)."""
    if _series_panels is not None:
        getter = getattr(_series_panels, "get_series_resource_limits", None)
        if callable(getter):
            try:
                limits = getter(context)
                if isinstance(limits, dict) and limits.get("memory_rerank_cache_size"):
                    return max(8, int(limits["memory_rerank_cache_size"]))
            except Exception:
                pass
    return 128


@dataclass
class HybridResult:
    """混合检索结果"""

    doc_id: int
    final_score: float  # 加权后的最终分数
    rrf_score: float  # RRF融合分数
    bm25_score: float | None  # BM25分数
    vector_score: float | None  # 向量分数
    content: str
    metadata: dict[str, Any]
    score_breakdown: dict[str, float] | None = None  # 各维度分数明细
    atom_projection: AtomProjectionProof | None = None


class HybridRetriever:
    """
    混合检索器

    结合BM25稀疏检索和向量密集检索,通过RRF融合结果,
    并应用重要性和时间衰减加权策略。

    主要特性:
    1. 并行执行BM25和向量检索(使用asyncio.gather)
    2. 使用RRF算法融合两路结果
    3. 应用重要性加权和时间衰减
    4. 支持退化机制(某一路失败时使用另一路)
    5. 确保两个索引中doc_id的一致性
    """

    rerank_excerpt_max_chars: int = 350
    rerank_min_score: float = 0.60
    rerank_high_confidence_score: float = 0.85
    rerank_medium_confidence_cap: int = 3
    rerank_timeout_seconds: float = 2.5

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
        rrf_fusion: RRFFusion,
        config: dict[str, Any] | None = None,
        rerank_provider_resolver: Callable[[], Any] | None = None,
    ):
        """
        初始化混合检索器

        Args:
            bm25_retriever: BM25检索器实例
            vector_retriever: 向量检索器实例
            rrf_fusion: RRF融合器实例
            config: 配置字典,支持以下参数:
                - decay_rate: 时间衰减率,默认0.01
                - importance_weight: 重要性权重,默认1.0
                - fallback_enabled: 启用退化机制,默认True
                - rerank_enabled: 启用Rerank重排序,默认False
                - rerank_candidates: 送入Rerank的融合候选数量,默认20
            rerank_provider_resolver: 返回RerankProvider实例的可调用对象(可选)。
                使用动态解析而非缓存实例: AstrBot会重建Provider实例,旧实例的
                httpx客户端可能已关闭。传入None时即使rerank_enabled也会跳过重排序。
        """
        self.bm25_retriever = bm25_retriever
        self.vector_retriever = vector_retriever
        self.rrf_fusion = rrf_fusion
        self.config = config or {}
        self.rerank_provider_resolver = rerank_provider_resolver

        # 配置参数
        self.decay_rate = self.config.get("decay_rate", 0.01)
        self.fallback_enabled = self.config.get("fallback_enabled", True)

        # Rerank重排序参数
        self.rerank_enabled = bool(self.config.get("rerank_enabled", False))
        self.rerank_candidates = max(
            2, min(100, int(self.config.get("rerank_candidates", 20) or 20))
        )
        self.rerank_excerpt_max_chars = max(
            120,
            min(2400, int(self.config.get("rerank_excerpt_max_chars", 350) or 350)),
        )
        self.rerank_min_score = clamp_float(
            self.config.get("rerank_min_score"), default=0.60
        )
        self.rerank_high_confidence_score = clamp_float(
            self.config.get("rerank_high_confidence_score"), default=0.85
        )
        self.rerank_medium_confidence_cap = max(
            1, int(self.config.get("rerank_medium_confidence_cap", 3) or 3)
        )
        self.rerank_timeout_seconds = max(
            0.1,
            float(
                self.config.get(
                    "rerank_timeout_seconds",
                    self.config.get("retrieval_timeout_seconds", 2.5),
                )
                or 2.5
            ),
        )

        # 加权求和各维度权重（可通过配置覆盖）
        self.score_alpha = self.config.get("score_alpha", 0.5)  # 检索相关性
        self.score_beta = self.config.get("score_beta", 0.25)  # 重要性
        self.score_gamma = self.config.get("score_gamma", 0.25)  # 时间新鲜度

        # MMR 多样性参数
        self.mmr_lambda = self.config.get("mmr_lambda", 0.7)  # 相关性 vs 多样性权衡

        # 融合策略：score=分数归一化加权融合（默认），rrf=排名级 RRF
        self.fusion_mode = str(
            self.config.get("fusion_mode", "score") or "score"
        ).lower()
        self.fusion_bm25_weight = min(
            1.0, max(0.0, float(self.config.get("fusion_bm25_weight", 0.5)))
        )
        # 每路召回 k 的多少倍候选再融合：只取 k 会让融合在很小的候选池里重排
        self.candidate_multiplier = max(
            1, min(10, int(self.config.get("recall_candidate_multiplier", 3) or 1))
        )
        # 两路共识奖励：中文改写查询上明显提升首位命中
        self.fusion_agreement_bonus = min(
            1.0, max(0.0, float(self.config.get("fusion_agreement_bonus", 0.25)))
        )

    async def _search_route(
        self, route_name: str, search_coro
    ) -> tuple[list, Exception | None]:
        """Run one retrieval route and convert ordinary failures into route errors."""
        return await search_route(
            route_name, search_coro, self.config.get("retrieval_timeout_seconds", 10.0)
        )

    async def search(
        self,
        query: str,
        k: int = 10,
        session_id: str | None = None,
        persona_id: str | None = None,
        interaction_type: str | tuple[str, ...] | None = None,
        source_platform: str | None = None,
        source_session_id: str | None = None,
        execution_context=None,
        diagnostics: dict[str, Any] | None = None,
        relevance_only: bool = False,
        narrative_plan=None,
        excluded_session_ids: tuple[str, ...] | None = None,
        *,
        skip_rerank: bool = False,
        local_only: bool = False,
    ) -> list[HybridResult]:
        """
        执行混合检索

        Args:
            query: 查询字符串
            k: 返回的结果数量
            session_id: 会话ID过滤(可选)
            persona_id: 人格ID过滤(可选)
            diagnostics: 可选路线故障输出（仅 Beta 主动检索使用，不改变返回契约）
            skip_rerank: 跳过文档路内部精排（由 DualRouteRetriever 汇聚三路后统一精排）

        Returns:
            List[HybridResult]: 混合检索结果,按最终分数降序排列
        """
        if not query or not query.strip():
            return []

        local_only = bool(
            local_only or getattr(execution_context, "local_only", False) is True
        )
        retrieval_context = execution_context
        if getattr(execution_context, "remote_deadline", None) is not None:
            budget = execution_context.budget
            reserve = min(0.15, budget.search_remaining() * 0.20)
            retrieval_context = execution_context.with_deadline(
                budget.search_deadline - reserve
            )
        candidate_k = max(k, k * self.candidate_multiplier)
        eff_rerank_candidates = self.effective_rerank_candidates()
        if self.rerank_enabled and not skip_rerank:
            candidate_k = max(candidate_k, eff_rerank_candidates)
        if narrative_plan is not None:
            candidate_k = narrative_plan.initial
        # Retrieve enough candidates before reranking, not just before fusion.
        bm25_args = (
            query,
            candidate_k,
            session_id,
            persona_id,
        )
        route_kwargs = {
            "interaction_type": interaction_type,
            "source_platform": source_platform,
            "source_session_id": source_session_id,
            "excluded_session_ids": tuple(excluded_session_ids)
            if excluded_session_ids
            else None,
        }

        route_kwargs = {
            key: value for key, value in route_kwargs.items() if value is not None
        }

        async def run_route(route_name, method, args):
            if execution_context is None:
                return await self._search_route(
                    route_name, method(*args, **route_kwargs)
                )
            outcome = await retrieval_context.run(
                f"document_{route_name.casefold()}",
                method,
                *args,
                discriminator={
                    "query": args[0],
                    "session_id": session_id,
                    "persona_id": persona_id,
                    "candidate_limit": args[1],
                    **route_kwargs,
                },
                remote=route_name == "vector",
                **route_kwargs,
            )
            if outcome.get("state") == "completed":
                return outcome.get("value", []), None
            error = RuntimeError(
                "retrieval_route_" + str(outcome.get("state", "error"))
            )
            return [], error

        while True:
            bm25_args = (query, candidate_k, session_id, persona_id)
            (
                (bm25_results, bm25_error),
                (vector_results, vector_error),
            ) = await asyncio.gather(
                run_route("BM25", self.bm25_retriever.search, bm25_args),
                run_route(
                    "vector",
                    self.vector_retriever.search,
                    bm25_args,
                )
                if not local_only
                else asyncio.sleep(0, result=([], None)),
            )
            if narrative_plan is None:
                break
            raw_count = max(len(bm25_results), len(vector_results))
            preliminary = self.rrf_fusion.fuse(
                [
                    BM25Result(r.doc_id, r.score, r.content, r.metadata)
                    for r in bm25_results
                ],
                [
                    VectorResult(r.doc_id, r.score, r.content, r.metadata)
                    for r in vector_results
                ],
                top_k=len(bm25_results) + len(vector_results),
            )
            valid = await narrative_plan.validate(
                self._apply_relevance(preliminary), execution_context, "document_policy"
            )
            if valid:
                narrative_plan.document_fallback = list(valid)
            valid_map = {r.doc_id: r for r in valid}
            bm25_results = [
                replace(
                    r,
                    content=valid_map[r.doc_id].content,
                    metadata=valid_map[r.doc_id].metadata,
                )
                for r in bm25_results
                if r.doc_id in valid_map
            ]
            vector_results = [
                replace(
                    r,
                    content=valid_map[r.doc_id].content,
                    metadata=valid_map[r.doc_id].metadata,
                )
                for r in vector_results
                if r.doc_id in valid_map
            ]
            if (
                len(valid) >= narrative_plan.target_k
                or raw_count < candidate_k
                or candidate_k >= narrative_plan.document_ceiling
                or not narrative_plan.can_expand(execution_context)
            ):
                narrative_plan.publish_documents(valid)
                break
            candidate_k = min(candidate_k * 2, narrative_plan.document_ceiling)
        record_route(diagnostics, "bm25", bm25_error)
        record_route(diagnostics, "vector", vector_error)
        if diagnostics is not None:
            diagnostics["candidate_limited"] = (
                len(bm25_results) >= candidate_k or len(vector_results) >= candidate_k
            )

        # 2. 处理退化情况
        if bm25_error and vector_error:
            return []

        if bm25_error:
            if self.fallback_enabled and vector_results:
                if relevance_only:
                    return self._apply_relevance(
                        self.rrf_fusion._convert_vector_only(vector_results, k)
                    )
                return self._fallback_vector_only(vector_results, k)
            return []

        if vector_error:
            if self.fallback_enabled and bm25_results:
                if relevance_only:
                    return self._apply_relevance(
                        self.rrf_fusion._convert_bm25_only(bm25_results, k)
                    )
                return self._fallback_bm25_only(bm25_results, k)
            return []

        # 3. RRF融合
        # 转换结果类型以匹配RRF融合器期望的类型
        rrf_bm25_results = [
            BM25Result(
                doc_id=r.doc_id, score=r.score, content=r.content, metadata=r.metadata
            )
            for r in bm25_results
        ]

        rrf_vector_results = [
            VectorResult(
                doc_id=r.doc_id, score=r.score, content=r.content, metadata=r.metadata
            )
            for r in vector_results
        ]

        # 启用重排序或 MMR 去重时保留超采候选池，避免截断到 k 后 _apply_mmr 沦为死代码
        rerank_active = (
            not skip_rerank
            and self.rerank_enabled
            and self.rerank_provider_resolver is not None
            and not local_only
        )
        mmr_pool_k = (
            min(max(k * 2, k + 4), max(k, 40))
            if (not relevance_only and not skip_rerank and k > 1)
            else k
        )
        fuse_top_k = max(
            eff_rerank_candidates if rerank_active else k,
            mmr_pool_k,
        )
        if relevance_only or skip_rerank:
            fuse_top_k = max(k, eff_rerank_candidates if rerank_active else k)
        if diagnostics is not None and len(
            {r.doc_id for r in bm25_results} | {r.doc_id for r in vector_results}
        ) > min(k, fuse_top_k):
            diagnostics["candidate_limited"] = True

        if self.fusion_mode == "rrf":
            fused_results = self.rrf_fusion.fuse(
                rrf_bm25_results, rrf_vector_results, top_k=fuse_top_k
            )
        else:
            fused_results = self.rrf_fusion.fuse_scores(
                rrf_bm25_results,
                rrf_vector_results,
                top_k=fuse_top_k,
                bm25_weight=self.fusion_bm25_weight,
                agreement_bonus=self.fusion_agreement_bonus,
            )

        if not fused_results:
            return []

        # 3.5 Rerank 重排序：按查询相关性重打分，保留 MMR 超采池供后续加权与多样性去重
        rerank_top_k = k if relevance_only else mmr_pool_k
        rerank_meta: dict[str, Any] = {}
        if rerank_active:
            if execution_context is None:
                fused_results, rerank_meta = await self.score_rerank_candidates(
                    query,
                    fused_results,
                    rerank_top_k,
                    compact=True,
                    apply_threshold=True,
                    confidence_target_k=k,
                )
            else:
                rerank_context = execution_context
                if narrative_plan is not None and hasattr(
                    execution_context, "with_deadline"
                ):
                    reserve = min(0.12, execution_context.budget.remaining() * 0.15)
                    rerank_context = execution_context.with_deadline(
                        execution_context.budget.deadline - reserve
                    )
                rerank = await rerank_context.run(
                    "document_rerank",
                    self.score_rerank_candidates,
                    query,
                    copy.deepcopy(fused_results),
                    rerank_top_k,
                    timings=execution_context.route_elapsed_ms,
                    compact=True,
                    apply_threshold=True,
                    confidence_target_k=k,
                    remote=True,
                    discriminator={
                        "query": query,
                        "candidate_ids": [item.doc_id for item in fused_results],
                        "session_id": session_id,
                        "persona_id": persona_id,
                        **route_kwargs,
                    },
                )
                if rerank.get("state") == "completed":
                    val = rerank.get("value")
                    if isinstance(val, tuple) and len(val) == 2:
                        fused_results, rerank_meta = val
                    elif isinstance(val, list):
                        fused_results = val
            if diagnostics is not None and rerank_meta:
                diagnostics["rerank"] = dict(rerank_meta)
                if rerank_meta.get("rejected_all"):
                    diagnostics["rerank_rejected_all"] = True
            if not fused_results:
                return []

        if relevance_only:
            # Beta 在任何新鲜度截断前使用相关性，成功的 Rerank 优先保留。
            return self._apply_relevance(fused_results)[:k]

        if skip_rerank:
            # Post-fusion orchestrator applies unified rerank, weighting and MMR.
            current_time = time.time()
            return await asyncio.to_thread(
                self._apply_weighting, fused_results[:k], current_time
            )

        # 4. 应用加权（通过线程池卸载 CPU 密集型 json.loads + 循环）
        current_time = time.time()
        weighted_results = await asyncio.to_thread(
            self._apply_weighting, fused_results, current_time
        )

        effective_k = int(rerank_meta.get("effective_k", k)) if rerank_meta else k
        effective_k = max(0, min(k, effective_k))
        if effective_k <= 0:
            return []

        # 5. MMR 去重（通过线程池卸载 O(k*n) Jaccard 集合运算）
        if len(weighted_results) > 1:
            weighted_results = await asyncio.to_thread(
                self._apply_mmr, weighted_results, effective_k
            )
        else:
            weighted_results = weighted_results[:effective_k]

        return weighted_results

    def _apply_relevance(self, fused_results: list[FusedResult]) -> list[HybridResult]:
        converted = {
            item.doc_id: item
            for item in self._apply_weighting(fused_results, time.time())
        }
        max_rrf = max((item.rrf_score for item in fused_results), default=1.0) or 1.0
        results = []
        for item in fused_results:
            result = converted[item.doc_id]
            relevance = (
                item.rerank_score
                if item.rerank_score is not None
                else item.rrf_score / max_rrf
            )
            result.final_score = relevance
            result.score_breakdown["agentic_relevance"] = relevance
            results.append(result)
        results.sort(key=lambda result: result.final_score, reverse=True)
        return results

    @staticmethod
    def _calibrate_rerank_score(raw_score: float) -> float:
        """Preserve calibrated [0, 1] probability directly without min-max stretching."""
        value = float(raw_score)
        if 0.0 <= value <= 1.0:
            return value
        clamped = max(-20.0, min(20.0, value))
        return 1.0 / (1.0 + math.exp(-clamped))

    def compute_confidence_cap(self, scores: list[float], requested_k: int) -> int:
        """Determine allowed result count from high- vs medium-confidence scores.

        High-confidence hits (>= ``rerank_high_confidence_score``) may fill up
        to ``requested_k``; medium-confidence hits are capped at
        ``rerank_medium_confidence_cap`` (default 3).
        """
        if requested_k <= 0 or not scores:
            return 0
        high_count = sum(1 for s in scores if s >= self.rerank_high_confidence_score)
        medium_cap = min(requested_k, self.rerank_medium_confidence_cap)
        if high_count >= medium_cap:
            return min(requested_k, high_count)
        return min(requested_k, medium_cap, len(scores))

    def effective_rerank_candidates(self, provider: Any = None) -> int:
        """Compute effective rerank candidate pool honoring low-memory cloud caps."""
        resolved_provider = provider
        if resolved_provider is None and callable(self.rerank_provider_resolver):
            try:
                resolved_provider = self.rerank_provider_resolver()
            except Exception:
                resolved_provider = None
        provider_id = str(self.config.get("rerank_provider_id") or "")
        return resolve_effective_rerank_candidates(
            self.rerank_candidates,
            provider=resolved_provider,
            provider_id=provider_id,
            context=getattr(self, "context", None),
        )

    async def score_rerank_candidates(
        self,
        query: str,
        candidates: list[Any],
        k: int,
        *,
        timings=None,
        compact: bool = True,
        apply_threshold: bool = True,
        confidence_target_k: int | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Score candidates with the Rerank provider using calibrated absolute probabilities.

        - Never applies min-max stretching across candidates.
        - Rejects candidates below ``self.rerank_min_score`` (returns ``[]`` if all fail).
        - Works for both ``FusedResult`` and ``HybridResult`` candidates.
        """
        meta: dict[str, Any] = {
            "reranked": False,
            "rejected_all": False,
            "input_count": len(candidates),
            "passed_count": len(candidates),
            "high_confidence_count": 0,
            "effective_k": confidence_target_k
            if confidence_target_k is not None
            else k,
        }
        if not candidates or k <= 0:
            return [], meta
        if self.rerank_provider_resolver is None:
            return candidates[:k], meta
        try:
            provider = self.rerank_provider_resolver()
        except Exception as exc:
            logger.warning("Rerank provider resolution failed: %s", type(exc).__name__)
            return candidates[:k], meta
        if provider is None:
            return candidates[:k], meta

        # Cache scores only. Current candidates and their access checks remain fresh.
        if not hasattr(self, "_rerank_locks"):
            self._rerank_locks = {}
            self._rerank_cache = OrderedDict()
            self._rerank_provider = provider
            self._rerank_retry_at = 0.0
            self._rerank_consecutive_failures = 0
        elif not hasattr(self, "_rerank_consecutive_failures"):
            self._rerank_consecutive_failures = 0

        prepare_started = time.monotonic()

        def _build_texts() -> list[str]:
            texts: list[str] = []
            for item in candidates:
                metadata = getattr(item, "metadata", None)
                matched_atoms = (
                    metadata.get("matched_atoms")
                    if isinstance(metadata, dict)
                    else None
                )
                content = str(getattr(item, "content", "") or "")
                if compact or matched_atoms:
                    texts.append(
                        build_rerank_document(
                            query,
                            content,
                            matched_atoms=matched_atoms,
                            max_chars=self.rerank_excerpt_max_chars,
                            fallback_target_chars=self.rerank_excerpt_max_chars,
                        )
                    )
                else:
                    texts.append(content)
            return texts

        scoring_texts = await asyncio.to_thread(_build_texts)
        canonical_order = sorted(range(len(candidates)), key=lambda i: scoring_texts[i])
        documents = [scoring_texts[i] for i in canonical_order]
        if timings is not None:
            timings["rerank_prepare"] = int((time.monotonic() - prepare_started) * 1000)

        key = hashlib.sha256(
            json.dumps(
                [id(provider), query, documents],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        lock_key = (id(provider), key)
        entry = self._rerank_locks.setdefault(lock_key, [asyncio.Lock(), 0])
        entry[1] += 1
        lock_started = time.monotonic()
        lock_acquired = False
        try:
            async with entry[0]:
                lock_acquired = True
                if timings is not None:
                    timings["rerank_lock"] = int(
                        (time.monotonic() - lock_started) * 1000
                    )
                if self._rerank_provider is not provider:
                    self._rerank_cache.clear()
                    self._rerank_provider = provider
                    self._rerank_retry_at = 0.0
                    self._rerank_consecutive_failures = 0
                now = time.monotonic()
                cached = self._rerank_cache.get(key)
                if cached is not None and now < cached[0]:
                    rerank_results = cached[1]
                    self._rerank_cache.move_to_end(key)
                else:
                    self._rerank_cache.pop(key, None)
                    if now < self._rerank_retry_at:
                        meta["cooldown_active"] = True
                        return candidates[:k], meta
                    provider_started = time.monotonic()
                    effective_timeout = (
                        max(0.05, float(timeout_seconds))
                        if timeout_seconds is not None
                        else self.rerank_timeout_seconds
                    )
                    try:
                        rerank_results = await asyncio.wait_for(
                            provider.rerank(query=query, documents=documents),
                            timeout=effective_timeout,
                        )
                        if not rerank_results or any(
                            not isinstance(r.index, int)
                            or not 0 <= r.index < len(documents)
                            or not math.isfinite(float(r.relevance_score))
                            for r in rerank_results
                        ):
                            raise ValueError("Invalid rerank scores")
                    except Exception as exc:
                        message = str(exc).lower()
                        status_code = getattr(exc, "status_code", None)
                        hard = status_code in {400, 401, 403, 429} or any(
                            marker in message
                            for marker in (
                                "400",
                                "401",
                                "403",
                                "429",
                                "arrearage",
                                "unauthorized",
                            )
                        )
                        cooldown_seconds = 0.0
                        if self._rerank_provider is provider:
                            if hard:
                                cooldown_seconds = 300.0
                                self._rerank_retry_at = (
                                    time.monotonic() + cooldown_seconds
                                )
                            else:
                                self._rerank_consecutive_failures = (
                                    int(
                                        getattr(self, "_rerank_consecutive_failures", 0)
                                    )
                                    + 1
                                )
                                if self._rerank_consecutive_failures >= 3:
                                    cooldown_seconds = 5.0
                                    self._rerank_retry_at = (
                                        time.monotonic() + cooldown_seconds
                                    )
                                else:
                                    self._rerank_retry_at = 0.0
                        meta["error"] = type(exc).__name__
                        meta["cooldown_seconds"] = cooldown_seconds
                        logger.warning(
                            "Rerank failed (consecutive=%d, cooldown=%.0fs); using local ranking: %s",
                            int(getattr(self, "_rerank_consecutive_failures", 0)),
                            cooldown_seconds,
                            type(exc).__name__,
                        )
                        return candidates[:k], meta
                    finally:
                        if timings is not None:
                            timings["rerank_provider"] = int(
                                (time.monotonic() - provider_started) * 1000
                            )
                    if self._rerank_provider is provider:
                        self._rerank_consecutive_failures = 0
                        self._rerank_retry_at = 0.0
                    self._rerank_cache[key] = (time.monotonic() + 45.0, rerank_results)
                    cache_limit = resolve_rerank_cache_max_size(
                        getattr(self, "context", None)
                    )
                    while len(self._rerank_cache) > cache_limit:
                        self._rerank_cache.popitem(last=False)
        finally:
            if timings is not None and not lock_acquired:
                timings["rerank_lock"] = int((time.monotonic() - lock_started) * 1000)
            entry[1] -= 1
            if not entry[1]:
                self._rerank_locks.pop(lock_key, None)

        # Calibrated absolute probability mapping (NO min-max stretching!).
        rerank_map: dict[int, float] = {}
        for item in rerank_results:
            if not 0 <= item.index < len(candidates):
                continue
            rerank_map[canonical_order[item.index]] = self._calibrate_rerank_score(
                float(item.relevance_score)
            )

        scored: list[tuple[float, Any]] = []
        for i, cand in enumerate(candidates):
            prob = rerank_map.get(i, 0.0)
            if hasattr(cand, "rerank_score"):
                cand.rerank_score = prob
            if isinstance(getattr(cand, "score_breakdown", None), dict):
                cand.score_breakdown["rerank"] = round(prob, 4)
            scored.append((prob, cand))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        meta["reranked"] = True

        if apply_threshold and self.rerank_min_score > 0.0:
            passed = [
                (prob, cand) for prob, cand in scored if prob >= self.rerank_min_score
            ]
        else:
            passed = scored

        meta["passed_count"] = len(passed)
        meta["high_confidence_count"] = sum(
            1 for prob, _ in passed if prob >= self.rerank_high_confidence_score
        )
        if not passed:
            meta["rejected_all"] = True
            meta["effective_k"] = 0
            return [], meta

        target_k = confidence_target_k if confidence_target_k is not None else k
        meta["effective_k"] = self.compute_confidence_cap(
            [prob for prob, _ in passed], target_k
        )
        return [cand for _, cand in passed[:k]], meta

    async def _apply_rerank(
        self,
        query: str,
        fused_results: list[FusedResult],
        k: int,
        *,
        timings=None,
        compact=False,
    ) -> list[FusedResult]:
        """Backwards-compatible wrapper delegating to calibrated ``score_rerank_candidates``."""
        if len(fused_results) <= 1 or k <= 0:
            return fused_results[: max(0, k)]
        ranked, _ = await self.score_rerank_candidates(
            query,
            fused_results,
            k,
            timings=timings,
            compact=compact,
            apply_threshold=False,
        )
        return ranked

    def _apply_weighting(
        self, fused_results: list[FusedResult], current_time: float
    ) -> list[HybridResult]:
        """
        应用重要性和时间衰减加权

        使用加权求和（而非乘法）避免任何单一维度低分导致整体清零。
        时间衰减基于 max(create_time, last_access_time)，高频访问记忆衰减更慢。

        Args:
            fused_results: RRF融合后的结果
            current_time: 当前时间戳

        Returns:
            List[HybridResult]: 加权后的结果,按最终分数降序排列
        """
        if not fused_results:
            return []

        # 先归一化 RRF 分数到 [0, 1]
        max_rrf = max(r.rrf_score for r in fused_results)
        if max_rrf <= 0:
            max_rrf = 1.0

        hybrid_results = []

        for result in fused_results:
            metadata = safe_json_dict(result.metadata)

            # 获取重要性(默认0.5)，限制在 [0, 1]
            importance = clamp_float(metadata.get("importance"), default=0.5)

            # 时间衰减：取 create_time 与 last_access_time 的较大值
            # 高频访问的记忆衰减更慢，符合"记忆强化"认知规律
            create_time = safe_float(metadata.get("create_time"), current_time)
            last_access_time = safe_float(metadata.get("last_access_time"), 0.0)
            reference_time = max(create_time, last_access_time)
            days_old = max(0.0, (current_time - reference_time) / 86400)
            recency_weight = math.exp(-self.decay_rate * days_old)

            # 归一化 RRF 分数
            rrf_normalized = result.rrf_score / max_rrf

            # 相关性项：启用重排序时以 Rerank 相关性分数替代 RRF 归一化排名
            # （Rerank 分数已在 _apply_rerank 中归一化到 [0,1]）
            if result.rerank_score is not None:
                relevance_score = clamp_float(
                    result.rerank_score, default=rrf_normalized
                )
            else:
                relevance_score = rrf_normalized

            # 加权求和：各维度互补而非互斥
            final_score = (
                self.score_alpha * relevance_score
                + self.score_beta * importance
                + self.score_gamma * recency_weight
            )

            score_breakdown = {
                "rrf_normalized": round(rrf_normalized, 4),
                "importance": round(importance, 4),
                "recency_weight": round(recency_weight, 4),
                "days_old": round(days_old, 2),
                "final_score": round(final_score, 4),
            }
            if result.rerank_score is not None:
                score_breakdown["rerank"] = round(relevance_score, 4)

            hybrid_results.append(
                HybridResult(
                    doc_id=result.doc_id,
                    final_score=final_score,
                    rrf_score=result.rrf_score,
                    bm25_score=result.bm25_score,
                    vector_score=result.vector_score,
                    content=result.content,
                    metadata=metadata,
                    score_breakdown=score_breakdown,
                )
            )

        # 按最终分数降序排序
        hybrid_results.sort(key=lambda x: x.final_score, reverse=True)

        return hybrid_results

    def _apply_mmr(self, results: list[HybridResult], k: int) -> list[HybridResult]:
        """
        最大边际相关性（MMR）去重，避免多条语义重复的记忆占据 Top-K。

        使用内容词袋相似度作为轻量代理（无需额外向量计算）。
        mmr_lambda 越高越偏向相关性，越低越偏向多样性。

        Args:
            results: 已按 final_score 降序排列的候选结果
            k: 最终返回数量

        Returns:
            List[HybridResult]: 去重后的结果
        """
        if len(results) <= k:
            return results

        def _token_set(text: str) -> set[str]:
            lowered = text.lower()
            tokens = set(lowered.split())
            for chunk in re.findall(r"[\u4e00-\u9fff]+", lowered):
                if len(chunk) == 1:
                    tokens.add(chunk)
                else:
                    tokens.update(chunk[idx : idx + 2] for idx in range(len(chunk) - 1))
            return tokens if tokens else {"<empty>"}

        selected: list[HybridResult] = []
        candidates = list(results)

        while candidates and len(selected) < k:
            if not selected:
                # 第一条直接选最高分
                selected.append(candidates.pop(0))
                continue

            best_idx = -1
            best_mmr = -1.0
            selected_tokens = [_token_set(s.content) for s in selected]

            for i, cand in enumerate(candidates):
                cand_tokens = _token_set(cand.content)
                # 与已选结果的最大 Jaccard 相似度
                max_sim = max(
                    len(cand_tokens & st) / max(len(cand_tokens | st), 1)
                    for st in selected_tokens
                )
                mmr_score = (
                    self.mmr_lambda * cand.final_score - (1 - self.mmr_lambda) * max_sim
                )
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            if best_idx >= 0:
                selected.append(candidates.pop(best_idx))
            else:
                break

        return selected

    def _fallback_bm25_only(self, bm25_results: list, k: int) -> list[HybridResult]:
        """
        BM25退化:仅使用BM25结果

        Args:
            bm25_results: BM25检索结果
            k: 返回的结果数量

        Returns:
            List[HybridResult]: 退化后的结果
        """
        # 将BM25结果转换为FusedResult
        fused_results = self.rrf_fusion._convert_bm25_only(bm25_results, k)

        # 应用加权
        current_time = time.time()
        return self._apply_weighting(fused_results, current_time)

    def _fallback_vector_only(self, vector_results: list, k: int) -> list[HybridResult]:
        """
        向量退化:仅使用向量结果

        Args:
            vector_results: 向量检索结果
            k: 返回的结果数量

        Returns:
            List[HybridResult]: 退化后的结果
        """
        # 将向量结果转换为FusedResult
        fused_results = self.rrf_fusion._convert_vector_only(vector_results, k)

        # 应用加权
        current_time = time.time()
        return self._apply_weighting(fused_results, current_time)

    async def add_memory(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        source_validator=None,
        embedding: list[float] | None = None,
    ) -> int:
        """
        添加记忆到两个索引

        Args:
            content: 记忆内容
            metadata: 元数据(必须包含:importance, create_time, last_access_time,
                     session_id, persona_id)

        Returns:
            int: 文档ID(两个索引中一致)
        """
        # 确保metadata存在
        metadata = metadata or {}

        # 补充默认元数据
        if "importance" not in metadata:
            metadata["importance"] = 0.5
        if "create_time" not in metadata:
            metadata["create_time"] = time.time()
        if "last_access_time" not in metadata:
            metadata["last_access_time"] = time.time()
        if "session_id" not in metadata:
            metadata["session_id"] = None
        if "persona_id" not in metadata:
            metadata["persona_id"] = None

        # 先添加到向量库获取doc_id
        doc_id = await self.vector_retriever.add_document(
            content,
            metadata,
            source_validator=source_validator,
            **({"embedding": embedding} if embedding is not None else {}),
        )

        # 使用相同的doc_id添加到BM25索引。BM25失败时必须清理已经
        # 写入的向量和文档记录，否则调用方无法得知残留记录的ID。
        try:
            if source_validator is not None:
                valid = source_validator()
                if asyncio.iscoroutine(valid) or hasattr(valid, "__await__"):
                    valid = await valid
                if valid is not True:
                    await self.vector_retriever.delete_document(doc_id)
                    raise ValueError("source_snapshot_changed")
            await self.bm25_retriever.add_document(doc_id, content, metadata)
        except asyncio.CancelledError:
            await asyncio.shield(self.vector_retriever.delete_document(doc_id))
            raise
        except Exception:
            await self.vector_retriever.delete_document(doc_id)
            raise

        return doc_id

    async def update_metadata(self, doc_id: int, metadata: dict[str, Any]) -> bool:
        """
        同步更新所有存储层的元数据

        ID体系说明：
        - doc_id (int): documents表的主键，统一标识符
        - 三个存储层都使用这个整数ID进行关联
        - FAISS内部使用UUID，但对外接口使用整数ID

        更新策略：
        1. FAISS向量库（通过vector_retriever，会更新DocumentStorage）
        2. documents表无需额外更新（已在步骤1完成）
        3. BM25索引不存储metadata，从documents表读取

        Args:
            doc_id: 文档ID (整数)
            metadata: 新的元数据字典

        Returns:
            bool: 是否更新成功
        """
        try:
            # 更新FAISS向量库（这会同步更新DocumentStorage中的metadata）
            vector_success = await self.vector_retriever.update_metadata(
                doc_id, metadata
            )

            if not vector_success:
                logger.error(f"[同步更新] FAISS更新失败 (doc_id={doc_id})")
                return False

            logger.info(f"[同步更新] 元数据更新成功 (doc_id={doc_id})")
            return True

        except Exception as e:
            logger.error(f"[同步更新] 失败 (doc_id={doc_id}): {e}", exc_info=True)
            return False

    async def delete_memory(self, doc_id: int) -> bool:
        """
        从多个存储层中删除记忆（带事务回滚机制）

        Args:
            doc_id: 文档ID

        Returns:
            bool: 是否成功删除
        """
        backup_content: str | None = None
        backup_metadata: dict[str, Any] = {}

        try:
            # Backup the original document so BM25 can be restored on failure.
            try:
                async with self.bm25_retriever._connect() as db:
                    cursor = await db.execute(
                        "SELECT text, metadata FROM documents WHERE id = ?", (doc_id,)
                    )
                    row = await cursor.fetchone()
                    if row:
                        backup_content = row[0]
                        metadata_raw = row[1]
                        if isinstance(metadata_raw, str) and metadata_raw:
                            try:
                                backup_metadata = json.loads(metadata_raw)
                            except (json.JSONDecodeError, TypeError):
                                backup_metadata = {}
                        elif isinstance(metadata_raw, dict):
                            backup_metadata = metadata_raw
            except Exception as e:
                logger.warning(f"[删除] 备份文档内容失败 (doc_id={doc_id}): {e}")

            # 优化1: 先删除BM25索引（外键引用）
            try:
                bm25_deleted = await self.bm25_retriever.delete_document(doc_id)
                if not bm25_deleted:
                    logger.warning(f"[删除] BM25索引删除失败 (doc_id={doc_id})")
                    return False
                logger.debug(f"[删除] BM25索引已删除 (doc_id={doc_id})")
            except Exception as e:
                logger.error(f"[删除] BM25删除异常 (doc_id={doc_id}): {e}")
                return False

            # 再删除向量库（主数据）
            try:
                vector_deleted = await self.vector_retriever.delete_document(doc_id)
                if not vector_deleted:
                    logger.error(f"[删除] 向量库删除失败，需回滚 (doc_id={doc_id})")
                    # 回滚: 恢复BM25索引
                    await self._rollback_bm25_delete(
                        doc_id, backup_content, backup_metadata
                    )
                    return False
                logger.debug(f"[删除] 向量库已删除 (doc_id={doc_id})")
            except Exception as e:
                logger.error(f"[删除] 向量删除异常，回滚BM25 (doc_id={doc_id}): {e}")
                # 回滚: 恢复BM25索引
                await self._rollback_bm25_delete(
                    doc_id, backup_content, backup_metadata
                )
                return False

            # 最后删除documents表记录
            try:
                async with self.bm25_retriever._connect() as db:
                    await db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                    await db.commit()
                logger.debug(f"[删除] documents表已删除 (doc_id={doc_id})")
            except Exception as e:
                logger.warning(f"[删除] documents表删除失败 (doc_id={doc_id}): {e}")
                # documents表删除失败不影响整体，因为主要数据已删除

            logger.info(f"[删除] 记忆删除成功 (doc_id={doc_id})")
            return True

        except Exception as e:
            logger.error(f"[删除] 删除记忆失败 (doc_id={doc_id}): {e}", exc_info=True)
            return False

    async def _rollback_bm25_delete(
        self,
        doc_id: int,
        content: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        回滚BM25删除操作（尽力而为，实际恢复索引）

        Args:
            doc_id: 文档ID
            content: Backed-up document text captured before deletion
            metadata: 文档元数据（可选）
        """
        if not content:
            logger.error(
                f"[回滚] 缺少备份文本，无法恢复BM25索引 (doc_id={doc_id})。"
                "建议执行索引重建修复一致性。"
            )
            return

        try:
            rollback_ok = await self.bm25_retriever.update_document(
                doc_id, content, metadata or {}
            )
            if rollback_ok:
                logger.info(f"[回滚] 已恢复BM25索引 (doc_id={doc_id})")
            else:
                logger.error(
                    f"[回滚] BM25索引恢复失败 (doc_id={doc_id})，建议执行索引重建"
                )
        except Exception as e:
            logger.error(
                f"[回滚] BM25索引恢复异常 (doc_id={doc_id}): {e}",
                exc_info=True,
            )
