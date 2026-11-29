"""Tests for Phase 1.1 fallback summary, Phase 1.3 prewarm/sidecar config,
Phase 2 allowlisted same-role cross-group sharing, and Chat Dynamics narrative.py linkage.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

STAGING_ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "astrbot_plugin_dynamics_memory"
if PKG_NAME not in sys.modules:
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(STAGING_ROOT)]
    sys.modules[PKG_NAME] = pkg


def _install_minimal_astrbot_stubs() -> None:
    """Install minimal astrbot module stubs when running pytest outside AstrBot."""
    try:
        import astrbot.api  # noqa: F401

        return
    except Exception:
        pass

    logger = logging.getLogger("astrbot-cross-group-test")
    logger.addHandler(logging.NullHandler())

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        return mod

    def _noop_decorator(*_a, **_kw):
        def _wrap(fn):
            return fn

        return _wrap

    class _FakeCommandGroup:
        def command(self, *_a, **_kw):
            return _noop_decorator()

        def __call__(self, fn):
            fn.command = self.command
            return fn

    class _TextPart:
        def __init__(self, text: str = ""):
            self.text = text
            self._no_save = False

        def mark_as_temp(self):
            self._no_save = True
            return self

    class _FunctionTool:
        def __class_getitem__(cls, _item):
            return cls

        def __init__(self, *a, **kw):
            pass

    astrbot_mod = _pkg("astrbot")
    astrbot_mod.logger = logger
    api_mod = _pkg("astrbot.api")
    api_mod.logger = logger
    api_mod.sp = SimpleNamespace()
    event_mod = _pkg("astrbot.api.event")
    event_mod.AstrMessageEvent = type("AstrMessageEvent", (), {})
    event_mod.MessageEventResult = type("MessageEventResult", (), {})
    event_filter_mod = types.ModuleType("astrbot.api.event.filter")
    event_filter_mod.CustomFilter = type("CustomFilter", (), {})
    event_filter_mod.PlatformAdapterType = SimpleNamespace(ALL="all")
    event_filter_mod.PermissionType = SimpleNamespace(ADMIN="admin")
    event_filter_mod.permission_type = _noop_decorator
    event_filter_mod.on_astrbot_loaded = _noop_decorator
    event_filter_mod.on_llm_request = _noop_decorator
    event_filter_mod.on_llm_response = _noop_decorator
    event_filter_mod.after_message_sent = _noop_decorator
    event_filter_mod.custom_filter = _noop_decorator
    event_filter_mod.command = _noop_decorator
    event_filter_mod.command_group = lambda *_a, **_kw: _FakeCommandGroup()
    event_mod.filter = event_filter_mod

    platform_mod = types.ModuleType("astrbot.api.platform")
    platform_mod.MessageType = SimpleNamespace(
        FRIEND_MESSAGE="friend", GROUP_MESSAGE="group"
    )
    provider_mod = types.ModuleType("astrbot.api.provider")
    provider_mod.ProviderRequest = type("ProviderRequest", (), {})
    provider_mod.LLMResponse = type("LLMResponse", (), {})
    star_mod = types.ModuleType("astrbot.api.star")
    star_mod.Context = type("Context", (), {})
    star_mod.Star = type("Star", (), {"__init__": lambda self, ctx=None: None})
    star_mod.StarTools = SimpleNamespace(get_data_dir=lambda name="": Path("."))
    astrbot_mod.api = api_mod
    api_mod.event = event_mod
    api_mod.platform = platform_mod
    api_mod.provider = provider_mod
    api_mod.star = star_mod

    core_mod = _pkg("astrbot.core")
    agent_mod = _pkg("astrbot.core.agent")
    agent_msg_mod = types.ModuleType("astrbot.core.agent.message")
    agent_msg_mod.TextPart = _TextPart
    agent_tool_mod = types.ModuleType("astrbot.core.agent.tool")
    agent_tool_mod.FunctionTool = _FunctionTool
    agent_tool_mod.ToolExecResult = Any
    agent_run_ctx = types.ModuleType("astrbot.core.agent.run_context")
    agent_run_ctx.ContextWrapper = type(
        "ContextWrapper", (), {"__class_getitem__": classmethod(lambda cls, _item: cls)}
    )
    core_astr_agent = types.ModuleType("astrbot.core.astr_agent_context")
    core_astr_agent.AstrAgentContext = type("AstrAgentContext", (), {})

    db_mod = _pkg("astrbot.core.db")
    vec_mod = _pkg("astrbot.core.db.vec_db")
    faiss_pkg = _pkg("astrbot.core.db.vec_db.faiss_impl")
    faiss_vec = types.ModuleType("astrbot.core.db.vec_db.faiss_impl.vec_db")
    faiss_vec.FaissVecDB = type("FaissVecDB", (), {})
    msg_mod = _pkg("astrbot.core.message")
    msg_comp = types.ModuleType("astrbot.core.message.components")
    for cname in (
        "Plain",
        "Image",
        "Record",
        "Video",
        "File",
        "Face",
        "At",
        "AtAll",
        "Forward",
        "Reply",
    ):
        setattr(msg_comp, cname, type(cname, (), {}))
    core_prov = _pkg("astrbot.core.provider")
    core_prov_mod = types.ModuleType("astrbot.core.provider.provider")
    core_prov_mod.EmbeddingProvider = type("EmbeddingProvider", (), {})
    core_prov_mod.Provider = type("Provider", (), {})
    core_prov_ent = types.ModuleType("astrbot.core.provider.entities")
    core_prov_ent.ProviderRequest = provider_mod.ProviderRequest
    core_prov_ent.LLMResponse = provider_mod.LLMResponse

    astrbot_mod.core = core_mod
    core_mod.agent = agent_mod
    agent_mod.message = agent_msg_mod
    agent_mod.tool = agent_tool_mod
    agent_mod.run_context = agent_run_ctx
    core_mod.astr_agent_context = core_astr_agent
    core_mod.db = db_mod
    core_mod.message = msg_mod
    core_mod.provider = core_prov
    db_mod.vec_db = vec_mod
    vec_mod.faiss_impl = faiss_pkg
    faiss_pkg.vec_db = faiss_vec
    msg_mod.components = msg_comp
    core_prov.provider = core_prov_mod
    core_prov.entities = core_prov_ent

    sys.modules.update(
        {
            "astrbot": astrbot_mod,
            "astrbot.api": api_mod,
            "astrbot.api.event": event_mod,
            "astrbot.api.event.filter": event_filter_mod,
            "astrbot.api.platform": platform_mod,
            "astrbot.api.provider": provider_mod,
            "astrbot.api.star": star_mod,
            "astrbot.core": core_mod,
            "astrbot.core.agent": agent_mod,
            "astrbot.core.agent.message": agent_msg_mod,
            "astrbot.core.agent.tool": agent_tool_mod,
            "astrbot.core.agent.run_context": agent_run_ctx,
            "astrbot.core.astr_agent_context": core_astr_agent,
            "astrbot.core.db": db_mod,
            "astrbot.core.db.vec_db": vec_mod,
            "astrbot.core.db.vec_db.faiss_impl": faiss_pkg,
            "astrbot.core.db.vec_db.faiss_impl.vec_db": faiss_vec,
            "astrbot.core.message": msg_mod,
            "astrbot.core.message.components": msg_comp,
            "astrbot.core.provider": core_prov,
            "astrbot.core.provider.provider": core_prov_mod,
            "astrbot.core.provider.entities": core_prov_ent,
        }
    )
    if "quart" not in sys.modules:
        try:
            import quart  # noqa: F401
        except ImportError:
            quart_mod = types.ModuleType("quart")
            quart_mod.request = SimpleNamespace(args={}, headers={})
            quart_mod.jsonify = lambda obj=None, **kw: obj if obj is not None else kw
            quart_mod.Response = type("Response", (), {})
            sys.modules["quart"] = quart_mod
    if "aiosqlite" not in sys.modules:
        try:
            import aiosqlite  # noqa: F401
        except ImportError:
            aio_mod = types.ModuleType("aiosqlite")
            aio_mod.Connection = type("Connection", (), {})
            aio_mod.Row = type("Row", (), {})
            sys.modules["aiosqlite"] = aio_mod


_install_minimal_astrbot_stubs()


def _resolve_cd_root() -> Path:
    env_val = os.environ.get("CHAT_DYNAMICS_ROOT", "").strip()
    candidates: list[Path] = []
    if env_val:
        candidates.append(Path(env_val))
    candidates.extend(
        [
            STAGING_ROOT.parent / "astrbot_plugin_chat_dynamics",
            Path("/src/astrbot_plugin_chat_dynamics"),
            Path(
                r"c:\astrbot\work\dynamics_memory_opt_20261129\astrbot_plugin_chat_dynamics"
            ),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


CD_ROOT = _resolve_cd_root()
CD_PKG_NAME = "astrbot_plugin_chat_dynamics_staged"
if CD_ROOT.exists() and CD_PKG_NAME not in sys.modules:
    cd_pkg = types.ModuleType(CD_PKG_NAME)
    cd_pkg.__path__ = [str(CD_ROOT)]
    sys.modules[CD_PKG_NAME] = cd_pkg


from astrbot_plugin_dynamics_memory.core.base.config_manager import ConfigManager
from astrbot_plugin_dynamics_memory.core.event_handler_modules.memory_recall import (
    MemoryRecall,
)
from astrbot_plugin_dynamics_memory.core.event_handler_modules.message_utils import (
    OriginalInput,
)
from astrbot_plugin_dynamics_memory.core.memory_scope import (
    CROSS_GROUP_MEMORY_PREFIX,
    memory_metadata_matches_policy,
    resolve_cross_group_peer_sources,
    resolve_memory_access_policy,
    resolve_shared_group_sources,
    resolve_verified_group_sessions,
    resolve_verified_shared_group_sources_for_scope,
)
from astrbot_plugin_dynamics_memory.core.narrative_api import scope_key
from astrbot_plugin_dynamics_memory.core.recall_runtime import (
    BoundedRecallTaskPool,
    RecallDeadline,
)
from astrbot_plugin_dynamics_memory.core.retrieval.hybrid_retriever import HybridResult
from astrbot_plugin_dynamics_memory.core.utils.injection_adapter import InjectionAdapter
from astrbot_plugin_dynamics_memory.main import (
    UNVERIFIED_SUMMARY_FALLBACK_PREFIX,
    LivingMemoryPlugin,
)


# =============================================================================
# Fakes & Helpers
# =============================================================================


class FakeEvent:
    def __init__(
        self,
        umo: str,
        *,
        platform_id: str | None = None,
        platform_name: str = "aiocqhttp",
        sender_id: str = "user_1",
        sender_name: str = "Alice",
        is_group: bool = True,
    ):
        self.unified_msg_origin = umo
        self._platform_id = platform_id or umo.split(":", 1)[0]
        self._platform_name = platform_name
        self._sender_id = sender_id
        self._sender_name = sender_name
        self._is_group = is_group

    def get_platform_id(self) -> str:
        return self._platform_id

    def get_platform_name(self) -> str:
        return self._platform_name

    def get_sender_id(self) -> str:
        return self._sender_id

    def get_sender_name(self) -> str:
        return self._sender_name

    def get_group_id(self) -> str:
        return self.unified_msg_origin.rsplit(":", 1)[-1] if self._is_group else ""

    def get_message_type(self):
        from astrbot.api.platform import MessageType

        return (
            MessageType.GROUP_MESSAGE if self._is_group else MessageType.FRIEND_MESSAGE
        )

    def get_extra(self, _key: str, default=None):
        return default


class FakeConversationManager:
    def __init__(self, sessions: dict[str, Any]):
        self._sessions = sessions
        self.store = SimpleNamespace(
            recall_narrative_events=self._recall_narrative_events,
            load_narrative_sources_many=self._load_narrative_sources_many,
        )

    async def get_session_info(self, session_id: str):
        return self._sessions.get(session_id)

    async def get_messages(
        self, session_id: str, limit: int = 7, use_cache: bool = True
    ):
        return []

    async def _recall_narrative_events(self, scope: dict, query: str, limit: int = 2):
        return []

    async def _load_narrative_sources_many(self, metadatas: list[dict]):
        return [[] for _ in metadatas]


class FakeEmbeddingProvider:
    def __init__(self):
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[str] = []

    async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(list(texts))
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    async def get_embedding(self, text: str) -> list[float]:
        self.single_calls.append(text)
        return [0.5, 0.5, 0.5, 0.5]


class FakeDualRouteRetriever:
    def __init__(self):
        self.rerank_calls: list[dict[str, Any]] = []
        self.document_retriever = SimpleNamespace(
            rerank_enabled=True,
            rerank_timeout_seconds=2.0,
        )

    def _can_post_fusion_rerank(self, local_only: bool) -> bool:
        return not local_only

    async def rerank_merged_candidates(
        self,
        query: str,
        candidates: list[HybridResult],
        k: int,
        *,
        diagnostics: dict[str, Any] | None = None,
        current_session_id: str | None = None,
        temporal_intent: str | None = None,
        time_hint_days: int | None = None,
        phase_timings: dict[str, float] | None = None,
        timeout_seconds: float | None = None,
        max_cross_group_results: int | None = None,
        execution_context=None,
        current_sender_id: str | None = None,
        current_sender_name: str | None = None,
    ) -> list[HybridResult]:
        self.rerank_calls.append(
            {
                "query": query,
                "candidate_ids": [c.doc_id for c in candidates],
                "candidate_is_cross_group": {
                    c.doc_id: (
                        c.metadata.get("is_cross_group")
                        if isinstance(c.metadata, dict)
                        else None
                    )
                    for c in candidates
                },
                "k": k,
                "current_session_id": current_session_id,
                "max_cross_group_results": max_cross_group_results,
            }
        )
        # Apply same-group priority + cross-group cap mimicking DualRouteRetriever
        ordered = sorted(candidates, key=lambda c: c.final_score, reverse=True)
        if max_cross_group_results is None:
            return ordered[:k]
        selected: list[HybridResult] = []
        cross_used = 0
        for item in ordered:
            if len(selected) >= k:
                break
            meta = item.metadata if isinstance(item.metadata, dict) else {}
            if meta.get("is_cross_group") is False:
                is_cross = False
            elif meta.get("is_cross_group") is True:
                is_cross = True
            else:
                item_umo = str(
                    meta.get("source_umo")
                    or meta.get("source_session_id")
                    or meta.get("session_id")
                    or ""
                )
                is_cross = bool(
                    current_session_id and item_umo and item_umo != current_session_id
                )
            if is_cross:
                if cross_used >= max_cross_group_results:
                    continue
                cross_used += 1
            selected.append(item)
        return selected[:k]


class FakeMemoryEngine:
    def __init__(
        self,
        docs_by_id: dict[int, dict[str, Any]],
        *,
        embedding_provider: FakeEmbeddingProvider | None = None,
        dual_route_retriever: FakeDualRouteRetriever | None = None,
    ):
        self.docs_by_id = docs_by_id
        self.faiss_db = SimpleNamespace(embedding_provider=embedding_provider)
        self.dual_route_retriever = dual_route_retriever
        self.hybrid_retriever = None
        self.semantic_calls: list[dict[str, Any]] = []
        self.local_calls: list[dict[str, Any]] = []

    async def get_memory(self, doc_id: int) -> dict[str, Any] | None:
        return self.docs_by_id.get(doc_id)

    async def search_narrative_history(
        self,
        query: str,
        k: int,
        origins: tuple[str, ...],
        personas: tuple[str, ...],
    ) -> list[HybridResult]:
        self.local_calls.append(
            {"query": query, "origins": origins, "personas": personas}
        )
        out: list[HybridResult] = []
        for doc_id, doc in self.docs_by_id.items():
            meta = doc["metadata"]
            src = meta.get("source_session_id") or meta.get("session_id")
            if src in origins:
                out.append(
                    HybridResult(
                        doc_id=doc_id,
                        final_score=float(meta.get("_test_score", 0.8)),
                        rrf_score=float(meta.get("_test_score", 0.8)),
                        bm25_score=0.8,
                        vector_score=0.8,
                        content=doc["text"],
                        metadata=dict(meta),
                    )
                )
        return out[:k]

    async def search_narrative_semantic(
        self,
        query: str,
        k: int,
        origin: str,
        personas: tuple[str, ...],
        *,
        execution_context=None,
        skip_rerank: bool = False,
        sub_queries=None,
        temporal_intent=None,
        time_hint_days=None,
        phase_timings=None,
    ) -> list[HybridResult]:
        self.semantic_calls.append(
            {
                "query": query,
                "origin": origin,
                "skip_rerank": skip_rerank,
                "has_emb_cache": getattr(execution_context, "embedding_cache", None)
                is not None,
            }
        )
        # Simulate semantic route reading from the shared QueryEmbeddingCache
        emb_cache = getattr(execution_context, "embedding_cache", None)
        provider = getattr(self.faiss_db, "embedding_provider", None)
        if emb_cache is not None and provider is not None:
            await emb_cache.get_embeddings_batch(provider, [query])
        out: list[HybridResult] = []
        for doc_id, doc in self.docs_by_id.items():
            meta = doc["metadata"]
            src = meta.get("source_session_id") or meta.get("session_id")
            if src == origin:
                out.append(
                    HybridResult(
                        doc_id=doc_id,
                        final_score=float(meta.get("_test_score", 0.85)),
                        rrf_score=float(meta.get("_test_score", 0.85)),
                        bm25_score=0.8,
                        vector_score=0.85,
                        content=doc["text"],
                        metadata=dict(meta),
                    )
                )
        return out[:k]


class FakeEvidenceService:
    def __init__(
        self,
        *,
        view_response: dict[str, Any],
        revocations: list[dict[str, Any]] | None = None,
    ):
        self.view_response = view_response
        self.revocations = revocations or []
        self.calls: list[dict[str, Any]] = []

    def peek_evidence_revision(self, scope: dict) -> dict:
        return {
            "schema_version": 1,
            "available": True,
            "scope_key": scope_key(scope),
            "correction_revision": 1,
            "revocations": list(self.revocations),
        }

    async def list_ready_atoms(self, scope: dict, limit: int = 100) -> list[dict]:
        return []

    async def get_evidence_view(
        self,
        scope: dict,
        *,
        source_refs=None,
        purpose: str = "reply",
        card_version: str = "",
        conversation_id=None,
        snapshot_fingerprint=None,
        typed_items=None,
        allow_derivation: bool = True,
        priority: int | None = None,
    ) -> dict:
        self.calls.append(
            {
                "scope": dict(scope),
                "source_refs": list(source_refs or []),
                "purpose": purpose,
                "allow_derivation": allow_derivation,
                "priority": priority,
            }
        )
        resp = dict(self.view_response)
        resp.setdefault("schema_version", 1)
        resp.setdefault("scope_key", scope_key(scope))
        resp.setdefault("purpose", purpose)
        resp.setdefault("card_version", card_version)
        resp.setdefault("correction_revision", 1)
        resp.setdefault("revocations", list(self.revocations))
        resp.setdefault("history_projection", {})
        resp.setdefault("diagnostics", {})
        return resp


def _make_plugin_stub(
    *,
    config_dict: dict[str, Any],
    engine: FakeMemoryEngine,
    conv_manager: FakeConversationManager,
    evidence_service: FakeEvidenceService,
    allowed_umos: set[str] | None = None,
) -> LivingMemoryPlugin:
    plugin = object.__new__(LivingMemoryPlugin)
    plugin.context = None
    plugin._series_enabled = True
    plugin._terminating = False
    plugin.config_manager = ConfigManager(config_dict)
    plugin._recall_runtime = BoundedRecallTaskPool(
        max_inflight=16, max_cache=32, cache_ttl_seconds=2.0
    )
    plugin.initializer = SimpleNamespace(
        is_initialized=True,
        memory_engine=engine,
        conversation_manager=conv_manager,
        memory_processor=None,
    )
    plugin.evidence_service = evidence_service
    plugin.event_handler = None

    async def _allow(scope: dict, actor_id: str = "") -> bool:
        if allowed_umos is None:
            return True
        return scope.get("umo") in allowed_umos

    async def _resolve_refs(scope: dict, materials: list[dict]):
        return list(materials), 0

    plugin._narrative_scope_allowed = _allow
    plugin._resolve_evidence_source_refs = _resolve_refs
    plugin.series_runtime_allowed = lambda: True
    return plugin


# =============================================================================
# 1. Schema & ConfigManager registration tests
# =============================================================================


def test_schema_and_config_manager_defaults_and_overrides():
    schema = json.loads(
        (STAGING_ROOT / "_conf_schema.json").read_text(encoding="utf-8")
    )
    recall_items = schema["recall_engine"]["items"]
    filtering_items = schema["filtering_settings"]["items"]
    sidecar_items = schema["evidence_sidecar"]["items"]

    assert recall_items["query_rewrite_timeout_seconds"]["default"] == 1.3
    assert recall_items["enable_unverified_summary_fallback"]["default"] is True
    assert recall_items["unverified_summary_fallback_limit"]["default"] == 3

    assert filtering_items["enable_cross_group_recall"]["default"] is True
    assert filtering_items["shared_group_sources"]["default"] == ""

    assert sidecar_items["per_scope_hourly_limit"]["default"] == 60
    assert sidecar_items["max_pending_per_scope"]["default"] == 500
    assert sidecar_items["stale_queue_days"]["default"] == 7

    cm_default = ConfigManager({})
    assert cm_default.get("recall_engine.query_rewrite_timeout_seconds") == 1.3
    assert cm_default.get("recall_engine.enable_unverified_summary_fallback") is True
    assert cm_default.get("recall_engine.unverified_summary_fallback_limit") == 3
    assert cm_default.get("filtering_settings.enable_cross_group_recall") is True
    assert cm_default.get("filtering_settings.shared_group_sources") == ""
    assert cm_default.get("evidence_sidecar.per_scope_hourly_limit") == 60
    assert cm_default.get("evidence_sidecar.max_pending_per_scope") == 500
    assert cm_default.get("evidence_sidecar.stale_queue_days") == 7

    cm_override = ConfigManager(
        {
            "recall_engine": {
                "enable_unverified_summary_fallback": False,
                "unverified_summary_fallback_limit": 5,
                "query_rewrite_timeout_seconds": 1.5,
            },
            "filtering_settings": {
                "enable_cross_group_recall": False,
                "shared_group_sources": ["qq:GroupMessage:100", "qq:GroupMessage:200"],
            },
            "evidence_sidecar": {
                "per_scope_hourly_limit": 90,
                "max_pending_per_scope": 300,
                "stale_queue_days": 14,
            },
        }
    )
    assert cm_override.get("recall_engine.enable_unverified_summary_fallback") is False
    assert cm_override.get("recall_engine.unverified_summary_fallback_limit") == 5
    assert cm_override.get("recall_engine.query_rewrite_timeout_seconds") == 1.5
    assert cm_override.get("filtering_settings.enable_cross_group_recall") is False
    assert cm_override.get("filtering_settings.shared_group_sources") == (
        "qq:GroupMessage:100\nqq:GroupMessage:200"
    )
    assert cm_override.get("evidence_sidecar.per_scope_hourly_limit") == 90
    assert cm_override.get("evidence_sidecar.max_pending_per_scope") == 300
    assert cm_override.get("evidence_sidecar.stale_queue_days") == 14


# =============================================================================
# 2. Phase 1.1: Controlled secondary-summary fallback & kill-switch
# =============================================================================


def _run_async(coro):
    return asyncio.run(coro)


def test_recall_context_secondary_summary_fallback_when_pending():
    async def _body():
        group_a = "qq:GroupMessage:1001"
        scope = {
            "platform": "qq",
            "umo": group_a,
            "persona_id": "anan",
            "instance_id": "anan",
        }
        docs = {
            i: {
                "id": i,
                "text": f"我们在讨论第 {i} 次活动安排",
                "metadata": {
                    "status": "active",
                    "session_id": group_a,
                    "source_session_id": group_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.9 - i * 0.05,
                },
            }
            for i in range(1, 6)
        }
        emb_provider = FakeEmbeddingProvider()
        dual = FakeDualRouteRetriever()
        engine = FakeMemoryEngine(
            docs, embedding_provider=emb_provider, dual_route_retriever=dual
        )
        conv = FakeConversationManager({group_a: SimpleNamespace(platform="aiocqhttp")})
        evidence_service = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [],
                "slots": {
                    "current_evidence": [],
                    "commitments_and_boundaries": [],
                    "recent": [],
                    "historical_claims": [],
                },
                "evidence_status": "pending",
            }
        )
        plugin = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "top_k": 5,
                    "enable_unverified_summary_fallback": True,
                    "unverified_summary_fallback_limit": 3,
                    "query_rewrite_enabled": False,
                }
            },
            engine=engine,
            conv_manager=conv,
            evidence_service=evidence_service,
        )

        result = await plugin.recall_context(scope, "活动安排", purpose="reply")
        assert result["available"] is True
        assert result["evidence_status"] == "fallback_summary"
        assert len(result["items"]) == 3  # capped at fallback_limit=3 (< top_k=5)
        for item in result["items"]:
            assert item["fact_kind"] == "secondary_summary"
            assert item["provenance_kind"] == "unverified_summary_fallback"
            assert item["text"].startswith(UNVERIFIED_SUMMARY_FALLBACK_PREFIX)
            assert item["is_cross_group"] is False
        # Background derivation was still requested with hot priority (10)
        assert len(evidence_service.calls) == 1
        assert evidence_service.calls[0]["allow_derivation"] is True
        assert evidence_service.calls[0]["priority"] == 10

    _run_async(_body())


def test_recall_context_fallback_kill_switch_and_ready_priority_and_revocation():
    async def _body():
        group_a = "qq:GroupMessage:1001"
        scope = {
            "platform": "qq",
            "umo": group_a,
            "persona_id": "anan",
            "instance_id": "anan",
        }
        docs = {
            1: {
                "id": 1,
                "text": "被撤销的旧记忆",
                "metadata": {
                    "status": "active",
                    "session_id": group_a,
                    "source_session_id": group_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                },
            },
            2: {
                "id": 2,
                "text": "仍然有效的群聊摘要",
                "metadata": {
                    "status": "active",
                    "session_id": group_a,
                    "source_session_id": group_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                },
            },
        }
        conv = FakeConversationManager({group_a: SimpleNamespace(platform="aiocqhttp")})

        # 1. Kill-switch OFF -> items == [], evidence_status stays "pending"
        ev_pending = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [],
                "slots": {},
                "evidence_status": "pending",
            }
        )
        plugin_off = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "enable_unverified_summary_fallback": False,
                    "query_rewrite_enabled": False,
                }
            },
            engine=FakeMemoryEngine(docs),
            conv_manager=conv,
            evidence_service=ev_pending,
        )
        res_off = await plugin_off.recall_context(scope, "群聊摘要", purpose="reply")
        assert res_off["items"] == []
        assert res_off["evidence_status"] == "pending"

        # 2. Revocation guard -> revoked source_id "1" is excluded from fallback
        ev_revoked = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [],
                "slots": {},
                "evidence_status": "pending",
            },
            revocations=[{"target_id": "1", "action": "withdraw", "affected_ids": []}],
        )
        plugin_rev = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "enable_unverified_summary_fallback": True,
                    "query_rewrite_enabled": False,
                }
            },
            engine=FakeMemoryEngine(docs),
            conv_manager=conv,
            evidence_service=ev_revoked,
        )
        res_rev = await plugin_rev.recall_context(scope, "群聊摘要", purpose="reply")
        assert res_rev["evidence_status"] == "fallback_summary"
        assert [row["source_id"] for row in res_rev["items"]] == ["2"]

        # 3. READY evidence_view atoms strictly win over fallback
        ready_atom = {
            "atom_id": "atom_ready_1",
            "kind": "utterance_fact",
            "claim": "已核验原话：周末去爬山",
            "status": "verified_utterance",
            "source_status": "exact_event",
            "source_refs": [{"material_id": "ev1:abc"}],
            "root_evidence_ids": ["ev1:abc"],
            "root_material_ids": [],
        }
        ev_ready = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [ready_atom],
                "slots": {
                    "current_evidence": [ready_atom],
                    "commitments_and_boundaries": [],
                    "recent": [],
                    "historical_claims": [],
                },
                "evidence_status": "ready",
            }
        )
        plugin_ready = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "enable_unverified_summary_fallback": True,
                    "query_rewrite_enabled": False,
                }
            },
            engine=FakeMemoryEngine(docs),
            conv_manager=conv,
            evidence_service=ev_ready,
        )
        res_ready = await plugin_ready.recall_context(scope, "爬山", purpose="reply")
        assert res_ready["evidence_status"] == "ready"
        assert len(res_ready["items"]) == 1
        assert res_ready["items"][0]["item_kind"] == "evidence_atom"
        assert res_ready["items"][0]["provenance_kind"] == "exact_event"

    _run_async(_body())


# =============================================================================
# 3. Phase 1.3: Single embedding prewarm across multiple scopes
# =============================================================================


def test_recall_context_prewarms_embedding_once_across_scopes():
    async def _body():
        group_a = "qq:GroupMessage:1001"
        group_b = "qq:GroupMessage:1002"
        scope = {
            "platform": "qq",
            "umo": group_a,
            "persona_id": "anan",
            "instance_id": "anan",
        }
        docs = {
            1: {
                "id": 1,
                "text": "本群记录：喜欢抹茶",
                "metadata": {
                    "status": "active",
                    "session_id": group_a,
                    "source_session_id": group_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                },
            },
            2: {
                "id": 2,
                "text": "别群记录：也讨论过抹茶",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                },
            },
        }
        emb_provider = FakeEmbeddingProvider()
        dual = FakeDualRouteRetriever()
        engine = FakeMemoryEngine(
            docs, embedding_provider=emb_provider, dual_route_retriever=dual
        )
        conv = FakeConversationManager(
            {
                group_a: SimpleNamespace(platform="aiocqhttp"),
                group_b: SimpleNamespace(platform="aiocqhttp"),
            }
        )
        ev = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [],
                "slots": {},
                "evidence_status": "pending",
            }
        )
        plugin = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "top_k": 5,
                    "query_rewrite_enabled": False,
                    "enable_unverified_summary_fallback": True,
                },
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "shared_group_sources": f"{group_a}\n{group_b}",
                    "private_shared_group_instance_id": "anan",
                },
            },
            engine=engine,
            conv_manager=conv,
            evidence_service=ev,
        )

        await plugin.recall_context(scope, "抹茶甜品", purpose="reply")
        # 4 semantic scopes ran (legacy A, managed A, legacy B, managed B),
        # yet DashScope embedding was invoked ONLY ONCE via prewarm!
        assert len(engine.semantic_calls) == 4
        assert len(emb_provider.single_calls) + len(emb_provider.batch_calls) == 1
        assert emb_provider.single_calls == ["抹茶甜品"]

    _run_async(_body())


def test_ensure_runtime_components_wires_evidence_sidecar_config(tmp_path, monkeypatch):
    async def _body():
        from astrbot_plugin_dynamics_memory import main as main_mod

        captured_kwargs: dict[str, Any] = {}

        class SpyEvidenceViewService:
            def __init__(
                self,
                sidecar,
                scope_key_fn,
                derive_callback=None,
                *,
                queue_size=128,
                per_scope_hourly_limit=60,
                max_pending_per_scope=500,
                stale_queue_days=7,
                **extra,
            ):
                captured_kwargs.update(
                    {
                        "queue_size": queue_size,
                        "per_scope_hourly_limit": per_scope_hourly_limit,
                        "max_pending_per_scope": max_pending_per_scope,
                        "stale_queue_days": stale_queue_days,
                    }
                )
                self.sidecar = sidecar

            async def initialize(self):
                pass

            def defer_policy_wakeup(self, _scope):
                return True

        monkeypatch.setattr(main_mod, "EvidenceViewService", SpyEvidenceViewService)

        plugin = object.__new__(LivingMemoryPlugin)
        plugin.context = SimpleNamespace()
        plugin._series_enabled = True
        plugin._terminating = False
        plugin._data_dir = str(tmp_path)
        plugin._component_init_lock = asyncio.Lock()
        plugin._blocking_policy_gate = SimpleNamespace(owner_ready=None, wakeup=None)
        plugin._background_tasks = None
        plugin._recall_runtime = None
        plugin.config_manager = ConfigManager(
            {
                "evidence_sidecar": {
                    "per_scope_hourly_limit": 75,
                    "max_pending_per_scope": 420,
                    "stale_queue_days": 10,
                }
            }
        )
        plugin.initializer = SimpleNamespace(
            is_initialized=True,
            memory_engine=SimpleNamespace(),
            memory_processor=SimpleNamespace(),
            conversation_manager=SimpleNamespace(),
            decay_scheduler=SimpleNamespace(evidence_sidecar=None),
        )
        plugin.event_handler = SimpleNamespace()
        plugin.command_handler = SimpleNamespace()
        plugin.evidence_service = None
        plugin.event_bus_service = None
        plugin.series_runtime_allowed = lambda: True
        plugin._register_agent_tools_if_needed = lambda: None

        ok = await plugin._ensure_runtime_components()
        assert ok is True
        assert captured_kwargs == {
            "queue_size": 128,
            "per_scope_hourly_limit": 75,
            "max_pending_per_scope": 420,
            "stale_queue_days": 10,
        }

    _run_async(_body())


# =============================================================================
# 4. Phase 2.1: Allowlisted vs non-allowlisted group isolation & private barrier
# =============================================================================


def test_memory_scope_allowlist_isolation_and_private_barrier():
    async def _body():
        group_a = "qq:GroupMessage:1001"
        group_b = "qq:GroupMessage:1002"
        group_c = "qq:GroupMessage:9999"  # NOT allowlisted
        tg_group = "tg:GroupMessage:2001"  # Different platform
        priv_umo = "qq:FriendMessage:5555"

        # shared_group_sources falls back to private_shared_group_sources when empty
        cfg_fallback = ConfigManager(
            {
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "enable_group_to_private_recall": True,
                    "private_shared_group_sources": f"{group_a}\n{group_b}\n{tg_group}",
                    "private_shared_group_instance_id": "wb_anan",
                    "persona_aliases": "default=wb_anan",
                    "use_session_filtering": False,
                    "memory_scope_mode": "global",
                }
            }
        )
        assert resolve_shared_group_sources(cfg_fallback) == [
            group_a,
            group_b,
            tg_group,
        ]

        conv = FakeConversationManager(
            {
                group_a: SimpleNamespace(platform="aiocqhttp"),
                group_b: SimpleNamespace(platform="aiocqhttp"),
                group_c: SimpleNamespace(platform="aiocqhttp"),
                tg_group: SimpleNamespace(platform="telegram"),
            }
        )

        # Allowlisted group A (via persona alias default->wb_anan) gets own + read-only group B
        ev_a = FakeEvent(
            group_a, platform_id="qq", platform_name="aiocqhttp", is_group=True
        )
        verified_a = await resolve_verified_group_sessions(cfg_fallback, ev_a, conv)
        assert verified_a == (group_a, group_b)
        policy_a = resolve_memory_access_policy(
            cfg_fallback,
            ev_a,
            persona_id="default",
            verified_group_sessions=verified_a,
        )
        assert len(policy_a.read_scopes) == 2
        assert policy_a.read_scopes[0].session_ids == (group_a,)
        assert policy_a.read_scopes[0].read_only is False
        assert policy_a.read_scopes[1].source_session_id == group_b
        assert policy_a.read_scopes[1].read_only is True
        assert policy_a.read_scopes[1].require_persona is True
        assert policy_a.read_scopes[1].interaction_types == ("group_chat",)

        # Non-allowlisted group C stays STRICTLY single-group isolated even under global mode!
        ev_c = FakeEvent(
            group_c, platform_id="qq", platform_name="aiocqhttp", is_group=True
        )
        verified_c = await resolve_verified_group_sessions(cfg_fallback, ev_c, conv)
        assert verified_c == ()
        policy_c = resolve_memory_access_policy(
            cfg_fallback,
            ev_c,
            persona_id="wb_anan",
            verified_group_sessions=(group_a, group_b, group_c),
        )
        assert len(policy_c.read_scopes) == 1
        assert policy_c.read_scopes[0].session_ids == (group_c,)

        # Mismatched persona denies cross-group sharing even for allowlisted group A
        policy_wrong_persona = resolve_memory_access_policy(
            cfg_fallback,
            ev_a,
            persona_id="other_character",
            verified_group_sessions=verified_a,
        )
        assert len(policy_wrong_persona.read_scopes) == 1

        # Private memory NEVER matches group policy
        assert not memory_metadata_matches_policy(
            {
                "interaction_type": "group_chat",
                "memory_visibility": "private",
                "source_session_id": group_b,
                "source_platform": "qq",
            },
            interaction_type=("group_chat",),
            source_platform="qq",
            source_session_id=group_b,
        )
        assert not memory_metadata_matches_policy(
            {
                "interaction_type": "group_chat",
                "memory_visibility": "group",
                "source_session_id": priv_umo,
                "source_platform": "qq",
            },
            interaction_type=("group_chat",),
            source_platform="qq",
        )

        # Private chat remains strictly one-way read-only from verified group sources & writes to itself
        ev_priv = FakeEvent(
            priv_umo, platform_id="qq", platform_name="aiocqhttp", is_group=False
        )
        verified_priv = await resolve_verified_group_sessions(
            cfg_fallback, ev_priv, conv
        )
        assert verified_priv == (group_a, group_b)
        policy_priv = resolve_memory_access_policy(
            cfg_fallback,
            ev_priv,
            persona_id="wb_anan",
            verified_group_sessions=verified_priv,
        )
        assert policy_priv.write_scope == priv_umo
        assert policy_priv.write_visibility == "private"
        assert policy_priv.read_scopes[0].session_ids == (priv_umo,)
        assert [s.source_session_id for s in policy_priv.read_scopes[1:]] == [
            group_a,
            group_b,
        ]
        assert all(s.read_only for s in policy_priv.read_scopes[1:])

    _run_async(_body())


# =============================================================================
# 5. Phase 2.2: Cross-group prefix, slot capping, & private-never-leaks in recall_context + MemoryRecall
# =============================================================================


def test_recall_context_cross_group_prefix_cap_and_no_private_leak():
    async def _body():
        group_a = "qq:GroupMessage:1001"
        group_b = "qq:GroupMessage:1002"
        group_c = "qq:GroupMessage:9999"
        priv_umo = "qq:FriendMessage:5555"
        scope_a = {
            "platform": "qq",
            "umo": group_a,
            "persona_id": "anan",
            "instance_id": "anan",
        }
        scope_c = {
            "platform": "qq",
            "umo": group_c,
            "persona_id": "anan",
            "instance_id": "anan",
        }
        managed_origin_a = scope_key(scope_a)
        docs = {
            1: {
                "id": 1,
                "text": "本群记忆：大家约了周六看电影",
                "metadata": {
                    "status": "active",
                    "session_id": group_a,
                    "source_session_id": group_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.90,
                },
            },
            # Same-group managed_origin memory ("narrative:v1:...") — MUST be tagged
            # is_cross_group=False and MUST NOT be capped against max_cross_group_results!
            8: {
                "id": 8,
                "text": "本群托管记忆：周六下午三点影院集合",
                "metadata": {
                    "status": "active",
                    "session_id": managed_origin_a,
                    "source_session_id": managed_origin_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.91,
                },
            },
            2: {
                "id": 2,
                "text": "群B记忆1：小明说喜欢悬疑片",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.99,
                },
            },
            3: {
                "id": 3,
                "text": "群B记忆2：小红推荐了科幻片",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.98,
                },
            },
            4: {
                "id": 4,
                "text": "群B记忆3：老王买了爆米花",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.97,
                },
            },
            # Private memory poisoned under group_b session_id — MUST NEVER LEAK!
            5: {
                "id": 5,
                "text": "私聊机密：用户悄悄说的话",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "private",
                    "persona_id": "anan",
                    "_test_score": 1.0,
                },
            },
            # Wrong-persona memory in group_b — MUST NEVER LEAK!
            6: {
                "id": 6,
                "text": "别的角色记忆：不属于安安",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "other_bot",
                    "_test_score": 1.0,
                },
            },
            # Pure private session memory — MUST NEVER LEAK!
            7: {
                "id": 7,
                "text": "纯私聊记录",
                "metadata": {
                    "status": "active",
                    "session_id": priv_umo,
                    "source_session_id": priv_umo,
                    "interaction_type": "private_chat",
                    "memory_visibility": "private",
                    "persona_id": "anan",
                    "_test_score": 1.0,
                },
            },
        }
        dual = FakeDualRouteRetriever()
        engine = FakeMemoryEngine(
            docs, embedding_provider=FakeEmbeddingProvider(), dual_route_retriever=dual
        )
        conv = FakeConversationManager(
            {
                group_a: SimpleNamespace(platform="aiocqhttp"),
                group_b: SimpleNamespace(platform="aiocqhttp"),
                group_c: SimpleNamespace(platform="aiocqhttp"),
            }
        )
        ev = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [],
                "slots": {},
                "evidence_status": "pending",
            }
        )
        plugin = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "top_k": 4,
                    "query_rewrite_enabled": False,
                    "enable_unverified_summary_fallback": True,
                    "unverified_summary_fallback_limit": 4,
                },
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "shared_group_sources": f"{group_a}\n{group_b}",
                    "private_shared_group_instance_id": "anan",
                },
            },
            engine=engine,
            conv_manager=conv,
            evidence_service=ev,
        )

        res_a = await plugin.recall_context(scope_a, "看电影", purpose="reply")
        assert res_a["evidence_status"] == "fallback_summary"
        # DualRouteRetriever received max_cross_group_results = max(1, 4 // 2) == 2
        assert dual.rerank_calls
        last_call = dual.rerank_calls[-1]
        assert last_call["max_cross_group_results"] == 2
        # Same-group legacy (1) and managed_origin (8) MUST explicitly pass is_cross_group=False
        assert last_call["candidate_is_cross_group"][1] is False
        assert last_call["candidate_is_cross_group"][8] is False
        assert last_call["candidate_is_cross_group"][2] is True
        # Never leaked private (5, 7) or wrong-persona (6)
        returned_ids = {row["source_id"] for row in res_a["items"]}
        assert "5" not in returned_ids
        assert "6" not in returned_ids
        assert "7" not in returned_ids
        assert "1" in returned_ids  # current group legacy preserved
        assert (
            "8" in returned_ids
        )  # current group managed_origin preserved (not capped!)
        managed_item = next(row for row in res_a["items"] if row["source_id"] == "8")
        assert managed_item["is_cross_group"] is False
        cross_items = [row for row in res_a["items"] if row["is_cross_group"]]
        assert (
            len(cross_items) == 2
        )  # capped at max(1, top_k // 2) without counting managed_origin
        for row in cross_items:
            assert row["source_umo"] == group_b
            assert UNVERIFIED_SUMMARY_FALLBACK_PREFIX in row["text"]
            assert CROSS_GROUP_MEMORY_PREFIX in row["text"]

        # Hybrid fallback rerank path also caps cross-group BEFORE truncating winners to eff_k
        class _FakeHybridReranker:
            rerank_timeout_seconds = 2.0

            def effective_rerank_candidates(self) -> int:
                return 20

            async def score_rerank_candidates(
                self, query, candidates, pool_sz, **kwargs
            ):
                ordered = sorted(candidates, key=lambda r: r.final_score, reverse=True)
                return ordered, {"reranked": True, "effective_k": 4}

        engine_hybrid = FakeMemoryEngine(
            docs, embedding_provider=FakeEmbeddingProvider(), dual_route_retriever=None
        )
        engine_hybrid.hybrid_retriever = _FakeHybridReranker()
        plugin_hybrid = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "top_k": 4,
                    "query_rewrite_enabled": False,
                    "enable_unverified_summary_fallback": True,
                    "unverified_summary_fallback_limit": 4,
                },
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "shared_group_sources": f"{group_a}\n{group_b}",
                    "private_shared_group_instance_id": "anan",
                },
            },
            engine=engine_hybrid,
            conv_manager=conv,
            evidence_service=ev,
        )
        res_hybrid = await plugin_hybrid.recall_context(
            scope_a, "看电影", purpose="reply"
        )
        hybrid_ids = {row["source_id"] for row in res_hybrid["items"]}
        assert (
            "1" in hybrid_ids and "8" in hybrid_ids
        )  # same-group NOT crowded out by 3 higher-scoring cross-group docs
        hybrid_cross = [row for row in res_hybrid["items"] if row["is_cross_group"]]
        assert len(hybrid_cross) == 2

        # Non-allowlisted group C never fans out to group A or group B
        engine.semantic_calls.clear()
        engine.local_calls.clear()
        res_c = await plugin.recall_context(scope_c, "看电影", purpose="reply")
        assert res_c["routes"]["cross_group"] == 0
        assert all(
            group_b not in call["origins"] and group_a not in call["origins"]
            for call in engine.local_calls
        )
        assert all(
            call["origin"] not in {group_a, group_b} for call in engine.semantic_calls
        )

    _run_async(_body())


def test_memory_recall_native_cross_group_prefix_cap_and_private_filter(
    monkeypatch,
):
    async def _body():
        from astrbot_plugin_dynamics_memory.core.event_handler_modules import (
            memory_recall as mr_mod,
        )

        group_a = "qq:GroupMessage:1001"
        group_b = "qq:GroupMessage:1002"
        cfg = ConfigManager(
            {
                "recall_engine": {
                    "top_k": 4,
                    "query_rewrite_enabled": False,
                },
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "shared_group_sources": f"{group_a}\n{group_b}",
                    "private_shared_group_instance_id": "anan",
                },
            }
        )

        same_mem = HybridResult(
            doc_id=10,
            final_score=0.80,
            rrf_score=0.80,
            bm25_score=0.8,
            vector_score=0.8,
            content="本群记忆：今天吃火锅",
            metadata={
                "session_id": group_a,
                "source_session_id": group_a,
                "interaction_type": "group_chat",
                "memory_visibility": "group",
                "persona_id": "anan",
            },
        )
        cross_mems = [
            HybridResult(
                doc_id=20 + i,
                final_score=0.95 - i * 0.01,
                rrf_score=0.95 - i * 0.01,
                bm25_score=0.9,
                vector_score=0.9,
                content=f"别群记忆 #{i}：吃火锅推荐毛肚",
                metadata={
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                },
            )
            for i in range(4)
        ]
        private_poison = HybridResult(
            doc_id=99,
            final_score=1.0,
            rrf_score=1.0,
            bm25_score=1.0,
            vector_score=1.0,
            content="私聊秘密：绝不能进群",
            metadata={
                "session_id": group_b,
                "source_session_id": group_b,
                "interaction_type": "group_chat",
                "memory_visibility": "private",
                "persona_id": "anan",
            },
        )

        dual = FakeDualRouteRetriever()

        class StubEngine:
            dual_route_retriever = dual
            hybrid_retriever = None
            faiss_db = SimpleNamespace(embedding_provider=None)

            async def search_memories(self, **kwargs):
                if kwargs.get("source_session_id") == group_b:
                    return [*cross_mems, private_poison]
                return [same_mem]

        conv = FakeConversationManager(
            {
                group_a: SimpleNamespace(platform="aiocqhttp"),
                group_b: SimpleNamespace(platform="aiocqhttp"),
            }
        )
        captured_memory_list: list[dict[str, Any]] = []

        async def capture_evidence_filter(event, req, memory_list, query, persona_id):
            captured_memory_list.extend(memory_list)
            return memory_list

        async def allow_summary_guard(event, req, sources, **kwargs):
            async def _validator():
                return True

            req._lm_private_summary_validate_v1 = _validator
            return True

        async def fake_get_persona(_ctx, _event):
            return "anan"

        monkeypatch.setattr(mr_mod, "get_persona_id", fake_get_persona)

        msg_utils = SimpleNamespace(
            resolve_original_input=lambda _ev: asyncio.sleep(
                0,
                result=OriginalInput(
                    status="not_owned",
                    query_text="今晚吃火锅吗",
                    scope=None,
                    current_event_key="",
                    messages=(),
                ),
            )
        )
        recall = MemoryRecall(
            context=None,
            config_manager=cfg,
            memory_engine=StubEngine(),
            conversation_manager=conv,
            message_utils=msg_utils,
            injection_adapter=InjectionAdapter(),
            evidence_filter=capture_evidence_filter,
            summary_guard=allow_summary_guard,
        )
        req = SimpleNamespace(
            extra_user_content_parts=[], contexts=[], system_prompt=""
        )
        ev = FakeEvent(
            group_a, platform_id="qq", platform_name="aiocqhttp", is_group=True
        )
        await recall.handle_memory_recall(ev, req, budget=RecallDeadline.start(5.0))

        assert dual.rerank_calls
        assert dual.rerank_calls[-1]["max_cross_group_results"] == 2
        assert captured_memory_list
        ids = {row["id"] for row in captured_memory_list}
        assert 99 not in ids  # private memory never leaks
        assert 10 in ids
        cross_rows = [row for row in captured_memory_list if row.get("is_cross_group")]
        assert len(cross_rows) == 2
        for row in cross_rows:
            assert row["source_umo"] == group_b
            assert row["content"].startswith(CROSS_GROUP_MEMORY_PREFIX)

    _run_async(_body())


# =============================================================================
# 6. Chat Dynamics narrative.py linkage test
# =============================================================================


def test_chat_dynamics_narrative_consumes_fallback_and_cross_group_safely():
    if not CD_ROOT.exists():
        pytest.skip(f"Optional sibling Chat Dynamics checkout not present at {CD_ROOT}")

    async def _body():
        core_dir = CD_ROOT / "core"
        # Load core package + narrative module from the staged Chat Dynamics copy
        core_pkg_name = f"{CD_PKG_NAME}.core"
        if core_pkg_name not in sys.modules:
            core_pkg = types.ModuleType(core_pkg_name)
            core_pkg.__path__ = [str(core_dir)]
            sys.modules[core_pkg_name] = core_pkg
        spec = importlib.util.spec_from_file_location(
            f"{core_pkg_name}.narrative", core_dir / "narrative.py"
        )
        assert spec is not None and spec.loader is not None
        narrative_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = narrative_mod
        spec.loader.exec_module(narrative_mod)

        scope = {
            "platform": "qq",
            "umo": "qq:GroupMessage:1001",
            "persona_id": "anan",
            "instance_id": "anan",
        }
        fallback_text_own = (
            UNVERIFIED_SUMMARY_FALLBACK_PREFIX + "本群摘要：上次大家说要去海边"
        )
        fallback_text_cross = (
            UNVERIFIED_SUMMARY_FALLBACK_PREFIX
            + CROSS_GROUP_MEMORY_PREFIX
            + "授权群B摘要：群友B提到喜欢海鲜"
        )

        # 1. decision_materials preserves is_cross_group and puts fallback after historical
        dm = narrative_mod.decision_materials(
            [
                {
                    "provider": "livingmemory",
                    "source_id": "fb_1",
                    "fact_kind": "secondary_summary",
                    "provenance_kind": "unverified_summary_fallback",
                    "text": fallback_text_cross,
                    "is_cross_group": True,
                    "source_umo": "qq:GroupMessage:1002",
                    "unknown": True,
                },
                {
                    "provider": "livingmemory",
                    "source_id": "hist_1",
                    "fact_kind": "subjective",
                    "provenance_kind": "historical",
                    "text": "本群历史记录",
                    "is_cross_group": False,
                    "source_umo": "qq:GroupMessage:1001",
                    "unknown": True,
                },
            ]
        )
        assert dm[0]["source_id"] == "hist_1"
        assert dm[1]["source_id"] == "fb_1"
        assert dm[1]["is_cross_group"] is True
        assert dm[1]["source_umo"] == "qq:GroupMessage:1002"

        # 2. TurnContextBundle.decision_context routes fallback into clearly labeled
        #    secondary_memory_references slot and keeps verified evidence_slots separate!
        payload = {
            "schema_version": 1,
            "scope": scope,
            "snapshot": {
                "revision": 1,
                "scope_revision": 1,
                "availability": "available",
                "activity": "在看书",
                "commitments": [],
            },
            "context_items": [
                {
                    "scope": scope,
                    "source_id": "fb_own",
                    "provider": "livingmemory",
                    "fact_kind": "secondary_summary",
                    "provenance_kind": "unverified_summary_fallback",
                    "text": fallback_text_own,
                    "is_cross_group": False,
                    "source_umo": "qq:GroupMessage:1001",
                    "unknown": True,
                },
                {
                    "scope": scope,
                    "source_id": "fb_cross",
                    "provider": "livingmemory",
                    "fact_kind": "secondary_summary",
                    "provenance_kind": "unverified_summary_fallback",
                    "text": fallback_text_cross,
                    "is_cross_group": True,
                    "source_umo": "qq:GroupMessage:1002",
                    "unknown": True,
                },
            ],
            "secondary_memory_references": [
                {
                    "scope": scope,
                    "source_id": "fb_own",
                    "provider": "livingmemory",
                    "fact_kind": "secondary_summary",
                    "provenance_kind": "unverified_summary_fallback",
                    "text": fallback_text_own,
                    "is_cross_group": False,
                    "source_umo": "qq:GroupMessage:1001",
                    "unknown": True,
                },
                {
                    "scope": scope,
                    "source_id": "fb_cross",
                    "provider": "livingmemory",
                    "fact_kind": "secondary_summary",
                    "provenance_kind": "unverified_summary_fallback",
                    "text": fallback_text_cross,
                    "is_cross_group": True,
                    "source_umo": "qq:GroupMessage:1002",
                    "unknown": True,
                },
            ],
            "evidence_view": {
                "schema_version": 1,
                "available": True,
                "scope_key": narrative_mod._narrative_scope_key(scope),
                "purpose": "reply",
                "card_version": "v1",
                "correction_revision": 1,
                "atoms": [],
                "slots": {
                    "current_evidence": [],
                    "commitments_and_boundaries": [],
                    "recent": [],
                    "historical_claims": [],
                },
                "history_projection": {},
                "revocations": [],
            },
            "captured_at": 1700000000,
            "speaker_id": "user_1",
        }
        bundle = narrative_mod.TurnContextBundle(
            "turn_1", json.dumps(payload, ensure_ascii=False)
        )
        decision_ctx = bundle.decision_context(budget=4000)
        assert "secondary_memory_references" in decision_ctx
        sec = decision_ctx["secondary_memory_references"]
        assert "非已核验原话" in sec["label"]
        assert len(sec["items"]) == 2
        assert sec["items"][0]["provenance_kind"] == "unverified_summary_fallback"
        assert sec["items"][1]["is_cross_group"] is True
        assert sec["items"][1]["source_umo"] == "qq:GroupMessage:1002"
        assert CROSS_GROUP_MEMORY_PREFIX.strip() in sec["items"][1]["text"]
        # Verified evidence_slots must stay strictly empty (never polluted by fallback!)
        for slot_rows in decision_ctx["evidence_slots"].values():
            assert slot_rows == []
        # Not duplicated in decision context_items
        assert decision_ctx["context_items"] == []

        # 3. Full NarrativeCoordinator._prepare consumes recall_context fallback_summary + cross-group items
        class StubCoordinator(narrative_mod.NarrativeCoordinator):
            def __init__(self):
                self.plugin = SimpleNamespace(
                    _runtime_config=SimpleNamespace(
                        narrative_enabled=True,
                        narrative_all_groups=True,
                        narrative_sessions=(),
                        enabled=True,
                    ),
                    context=SimpleNamespace(conversation_manager=None),
                    integrations=SimpleNamespace(narrative_provider=lambda _name: None),
                    time_service=SimpleNamespace(
                        wall_time=lambda: 1700000000.0, time=lambda: 100.0
                    ),
                    is_group_takeover_enabled=lambda _gid: True,
                )
                self._bundles = {}
                self.journal = SimpleNamespace(
                    expression_context=lambda _s: {},
                    failure_context=lambda _s, _a, _n: [],
                    enqueue=lambda *a, **kw: None,
                )

                class _StubIO:
                    async def call(self, _name, _fn, *a, **kw):
                        return None

                self._io = _StubIO()

            def start(self):
                pass

            async def bind_async(self, events, bundle):
                pass

            async def call(
                self, provider, method, *args, timeout=None, on_unavailable=None
            ):
                if provider == "worldbook" and method == "get_character_context":
                    return {
                        "schema_version": 1,
                        "available": True,
                        "persona_id": "anan",
                        "instance_id": "anan",
                        "scope": dict(scope),
                        "core_prompt": "core",
                        "group_rules": "",
                        "card_id": "c1",
                    }
                if provider == "dynamic_life_state" and method == "get_snapshot":
                    return {
                        "schema_version": 1,
                        "managed": True,
                        "revision": 1,
                        "scope_revision": 1,
                        "availability": "available",
                    }
                if provider == "livingmemory" and method == "recall_context":
                    return {
                        "schema_version": 1,
                        "available": True,
                        "evidence_status": "fallback_summary",
                        "evidence_view": {
                            "schema_version": 1,
                            "available": True,
                            "scope_key": narrative_mod._narrative_scope_key(scope),
                            "purpose": "reply",
                            "card_version": args[3],
                            "correction_revision": 1,
                            "atoms": [],
                            "slots": {
                                "current_evidence": [],
                                "commitments_and_boundaries": [],
                                "recent": [],
                                "historical_claims": [],
                            },
                            "history_projection": {},
                            "revocations": [],
                            "evidence_status": "fallback_summary",
                        },
                        "items": [
                            {
                                "item_kind": "secondary_summary",
                                "source_id": "doc_cross_1",
                                "scope": dict(scope),
                                "fact_kind": "secondary_summary",
                                "provenance_kind": "unverified_summary_fallback",
                                "text": fallback_text_cross,
                                "is_cross_group": True,
                                "source_umo": "qq:GroupMessage:1002",
                                "unknown": True,
                            }
                        ],
                    }
                return {"schema_version": 1, "available": True, "items": []}

        coord = StubCoordinator()
        fake_msg = SimpleNamespace(
            message_id="m1",
            author="user_1",
            text="海鲜好吃吗",
            source_text="海鲜好吃吗",
            timestamp=99.0,
            reply_to=None,
            mentioned_users=(),
            semantics=SimpleNamespace(
                sender_is_bot=False,
                mentioned_user_ids=(),
                quoted_message_id=None,
                quoted_author_id=None,
                recipient_ids=(),
                scenes=(),
                emotions=(),
                features=None,
            ),
            context_evidence=(),
        )
        fake_turn = SimpleNamespace(
            session_key=scope["umo"],
            epoch=1,
            revision=1,
            author="user_1",
            text="海鲜好吃吗",
            messages=(fake_msg,),
            background=(),
            wake_kind="ambient",
            bot_id="bot_1",
            mandatory_reply=False,
            peer_continuation=None,
        )
        fake_event = SimpleNamespace(
            unified_msg_origin=scope["umo"],
            _extras={},
            message_obj=SimpleNamespace(message_id="m1", timestamp=1700000000.0),
        )
        fake_item = SimpleNamespace(
            context=fake_turn, events=(fake_event,), narrative_bundle=None
        )
        fake_runtime = SimpleNamespace(
            umo=scope["umo"], session_key=scope["umo"], epoch=1, topic_stop_revisions={}
        )
        fake_persona = SimpleNamespace(
            persona_id="anan", conversation_id="", fingerprint="fp1"
        )
        trace = narrative_mod._PrepareTrace("t1", "s1", "reply", 0.0)

        prepared_bundle = await coord._prepare(
            fake_runtime, fake_item, fake_persona, trace, lightweight=False
        )
        assert prepared_bundle is not None
        wire = prepared_bundle.wire()
        assert (
            wire["availability"]["livingmemory_evidence_status"] == "fallback_summary"
        )
        assert wire["availability"]["livingmemory_secondary_summary_count"] == 1
        assert len(wire["secondary_memory_references"]) == 1
        ref = wire["secondary_memory_references"][0]
        assert ref["provenance_kind"] == "unverified_summary_fallback"
        assert ref["is_cross_group"] is True
        assert ref["source_umo"] == "qq:GroupMessage:1002"
        assert UNVERIFIED_SUMMARY_FALLBACK_PREFIX.strip() in ref["text"]
        assert CROSS_GROUP_MEMORY_PREFIX.strip() in ref["text"]
        # Evidence view verified atoms stay strictly empty
        assert wire["evidence_view"]["atoms"] == []

        # 4. reply_material projection also delivers fallback + cross-group prefixes via context_items
        #    while keeping verified evidence_slots empty.
        proj_mod = importlib.import_module(f"{core_pkg_name}.narrative_projection")
        projected = proj_mod.reply_material(wire, budget=8000)
        for slot_rows in projected["evidence_slots"].values():
            assert slot_rows == []
        proj_fb = [
            row
            for row in projected["context_items"]
            if row.get("provenance_kind") == "unverified_summary_fallback"
        ]
        assert len(proj_fb) == 1
        assert proj_fb[0]["fact_kind"] == "secondary_summary"
        assert UNVERIFIED_SUMMARY_FALLBACK_PREFIX.strip() in proj_fb[0]["text"]
        assert CROSS_GROUP_MEMORY_PREFIX.strip() in proj_fb[0]["text"]

    _run_async(_body())


# =============================================================================
# 7. Round 2 Hotfix: Batched multi-scope cross-group search, single atom_policy,
#    fail-closed privacy filtering, and zero-latency temporal intent when rewrite OFF
# =============================================================================


def test_recall_context_batches_cross_group_and_preserves_temporal_intent_when_rewrite_off():
    async def _body():
        group_a = "qq:GroupMessage:1001"
        group_b = "qq:GroupMessage:1002"
        group_c = "qq:GroupMessage:1003"
        group_unauth = "qq:GroupMessage:9999"
        scope_a = {
            "platform": "qq",
            "umo": group_a,
            "persona_id": "anan",
            "instance_id": "anan",
        }
        managed_b = scope_key({**scope_a, "umo": group_b})
        managed_c = scope_key({**scope_a, "umo": group_c})

        docs = {
            1: {
                "id": 1,
                "text": "本群记录：昨天大家讨论了露营",
                "metadata": {
                    "status": "active",
                    "session_id": group_a,
                    "source_session_id": group_a,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.90,
                },
            },
            2: {
                "id": 2,
                "text": "授权群B记录：昨天群友B带了帐篷",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.96,
                },
            },
            3: {
                "id": 3,
                "text": "授权群C托管记录：群友C准备了手电筒",
                "metadata": {
                    "status": "active",
                    "session_id": managed_c,
                    "source_session_id": managed_c,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.95,
                },
            },
            4: {
                "id": 4,
                "text": "未授权群泄露尝试",
                "metadata": {
                    "status": "active",
                    "session_id": group_unauth,
                    "source_session_id": group_unauth,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "anan",
                    "_test_score": 0.99,
                },
            },
            5: {
                "id": 5,
                "text": "私聊泄露尝试",
                "metadata": {
                    "status": "active",
                    "session_id": group_b,
                    "source_session_id": group_b,
                    "interaction_type": "group_chat",
                    "memory_visibility": "private",
                    "persona_id": "anan",
                    "_test_score": 0.99,
                },
            },
            6: {
                "id": 6,
                "text": "异角色泄露尝试",
                "metadata": {
                    "status": "active",
                    "session_id": group_c,
                    "source_session_id": group_c,
                    "interaction_type": "group_chat",
                    "memory_visibility": "group",
                    "persona_id": "other_bot",
                    "_test_score": 0.99,
                },
            },
        }

        class BatchedFakeDual(FakeDualRouteRetriever):
            def __init__(self):
                super().__init__()
                self.search_calls: list[dict[str, Any]] = []

            async def search(
                self,
                query: str,
                k: int = 5,
                session_id: str | None = None,
                persona_id: str | None = None,
                *,
                session_ids=None,
                source_session_ids=None,
                interaction_type=None,
                source_platform=None,
                source_session_id=None,
                excluded_session_ids=None,
                execution_context=None,
                skip_rerank: bool = False,
                sub_queries=None,
                temporal_intent: str | None = None,
                time_hint_days: int | None = None,
                phase_timings: dict[str, float] | None = None,
                **kwargs,
            ):
                self.search_calls.append(
                    {
                        "query": query,
                        "k": k,
                        "session_id": session_id,
                        "session_ids": tuple(session_ids)
                        if session_ids is not None
                        else None,
                        "source_session_ids": (
                            tuple(source_session_ids)
                            if source_session_ids is not None
                            else None
                        ),
                        "temporal_intent": temporal_intent,
                        "time_hint_days": time_hint_days,
                        "skip_rerank": skip_rerank,
                    }
                )
                if phase_timings is not None:
                    phase_timings["atom_route"] = 12.5
                # Intentionally return valid peer rows PLUS poisoned unauth/private/wrong-persona rows
                return [
                    HybridResult(
                        doc_id=did,
                        final_score=float(doc["metadata"].get("_test_score", 0.8)),
                        rrf_score=float(doc["metadata"].get("_test_score", 0.8)),
                        bm25_score=0.5,
                        vector_score=0.5,
                        content=doc["text"],
                        metadata=dict(doc["metadata"]),
                    )
                    for did, doc in docs.items()
                    if did in {2, 3, 4, 5, 6}
                ]

        dual = BatchedFakeDual()
        atom_policy_calls: list[list[int]] = []

        class BatchedFakeEngine(FakeMemoryEngine):
            async def _apply_atom_policy(self, rows):
                atom_policy_calls.append([r.doc_id for r in rows])
                return list(rows)

        engine = BatchedFakeEngine(
            docs, embedding_provider=FakeEmbeddingProvider(), dual_route_retriever=dual
        )
        conv = FakeConversationManager(
            {
                group_a: SimpleNamespace(platform="aiocqhttp"),
                group_b: SimpleNamespace(platform="aiocqhttp"),
                group_c: SimpleNamespace(platform="aiocqhttp"),
            }
        )
        ev = FakeEvidenceService(
            view_response={
                "available": True,
                "atoms": [],
                "slots": {},
                "evidence_status": "pending",
            }
        )
        plugin = _make_plugin_stub(
            config_dict={
                "recall_engine": {
                    "top_k": 4,
                    "query_rewrite_enabled": False,
                    "enable_unverified_summary_fallback": True,
                    "unverified_summary_fallback_limit": 4,
                },
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "shared_group_sources": f"{group_a}\n{group_b}\n{group_c}",
                    "private_shared_group_instance_id": "anan",
                },
            },
            engine=engine,
            conv_manager=conv,
            evidence_service=ev,
        )

        res = await plugin.recall_context(scope_a, "昨天露营准备了啥", purpose="reply")
        assert res["available"] is True
        assert res["evidence_status"] == "fallback_summary"

        # 1. Cross-group semantic collapsed 2 peers (4 origins) into EXACTLY 1 batched dual.search call!
        assert len(dual.search_calls) == 1
        sc = dual.search_calls[0]
        assert set(sc["session_ids"]) == {group_b, managed_b, group_c, managed_c}
        assert set(sc["source_session_ids"]) == {group_b, managed_b, group_c, managed_c}
        assert sc["skip_rerank"] is True
        # Zero-latency regex temporal intent preserved even though query_rewrite_enabled=False!
        assert sc["temporal_intent"] == "recent"
        assert sc["time_hint_days"] == 2

        # 2. Cross-group local collapsed into EXACTLY 1 batched local call across all 4 peer origins!
        cross_local_calls = [
            c
            for c in engine.local_calls
            if group_b in c["origins"] or group_c in c["origins"]
        ]
        assert len(cross_local_calls) == 1
        assert set(cross_local_calls[0]["origins"]) == {
            group_b,
            managed_b,
            group_c,
            managed_c,
        }

        # 3. Single batched _apply_atom_policy call on the pre-filtered cross-group candidates (only 2 & 3!)
        assert len(atom_policy_calls) == 1
        assert set(atom_policy_calls[0]) == {2, 3}

        # 4. Poisoned unauth (4), private (5), wrong-persona (6) were strictly rejected!
        by_id = {row["source_id"]: row for row in res["items"]}
        assert "4" not in by_id
        assert "5" not in by_id
        assert "6" not in by_id
        assert "1" in by_id and by_id["1"]["is_cross_group"] is False
        assert "2" in by_id and by_id["2"]["is_cross_group"] is True
        assert by_id["2"]["source_umo"] == group_b
        assert CROSS_GROUP_MEMORY_PREFIX in by_id["2"]["text"]
        assert "3" in by_id and by_id["3"]["is_cross_group"] is True
        assert by_id["3"]["source_umo"] == group_c
        assert CROSS_GROUP_MEMORY_PREFIX in by_id["3"]["text"]

    _run_async(_body())


def test_memory_recall_batches_read_only_peer_groups(monkeypatch):
    async def _body():
        from astrbot_plugin_dynamics_memory.core.event_handler_modules import (
            memory_recall as mr_mod,
        )

        group_a = "qq:GroupMessage:1001"
        group_b = "qq:GroupMessage:1002"
        group_c = "qq:GroupMessage:1003"
        group_unauth = "qq:GroupMessage:9999"
        cfg = ConfigManager(
            {
                "recall_engine": {
                    "top_k": 4,
                    "query_rewrite_enabled": False,
                },
                "filtering_settings": {
                    "enable_cross_group_recall": True,
                    "shared_group_sources": f"{group_a}\n{group_b}\n{group_c}",
                    "private_shared_group_instance_id": "anan",
                },
            }
        )

        class BatchedDualForRecall(FakeDualRouteRetriever):
            def __init__(self):
                super().__init__()
                self.search_calls: list[dict[str, Any]] = []

            async def search(
                self,
                query: str,
                k: int = 5,
                session_id: str | None = None,
                persona_id: str | None = None,
                *,
                session_ids=None,
                source_session_ids=None,
                **kwargs,
            ):
                self.search_calls.append(
                    {
                        "session_id": session_id,
                        "persona_id": persona_id,
                        "session_ids": tuple(session_ids)
                        if session_ids is not None
                        else None,
                        "source_session_ids": (
                            tuple(source_session_ids)
                            if source_session_ids is not None
                            else None
                        ),
                    }
                )
                return [
                    HybridResult(
                        doc_id=21,
                        final_score=0.95,
                        rrf_score=0.95,
                        bm25_score=0.9,
                        vector_score=0.9,
                        content="群B记忆：喜欢烤肉",
                        metadata={
                            "session_id": group_b,
                            "source_session_id": group_b,
                            "source_platform": "aiocqhttp",
                            "interaction_type": "group_chat",
                            "memory_visibility": "group",
                            "persona_id": "anan",
                            "status": "active",
                        },
                    ),
                    HybridResult(
                        doc_id=22,
                        final_score=0.94,
                        rrf_score=0.94,
                        bm25_score=0.9,
                        vector_score=0.9,
                        content="群C记忆：喜欢拉面",
                        metadata={
                            "session_id": group_c,
                            "source_session_id": group_c,
                            "source_platform": "aiocqhttp",
                            "interaction_type": "group_chat",
                            "memory_visibility": "group",
                            "persona_id": "anan",
                            "status": "active",
                        },
                    ),
                    # Poisoned private & unauthorized rows MUST be dropped
                    HybridResult(
                        doc_id=23,
                        final_score=0.99,
                        rrf_score=0.99,
                        bm25_score=0.9,
                        vector_score=0.9,
                        content="私聊机密不可泄漏",
                        metadata={
                            "session_id": group_b,
                            "source_session_id": group_b,
                            "source_platform": "aiocqhttp",
                            "interaction_type": "group_chat",
                            "memory_visibility": "private",
                            "persona_id": "anan",
                            "status": "active",
                        },
                    ),
                    HybridResult(
                        doc_id=24,
                        final_score=0.99,
                        rrf_score=0.99,
                        bm25_score=0.9,
                        vector_score=0.9,
                        content="未授权群不可泄漏",
                        metadata={
                            "session_id": group_unauth,
                            "source_session_id": group_unauth,
                            "source_platform": "aiocqhttp",
                            "interaction_type": "group_chat",
                            "memory_visibility": "group",
                            "persona_id": "anan",
                            "status": "active",
                        },
                    ),
                ]

        dual = BatchedDualForRecall()
        own_search_calls: list[str] = []
        atom_policy_batches: list[list[int]] = []

        class StubEngine:
            def __init__(self):
                self.dual_route_retriever = dual
                self.hybrid_retriever = None
                self.faiss_db = SimpleNamespace(embedding_provider=None)

            def _filter_by_retrieval_policy(self, rows):
                return list(rows)

            async def _apply_atom_policy(self, rows):
                atom_policy_batches.append([r.doc_id for r in rows])
                return list(rows)

            async def search_memories(self, query, k=5, session_id=None, **kw):
                own_search_calls.append(str(session_id or kw.get("source_session_id")))
                return [
                    HybridResult(
                        doc_id=10,
                        final_score=0.80,
                        rrf_score=0.80,
                        bm25_score=0.8,
                        vector_score=0.8,
                        content="本群记忆：今天吃火锅",
                        metadata={
                            "session_id": group_a,
                            "source_session_id": group_a,
                            "source_platform": "aiocqhttp",
                            "interaction_type": "group_chat",
                            "memory_visibility": "group",
                            "persona_id": "anan",
                            "status": "active",
                        },
                    )
                ]

        captured_memory_list: list[dict[str, Any]] = []

        async def capture_evidence_filter(event, req, memory_list, query, persona_id):
            captured_memory_list.extend(memory_list)
            return memory_list

        async def allow_summary_guard(event, req, sources, **kwargs):
            async def _validator():
                return True

            req._lm_private_summary_validate_v1 = _validator
            return True

        async def _fake_get_persona(_ctx, _ev):
            return "anan"

        monkeypatch.setattr(mr_mod, "get_persona_id", _fake_get_persona)

        conv = FakeConversationManager(
            {
                group_a: SimpleNamespace(platform="aiocqhttp"),
                group_b: SimpleNamespace(platform="aiocqhttp"),
                group_c: SimpleNamespace(platform="aiocqhttp"),
            }
        )
        msg_utils = SimpleNamespace(
            resolve_original_input=lambda _ev: asyncio.sleep(
                0,
                result=OriginalInput(
                    status="not_owned",
                    query_text="今晚吃什么",
                    scope=None,
                    current_event_key="",
                    messages=(),
                ),
            )
        )
        recall = MemoryRecall(
            context=None,
            config_manager=cfg,
            memory_engine=StubEngine(),
            conversation_manager=conv,
            message_utils=msg_utils,
            injection_adapter=InjectionAdapter(),
            evidence_filter=capture_evidence_filter,
            summary_guard=allow_summary_guard,
        )
        req = SimpleNamespace(
            extra_user_content_parts=[],
            contexts=[],
            system_prompt="",
        )
        event = FakeEvent(
            group_a, platform_id="qq", platform_name="aiocqhttp", is_group=True
        )
        await recall.handle_memory_recall(event, req, budget=RecallDeadline.start(5.0))

        # Own scope called search_memories ONCE; 2 peer scopes collapsed into 1 batched dual.search!
        assert own_search_calls == [group_a]
        assert len(dual.search_calls) == 1
        assert set(dual.search_calls[0]["session_ids"]) == {group_b, group_c}
        assert set(dual.search_calls[0]["source_session_ids"]) == {group_b, group_c}
        assert len(atom_policy_batches) == 1
        assert set(atom_policy_batches[0]) == {21, 22}

        assert captured_memory_list
        ids = {row["id"] for row in captured_memory_list}
        assert 23 not in ids  # private memory never leaks
        assert 24 not in ids  # unauthorized group never leaks
        assert 10 in ids
        cross_rows = [row for row in captured_memory_list if row.get("is_cross_group")]
        assert len(cross_rows) == 2
        assert {row["source_umo"] for row in cross_rows} == {group_b, group_c}
        assert all(
            row["content"].startswith(CROSS_GROUP_MEMORY_PREFIX) for row in cross_rows
        )

    _run_async(_body())
