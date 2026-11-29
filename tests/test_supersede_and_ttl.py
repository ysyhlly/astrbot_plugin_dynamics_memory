"""Tests for conservative supersede conflict detection, temporal TTL tagging,
recall-time soft downweighting, and daily lifecycle/graph-edge maintenance.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import sqlite3
import sys
import time
import types
from collections import OrderedDict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Lightweight stubs so unit tests run cleanly both on host Python and inside
# the AstrBot Docker container.
# ---------------------------------------------------------------------------


def _find_spec_safe(name: str):
    try:
        return importlib.util.find_spec(name)
    except (ValueError, ImportError):
        return None


def _ensure_aiosqlite_shim() -> None:
    if _find_spec_safe("aiosqlite") is not None:
        return
    existing = sys.modules.get("aiosqlite")
    if existing is not None and hasattr(existing, "connect"):
        return

    class _CursorWrapper:
        def __init__(self, cur: sqlite3.Cursor) -> None:
            self._cur = cur

        @property
        def rowcount(self) -> int:
            return self._cur.rowcount

        @property
        def lastrowid(self) -> int | None:
            return self._cur.lastrowid

        async def fetchone(self):
            return self._cur.fetchone()

        async def fetchall(self):
            return self._cur.fetchall()

        async def close(self) -> None:
            self._cur.close()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            self._cur.close()
            return False

    class _ConnectionWrapper:
        def __init__(self, path: str | Path, **kwargs: Any) -> None:
            self._path = str(path)
            self._kwargs = kwargs
            self._conn: sqlite3.Connection | None = None

        @property
        def row_factory(self):
            return self._conn.row_factory if self._conn else None

        @row_factory.setter
        def row_factory(self, value) -> None:
            if self._conn is not None:
                self._conn.row_factory = value

        def _open(self) -> "_ConnectionWrapper":
            if self._conn is None:
                self._conn = sqlite3.connect(self._path, **self._kwargs)
            return self

        def __await__(self):
            async def _coro():
                return self._open()

            return _coro().__await__()

        async def __aenter__(self):
            return self._open()

        async def __aexit__(self, exc_type, exc, tb):
            await self.close()
            return False

        async def execute(self, sql: str, parameters: Any = ()):
            assert self._conn is not None
            cur = self._conn.execute(sql, parameters)
            return _CursorWrapper(cur)

        async def executemany(self, sql: str, seq_of_parameters: Any):
            assert self._conn is not None
            cur = self._conn.executemany(sql, seq_of_parameters)
            return _CursorWrapper(cur)

        async def commit(self) -> None:
            if self._conn is not None:
                self._conn.commit()

        async def rollback(self) -> None:
            if self._conn is not None:
                self._conn.rollback()

        async def close(self) -> None:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    mod = existing if existing is not None else types.ModuleType("aiosqlite")
    mod.Connection = _ConnectionWrapper  # type: ignore[attr-defined]
    mod.Row = sqlite3.Row  # type: ignore[attr-defined]
    mod.OperationalError = sqlite3.OperationalError  # type: ignore[attr-defined]
    mod.Error = sqlite3.Error  # type: ignore[attr-defined]
    mod.connect = lambda database, **kwargs: _ConnectionWrapper(database, **kwargs)  # type: ignore[attr-defined]
    sys.modules["aiosqlite"] = mod


def _ensure_astrbot_stub() -> None:
    if "astrbot" in sys.modules or _find_spec_safe("astrbot") is not None:
        return

    class _Dummy:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def __class_getitem__(cls, item: Any):
            return cls

    class _MessageType:
        GROUP_MESSAGE = "GroupMessage"
        FRIEND_MESSAGE = "FriendMessage"

    class _AutoStubModule(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__"):
                raise AttributeError(name)
            return _Dummy

    def _ensure_pkg(name: str, attrs: dict[str, Any] | None = None) -> types.ModuleType:
        parts = name.split(".")
        parent = None
        for idx in range(len(parts)):
            full = ".".join(parts[: idx + 1])
            mod = sys.modules.get(full)
            if mod is None:
                mod = _AutoStubModule(full)
                mod.__path__ = []
                sys.modules[full] = mod
                if parent is not None:
                    setattr(parent, parts[idx], mod)
            elif not hasattr(mod, "__path__"):
                mod.__path__ = []
            parent = mod
        assert parent is not None
        for k, v in (attrs or {}).items():
            setattr(parent, k, v)
        return parent

    _ensure_pkg(
        "astrbot.api", {"logger": logging.getLogger("astrbot.test"), "sp": _Dummy()}
    )
    _ensure_pkg(
        "astrbot.api.event", {"AstrMessageEvent": _Dummy, "MessageEventResult": _Dummy}
    )
    _ensure_pkg(
        "astrbot.api.event.filter", {"CustomFilter": _Dummy, "PermissionType": _Dummy}
    )
    _ensure_pkg("astrbot.api.platform", {"MessageType": _MessageType})
    _ensure_pkg(
        "astrbot.api.provider", {"LLMResponse": _Dummy, "ProviderRequest": _Dummy}
    )
    _ensure_pkg(
        "astrbot.api.star", {"Context": _Dummy, "Star": _Dummy, "StarTools": _Dummy}
    )
    _ensure_pkg("astrbot.api.message_components", {"Plain": _Dummy, "At": _Dummy})
    _ensure_pkg("astrbot.core.agent.message", {"TextPart": _Dummy})
    _ensure_pkg("astrbot.core.agent.run_context", {"ContextWrapper": _Dummy})
    _ensure_pkg(
        "astrbot.core.agent.tool", {"FunctionTool": _Dummy, "ToolExecResult": _Dummy}
    )
    _ensure_pkg("astrbot.core.astr_agent_context", {"AstrAgentContext": _Dummy})
    _ensure_pkg(
        "astrbot.core.db.vec_db.faiss_impl.document_storage",
        {"DocumentStorage": _Dummy},
    )
    _ensure_pkg("astrbot.core.db.vec_db.faiss_impl.vec_db", {"FaissVecDB": _Dummy})
    _ensure_pkg("astrbot.core.message.components", {"Plain": _Dummy})
    _ensure_pkg(
        "astrbot.core.provider.provider",
        {"EmbeddingProvider": _Dummy, "Provider": _Dummy},
    )


_ensure_aiosqlite_shim()
_ensure_astrbot_stub()

import aiosqlite  # noqa: E402

STAGING_ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "astrbot_plugin_dynamics_memory"
if PKG_NAME not in sys.modules:
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(STAGING_ROOT)]
    sys.modules[PKG_NAME] = pkg

from astrbot_plugin_dynamics_memory.core.event_handler_modules.memory_reflection_storage import (  # noqa: E402
    MemoryReflectionStorageMixin,
)
from astrbot_plugin_dynamics_memory.core.managers.memory_engine_recall import (  # noqa: E402
    EXPIRED_MEMORY_SCORE_MULTIPLIER,
    MemoryEngineRecallMixin,
)
from astrbot_plugin_dynamics_memory.core.models.conversation_models import Message  # noqa: E402
from astrbot_plugin_dynamics_memory.core.processors.memory_processor import (  # noqa: E402
    MemoryProcessor,
    _render_reflection_prompts,
)
from astrbot_plugin_dynamics_memory.core.processors.memory_processor_parse import (  # noqa: E402
    EPHEMERAL_DEFAULT_TTL_DAYS,
    PLAN_TODO_GRACE_DAYS,
    build_storage_format,
    extract_by_regex,
    filter_superseded_memory_ids,
    normalize_parsed_data,
    parse_llm_response,
    resolve_temporal_ttl,
)
from astrbot_plugin_dynamics_memory.core.retrieval.hybrid_retriever import HybridResult  # noqa: E402
from astrbot_plugin_dynamics_memory.core.schedulers.decay_scheduler import (  # noqa: E402
    DecayScheduler,
)
from astrbot_plugin_dynamics_memory.core.validators.index_maintenance import (  # noqa: E402
    IndexValidator,
    sync_inactive_graph_edges_for_engine,
)


# ===========================================================================
# 1. Reflection prompt static prefix cache & candidate placement
# ===========================================================================


@pytest.mark.parametrize(
    "prompt_file",
    [
        STAGING_ROOT / "core" / "prompts" / "group_chat_prompt.txt",
        STAGING_ROOT / "core" / "prompts" / "private_chat_prompt.txt",
    ],
)
def test_reflection_prompt_keeps_system_prefix_static_with_candidates(
    prompt_file: Path,
) -> None:
    template = prompt_file.read_text(encoding="utf-8")
    assert "superseded_memory_ids" in template
    assert "temporal_kind" in template
    assert "valid_until" in template

    static_no_cand, user_no_cand = _render_reflection_prompts(
        template,
        "[张三 | ID: 1 | 2026-11-29 10:00:00] 我现在不喝咖啡改喝茶了",
        "2026-11-29 10:05",
    )
    candidates = [
        {"id": 101, "summary": "张三以前喜欢喝美式咖啡", "date": "2026-10-01"},
        {"id": 202, "summary": "张三周六去爬山", "date": "2026-11-15"},
    ]
    static_with_cand, user_with_cand = _render_reflection_prompts(
        template,
        "[张三 | ID: 1 | 2026-11-29 10:00:00] 我现在不喝咖啡改喝茶了",
        "2026-11-29 10:05",
        candidate_memories=candidates,
    )

    # CRITICAL: static prefix (appended to system_prompt) MUST remain byte-identical
    assert static_no_cand != ""
    assert static_with_cand == static_no_cand
    assert "101" not in static_with_cand
    assert "美式咖啡" not in static_with_cand

    # Candidate section sits cleanly in the USER prompt tail
    assert "[ID: 101 | 2026-10-01]" in user_with_cand
    assert "[ID: 202 | 2026-11-15]" in user_with_cand
    assert "美式咖啡" in user_with_cand
    assert "[ID: 101" not in user_no_cand


# ===========================================================================
# 2. Conservative candidate-validated supersede
# ===========================================================================


def test_filter_superseded_memory_ids_rejects_hallucinated_and_foreign_ids() -> None:
    assert filter_superseded_memory_ids(
        [10, 999, -5, True, "20", "bad", 10], {10, 20}
    ) == [10, 20]
    assert filter_superseded_memory_ids([10, 20], set()) == []
    assert filter_superseded_memory_ids([10, 20], None) == []
    assert filter_superseded_memory_ids([10.5, 0, False, "10.0"], {10}) == []


class _FakeLLMResponse:
    def __init__(self, text: str) -> None:
        self.completion_text = text
        self.usage = None


class _FakeProvider:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []
        self.provider_config = {"id": "fake-provider"}

    async def text_chat(self, prompt: str, system_prompt: str, **kwargs: Any):
        self.calls.append(
            {"prompt": prompt, "system_prompt": system_prompt, "kwargs": kwargs}
        )
        return _FakeLLMResponse(self.reply_text)


def test_memory_processor_filters_hallucinated_superseded_ids_and_keeps_system_prompt_static() -> (
    None
):
    async def _run() -> None:
        llm_json = json.dumps(
            {
                "summary": "张三现在改喝乌龙茶了，不再喝美式咖啡，我记住了这个变化。",
                "topics": ["饮品偏好"],
                "key_facts": ["张三不再喝美式咖啡", "张三现在喜欢喝乌龙茶"],
                "participants": ["张三", "我"],
                "sentiment": "neutral",
                "importance": 0.7,
                "temporal_kind": "evergreen",
                "valid_until": None,
                "superseded_memory_ids": [101, 9999, 404],
            },
            ensure_ascii=False,
        )
        provider = _FakeProvider(llm_json)
        processor = MemoryProcessor(context=None, llm_provider=provider, config={})
        msg = Message(
            id=1,
            session_id="qq:GroupMessage:1001",
            role="user",
            content="我现在不喝咖啡了，改喝乌龙茶",
            sender_id="1",
            sender_name="张三",
            group_id="1001",
            timestamp=time.time(),
        )

        candidates = [
            {"id": 101, "summary": "张三喜欢喝美式咖啡", "date": "2026-10-01"},
        ]
        _, metadata_with_cands, _ = await processor.process_conversation(
            [msg],
            is_group_chat=True,
            candidate_memories=candidates,
        )
        assert metadata_with_cands["superseded_memory_ids"] == [101]

        # Second call with NO candidates: hallucinated IDs must be stripped completely
        _, metadata_no_cands, _ = await processor.process_conversation(
            [msg],
            is_group_chat=True,
            candidate_memories=[],
        )
        assert "superseded_memory_ids" not in metadata_no_cands

        # System prompt MUST be identical across calls (prefix cache preserved)
        assert len(provider.calls) == 2
        assert provider.calls[0]["system_prompt"] == provider.calls[1]["system_prompt"]
        assert "[ID: 101" in provider.calls[0]["prompt"]
        assert "[ID: 101" not in provider.calls[1]["prompt"]

    asyncio.run(_run())


class _DummyReflectionHost(MemoryReflectionStorageMixin):
    def __init__(
        self, *, memory_engine: Any, config: dict[str, Any] | None = None
    ) -> None:
        self.memory_engine = memory_engine
        self.config_manager = config if config is not None else {}
        self.consolidation_manager = None
        self.conversation_manager = None
        self.memory_processor = None


def test_fetch_supersede_candidates_enforces_same_scope_persona_and_graceful_fallback() -> (
    None
):
    async def _run() -> None:
        scope = "qq:GroupMessage:1001"
        persona = "persona_a"

        class _MockEngine:
            async def search_memories(self, **kwargs: Any):
                return [
                    # Valid same scope + same persona + active
                    HybridResult(
                        doc_id=11,
                        final_score=0.9,
                        rrf_score=0.5,
                        bm25_score=None,
                        vector_score=0.9,
                        content="张三喜欢咖啡",
                        metadata={
                            "session_id": scope,
                            "persona_id": persona,
                            "status": "active",
                            "persona_summary": "张三喜欢美式咖啡",
                        },
                    ),
                    # Foreign scope -> MUST be rejected
                    HybridResult(
                        doc_id=22,
                        final_score=0.95,
                        rrf_score=0.5,
                        bm25_score=None,
                        vector_score=0.95,
                        content="别的群的张三",
                        metadata={
                            "session_id": "qq:GroupMessage:9999",
                            "persona_id": persona,
                            "status": "active",
                        },
                    ),
                    # Foreign persona -> MUST be rejected
                    HybridResult(
                        doc_id=33,
                        final_score=0.92,
                        rrf_score=0.5,
                        bm25_score=None,
                        vector_score=0.92,
                        content="别的人格记忆",
                        metadata={
                            "session_id": scope,
                            "persona_id": "persona_b",
                            "status": "active",
                        },
                    ),
                    # Already superseded -> MUST be rejected
                    HybridResult(
                        doc_id=44,
                        final_score=0.88,
                        rrf_score=0.5,
                        bm25_score=None,
                        vector_score=0.88,
                        content="已被取代的旧记忆",
                        metadata={
                            "session_id": scope,
                            "persona_id": persona,
                            "status": "active",
                            "superseded_by": 99,
                        },
                    ),
                    # Archived -> MUST be rejected
                    HybridResult(
                        doc_id=55,
                        final_score=0.85,
                        rrf_score=0.5,
                        bm25_score=None,
                        vector_score=0.85,
                        content="已归档记忆",
                        metadata={
                            "session_id": scope,
                            "persona_id": persona,
                            "status": "archived",
                        },
                    ),
                ]

        msg = Message(
            id=2,
            session_id=scope,
            role="user",
            content="我现在改喝茶不喝咖啡了",
            sender_id="1",
            sender_name="张三",
            group_id="1001",
            timestamp=time.time(),
        )
        host = _DummyReflectionHost(memory_engine=_MockEngine())
        candidates = await host._fetch_supersede_candidates(
            [msg], memory_scope=scope, persona_id=persona
        )
        assert [c["id"] for c in candidates] == [11]
        assert "美式咖啡" in candidates[0]["summary"]

        # Search error degrades gracefully to []
        class _BrokenEngine:
            async def search_memories(self, **kwargs: Any):
                raise RuntimeError("search offline")

        broken_host = _DummyReflectionHost(memory_engine=_BrokenEngine())
        assert (
            await broken_host._fetch_supersede_candidates(
                [msg], memory_scope=scope, persona_id=persona
            )
            == []
        )

    asyncio.run(_run())


def test_storage_task_supersedes_only_validated_candidates_without_deleting() -> None:
    async def _run() -> None:
        scope = "qq:GroupMessage:1001"
        persona = "p1"
        now = time.time()

        class _FakeGraphStore:
            def __init__(self) -> None:
                self.deactivated_calls: list[list[int]] = []

            async def deactivate_edges_for_memories(self, memory_ids: list[int]) -> int:
                self.deactivated_calls.append(list(memory_ids))
                return len(memory_ids)

        class _FakeEngine:
            def __init__(self) -> None:
                self.docs: dict[int, dict[str, Any]] = {
                    10: {
                        "id": 10,
                        "text": "张三喜欢喝美式咖啡",
                        "metadata": {
                            "session_id": scope,
                            "persona_id": persona,
                            "status": "active",
                        },
                    },
                    77: {
                        "id": 77,
                        "text": "别的群记忆",
                        "metadata": {
                            "session_id": "qq:GroupMessage:OTHER",
                            "persona_id": persona,
                            "status": "active",
                        },
                    },
                }
                self.deleted_ids: list[int] = []
                self.graph_store = _FakeGraphStore()

            async def search_memories(self, **kwargs: Any):
                return [
                    HybridResult(
                        doc_id=doc["id"],
                        final_score=0.9,
                        rrf_score=0.5,
                        bm25_score=None,
                        vector_score=0.9,
                        content=doc["text"],
                        metadata=dict(doc["metadata"]),
                    )
                    for doc in self.docs.values()
                ]

            async def find_similar_memory(self, *args: Any, **kwargs: Any):
                return (None, None)

            async def add_memory(
                self,
                *,
                content: str,
                session_id: str,
                persona_id: Any,
                importance: float,
                metadata: dict[str, Any],
                **kwargs: Any,
            ) -> int:
                new_id = 100
                self.docs[new_id] = {
                    "id": new_id,
                    "text": content,
                    "metadata": dict(metadata),
                }
                if metadata.get("superseded_memory_ids"):
                    await self.mark_memories_superseded(
                        metadata["superseded_memory_ids"], new_id
                    )
                return new_id

            async def mark_memories_superseded(
                self, memory_ids: list[int], by_memory_id: int
            ) -> int:
                for mid in memory_ids:
                    if mid in self.docs:
                        self.docs[mid]["metadata"]["superseded_by"] = by_memory_id
                return len(memory_ids)

            async def delete_memory(self, memory_id: int) -> bool:
                self.deleted_ids.append(memory_id)
                return True

        class _FakeConvManager:
            def __init__(self) -> None:
                self.store = self

            async def get_session_metadata(
                self, session_id: str, key: str, default=None
            ):
                return 0 if key == "last_summarized_index" else default

            async def get_session_revision(self, session_id: str) -> int:
                return 1

            async def commit_summary_cursor(self, *args: Any, **kwargs: Any) -> bool:
                return True

            def source_publication_lease(self, validator, session_id: str):
                return None

        class _FakeProcessor:
            def __init__(self) -> None:
                self.seen_candidates: list[dict[str, Any]] | None = None

            async def process_conversation(
                self,
                messages: list[Message],
                is_group_chat: bool = False,
                persona_id: str | None = None,
                candidate_memories: list[dict[str, Any]] | None = None,
                **kwargs: Any,
            ):
                self.seen_candidates = candidate_memories
                # Simulate an uncooperative processor trying to supersede valid(10) + foreign(77) + hallucinated(888)
                return (
                    "张三改喝乌龙茶了",
                    {
                        "topics": ["饮品"],
                        "key_facts": ["张三改喝乌龙茶"],
                        "superseded_memory_ids": [10, 77, 888],
                        "temporal_kind": "evergreen",
                    },
                    0.7,
                )

            def classify_atoms_from_metadata(self, **kwargs: Any):
                return []

        class _FullHost(MemoryReflectionStorageMixin):
            def __init__(self) -> None:
                self.memory_engine = _FakeEngine()
                self.conversation_manager = _FakeConvManager()
                self.memory_processor = _FakeProcessor()
                self.consolidation_manager = None
                self.config_manager = {
                    "memory_dedup.enabled": False,
                    "reflection_engine.source_retention_importance_threshold": 0.9,
                }

            def _eligible_reflection_messages(self, msgs):
                return msgs

            async def _history_rows_current(self, session_id, msgs):
                return True

            async def _owned_source_lineages_current(self, msgs):
                return True

        host = _FullHost()
        msg = Message(
            id=5,
            session_id=scope,
            role="user",
            content="我以后只喝乌龙茶了",
            sender_id="1",
            sender_name="张三",
            group_id="1001",
            timestamp=now,
        )

        ok = await host._storage_task(
            session_id=scope,
            history_messages=[msg],
            persona_id=persona,
            start_index=0,
            end_index=1,
            retry_count=0,
            memory_scope=scope,
            expected_revision=1,
        )
        assert ok is True
        # Only candidate #10 was passed to processor (77 belonged to another scope)
        assert [c["id"] for c in (host.memory_processor.seen_candidates or [])] == [10]
        # Only #10 was marked superseded_by=100; #77 untouched; nothing physically deleted
        assert host.memory_engine.docs[10]["metadata"].get("superseded_by") == 100
        assert "superseded_by" not in host.memory_engine.docs[77]["metadata"]
        assert host.memory_engine.docs[100]["metadata"]["superseded_memory_ids"] == [10]
        assert host.memory_engine.deleted_ids == []
        # Graph edges deactivated for superseded #10
        assert host.memory_engine.graph_store.deactivated_calls == [[10]]

    asyncio.run(_run())


# ===========================================================================
# 3. Temporal TTL parsing & defaults
# ===========================================================================


def test_temporal_ttl_parsing_defaults_and_grace() -> None:
    ref_ts = datetime(2026, 11, 29, 12, 0, 0).timestamp()

    # Default / missing / unknown -> evergreen with no expiry
    assert resolve_temporal_ttl(None, None, reference_ts=ref_ts) == (
        "evergreen",
        None,
        None,
    )
    assert resolve_temporal_ttl("bogus_kind", "2026-12-01", reference_ts=ref_ts) == (
        "evergreen",
        None,
        None,
    )

    # ephemeral_state without valid_until -> +14 days default
    kind, valid_until, expires_at = resolve_temporal_ttl(
        "ephemeral_state", None, reference_ts=ref_ts
    )
    assert kind == "ephemeral_state"
    assert valid_until == (
        datetime.fromtimestamp(ref_ts) + timedelta(days=EPHEMERAL_DEFAULT_TTL_DAYS)
    ).strftime("%Y-%m-%d")
    assert expires_at == pytest.approx(ref_ts + EPHEMERAL_DEFAULT_TTL_DAYS * 86400.0)

    # plan_todo with valid date -> normalized ISO date + 3-day grace
    kind, valid_until, expires_at = resolve_temporal_ttl(
        "plan_todo", "2026-12-10", reference_ts=ref_ts
    )
    assert kind == "plan_todo"
    assert valid_until == "2026-12-10"
    expected_grace = (
        datetime(2026, 12, 10, 23, 59, 59) + timedelta(days=PLAN_TODO_GRACE_DAYS)
    ).timestamp()
    assert expires_at == pytest.approx(expected_grace)

    # plan_todo with invalid calendar date -> no valid_until/expires_at
    assert resolve_temporal_ttl("plan_todo", "2026-02-30", reference_ts=ref_ts) == (
        "plan_todo",
        None,
        None,
    )

    # End-to-end parse_llm_response + build_storage_format persistence
    raw = json.dumps(
        {
            "summary": "张三计划 2026-12-10 去杭州出差三天。",
            "topics": ["出差"],
            "key_facts": ["张三计划2026-12-10去杭州出差"],
            "participants": ["张三"],
            "sentiment": "neutral",
            "importance": 0.6,
            "temporal_kind": "plan_todo",
            "valid_until": "2026-12-10",
        },
        ensure_ascii=False,
    )
    parsed = parse_llm_response(raw, is_group_chat=True)
    _, metadata = build_storage_format("fallback", parsed, is_group_chat=True)
    assert metadata["temporal_kind"] == "plan_todo"
    assert metadata["valid_until"] == "2026-12-10"
    assert metadata["expires_at"] == pytest.approx(expected_grace)


def test_normalize_parsed_data_ephemeral_fallback_and_regex_extraction() -> None:
    ref_ts = datetime(2026, 11, 29, 8, 0, 0).timestamp()
    normalized = normalize_parsed_data(
        {
            "summary": "李四今天感冒有点难受，我安慰了他。",
            "topics": ["近况"],
            "key_facts": ["李四今天感冒了"],
            "sentiment": "negative",
            "importance": 0.4,
            "temporal_kind": "ephemeral_state",
        },
        is_group_chat=False,
        reference_ts=ref_ts,
    )
    _, metadata = build_storage_format("fallback", normalized, is_group_chat=False)
    assert metadata["temporal_kind"] == "ephemeral_state"
    assert metadata["valid_until"] == date(2026, 12, 13).isoformat()
    assert metadata["expires_at"] == pytest.approx(ref_ts + 14 * 86400.0)

    # Regex fallback on malformed JSON still extracts temporal_kind / valid_until / superseded_memory_ids
    malformed = (
        '前缀垃圾 "summary": "张三改约周五开会了", "importance": 0.6, '
        '"temporal_kind": "plan_todo", "valid_until": "2026-12-05", '
        '"superseded_memory_ids": [12, 34]'
    )
    extracted = extract_by_regex(malformed, is_group_chat=False)
    assert extracted is not None
    assert extracted["temporal_kind"] == "plan_todo"
    assert extracted["valid_until"] == "2026-12-05"
    assert extracted["superseded_memory_ids"] == [12, 34]
    assert extracted["expires_at"] is not None


# ===========================================================================
# 4. Recall-time soft downweighting & historical bypass
# ===========================================================================


class _RecallHarness(MemoryEngineRecallMixin):
    def __init__(
        self, results: list[HybridResult], config: dict[str, Any] | None = None
    ) -> None:
        self.db_connection = None
        self.config = config or {"recent_memory_count": 0}
        self.db_path = ""
        self.faiss_db = None
        self.atom_enabled = False
        self.atom_store = None
        self.atom_retriever = None
        self.vector_retriever = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.index_writer = None
        self.graph_memory_manager = None
        self.graph_store = None
        self._search_cache_enabled = True
        self._search_cache_ttl = 60.0
        self._search_cache_max_size = 32
        self._search_cache_generation = 0
        self._search_cache: OrderedDict[Any, Any] = OrderedDict()
        self._access_update_pending = set()
        self._access_atom_update_pending = set()
        self._access_flush_task = None
        self._runtime_migration_finished = True
        self._runtime_migration_flag_loaded = True
        self._runtime_migration_checked_sessions = set()
        self._runtime_migration_inflight = set()
        self.index_maintenance_status = {}

        class _MockDualRoute:
            def __init__(self, rows: list[HybridResult]) -> None:
                self._rows = rows
                self.atom_retriever = None

            async def search(self, *args: Any, **kwargs: Any) -> list[HybridResult]:
                return list(self._rows)

        self.dual_route_retriever = _MockDualRoute(results)


def test_recall_downweights_expired_and_bypasses_for_specific_date_and_history_quote() -> (
    None
):
    async def _run() -> None:
        now = time.time()
        expired_doc = HybridResult(
            doc_id=1,
            final_score=0.90,
            rrf_score=0.5,
            bm25_score=None,
            vector_score=0.9,
            content="上周计划去吃火锅",
            metadata={
                "status": "active",
                "temporal_kind": "plan_todo",
                "valid_until": "2026-11-10",
                "expires_at": now - 86400 * 5,
            },
            score_breakdown={"base": 0.90},
        )
        active_doc = HybridResult(
            doc_id=2,
            final_score=0.70,
            rrf_score=0.4,
            bm25_score=None,
            vector_score=0.7,
            content="张三平时最爱吃辣火锅",
            metadata={
                "status": "active",
                "temporal_kind": "evergreen",
            },
            score_breakdown={"base": 0.70},
        )

        harness = _RecallHarness([expired_doc, active_doc])

        # 1. Normal query -> expired doc is soft-downweighted by 0.55 (0.90 * 0.55 = 0.495 < 0.70)
        normal_res = await harness.search_memories(
            "火锅", k=5, touch_access=False, temporal_intent="none"
        )
        assert [r.doc_id for r in normal_res] == [2, 1]
        assert normal_res[1].final_score == pytest.approx(
            0.90 * EXPIRED_MEMORY_SCORE_MULTIPLIER
        )
        assert normal_res[1].score_breakdown[
            "temporal_ttl_multiplier"
        ] == pytest.approx(EXPIRED_MEMORY_SCORE_MULTIPLIER)
        assert normal_res[0].final_score == pytest.approx(0.70)

        # 2. specific_date query -> expired doc keeps full score (0.90 > 0.70)
        date_res = await harness.search_memories(
            "火锅", k=5, touch_access=False, temporal_intent="specific_date"
        )
        assert [r.doc_id for r in date_res] == [1, 2]
        assert date_res[0].final_score == pytest.approx(0.90)
        assert "temporal_ttl_multiplier" not in (date_res[0].score_breakdown or {})

        # 3. history_quote purpose -> expired doc keeps full score (not poisoned by normal cache!)
        quote_res = await harness.search_memories(
            "火锅",
            k=5,
            touch_access=False,
            temporal_intent="none",
            purpose="history_quote",
        )
        assert [r.doc_id for r in quote_res] == [1, 2]
        assert quote_res[0].final_score == pytest.approx(0.90)

    asyncio.run(_run())


# ===========================================================================
# 5. Daily auto-archiving, protected >= 0.6, graph edge sync, sidecar prune
# ===========================================================================


def test_decay_scheduler_archives_low_importance_expired_protects_high_and_syncs_graph_and_sidecar(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_path = tmp_path / "livingmemory.db"
        now = time.time()

        async with aiosqlite.connect(db_path) as db:
            await db.execute(
                """
                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY,
                    doc_id TEXT,
                    text TEXT,
                    metadata TEXT
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE graph_edges (
                    id INTEGER PRIMARY KEY,
                    source_memory_id INTEGER,
                    status TEXT,
                    updated_at TEXT
                )
                """
            )
            rows = [
                # 1: expired past 14d grace, ephemeral_state, importance 0.4 (< 0.6) -> ARCHIVE
                (
                    1,
                    "d1",
                    "临时近况-低重要度",
                    json.dumps(
                        {
                            "status": "active",
                            "temporal_kind": "ephemeral_state",
                            "expires_at": now - 20 * 86400,
                            "importance": 0.4,
                        }
                    ),
                ),
                # 2: expired past 14d grace, plan_todo, importance 0.55 (< 0.6) -> ARCHIVE
                (
                    2,
                    "d2",
                    "过期计划-低重要度",
                    json.dumps(
                        {
                            "status": "active",
                            "temporal_kind": "plan_todo",
                            "expires_at": now - 16 * 86400,
                            "importance": 0.55,
                        }
                    ),
                ),
                # 3: expired past 14d grace, plan_todo, importance 0.6 (== 0.6) -> PROTECTED!
                (
                    3,
                    "d3",
                    "过期重要里程碑-正好0.6",
                    json.dumps(
                        {
                            "status": "active",
                            "temporal_kind": "plan_todo",
                            "expires_at": now - 30 * 86400,
                            "importance": 0.6,
                        }
                    ),
                ),
                # 4: expired past 14d grace, ephemeral_state, importance 0.85 -> PROTECTED!
                (
                    4,
                    "d4",
                    "过期高重要度经历",
                    json.dumps(
                        {
                            "status": "active",
                            "temporal_kind": "ephemeral_state",
                            "expires_at": now - 40 * 86400,
                            "importance": 0.85,
                        }
                    ),
                ),
                # 5: expired only 5 days ago (within 14d grace), importance 0.3 -> KEEP ACTIVE
                (
                    5,
                    "d5",
                    "刚过期还在宽限期内",
                    json.dumps(
                        {
                            "status": "active",
                            "temporal_kind": "ephemeral_state",
                            "expires_at": now - 5 * 86400,
                            "importance": 0.3,
                        }
                    ),
                ),
                # 6: evergreen, importance 0.3 -> KEEP ACTIVE
                (
                    6,
                    "d6",
                    "长期偏好",
                    json.dumps(
                        {
                            "status": "active",
                            "temporal_kind": "evergreen",
                            "importance": 0.3,
                        }
                    ),
                ),
                # 7: already superseded doc -> graph edge MUST be deactivated
                (
                    7,
                    "d7",
                    "已被取代旧记忆",
                    json.dumps(
                        {
                            "status": "active",
                            "superseded_by": 99,
                            "importance": 0.7,
                        }
                    ),
                ),
            ]
            await db.executemany("INSERT INTO documents VALUES (?, ?, ?, ?)", rows)
            await db.executemany(
                "INSERT INTO graph_edges VALUES (?, ?, ?, ?)",
                [
                    (101, 1, "active", "2026-10-01T00:00:00Z"),
                    (102, 2, "active", "2026-10-01T00:00:00Z"),
                    (103, 3, "active", "2026-10-01T00:00:00Z"),
                    (104, 7, "active", "2026-10-01T00:00:00Z"),
                ],
            )
            await db.commit()

        conn = await aiosqlite.connect(db_path)

        class _MockGraphStore:
            def __init__(self) -> None:
                self.calls: list[list[int]] = []

            async def deactivate_edges_for_memories(self, memory_ids: list[int]) -> int:
                self.calls.append(list(memory_ids))
                placeholders = ",".join("?" for _ in memory_ids)
                cur = await conn.execute(
                    f"UPDATE graph_edges SET status = 'inactive' "
                    f"WHERE status = 'active' AND source_memory_id IN ({placeholders})",
                    memory_ids,
                )
                await conn.commit()
                return int(cur.rowcount or 0)

        class _MockEngine:
            def __init__(self) -> None:
                self.db_connection = conn
                self.db_path = str(db_path)
                self.config = {
                    "auto_cleanup_enabled": False,
                    "protected_importance_threshold": 0.6,
                    "expired_memory_archive_grace_days": 14,
                    "evidence_sidecar": {
                        "stale_queue_days": 5,
                        "max_pending_per_scope": 300,
                    },
                }
                self.graph_store = _MockGraphStore()
                self.archived_batches: list[list[int]] = []

            async def apply_daily_decay(self, decay_rate: float, days: int = 1) -> int:
                return 0

            async def archive_memories(
                self, memory_ids: list[int], *, audit=None
            ) -> int:
                self.archived_batches.append(list(memory_ids))
                for mid in memory_ids:
                    cur = await conn.execute(
                        "SELECT metadata FROM documents WHERE id = ?", (mid,)
                    )
                    row = await cur.fetchone()
                    meta = json.loads(row[0])
                    meta["status"] = "archived"
                    meta["archived_at"] = now
                    await conn.execute(
                        "UPDATE documents SET metadata = ? WHERE id = ?",
                        (json.dumps(meta), mid),
                    )
                await conn.commit()
                return len(memory_ids)

            async def maintain_storage(self) -> dict[str, Any]:
                return {"success": True, "bytes_reclaimed": 0}

        class _MockSidecar:
            def __init__(self) -> None:
                self.stale_calls: list[dict[str, Any]] = []
                self.prune_old_calls: list[int] = []

            async def prune_stale_queue(
                self,
                stale_days: float = 7,
                max_pending_per_scope: int = 500,
                *,
                now: float | None = None,
                active_umos=None,
            ) -> dict[str, int]:
                self.stale_calls.append(
                    {
                        "stale_days": stale_days,
                        "max_pending_per_scope": max_pending_per_scope,
                    }
                )
                return {
                    "owner_wait_pruned": 3,
                    "deferred_pruned": 5,
                    "total_pruned": 8,
                }

            async def prune_old(self, retention_days: int = 30) -> dict[str, int]:
                self.prune_old_calls.append(retention_days)
                return {"deleted": 0}

        engine = _MockEngine()
        sidecar = _MockSidecar()
        scheduler = DecayScheduler(
            memory_engine=engine,
            decay_rate=0.0,
            data_dir=str(tmp_path),
            backup_enabled=False,
            evidence_sidecar=sidecar,
        )

        try:
            ok = await scheduler._execute_decay(days=1)
            assert ok is True

            # Only #1 and #2 archived; #3 (0.6), #4 (0.85), #5 (in grace), #6 (evergreen) protected!
            assert engine.archived_batches == [[1, 2]]

            # Verify graph edges for #1, #2 (archived) and #7 (superseded) were deactivated; #3 stays active
            cur = await conn.execute(
                "SELECT id, status FROM graph_edges ORDER BY id ASC"
            )
            edge_statuses = dict(await cur.fetchall())
            assert edge_statuses == {
                101: "inactive",
                102: "inactive",
                103: "active",
                104: "inactive",
            }

            # Verify sidecar.prune_stale_queue was called with nested config values
            assert len(sidecar.stale_calls) == 1
            assert sidecar.stale_calls[0]["stale_days"] == 5.0
            assert sidecar.stale_calls[0]["max_pending_per_scope"] == 300
            assert sidecar.prune_old_calls == [30]
        finally:
            await conn.close()

    asyncio.run(_run())


def test_sync_inactive_graph_edges_fallback_sql_and_active_document_sql(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db_path = tmp_path / "fallback_graph.db"
        async with aiosqlite.connect(db_path) as db:
            await db.execute(
                "CREATE TABLE documents (id INTEGER PRIMARY KEY, doc_id TEXT, text TEXT, metadata TEXT)"
            )
            await db.execute(
                "CREATE TABLE graph_edges (id INTEGER PRIMARY KEY, source_memory_id INTEGER, status TEXT, updated_at TEXT)"
            )
            await db.executemany(
                "INSERT INTO documents VALUES (?, ?, ?, ?)",
                [
                    (1, "d1", "active", json.dumps({"status": "active"})),
                    (2, "d2", "archived", json.dumps({"status": "archived"})),
                    (
                        3,
                        "d3",
                        "superseded",
                        json.dumps({"status": "active", "superseded_by": 1}),
                    ),
                ],
            )
            await db.executemany(
                "INSERT INTO graph_edges VALUES (?, ?, ?, ?)",
                [
                    (10, 1, "active", "2026-10-01T00:00:00Z"),
                    (20, 2, "active", "2026-10-01T00:00:00Z"),
                    (30, 3, "active", "2026-10-01T00:00:00Z"),
                ],
            )
            await db.commit()

        # Engine with NO deactivate_edges_for_memories on graph_store -> exercises fallback SQL
        class _BareEngine:
            db_connection = None
            graph_store = None

            def __init__(self, path: str) -> None:
                self.db_path = path

        res = await sync_inactive_graph_edges_for_engine(_BareEngine(str(db_path)))
        assert res == {"inactive_memories": 2, "deactivated_edges": 2}

        validator = IndexValidator(str(db_path), faiss_db=None)
        assert await validator._get_document_ids() == {1}

        async with aiosqlite.connect(db_path) as db:
            cur = await db.execute("SELECT id, status FROM graph_edges ORDER BY id ASC")
            assert dict(await cur.fetchall()) == {
                10: "active",
                20: "inactive",
                30: "inactive",
            }

    asyncio.run(_run())
