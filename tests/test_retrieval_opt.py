"""Unit and performance tests for Phase 1.3 / 2.2 / 4.2 retrieval & graph optimizations."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiosqlite
import pytest

# Ensure staging root is importable as `astrbot_plugin_dynamics_memory`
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

    logger = logging.getLogger("astrbot-retrieval-opt-test")
    logger.addHandler(logging.NullHandler())

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        return mod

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
    event_filter_mod.permission_type = lambda *a, **kw: lambda f: f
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
    star_mod.Star = type("Star", (), {})
    astrbot_mod.api = api_mod
    api_mod.event = event_mod
    api_mod.platform = platform_mod
    api_mod.provider = provider_mod
    api_mod.star = star_mod

    core_mod = _pkg("astrbot.core")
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

    astrbot_mod.core = core_mod
    core_mod.db = db_mod
    core_mod.message = msg_mod
    core_mod.provider = core_prov
    db_mod.vec_db = vec_mod
    vec_mod.faiss_impl = faiss_pkg
    faiss_pkg.vec_db = faiss_vec
    msg_mod.components = msg_comp
    core_prov.provider = core_prov_mod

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
            "astrbot.core.db": db_mod,
            "astrbot.core.db.vec_db": vec_mod,
            "astrbot.core.db.vec_db.faiss_impl": faiss_pkg,
            "astrbot.core.db.vec_db.faiss_impl.vec_db": faiss_vec,
            "astrbot.core.message": msg_mod,
            "astrbot.core.message.components": msg_comp,
            "astrbot.core.provider": core_prov,
            "astrbot.core.provider.provider": core_prov_mod,
        }
    )


_install_minimal_astrbot_stubs()

try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    _np_stub = types.ModuleType("numpy")
    _np_stub.ndarray = list
    _np_stub.float32 = float
    _np_stub.int64 = int
    sys.modules["numpy"] = _np_stub

from astrbot_plugin_dynamics_memory.core.models.graph_models import (
    GraphEdge,
    GraphEntry,
    GraphNode,
)
from astrbot_plugin_dynamics_memory.core.retrieval.dual_route_retriever import (
    DualRouteRetriever,
)
from astrbot_plugin_dynamics_memory.core.retrieval.graph_keyword_retriever import (
    GraphKeywordRetriever,
)
from astrbot_plugin_dynamics_memory.core.retrieval.graph_retriever import GraphRetriever
from astrbot_plugin_dynamics_memory.core.retrieval.hybrid_retriever import (
    HybridResult,
    HybridRetriever,
)
from astrbot_plugin_dynamics_memory.core.retrieval.query_rewriter import (
    QueryRewriter,
    should_rewrite_query,
)
from astrbot_plugin_dynamics_memory.core.retrieval.rrf_fusion import (
    BM25Result,
    RRFFusion,
    VectorResult,
)
from astrbot_plugin_dynamics_memory.storage.graph_store import GraphStore


# =============================================================================
# 1. Query Rewriter Noise / Filler Gate Tests
# =============================================================================


class _FakeLLMProvider:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.calls: list[dict[str, Any]] = []

    async def text_chat(self, prompt: str = "", system_prompt: str = "", **kwargs):
        self.calls.append(
            {"prompt": prompt, "system_prompt": system_prompt, "kwargs": kwargs}
        )
        return SimpleNamespace(completion_text=self.response_text)


@pytest.mark.parametrize(
    "filler_msg",
    [
        "哈哈",
        "哈哈哈",
        "哈哈哈哈！",
        "嗯",
        "嗯嗯",
        "嗯嗯，好的！",
        "哦",
        "哦哦~",
        "好的",
        "草",
        "草哈哈哈",
        "确实",
        "确实！",
        "666",
        "6666",
        "2333",
        "[表情]",
        "[动画表情]",
        "[图片] 哈哈",
        "???",
        "...",
        "！！！",
        "😂",
        "ok",
        "xswl",
    ],
)
def test_should_rewrite_skips_filler_even_with_context(filler_msg: str):
    recent = [{"sender_name": "老王", "content": "昨天秋叶原那家豚骨拉面绝了"}]
    trig, reason, temp, hint = should_rewrite_query(filler_msg, recent_messages=recent)
    assert trig is False
    assert reason == "filler"
    assert temp == "none"
    assert hint is None


def test_should_rewrite_still_triggers_for_substantive_short_and_markers():
    recent = [{"sender_name": "老王", "content": "我在玩一款新出的动作游戏"}]

    # Substantive short question WITH context -> still triggers short_with_context
    for query in ("叫啥名字", "什么游戏", "好吃吗", "安安在哪"):
        trig, reason, _, _ = should_rewrite_query(query, recent_messages=recent)
        assert trig is True, f"Expected trigger for {query!r}"
        assert reason == "short_with_context"

    # Filler WITH reply quote -> MUST still trigger reply_quote
    trig, reason, _, _ = should_rewrite_query(
        "哈哈",
        recent_messages=recent,
        reply_quote="老王: 昨天去的那家店超好吃",
    )
    assert trig is True
    assert reason == "reply_quote"

    # Filler WITH temporal marker -> MUST trigger temporal
    trig, reason, temp, hint = should_rewrite_query(
        "确实，昨天也是",
        recent_messages=recent,
    )
    assert trig is True
    assert reason == "temporal"
    assert temp == "recent"
    assert hint == 2

    # Filler WITH coreference marker -> MUST trigger coreference
    trig, reason, _, _ = should_rewrite_query(
        "哈哈，他呢",
        recent_messages=recent,
    )
    assert trig is True
    assert reason == "coreference"


@pytest.mark.asyncio
async def test_query_rewriter_makes_zero_llm_calls_on_filler_and_default_timeout():
    llm = _FakeLLMProvider('{"standalone_query":"should not run"}')
    rewriter = QueryRewriter(provider_resolver=lambda: llm)
    assert rewriter.timeout_seconds == 1.3

    recent = [{"sender_name": "小明", "content": "今晚吃火锅吗"}]
    res = await rewriter.rewrite("哈哈哈", recent_messages=recent)
    assert res.triggered is False
    assert res.rewritten is False
    assert len(llm.calls) == 0


# =============================================================================
# 2. Graph Store Slow Query Optimization: Hub Skipping & Edge Capping
# =============================================================================


class _SimpleTextProcessor:
    async def tokenize_async(
        self, query: str, remove_stopwords: bool = True
    ) -> list[str]:
        return [tok for tok in query.replace("，", " ").split() if tok]


class _EmptyGraphVectorRetriever:
    async def search(self, query: str, k: int, *args, **kwargs):
        return []


def _make_node(value: str, node_type: str = "entity") -> GraphNode:
    canonical = value.strip().lower()
    return GraphNode(
        node_type=node_type,
        value=value,
        canonical_value=canonical,
    )


def _make_edge(
    src: GraphNode,
    tgt: GraphNode,
    *,
    relation: str = "related_to",
    memory_id: int = 1,
    weight: float = 1.0,
    status: str = "active",
) -> GraphEdge:
    return GraphEdge(
        source_key=src.node_key,
        target_key=tgt.node_key,
        relation_type=relation,
        source_memory_id=memory_id,
        weight=weight,
        confidence=0.9,
        status=status,
    )


@pytest.mark.asyncio
async def test_per_node_edge_cap_orders_by_weight_and_updated_at(tmp_path: Path):
    db_path = str(tmp_path / "graph_cap.db")
    store = GraphStore(db_path, cache_reads=True)
    await store.initialize()

    seed = _make_node("抹茶拿铁")
    neighbors = [_make_node(f"配料_{i:02d}") for i in range(20)]
    node_map = await store.upsert_nodes([seed, *neighbors])

    edges = []
    for idx, nbr in enumerate(neighbors):
        # Assign distinct weights so top-5 are deterministically neighbors 15..19
        edges.append(
            _make_edge(
                seed,
                nbr,
                relation=f"rel_{idx}",
                memory_id=100 + idx,
                weight=float(idx + 1),
            )
        )
    await store.add_edges(edges, node_map)

    # Bump updated_at on two equal-weight edges to verify secondary ordering
    tie_old = _make_node("同权旧")
    tie_new = _make_node("同权新")
    tie_map = await store.upsert_nodes([tie_old, tie_new])
    node_map.update(tie_map)
    await store.add_edges(
        [
            _make_edge(seed, tie_old, relation="tie_a", memory_id=201, weight=50.0),
            _make_edge(seed, tie_new, relation="tie_b", memory_id=202, weight=50.0),
        ],
        node_map,
    )
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "UPDATE graph_edges SET updated_at = '2025-01-01T00:00:00+00:00' WHERE source_memory_id = 201"
        )
        await db.execute(
            "UPDATE graph_edges SET updated_at = '2026-11-29T00:00:00+00:00' WHERE source_memory_id = 202"
        )
        await db.commit()

    # Cap to 1 edge per seed -> must pick tie_new (weight 50.0, newest updated_at)
    top_one = await store.get_neighbor_node_ids(
        [node_map[seed.node_key]],
        limit=10,
        max_edges_per_node=1,
    )
    assert top_one == [node_map[tie_new.node_key]]

    # Cap to 5 edges per seed -> tie_new, tie_old, plus top-3 heaviest (19, 18, 17)
    top_five = await store.get_neighbor_node_ids(
        [node_map[seed.node_key]],
        limit=20,
        max_edges_per_node=5,
    )
    expected_ids = {
        node_map[tie_new.node_key],
        node_map[tie_old.node_key],
        node_map[neighbors[19].node_key],
        node_map[neighbors[18].node_key],
        node_map[neighbors[17].node_key],
    }
    assert len(top_five) == 5
    assert set(top_five) == expected_ids

    await store.close()


@pytest.mark.asyncio
async def test_ultra_hub_canonical_and_degree_skipping_in_expansion(tmp_path: Path):
    db_path = str(tmp_path / "graph_hub.db")
    store = GraphStore(db_path, cache_reads=True)
    await store.initialize()

    bot_node = _make_node("bot")
    me_node = _make_node("我")
    assistant_node = _make_node("Assistant")
    power_user = _make_node("高活跃群友")
    specific_topic = _make_node("秋叶原拉面")
    specific_nbr = _make_node("豚骨汤底")
    hub_noise_nodes = [_make_node(f"噪声话题_{i}") for i in range(12)]
    bot_noise_nodes = [_make_node(f"机器人闲聊_{i}") for i in range(5)]

    all_nodes = [
        bot_node,
        me_node,
        assistant_node,
        power_user,
        specific_topic,
        specific_nbr,
        *hub_noise_nodes,
        *bot_noise_nodes,
    ]
    node_map = await store.upsert_nodes(all_nodes)

    edges = [
        # Specific topic connects to specific neighbor AND to canonical hub `bot`
        _make_edge(specific_topic, specific_nbr, memory_id=1, weight=2.0),
        _make_edge(specific_topic, bot_node, memory_id=2, weight=10.0),
        # Canonical hubs connect to noise
        *[
            _make_edge(bot_node, n, memory_id=10 + i, weight=5.0)
            for i, n in enumerate(bot_noise_nodes)
        ],
        _make_edge(me_node, bot_noise_nodes[0], memory_id=30, weight=5.0),
        _make_edge(assistant_node, bot_noise_nodes[1], memory_id=31, weight=5.0),
        # High-degree user hub (12 edges > hub_degree_threshold=10)
        *[
            _make_edge(power_user, n, memory_id=50 + i, weight=4.0)
            for i, n in enumerate(hub_noise_nodes)
        ],
    ]
    await store.add_edges(edges, node_map)

    # 1. Expanding from canonical ultra-hubs alone returns empty (skipped)
    for hub in (bot_node, me_node, assistant_node):
        assert (
            await store.get_neighbor_node_ids(
                [node_map[hub.node_key]], limit=10, hub_degree_threshold=10
            )
            == []
        )

    # 2. Expanding from high-degree hub alone (degree 12 > threshold 10) returns empty
    assert (
        await store.get_neighbor_node_ids(
            [node_map[power_user.node_key]], limit=10, hub_degree_threshold=10
        )
        == []
    )

    # 3. Expanding from mixed seeds (bot + power_user + specific_topic):
    #    only specific_topic expands, AND `bot` is filtered out from returned neighbors!
    nbrs = await store.get_neighbor_node_ids(
        [
            node_map[bot_node.node_key],
            node_map[power_user.node_key],
            node_map[specific_topic.node_key],
        ],
        limit=10,
        hub_degree_threshold=10,
    )
    assert nbrs == [node_map[specific_nbr.node_key]]

    await store.close()


@pytest.mark.asyncio
async def test_search_nodes_archived_vs_active_mixed_docs(tmp_path: Path):
    """Node appearing in 1 archived + 1 active doc stays searchable; archived-only is excluded."""
    db_path = str(tmp_path / "graph_docs_status.db")
    store = GraphStore(db_path, cache_reads=True)
    await store.initialize()

    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, text TEXT, metadata TEXT)"
        )
        await db.execute(
            "INSERT INTO documents(id, text, metadata) VALUES (1, 'old', ?)",
            (json.dumps({"status": "archived"}),),
        )
        await db.execute(
            "INSERT INTO documents(id, text, metadata) VALUES (2, 'live', ?)",
            (json.dumps({"status": "active"}),),
        )
        await db.commit()

    mixed = _make_node("夏目安安")
    archived_only = _make_node("已归档旧实体")
    nmap = await store.upsert_nodes([mixed, archived_only])

    await store.add_entry(
        GraphEntry(
            entry_key="e1",
            source_memory_id=1,
            session_id="g1",
            persona_id="p1",
            entry_type="entity",
            content="旧记忆提到夏目安安",
            node_keys=[mixed.node_key],
        ),
        nmap,
    )
    await store.add_entry(
        GraphEntry(
            entry_key="e2",
            source_memory_id=2,
            session_id="g1",
            persona_id="p1",
            entry_type="entity",
            content="新记忆提到夏目安安",
            node_keys=[mixed.node_key],
        ),
        nmap,
    )
    await store.add_entry(
        GraphEntry(
            entry_key="e3",
            source_memory_id=1,
            session_id="g1",
            persona_id="p1",
            entry_type="entity",
            content="只有归档记忆提到已归档旧实体",
            node_keys=[archived_only.node_key],
        ),
        nmap,
    )

    found_mixed = await store.search_nodes_by_tokens(["夏目安安"], limit=10)
    assert [n["canonical_value"] for n in found_mixed] == ["夏目安安"]

    found_archived = await store.search_nodes_by_tokens(["已归档旧实体"], limit=10)
    assert found_archived == []

    await store.close()


@pytest.mark.asyncio
async def test_graph_scale_latency_and_index_usage(tmp_path: Path):
    """Realistic ultra-hub graph completes well under 600ms and uses SQLite indexes."""
    db_path = str(tmp_path / "graph_scale.db")
    store = GraphStore(db_path, cache_reads=True)
    await store.initialize()

    now = "2026-11-29T00:00:00+00:00"
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, text TEXT, metadata TEXT)"
        )
        # Insert 1,800 nodes: node 1 = 'bot', node 2 = power user, nodes 3..1800 = regular
        node_rows = [
            (1, "entity:bot", "entity", "bot", "bot", "{}", now, now),
            (2, "entity:topuser", "entity", "群话痨", "群话痨", "{}", now, now),
            (
                3,
                "entity:target",
                "entity",
                "秋叶原豚骨拉面",
                "秋叶原豚骨拉面",
                "{}",
                now,
                now,
            ),
            (
                4,
                "entity:neighbor",
                "entity",
                "叉烧溏心蛋",
                "叉烧溏心蛋",
                "{}",
                now,
                now,
            ),
        ]
        for i in range(5, 1805):
            node_rows.append(
                (i, f"entity:n{i}", "entity", f"节点{i}", f"节点{i}", "{}", now, now)
            )
        await db.executemany(
            "INSERT INTO graph_nodes(id, node_key, node_type, node_value, canonical_value, metadata, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            node_rows,
        )
        # Populate 1,500 edges on `bot`, 650 edges on `topuser`, and 3 edges on target
        edge_rows = []
        eid = 1
        for i in range(5, 1505):
            edge_rows.append(
                (eid, f"bot|{i}", 1, i, "talked", i, 1.0, 0.8, "active", "{}", now, now)
            )
            eid += 1
        for i in range(5, 655):
            edge_rows.append(
                (
                    eid,
                    f"top|{i}",
                    2,
                    i,
                    "mentioned",
                    i,
                    1.0,
                    0.8,
                    "active",
                    "{}",
                    now,
                    now,
                )
            )
            eid += 1
        edge_rows.append(
            (
                eid,
                "target|nbr",
                3,
                4,
                "has_topping",
                9001,
                3.0,
                0.95,
                "active",
                "{}",
                now,
                now,
            )
        )
        edge_rows.append(
            (
                eid + 1,
                "target|bot",
                3,
                1,
                "mentioned_by",
                9001,
                5.0,
                0.9,
                "active",
                "{}",
                now,
                now,
            )
        )
        await db.executemany(
            "INSERT INTO graph_edges(id, edge_key, source_node_id, target_node_id, relation_type, "
            "source_memory_id, weight, confidence, status, metadata, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            edge_rows,
        )
        # Insert host documents & entries
        doc_rows = [
            (
                9001,
                "老王推荐秋叶原豚骨拉面配叉烧溏心蛋",
                json.dumps({"status": "active", "importance": 0.8}),
            ),
            (
                9002,
                "叉烧溏心蛋是秋叶原那家店的招牌配料",
                json.dumps({"status": "active", "importance": 0.7}),
            ),
        ]
        await db.executemany(
            "INSERT INTO documents(id, text, metadata) VALUES (?, ?, ?)", doc_rows
        )
        entry_rows = [
            (
                1,
                "ek1",
                9001,
                "qq:group:1",
                "anan",
                "relation",
                "has_topping",
                "秋叶原豚骨拉面 配 叉烧溏心蛋",
                "{}",
                None,
                None,
                now,
                now,
            ),
            (
                2,
                "ek2",
                9002,
                "qq:group:1",
                "anan",
                "entity",
                None,
                "叉烧溏心蛋招牌配料",
                "{}",
                None,
                None,
                now,
                now,
            ),
        ]
        await db.executemany(
            "INSERT INTO graph_entries(id, entry_key, source_memory_id, session_id, persona_id, entry_type, relation_type, content, metadata, edge_id, vector_doc_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            entry_rows,
        )
        await db.executemany(
            "INSERT INTO livingmemory_graph_entries_fts(entry_id, content) VALUES (?, ?)",
            [(1, "秋叶原豚骨拉面 配 叉烧溏心蛋"), (2, "叉烧溏心蛋招牌配料")],
        )
        await db.executemany(
            "INSERT INTO graph_entry_nodes(entry_id, node_id) VALUES (?, ?)",
            [(1, 3), (1, 1), (2, 4)],
        )
        await db.commit()

        # Verify EXPLAIN QUERY PLAN uses indexes (no SCAN graph_edges / SCAN graph_entry_nodes)
        plans = []
        for sql, params in [
            (
                "SELECT 1 FROM graph_edges WHERE source_node_id = ? AND status = 'active' LIMIT 64",
                (3,),
            ),
            (
                "SELECT 1 FROM graph_edges WHERE target_node_id = ? AND status = 'active' LIMIT 64",
                (3,),
            ),
            (
                "SELECT ge.id FROM graph_entry_nodes gen JOIN graph_entries ge ON ge.id = gen.entry_id WHERE gen.node_id = ? ORDER BY ge.id DESC LIMIT 64",
                (3,),
            ),
        ]:
            cur = await db.execute(f"EXPLAIN QUERY PLAN {sql}", params)
            plan_text = " | ".join(str(row[3]) for row in await cur.fetchall())
            plans.append(plan_text)
        assert (
            "idx_graph_edges_semantic" in plans[0] or "SEARCH graph_edges" in plans[0]
        )
        assert "idx_graph_edges_target" in plans[1]
        assert "idx_graph_entry_nodes_node" in plans[2]

    kw_ret = GraphKeywordRetriever(
        store,
        _SimpleTextProcessor(),
        config={"graph_max_edges_per_node": 64, "graph_hub_degree_threshold": 500},
    )
    graph_ret = GraphRetriever(
        kw_ret,
        _EmptyGraphVectorRetriever(),
        RRFFusion(),
        config={"graph_max_edges_per_node": 64, "graph_hub_degree_threshold": 500},
    )

    started = time.perf_counter()
    results = await graph_ret.search(
        "bot 群话痨 秋叶原豚骨拉面",
        k=10,
        session_id="qq:group:1",
        persona_id="anan",
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 600.0, f"Graph search took too long: {elapsed_ms:.1f}ms"
    doc_ids = {r.doc_id for r in results}
    assert 9001 in doc_ids
    assert 9002 in doc_ids  # Reached via 1-hop from 秋叶原豚骨拉面 -> 叉烧溏心蛋

    await store.close()


# =============================================================================
# 3. Graph Edge Deactivation Helper Tests
# =============================================================================


@pytest.mark.asyncio
async def test_deactivate_edges_for_memories_batched_and_idempotent(tmp_path: Path):
    db_path = str(tmp_path / "graph_deactivate.db")
    store = GraphStore(db_path, cache_reads=True)
    await store.initialize()

    a = _make_node("小明")
    b = _make_node("黑神话")
    c = _make_node("拉面")
    nmap = await store.upsert_nodes([a, b, c])
    await store.add_edges(
        [
            _make_edge(a, b, relation="plays", memory_id=10, weight=2.0),
            _make_edge(a, c, relation="likes", memory_id=11, weight=1.5),
            _make_edge(b, c, relation="mentions", memory_id=12, weight=1.0),
        ],
        nmap,
    )

    # Empty input -> 0
    assert await store.deactivate_edges_for_memories([]) == 0

    # Deactivate memories 10 and 11 -> transitions 2 active edges, leaves memory 12 active
    count = await store.deactivate_edges_for_memories([10, 11, 10])
    assert count == 2

    # Idempotent: second call returns 0
    assert await store.deactivate_edges_for_memories([10, 11]) == 0

    # Active neighbor expansion from `a` sees no active edges anymore
    assert await store.get_neighbor_node_ids([nmap[a.node_key]], limit=10) == []
    # Active edge from memory 12 (`b` -> `c`) remains intact
    assert await store.get_neighbor_node_ids([nmap[b.node_key]], limit=10) == [
        nmap[c.node_key]
    ]

    # Batching test with > _SQLITE_BATCH_SIZE (500) IDs
    bulk_ids = list(range(1000, 1650))
    assert await store.deactivate_edges_for_memories(bulk_ids) == 0

    await store.close()


# =============================================================================
# 4. Cross-Group Affinity & Slot Balance Tests
# =============================================================================


class _FakeBM25:
    def __init__(self, rows: list[BM25Result]):
        self.rows = rows

    async def search(self, query, k, *args, **kwargs):
        return self.rows[:k]


class _FakeVector:
    async def search(self, query, k, *args, **kwargs):
        return []


class _FakeGraph:
    async def search(self, query, k, *args, **kwargs):
        return []


class _FakeReranker:
    def __init__(self, score_map: dict[str, float]):
        self.score_map = score_map
        self.seen_docs: list[list[str]] = []

    async def rerank(self, query: str, documents: list[str]):
        self.seen_docs.append(list(documents))
        out = []
        for idx, doc in enumerate(documents):
            score = 0.5
            for key, val in self.score_map.items():
                if key in doc:
                    score = val
                    break
            out.append(SimpleNamespace(index=idx, relevance_score=score))
        out.sort(key=lambda r: r.relevance_score, reverse=True)
        return out


def _candidate(
    doc_id: int,
    text: str,
    *,
    session_id: str,
    is_cross_group: bool = False,
    rrf: float = 0.05,
    score: float = 0.8,
) -> HybridResult:
    meta: dict[str, Any] = {
        "status": "active",
        "importance": 0.5,
        "session_id": session_id,
    }
    if is_cross_group:
        meta["is_cross_group"] = True
        meta["source_umo"] = session_id
    return HybridResult(
        doc_id=doc_id,
        final_score=score,
        rrf_score=rrf,
        bm25_score=score,
        vector_score=None,
        content=text,
        metadata=meta,
        score_breakdown={"routes_hit_count": 1},
    )


@pytest.mark.asyncio
async def test_cross_group_affinity_priority_and_slot_capping_with_rerank():
    """Same-group gets +0.08 default bonus; max_cross_group_results caps cross-group slots."""
    score_map = {
        "XG_1": 0.95,
        "XG_2": 0.93,
        "XG_3": 0.91,
        "XG_4": 0.89,
        "SG_1": 0.82,
        "SG_2": 0.80,
        "SG_3": 0.78,
    }
    reranker = _FakeReranker(score_map)
    hybrid = HybridRetriever(
        _FakeBM25([]),
        _FakeVector(),
        RRFFusion(),
        config={
            "rerank_enabled": True,
            "rerank_min_score": 0.35,
            "rerank_high_confidence_score": 0.70,
            "rerank_candidates": 20,
        },
        rerank_provider_resolver=lambda: reranker,
    )
    dual = DualRouteRetriever(
        hybrid,
        _FakeGraph(),
        memory_loader=lambda i: asyncio.sleep(0, result=None),
        config={"rerank_post_fusion": True},
    )
    assert dual.affinity_session_bonus == 0.08

    pool = [
        _candidate(
            1,
            "XG_1 外群高分记忆一",
            session_id="qq:group:other1",
            is_cross_group=True,
            rrf=0.09,
        ),
        _candidate(
            2,
            "XG_2 外群高分记忆二",
            session_id="qq:group:other1",
            is_cross_group=True,
            rrf=0.08,
        ),
        _candidate(
            3,
            "XG_3 外群高分记忆三",
            session_id="qq:group:other2",
            is_cross_group=True,
            rrf=0.07,
        ),
        _candidate(
            4,
            "XG_4 外群高分记忆四",
            session_id="qq:group:other2",
            is_cross_group=True,
            rrf=0.06,
        ),
        _candidate(
            10,
            "SG_1 本群核心记忆一",
            session_id="qq:group:cur",
            is_cross_group=False,
            rrf=0.05,
        ),
        _candidate(
            11,
            "SG_2 本群核心记忆二",
            session_id="qq:group:cur",
            is_cross_group=False,
            rrf=0.04,
        ),
        _candidate(
            12,
            "SG_3 本群核心记忆三",
            session_id="qq:group:cur",
            is_cross_group=False,
            rrf=0.03,
        ),
    ]

    # Default (max_cross_group_results=None) preserves backwards-compatible uncapped selection
    uncapped = await dual.rerank_merged_candidates(
        "测试查询",
        list(pool),
        k=5,
        current_session_id="qq:group:cur",
    )
    assert len(uncapped) == 5
    uncapped_xg = [r for r in uncapped if r.metadata.get("is_cross_group")]
    assert len(uncapped_xg) >= 3  # Without cap, top-scoring cross-group items dominate

    # With max_cross_group_results=2: at most 2 cross-group hits, 3 slots backfilled by same-group
    capped = await dual.rerank_merged_candidates(
        "测试查询",
        list(pool),
        k=5,
        current_session_id="qq:group:cur",
        max_cross_group_results=2,
    )
    assert len(capped) == 5
    capped_xg = [r for r in capped if r.metadata.get("is_cross_group")]
    capped_sg = [r for r in capped if not r.metadata.get("is_cross_group")]
    assert len(capped_xg) == 2
    assert len(capped_sg) == 3
    assert {r.doc_id for r in capped_sg} == {10, 11, 12}
    for r in capped_sg:
        assert r.score_breakdown["affinity_session_bonus"] == 0.08
    for r in capped_xg:
        assert r.score_breakdown["affinity_session_bonus"] == 0.0
        assert r.score_breakdown["is_cross_group"] is True

    # With max_cross_group_results=0: strictly same-group only
    zero_xg = await dual.rerank_merged_candidates(
        "测试查询",
        list(pool),
        k=5,
        current_session_id="qq:group:cur",
        max_cross_group_results=0,
    )
    assert [r.doc_id for r in zero_xg] == [10, 11, 12]


@pytest.mark.asyncio
async def test_cross_group_rerank_pool_starvation_protection_and_fallback_cap():
    """Cross-group candidates with higher RRF must not starve same-group out of rerank_pool."""
    reranker = _FakeReranker({"SG_": 0.85, "XG_": 0.84})
    hybrid = HybridRetriever(
        _FakeBM25([]),
        _FakeVector(),
        RRFFusion(),
        config={
            "rerank_enabled": True,
            "rerank_min_score": 0.35,
            "rerank_high_confidence_score": 0.70,
            "rerank_candidates": 6,
        },
        rerank_provider_resolver=lambda: reranker,
    )
    dual = DualRouteRetriever(
        hybrid,
        _FakeGraph(),
        memory_loader=lambda i: asyncio.sleep(0, result=None),
        config={"rerank_post_fusion": True, "rerank_candidates": 6},
    )

    # 10 cross-group items with higher RRF followed by 4 same-group items
    candidates = [
        _candidate(
            i,
            f"XG_{i} 外群条目{i}",
            session_id="qq:group:other",
            is_cross_group=True,
            rrf=0.20 - i * 0.005,
        )
        for i in range(1, 11)
    ] + [
        _candidate(
            100 + j,
            f"SG_{j} 本群条目{j}",
            session_id="qq:group:cur",
            is_cross_group=False,
            rrf=0.05 - j * 0.005,
        )
        for j in range(1, 5)
    ]

    res = await dual.rerank_merged_candidates(
        "测试查询",
        candidates,
        k=4,
        current_session_id="qq:group:cur",
        max_cross_group_results=1,
    )
    assert len(res) == 4
    sg_hits = [r for r in res if not r.metadata.get("is_cross_group")]
    xg_hits = [r for r in res if r.metadata.get("is_cross_group")]
    assert len(xg_hits) <= 1
    assert len(sg_hits) >= 3

    # Fallback path (rerank disabled) also enforces max_cross_group_results via DualRouteRetriever.search
    bm25_rows = [
        BM25Result(
            1,
            0.99,
            "外群一内容",
            {
                "status": "active",
                "importance": 0.5,
                "session_id": "qq:group:other",
                "is_cross_group": True,
            },
        ),
        BM25Result(
            2,
            0.98,
            "外群二内容",
            {
                "status": "active",
                "importance": 0.5,
                "session_id": "qq:group:other",
                "is_cross_group": True,
            },
        ),
        BM25Result(
            3,
            0.97,
            "外群三内容",
            {
                "status": "active",
                "importance": 0.5,
                "session_id": "qq:group:other",
                "is_cross_group": True,
            },
        ),
        BM25Result(
            4,
            0.80,
            "本群一内容",
            {"status": "active", "importance": 0.5, "session_id": "qq:group:cur"},
        ),
        BM25Result(
            5,
            0.79,
            "本群二内容",
            {"status": "active", "importance": 0.5, "session_id": "qq:group:cur"},
        ),
    ]
    no_rerank_hybrid = HybridRetriever(
        _FakeBM25(bm25_rows),
        _FakeVector(),
        RRFFusion(),
        config={"rerank_enabled": False},
    )
    fallback_dual = DualRouteRetriever(
        no_rerank_hybrid,
        _FakeGraph(),
        memory_loader=lambda i: asyncio.sleep(0, result=None),
        config={"rerank_post_fusion": False},
    )
    fb_res = await fallback_dual.search(
        "测试",
        k=4,
        current_session_id="qq:group:cur",
        max_cross_group_results=1,
    )
    assert len([r for r in fb_res if r.metadata.get("is_cross_group")]) <= 1
    assert {4, 5}.issubset({r.doc_id for r in fb_res})


@pytest.mark.asyncio
async def test_explicit_is_cross_group_false_managed_session_affinity_and_uncapped():
    """Explicit is_cross_group=False managed rows get +0.08 affinity and bypass cross-group cap."""
    reranker = _FakeReranker(
        {
            "MGD_1": 0.85,
            "MGD_2": 0.84,
            "MGD_3": 0.83,
            "XG_1": 0.90,
            "XG_2": 0.89,
            "XG_3": 0.88,
        }
    )
    hybrid = HybridRetriever(
        _FakeBM25([]),
        _FakeVector(),
        RRFFusion(),
        config={
            "rerank_enabled": True,
            "rerank_min_score": 0.35,
            "rerank_high_confidence_score": 0.70,
            "rerank_candidates": 20,
        },
        rerank_provider_resolver=lambda: reranker,
    )
    dual = DualRouteRetriever(
        hybrid,
        _FakeGraph(),
        memory_loader=lambda i: asyncio.sleep(0, result=None),
        config={"rerank_post_fusion": True},
    )

    def _managed_same_group(doc_id: int, text: str, rrf: float) -> HybridResult:
        return HybridResult(
            doc_id=doc_id,
            final_score=0.8,
            rrf_score=rrf,
            bm25_score=0.8,
            vector_score=None,
            content=text,
            metadata={
                "status": "active",
                "importance": 0.5,
                "session_id": "narrative:v1:aiocqhttp:GroupMessage:12345",
                "is_cross_group": False,
            },
            score_breakdown={"routes_hit_count": 1},
        )

    pool = [
        _candidate(
            1,
            "XG_1 外群高分一",
            session_id="aiocqhttp:GroupMessage:99999",
            is_cross_group=True,
            rrf=0.09,
        ),
        _candidate(
            2,
            "XG_2 外群高分二",
            session_id="aiocqhttp:GroupMessage:99999",
            is_cross_group=True,
            rrf=0.08,
        ),
        _candidate(
            3,
            "XG_3 外群高分三",
            session_id="aiocqhttp:GroupMessage:88888",
            is_cross_group=True,
            rrf=0.07,
        ),
        _managed_same_group(21, "MGD_1 本群托管记忆一", rrf=0.05),
        _managed_same_group(22, "MGD_2 本群托管记忆二", rrf=0.04),
        _managed_same_group(23, "MGD_3 本群托管记忆三", rrf=0.03),
    ]

    # With max_cross_group_results=1: all 3 managed same-group items survive + at most 1 cross-group item
    res = await dual.rerank_merged_candidates(
        "本群聊了什么",
        pool,
        k=4,
        current_session_id="aiocqhttp:GroupMessage:12345",
        max_cross_group_results=1,
    )
    assert len(res) == 4
    managed_hits = [r for r in res if r.doc_id in {21, 22, 23}]
    xg_hits = [r for r in res if r.doc_id in {1, 2, 3}]
    assert len(managed_hits) == 3
    assert len(xg_hits) == 1
    for item in managed_hits:
        assert item.score_breakdown["affinity_session_bonus"] == 0.08
        assert item.score_breakdown["is_cross_group"] is False
        assert item.metadata["is_cross_group"] is False
    assert xg_hits[0].score_breakdown["affinity_session_bonus"] == 0.0
    assert xg_hits[0].score_breakdown["is_cross_group"] is True

    # With max_cross_group_results=0: all 3 managed same-group items still returned, 0 cross-group
    zero_res = await dual.rerank_merged_candidates(
        "本群聊了什么",
        pool,
        k=4,
        current_session_id="aiocqhttp:GroupMessage:12345",
        max_cross_group_results=0,
    )
    assert {r.doc_id for r in zero_res} == {21, 22, 23}


# =============================================================================
# 5. Round 2 Hotfix Tests: AtomStore PK/Multi-Scope, Bounded AtomRetriever,
#    DualRouteRetriever Multi-Group Batching, QueryRewriter Direct Client Path
# =============================================================================


@pytest.mark.asyncio
async def test_atom_store_multi_scope_pk_plan_and_batched_parent_rows(tmp_path: Path):
    """Verify AtomStore multi-group filters, PK lookup plan, and pooled parent row fetch."""
    from astrbot_plugin_dynamics_memory.core.models.memory_atom import (
        AtomType,
        MemoryAtom,
    )
    from astrbot_plugin_dynamics_memory.storage.atom_store import AtomStore

    db_path = str(tmp_path / "atom_opt.db")
    store = AtomStore(db_path, cache_reads=True)
    await store.initialize()

    # Create host documents table covering legacy, managed, peer, non-allowlisted, and private
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, text TEXT, metadata TEXT)"
        )
        docs = [
            (
                1,
                "peer1 legacy",
                json.dumps(
                    {
                        "status": "active",
                        "session_id": "qq:GroupMessage:111",
                        "source_session_id": "qq:GroupMessage:111",
                        "interaction_type": "group_chat",
                        "memory_visibility": "group",
                    }
                ),
            ),
            (
                2,
                "peer1 managed",
                json.dumps(
                    {
                        "status": "active",
                        "session_id": "narrative:v1:peer1",
                        "source_session_id": "narrative:v1:peer1",
                        "interaction_type": "group_chat",
                        "memory_visibility": "group",
                    }
                ),
            ),
            (
                3,
                "peer2 legacy",
                json.dumps(
                    {
                        "status": "active",
                        "session_id": "qq:GroupMessage:222",
                        "source_session_id": None,
                        "interaction_type": "group_chat",
                        "memory_visibility": "group",
                    }
                ),
            ),
            (
                4,
                "other unapproved",
                json.dumps(
                    {
                        "status": "active",
                        "session_id": "qq:GroupMessage:999",
                        "source_session_id": "qq:GroupMessage:999",
                        "interaction_type": "group_chat",
                        "memory_visibility": "group",
                    }
                ),
            ),
            (
                5,
                "private secret",
                json.dumps(
                    {
                        "status": "active",
                        "session_id": "qq:FriendMessage:555",
                        "source_session_id": "qq:FriendMessage:555",
                        "interaction_type": "private_chat",
                        "memory_visibility": "private",
                    }
                ),
            ),
        ]
        await db.executemany(
            "INSERT INTO documents(id, text, metadata) VALUES (?, ?, ?)", docs
        )
        await db.commit()

    atoms = [
        MemoryAtom(
            parent_memory_id=1,
            atom_type=AtomType.PREFERENCE,
            content="安安 喜欢 抹茶 拿铁 peer1",
            session_id="qq:GroupMessage:111",
            persona_id="anan",
        ),
        MemoryAtom(
            parent_memory_id=2,
            atom_type=AtomType.FACTUAL,
            content="安安 喜欢 抹茶 蛋糕 managed",
            session_id="narrative:v1:peer1",
            persona_id="anan",
        ),
        MemoryAtom(
            parent_memory_id=3,
            atom_type=AtomType.PREFERENCE,
            content="安安 喜欢 抹茶 冰激凌 peer2",
            session_id="qq:GroupMessage:222",
            persona_id="anan",
        ),
        MemoryAtom(
            parent_memory_id=4,
            atom_type=AtomType.FACTUAL,
            content="安安 喜欢 抹茶 外群未授权",
            session_id="qq:GroupMessage:999",
            persona_id="anan",
        ),
        MemoryAtom(
            parent_memory_id=5,
            atom_type=AtomType.FACTUAL,
            content="安安 喜欢 抹茶 私聊秘密",
            session_id="qq:FriendMessage:555",
            persona_id="anan",
        ),
    ]
    ids = await store.insert_many(atoms)

    # 1. Verify PK lookup plan (+ma.status / +ma.expires_at forces INTEGER PRIMARY KEY)
    async with aiosqlite.connect(db_path) as db:
        cur = await db.execute(
            "EXPLAIN QUERY PLAN SELECT ma.* FROM memory_atoms ma "
            "JOIN documents d ON d.id = ma.parent_memory_id "
            "WHERE ma.id IN (?, ?, ?) AND +ma.status = 'active' AND +ma.expires_at > ?",
            (ids[0], ids[1], ids[2], time.time()),
        )
        plan_text = " | ".join(str(r[3]) for r in await cur.fetchall())
        assert "INTEGER PRIMARY KEY" in plan_text
        assert "idx_atoms_status_expires" not in plan_text

    # 2. Multi-scope session_ids returns ONLY peer1 legacy + peer1 managed + peer2 legacy
    by_sids = await store.get_by_ids_filtered(
        ids,
        session_ids=(
            "qq:GroupMessage:111",
            "narrative:v1:peer1",
            "qq:GroupMessage:222",
        ),
        persona_id="anan",
        interaction_type=("group_chat", "unknown"),
    )
    assert {a.parent_memory_id for a in by_sids} == {1, 2, 3}

    # 3. search_fts with source_session_ids matches legacy with NULL source_session_id via COALESCE fallback
    fts_hits = await store.search_fts(
        "抹茶",
        limit=10,
        source_session_ids=("qq:GroupMessage:111", "qq:GroupMessage:222"),
        persona_id="anan",
        interaction_type=("group_chat", "unknown"),
    )
    assert {a.parent_memory_id for a in fts_hits} == {1, 3}

    # 4. Empty allowlist fails closed
    assert await store.get_by_ids_filtered(ids, session_ids=()) == []
    assert await store.search_fts("抹茶", limit=10, session_ids=()) == []

    # 5. Batched read-only parent row lookup (for atom_policy)
    grouped = await store.get_rows_by_parent_ids([1, 2, 3, 999])
    assert set(grouped.keys()) == {1, 2, 3}
    assert len(grouped[1]) == 1
    assert grouped[1][0][1] == 1
    assert grouped[1][0][3] == "active"

    await store.close()


@pytest.mark.asyncio
async def test_atom_retriever_bounded_vector_no_requery_storm():
    """Bounded vector search caps FAISS calls to <=2 and never re-queries rejected atom IDs."""
    from astrbot_plugin_dynamics_memory.core.models.memory_atom import (
        AtomType,
        MemoryAtom,
    )
    from astrbot_plugin_dynamics_memory.core.retrieval.atom_retriever import (
        AtomRetriever,
    )

    # Sparse scope: only atom 10 and atom 900 match out of 2,500 vectors in FAISS
    class _SpyAtomStore:
        def __init__(self):
            self.queried_batches: list[list[int]] = []

        async def search_fts(self, *args, **kwargs):
            return []

        async def get_by_ids_filtered(self, atom_ids: list[int], **kwargs):
            self.queried_batches.append(list(atom_ids))
            out = []
            for aid in atom_ids:
                if aid in (10, 900):
                    a = MemoryAtom(
                        parent_memory_id=aid,
                        atom_type=AtomType.FACTUAL,
                        content=f"matched atom {aid}",
                        session_id="qq:GroupMessage:111",
                    )
                    a.atom_id = aid
                    out.append(a)
            return out

    class _FakeIndex:
        def __init__(self, ntotal: int = 2500):
            self.ntotal = ntotal
            self.search_calls: list[int] = []

        def search(self, vec, k: int):
            self.search_calls.append(k)
            ids = list(range(1, k + 1))
            dists = [0.1 + i * 0.0001 for i in range(k)]
            return [dists], [ids]

    class _FakeEmbProvider:
        async def get_embedding(self, text: str):
            return [1.0, 0.0, 0.0, 0.0]

    fake_idx = _FakeIndex(2500)
    fake_vec_ret = SimpleNamespace(
        _storage=SimpleNamespace(index=fake_idx),
        _persister=None,
        embedding_provider=_FakeEmbProvider(),
        dimension=4,
        ntotal=2500,
    )
    spy_store = _SpyAtomStore()
    retriever = AtomRetriever(
        spy_store,
        config={"atom_vector_enabled": True, "atom_vector_max_fetch_k": 1024},
        atom_vector_retriever=fake_vec_ret,
    )

    hits = await retriever.search(
        "测试查询",
        k=30,
        session_ids=("qq:GroupMessage:111", "qq:GroupMessage:222"),
    )
    # At most 2 FAISS searches (pass 1 + pass 2 to 1024), NEVER 7 doubling passes!
    assert len(fake_idx.search_calls) <= 2
    assert max(fake_idx.search_calls) <= 1024
    # Zero duplicate atom IDs ever re-queried in SQLite across passes!
    all_queried = [aid for batch in spy_store.queried_batches for aid in batch]
    assert len(all_queried) == len(set(all_queried))
    assert {h.atom_id for h in hits} == {10, 900}


@pytest.mark.asyncio
async def test_dual_route_multi_group_session_ids_filtering():
    """Single DualRouteRetriever.search with session_ids filters all 3 routes strictly."""
    bm25_rows = [
        BM25Result(
            1,
            0.95,
            "peer1 记忆",
            {
                "status": "active",
                "importance": 0.6,
                "session_id": "qq:GroupMessage:111",
            },
        ),
        BM25Result(
            2,
            0.92,
            "peer1 托管记忆",
            {"status": "active", "importance": 0.6, "session_id": "narrative:v1:peer1"},
        ),
        BM25Result(
            3,
            0.99,
            "未授权外群记忆",
            {
                "status": "active",
                "importance": 0.8,
                "session_id": "qq:GroupMessage:999",
            },
        ),
        BM25Result(
            4,
            0.98,
            "私聊绝密记忆",
            {
                "status": "active",
                "importance": 0.9,
                "session_id": "qq:FriendMessage:555",
                "memory_visibility": "private",
            },
        ),
    ]
    captured_atom_kwargs: dict[str, Any] = {}

    class _SpyAtomRoute:
        async def search_parents(self, query, **kwargs):
            captured_atom_kwargs.update(kwargs)
            return []

    hybrid = HybridRetriever(
        _FakeBM25(bm25_rows),
        _FakeVector(),
        RRFFusion(),
        config={"rerank_enabled": False},
    )
    dual = DualRouteRetriever(
        hybrid,
        _FakeGraph(),
        memory_loader=lambda i: asyncio.sleep(0, result=None),
        config={"rerank_post_fusion": False},
        atom_retriever=_SpyAtomRoute(),
    )

    res = await dual.search(
        "测试",
        k=5,
        session_ids=("qq:GroupMessage:111", "narrative:v1:peer1"),
        skip_rerank=True,
    )
    assert {r.doc_id for r in res} == {1, 2}
    assert captured_atom_kwargs.get("session_ids") == (
        "qq:GroupMessage:111",
        "narrative:v1:peer1",
    )

    # Empty allowlist fails closed immediately
    assert await dual.search("测试", k=5, session_ids=(), skip_rerank=True) == []


@pytest.mark.asyncio
async def test_query_rewriter_uses_direct_openai_client_non_thinking_and_fallback():
    """Direct client.chat.completions.create passes non-thinking flags bypassing text_chat kwargs drop."""
    direct_calls: list[dict[str, Any]] = []
    text_chat_calls: list[dict[str, Any]] = []

    class _FakeOpenAIProvider:
        def __init__(self, *, fail_direct: bool = False):
            self.fail_direct = fail_direct
            self.api_keys = ["sk-dummy"]
            self.client = SimpleNamespace(
                api_key="",
                chat=SimpleNamespace(completions=SimpleNamespace(create=self._create)),
            )

        def get_model(self) -> str:
            return "deepseek/deepseek-v4.1-flash"

        async def _create(self, **kwargs):
            direct_calls.append(kwargs)
            if self.fail_direct:
                raise RuntimeError("proxy unsupported")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"standalone_query":"老王推荐的拉面店","sub_queries":["拉面店"],"temporal_intent":"recent","time_hint_days":2}'
                        )
                    )
                ]
            )

        async def text_chat(self, prompt: str = "", system_prompt: str = "", **kwargs):
            text_chat_calls.append(kwargs)
            return SimpleNamespace(
                completion_text='{"standalone_query":"回退改写结果","sub_queries":[],"temporal_intent":"none","time_hint_days":null}'
            )

    # 1. Happy path: direct client called with non-thinking extra_body, max_tokens=160, temperature=0.0; text_chat NOT called
    prov = _FakeOpenAIProvider(fail_direct=False)
    rewriter = QueryRewriter(
        provider_resolver=lambda: prov,
        config={"query_rewrite_timeout_seconds": 1.3},
    )
    res = await rewriter.rewrite(
        "他昨天说的那家店",
        recent_messages=[{"sender_name": "老王", "content": "秋叶原拉面"}],
    )
    assert res.rewritten is True
    assert res.standalone_query == "老王推荐的拉面店"
    assert len(direct_calls) == 1
    assert len(text_chat_calls) == 0
    assert direct_calls[0]["model"] == "deepseek/deepseek-v4.1-flash"
    assert direct_calls[0]["temperature"] == 0.0
    assert direct_calls[0]["max_tokens"] == 160
    assert direct_calls[0]["extra_body"] == {
        "enable_thinking": False,
        "thinking": {"type": "disabled"},
    }
    assert direct_calls[0]["timeout"] == 1.3

    # 2. Fallback path: direct client error gracefully falls back to text_chat with request_max_retries=1
    direct_calls.clear()
    text_chat_calls.clear()
    prov_fb = _FakeOpenAIProvider(fail_direct=True)
    rewriter_fb = QueryRewriter(provider_resolver=lambda: prov_fb)
    res_fb = await rewriter_fb.rewrite(
        "他说的那个",
        recent_messages=[{"sender_name": "老王", "content": "拉面"}],
    )
    assert res_fb.rewritten is True
    assert res_fb.standalone_query == "回退改写结果"
    assert len(direct_calls) == 1
    assert len(text_chat_calls) == 1
    assert text_chat_calls[0].get("request_max_retries") == 1
