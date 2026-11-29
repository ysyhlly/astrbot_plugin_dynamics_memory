"""GraphStore 的读取方法与图快照组装。

宿主契约：``_connect`` / ``_read_connect`` 连接工厂与
``_NODE_TOKEN_QUERY_BATCH_SIZE`` 批量常量由 ``GraphStore`` 提供。
"""

from __future__ import annotations

import math
from typing import Any

import aiosqlite

from astrbot.api import logger

from ..core.memory_scope import adapter_sql, normalize_interaction_types
from ..core.utils.json_utils import safe_json_dict
from ..core.utils.number_utils import safe_float

# 扩展候选先按 3 倍 limit 取回，再按 hub 惩罚重排后截断；
# 3 倍足以让低 degree 邻居/入口挤进前 limit，不会放大成全表扫描。
_EXPANSION_OVERFETCH = 3

# 单节点扩展上限与全局超高连接度中心节点（hub）阈值默认值。
DEFAULT_MAX_EDGES_PER_NODE = 64
DEFAULT_MAX_ENTRIES_PER_NODE = 64
DEFAULT_HUB_DEGREE_THRESHOLD = 500
DEFAULT_HUB_CANONICAL_VALUES: frozenset[str] = frozenset({"bot", "我", "assistant"})


def _normalize_hub_canonicals(
    hub_canonical_values: frozenset[str]
    | set[str]
    | tuple[str, ...]
    | list[str]
    | None,
) -> frozenset[str]:
    if hub_canonical_values is None:
        return DEFAULT_HUB_CANONICAL_VALUES
    return frozenset(
        str(val).strip().casefold()
        for val in hub_canonical_values
        if str(val or "").strip()
    )


class GraphStoreReadMixin:
    """GraphStore 的读取方法与图快照组装。"""

    # 宿主共享常量契约
    _NODE_TOKEN_QUERY_BATCH_SIZE: int

    # initialize() 之后按需探测：只有宿主 documents 表存在时才过滤 archived 记忆；
    # 独立图谱库（重建 shadow / 单元测试）没有该表，退化为不过滤。
    _documents_table_available: bool = False
    _documents_status_index_available: bool = False

    async def _documents_table_exists(self, db: aiosqlite.Connection) -> bool:
        """Return whether the shared database carries the host ``documents`` table."""
        if getattr(self, "_documents_table_available", False):
            return True
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('documents', 'idx_doc_status')"
        )
        names = {row[0] for row in await cursor.fetchall()}
        self._documents_table_available = "documents" in names
        self._documents_status_index_available = "idx_doc_status" in names
        return self._documents_table_available

    # Non-active sources in the host ``documents`` table. Malformed JSON counts
    # as active so a broken legacy row cannot silently hide graph memories.
    _NON_ACTIVE_DOCUMENTS_SQL: str = (
        "SELECT d.id FROM documents d WHERE "
        "CASE WHEN json_valid(d.metadata) THEN "
        "COALESCE(json_extract(d.metadata, '$.status'), 'active') "
        "ELSE 'active' END <> 'active'"
    )

    # Indexed range OR uses idx_doc_status once documents table enforces json_valid.
    _INDEXED_NON_ACTIVE_DOCUMENTS_SQL: str = (
        "SELECT d.id FROM documents d WHERE "
        "COALESCE(json_extract(d.metadata, '$.status'), 'active') < 'active' "
        "OR COALESCE(json_extract(d.metadata, '$.status'), 'active') > 'active'"
    )

    def _non_active_documents_sql(self) -> str:
        if getattr(self, "_documents_status_index_available", False):
            return self._INDEXED_NON_ACTIVE_DOCUMENTS_SQL
        return self._NON_ACTIVE_DOCUMENTS_SQL

    async def _archived_memory_exclusion(
        self, db: aiosqlite.Connection, column: str
    ) -> str | None:
        """Predicate excluding entries whose source memory is archived/deleted.

        Uses an exclusion (not an inclusion) predicate on purpose: graph entries
        whose source document is missing from ``documents`` (rebuild shadow rows,
        fake/partial stores, half-written migrations) stay retrievable instead of
        being silently dropped. Malformed JSON metadata counts as active.

        Args:
            db: Open read connection used to probe the schema.
            column: Column holding the source memory id (e.g. ``ge.source_memory_id``).

        Returns:
            ``"<column> NOT IN (SELECT ... non-active documents)"`` or ``None``
            when the database has no host ``documents`` table.
        """
        if not await self._documents_table_exists(db):
            return None
        return f"{column} NOT IN ({self._non_active_documents_sql()})"

    @staticmethod
    def _hub_penalty(degree: int) -> float:
        """Weight multiplier for a node with the given active-edge degree."""
        return 1.0 / (1.0 + math.log1p(max(0, int(degree))))

    async def _bounded_node_degree(
        self,
        db: aiosqlite.Connection,
        node_id: int,
        cap: int,
    ) -> int:
        """Count active incident edges for ``node_id``, stopping once ``cap`` is reached.

        Uses ``idx_graph_edges_semantic`` (source) and ``idx_graph_edges_target``
        (target, status) with ``LIMIT`` so ultra-hubs with thousands of edges
        never scan more than ``cap`` rows.
        """
        bound = max(1, int(cap))
        src_cur = await db.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT 1 FROM graph_edges
                WHERE source_node_id = ? AND status = 'active'
                LIMIT ?
            )
            """,
            (node_id, bound),
        )
        src_row = await src_cur.fetchone()
        src_deg = int(src_row[0]) if src_row else 0
        if src_deg >= bound:
            return bound
        remaining = bound - src_deg
        tgt_cur = await db.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT 1 FROM graph_edges
                WHERE target_node_id = ? AND status = 'active'
                LIMIT ?
            )
            """,
            (node_id, remaining),
        )
        tgt_row = await tgt_cur.fetchone()
        tgt_deg = int(tgt_row[0]) if tgt_row else 0
        return src_deg + tgt_deg

    async def _inspect_nodes_for_expansion(
        self,
        db: aiosqlite.Connection,
        node_ids: list[int],
        *,
        hub_degree_threshold: int = DEFAULT_HUB_DEGREE_THRESHOLD,
        hub_canonical_values: frozenset[str] = DEFAULT_HUB_CANONICAL_VALUES,
    ) -> tuple[dict[int, int], set[int]]:
        """Return ``(bounded_degrees, ultra_hub_ids)`` for ``node_ids``.

        A node is classified as an ultra-hub if its normalized ``canonical_value``
        is in ``hub_canonical_values`` OR its active-edge degree strictly exceeds
        ``hub_degree_threshold``. Canonical hubs are detected via PK lookup alone
        with zero edge scans.
        """
        unique_ids = sorted({int(node_id) for node_id in node_ids})
        if not unique_ids:
            return {}, set()

        threshold = max(1, int(hub_degree_threshold))
        degree_cap = threshold + 1
        batch_size = max(1, int(getattr(self, "_SQLITE_BATCH_SIZE", 500)))
        canonicals: dict[int, str] = {}
        for start in range(0, len(unique_ids), batch_size):
            chunk = unique_ids[start : start + batch_size]
            placeholders = ",".join("?" * len(chunk))
            cur = await db.execute(
                f"SELECT id, canonical_value FROM graph_nodes WHERE id IN ({placeholders})",
                chunk,
            )
            for row in await cur.fetchall():
                canonicals[int(row[0])] = str(row[1] or "").strip().casefold()

        degrees: dict[int, int] = {}
        ultra_hub_ids: set[int] = set()
        for node_id in unique_ids:
            if canonicals.get(node_id, "") in hub_canonical_values:
                ultra_hub_ids.add(node_id)
                degrees[node_id] = degree_cap
                continue
            deg = await self._bounded_node_degree(db, node_id, degree_cap)
            degrees[node_id] = deg
            if deg > threshold:
                ultra_hub_ids.add(node_id)
        return degrees, ultra_hub_ids

    async def _node_hub_factors(
        self,
        db: aiosqlite.Connection,
        node_ids: list[int],
        *,
        degrees: dict[int, int] | None = None,
        hub_degree_threshold: int = DEFAULT_HUB_DEGREE_THRESHOLD,
    ) -> dict[int, float]:
        """Return normalized ``1/(1+log1p(degree))`` factors for expansion nodes.

        Degrees are computed with a bounded per-node active-edge probe so hub
        nodes expand with a lower weight than specific leaf nodes without
        triggering full-edge-table scans.
        """
        unique_ids = sorted({int(node_id) for node_id in node_ids})
        if not unique_ids:
            return {}
        if degrees is None:
            cap = max(1, int(hub_degree_threshold)) + 1
            degrees = {
                node_id: await self._bounded_node_degree(db, node_id, cap)
                for node_id in unique_ids
            }
        raw = {
            node_id: self._hub_penalty(degrees.get(node_id, 0))
            for node_id in unique_ids
        }
        peak = max(raw.values(), default=1.0) or 1.0
        return {node_id: value / peak for node_id, value in raw.items()}

    async def list_vector_doc_ids(self) -> list[int]:
        async with self._read_connect() as db:
            cursor = await db.execute(
                "SELECT DISTINCT vector_doc_id FROM graph_entries "
                "WHERE vector_doc_id IS NOT NULL"
            )
            return [int(row[0]) for row in await cursor.fetchall()]

    async def list_vector_doc_ids_by_source(self) -> dict[int, list[int]]:
        async with self._read_connect() as db:
            cursor = await db.execute(
                """
                SELECT source_memory_id, vector_doc_id
                FROM graph_entries
                WHERE vector_doc_id IS NOT NULL
                GROUP BY source_memory_id, vector_doc_id
                """
            )
            result: dict[int, list[int]] = {}
            for source_memory_id, vector_doc_id in await cursor.fetchall():
                result.setdefault(int(source_memory_id), []).append(int(vector_doc_id))
            return result

    async def iter_memory_entry_groups(self, batch_size: int = 100):
        """Yield graph-vector payloads grouped by source memory."""
        last_memory_id = -1
        async with self._read_connect() as db:
            while True:
                cursor = await db.execute(
                    """
                    SELECT DISTINCT source_memory_id
                    FROM graph_entries
                    WHERE source_memory_id > ?
                    ORDER BY source_memory_id
                    LIMIT ?
                    """,
                    (last_memory_id, max(1, int(batch_size))),
                )
                memory_ids = [int(row[0]) for row in await cursor.fetchall()]
                if not memory_ids:
                    break

                placeholders = ",".join("?" for _ in memory_ids)
                entry_cursor = await db.execute(
                    f"""
                    SELECT id, source_memory_id, content, metadata
                    FROM graph_entries
                    WHERE source_memory_id IN ({placeholders})
                    ORDER BY source_memory_id, id
                    """,
                    memory_ids,
                )
                rows = await entry_cursor.fetchall()

                grouped: dict[int, list[tuple[int, str, dict[str, Any]]]] = {}
                for entry_id, source_memory_id, content, metadata in rows:
                    grouped.setdefault(int(source_memory_id), []).append(
                        (int(entry_id), str(content or ""), safe_json_dict(metadata))
                    )
                yield [
                    (
                        source_memory_id,
                        entries[0][0],
                        [(content, metadata) for _, content, metadata in entries],
                    )
                    for source_memory_id, entries in grouped.items()
                    if entries
                ]
                last_memory_id = memory_ids[-1]

    @staticmethod
    def _build_document_policy_filter(
        interaction_type: str | tuple[str, ...] | None,
        source_session_id: str | None,
        excluded_session_ids: tuple[str, ...] | None,
    ) -> tuple[str | None, list[Any], bool]:
        """Build EXISTS filter against canonical documents table.

        Returns ``(sql_clause_or_none, params, impossible)``.
        """
        allowed_types = normalize_interaction_types(interaction_type)
        if allowed_types is not None and not allowed_types:
            return None, [], True
        if (
            allowed_types is None
            and source_session_id is None
            and not excluded_session_ids
        ):
            return None, [], False
        subclauses = ["d.id = ge.source_memory_id", "json_valid(d.metadata)"]
        subparams: list[Any] = []
        if allowed_types is not None:
            if set(allowed_types).issubset({"group_chat", "unknown"}):
                subclauses.append(
                    "COALESCE(json_extract(d.metadata, '$.memory_visibility'), '') != 'private'"
                )
            if len(allowed_types) == 1:
                subclauses.append(
                    "COALESCE(json_extract(d.metadata, '$.interaction_type'), 'unknown') = ?"
                )
                subparams.append(allowed_types[0])
            else:
                placeholders = ",".join("?" for _ in allowed_types)
                subclauses.append(
                    f"COALESCE(json_extract(d.metadata, '$.interaction_type'), 'unknown') IN ({placeholders})"
                )
                subparams.extend(allowed_types)
        elif source_session_id is not None:
            subclauses.append(
                "COALESCE(json_extract(d.metadata, '$.memory_visibility'), '') != 'private'"
            )
        if source_session_id is not None:
            subclauses.append(
                "COALESCE(json_extract(d.metadata, '$.source_session_id'), json_extract(d.metadata, '$.session_id'), '') = ?"
            )
            subparams.append(source_session_id)
        if excluded_session_ids:
            excl = tuple(excluded_session_ids)
            placeholders = ",".join("?" for _ in excl)
            subclauses.append(
                f"COALESCE(json_extract(d.metadata, '$.session_id'), '') NOT IN ({placeholders})"
            )
            subclauses.append(
                f"COALESCE(json_extract(d.metadata, '$.source_session_id'), '') NOT IN ({placeholders})"
            )
            subparams.extend(excl)
            subparams.extend(excl)
        return (
            f"EXISTS (SELECT 1 FROM documents d WHERE {' AND '.join(subclauses)})",
            subparams,
            False,
        )

    async def search_entries_by_bm25(
        self,
        fts_query: str,
        limit: int,
        session_id: str | None = None,
        persona_id: str | None = None,
        source_platform: str | None = None,
        interaction_type: str | tuple[str, ...] | None = None,
        source_session_id: str | None = None,
        excluded_session_ids: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Search graph entries through the FTS table."""
        filters: list[str] = []
        params: list[Any] = [fts_query]
        if session_id is not None:
            filters.append("ge.session_id = ?")
            params.append(session_id)
        if persona_id is not None:
            filters.append("ge.persona_id = ?")
            params.append(persona_id)
        if source_platform:
            prefix = source_platform.casefold() + ":groupmessage:"
            filters.append("substr(lower(ge.session_id), 1, length(?)) = ?")
            params.extend([prefix, prefix])
        if excluded_session_ids:
            excl = tuple(excluded_session_ids)
            placeholders = ",".join("?" for _ in excl)
            filters.append(f"COALESCE(ge.session_id, '') NOT IN ({placeholders})")
            params.extend(excl)
        doc_filter, doc_params, impossible = self._build_document_policy_filter(
            interaction_type, source_session_id, excluded_session_ids
        )
        if impossible:
            return []
        if doc_filter:
            filters.append(doc_filter)
            params.extend(doc_params)

        where_clause = f"AND {' AND '.join(filters)}" if filters else ""

        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            has_docs = await self._documents_table_exists(db)
            doc_join = (
                "LEFT JOIN documents d_status ON d_status.id = ge.source_memory_id"
                if has_docs
                else ""
            )
            if has_docs:
                filters.append(
                    "(d_status.id IS NULL OR NOT json_valid(d_status.metadata) "
                    "OR COALESCE(json_extract(d_status.metadata, '$.status'), 'active') = 'active')"
                )
            where_clause = f"AND {' AND '.join(filters)}" if filters else ""
            try:
                cursor = await db.execute(
                    f"""
                    SELECT ge.id, ge.source_memory_id, ge.content, ge.metadata,
                           ge.entry_type, ge.relation_type, ge.session_id, ge.persona_id,
                           bm25(livingmemory_graph_entries_fts) AS score
                    FROM livingmemory_graph_entries_fts
                    JOIN graph_entries ge ON ge.id = livingmemory_graph_entries_fts.entry_id
                    {doc_join}
                    WHERE livingmemory_graph_entries_fts MATCH ? {where_clause}
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (*params, limit),
                )
                rows = await cursor.fetchall()
            except Exception as e:
                logger.warning(f"[GraphStore] FTS 检索失败，已跳过图关键词路: {e}")
                rows = []

        if not rows:
            return []

        scores = [float(row["score"]) for row in rows]
        max_score = max(scores)
        min_score = min(scores)
        score_range = max_score - min_score
        hits: list[dict[str, Any]] = []
        for row in rows:
            normalized = (
                1.0
                if score_range == 0
                else (max_score - float(row["score"])) / score_range
            )
            metadata = safe_json_dict(row["metadata"])
            hits.append(
                {
                    "entry_id": int(row["id"]),
                    "source_memory_id": int(row["source_memory_id"]),
                    "content": row["content"],
                    "metadata": metadata,
                    "entry_type": row["entry_type"],
                    "relation_type": row["relation_type"],
                    "score": normalized,
                }
            )
        return hits

    @staticmethod
    def _prefix_range_bounds(token: str) -> tuple[str, str]:
        """Compute an index-friendly ``[start, end)`` range on ``canonical_value``."""
        lower = token.lower()
        return lower, lower[:-1] + chr(ord(lower[-1]) + 1)

    async def search_nodes_by_tokens(
        self, tokens: list[str], limit: int = 20
    ) -> list[dict[str, Any]]:
        """Find graph nodes whose canonical values overlap query tokens.

        Separates trigram-FTS5 lookups (``>=3`` chars) from short-token lookups
        (prefix range scan on ``idx_graph_nodes_canonical`` first, falling back
        to a covering-index ``LIKE`` probe only when needed), then validates
        active-document status on the bounded candidate set with short-circuit
        ``EXISTS`` instead of scanning all entries of hub nodes.
        """
        normalized_tokens = list(dict.fromkeys(str(token).strip() for token in tokens))
        normalized_tokens = [token for token in normalized_tokens if token]
        if not normalized_tokens:
            return []

        limit = max(1, int(limit))
        cand_limit = max(limit * _EXPANSION_OVERFETCH, 48)
        ownership, ownership_params = adapter_sql("ge.metadata")
        rows_by_id: dict[int, aiosqlite.Row] = {}

        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            has_docs = await self._documents_table_exists(db)

            for token in normalized_tokens:
                if (
                    self._node_fts_available
                    and len(token) >= 3
                    and "%" not in token
                    and "_" not in token
                ):
                    cursor = await db.execute(
                        """
                        SELECT gn.id, gn.node_key, gn.node_type, gn.node_value,
                               gn.canonical_value, gn.metadata
                        FROM livingmemory_graph_nodes_fts f
                        JOIN graph_nodes gn ON gn.id = f.rowid
                        WHERE f.canonical_value LIKE ?
                        ORDER BY LENGTH(gn.canonical_value) ASC
                        LIMIT ?
                        """,
                        (f"%{token}%", cand_limit),
                    )
                    for row in await cursor.fetchall():
                        rows_by_id.setdefault(int(row["id"]), row)
                else:
                    lower_bound, upper_bound = self._prefix_range_bounds(token)
                    prefix_cur = await db.execute(
                        """
                        SELECT id, node_key, node_type, node_value,
                               canonical_value, metadata
                        FROM graph_nodes
                        WHERE canonical_value >= ? AND canonical_value < ?
                        ORDER BY LENGTH(canonical_value) ASC
                        LIMIT ?
                        """,
                        (lower_bound, upper_bound, cand_limit),
                    )
                    prefix_rows = await prefix_cur.fetchall()
                    for row in prefix_rows:
                        rows_by_id.setdefault(int(row["id"]), row)

                    if len(prefix_rows) < limit:
                        escaped = (
                            token.lower()
                            .replace("\\", "\\\\")
                            .replace("%", "\\%")
                            .replace("_", "\\_")
                        )
                        sub_cur = await db.execute(
                            """
                            SELECT id FROM graph_nodes
                            WHERE canonical_value LIKE ? ESCAPE '\\'
                            ORDER BY LENGTH(canonical_value) ASC
                            LIMIT ?
                            """,
                            (f"%{escaped}%", cand_limit),
                        )
                        sub_ids = [
                            int(r[0])
                            for r in await sub_cur.fetchall()
                            if int(r[0]) not in rows_by_id
                        ]
                        if sub_ids:
                            ph = ",".join("?" * len(sub_ids))
                            full_cur = await db.execute(
                                f"""
                                SELECT id, node_key, node_type, node_value,
                                       canonical_value, metadata
                                FROM graph_nodes
                                WHERE id IN ({ph})
                                """,
                                sub_ids,
                            )
                            for row in await full_cur.fetchall():
                                rows_by_id.setdefault(int(row["id"]), row)

            if not rows_by_id:
                return []

            ranked_candidates = sorted(
                rows_by_id.values(),
                key=lambda row: (len(str(row["canonical_value"])), int(row["id"])),
            )[:cand_limit]

            if ownership_params or has_docs:
                cand_ids = [int(row["id"]) for row in ranked_candidates]
                cand_ph = ",".join("?" * len(cand_ids))
                filter_clauses: list[str] = [f"gn.id IN ({cand_ph})"]
                filter_params: list[Any] = list(cand_ids)
                if ownership_params:
                    filter_clauses.append(
                        "EXISTS ("
                        "SELECT 1 FROM graph_entry_nodes gen "
                        "JOIN graph_entries ge ON ge.id = gen.entry_id "
                        f"WHERE gen.node_id = gn.id AND {ownership}"
                        ")"
                    )
                    filter_params.extend(ownership_params)
                if has_docs:
                    # Short-circuit EXISTS: keep node if it has at least one active
                    # (or host-doc-less) entry, or has no entry links at all.
                    filter_clauses.append(
                        "("
                        "EXISTS ("
                        "SELECT 1 FROM graph_entry_nodes gen "
                        "JOIN graph_entries ge ON ge.id = gen.entry_id "
                        "LEFT JOIN documents d_status ON d_status.id = ge.source_memory_id "
                        "WHERE gen.node_id = gn.id "
                        "AND (d_status.id IS NULL OR NOT json_valid(d_status.metadata) "
                        "OR COALESCE(json_extract(d_status.metadata, '$.status'), 'active') = 'active')"
                        ") "
                        "OR NOT EXISTS ("
                        "SELECT 1 FROM graph_entry_nodes gen WHERE gen.node_id = gn.id"
                        ")"
                        ")"
                    )
                valid_cur = await db.execute(
                    f"SELECT gn.id FROM graph_nodes gn WHERE {' AND '.join(filter_clauses)}",
                    filter_params,
                )
                valid_ids = {int(row[0]) for row in await valid_cur.fetchall()}
                ranked_candidates = [
                    row for row in ranked_candidates if int(row["id"]) in valid_ids
                ]

        rows = ranked_candidates[:limit]
        return [
            {
                "id": int(row["id"]),
                "node_key": row["node_key"],
                "node_type": row["node_type"],
                "node_value": row["node_value"],
                "canonical_value": row["canonical_value"],
                "metadata": safe_json_dict(row["metadata"]),
            }
            for row in rows
        ]

    async def get_entries_for_node_ids(
        self,
        node_ids: list[int],
        limit: int,
        session_id: str | None = None,
        persona_id: str | None = None,
        source_platform: str | None = None,
        interaction_type: str | tuple[str, ...] | None = None,
        source_session_id: str | None = None,
        excluded_session_ids: tuple[str, ...] | None = None,
        *,
        max_entries_per_node: int = DEFAULT_MAX_ENTRIES_PER_NODE,
        hub_degree_threshold: int = DEFAULT_HUB_DEGREE_THRESHOLD,
        hub_canonical_values: frozenset[str] | set[str] | tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Expand one hop from matched nodes to their linked entries with per-node caps."""
        if not node_ids:
            return []

        unique_node_ids = sorted({int(nid) for nid in node_ids})
        entry_cap = max(1, int(max_entries_per_node))
        hub_canonicals = _normalize_hub_canonicals(hub_canonical_values)

        base_filters: list[str] = []
        base_params: list[Any] = []

        if session_id is not None:
            base_filters.append("ge.session_id = ?")
            base_params.append(session_id)
        if persona_id is not None:
            base_filters.append("ge.persona_id = ?")
            base_params.append(persona_id)
        if source_platform:
            prefix = source_platform.casefold() + ":groupmessage:"
            base_filters.append("substr(lower(ge.session_id), 1, length(?)) = ?")
            base_params.extend([prefix, prefix])
        if excluded_session_ids:
            excl = tuple(excluded_session_ids)
            excl_placeholders = ",".join("?" for _ in excl)
            base_filters.append(
                f"COALESCE(ge.session_id, '') NOT IN ({excl_placeholders})"
            )
            base_params.extend(excl)
        doc_filter, doc_params, impossible = self._build_document_policy_filter(
            interaction_type, source_session_id, excluded_session_ids
        )
        if impossible:
            return []
        if doc_filter:
            base_filters.append(doc_filter)
            base_params.extend(doc_params)

        aggregated_rows: dict[int, dict[str, Any]] = {}
        linked_by_entry: dict[int, set[int]] = {}

        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            has_docs = await self._documents_table_exists(db)
            doc_join = (
                "LEFT JOIN documents d_status ON d_status.id = ge.source_memory_id"
                if has_docs
                else ""
            )
            filters = list(base_filters)
            if has_docs:
                filters.append(
                    "(d_status.id IS NULL OR NOT json_valid(d_status.metadata) "
                    "OR COALESCE(json_extract(d_status.metadata, '$.status'), 'active') = 'active')"
                )
            where_clause = f"AND {' AND '.join(filters)}" if filters else ""

            degrees, ultra_hub_ids = await self._inspect_nodes_for_expansion(
                db,
                unique_node_ids,
                hub_degree_threshold=hub_degree_threshold,
                hub_canonical_values=hub_canonicals,
            )
            non_hub_ids = [nid for nid in unique_node_ids if nid not in ultra_hub_ids]
            all_ultra_hubs = not non_hub_ids
            expand_ids = non_hub_ids if non_hub_ids else unique_node_ids
            per_node_limit = (
                min(entry_cap, max(1, limit) * _EXPANSION_OVERFETCH)
                if all_ultra_hubs
                else entry_cap
            )
            factors = await self._node_hub_factors(
                db,
                expand_ids,
                degrees=degrees,
                hub_degree_threshold=hub_degree_threshold,
            )
            if all_ultra_hubs:
                factors = {nid: factor * 0.1 for nid, factor in factors.items()}

            sql = f"""
                SELECT ge.id, ge.source_memory_id, ge.content, ge.metadata,
                       ge.entry_type, ge.relation_type
                FROM graph_entry_nodes gen
                JOIN graph_entries ge ON ge.id = gen.entry_id
                {doc_join}
                WHERE gen.node_id = ? {where_clause}
                ORDER BY ge.id DESC
                LIMIT ?
            """
            for nid in expand_ids:
                cursor = await db.execute(sql, (nid, *base_params, per_node_limit))
                for row in await cursor.fetchall():
                    entry_id = int(row["id"])
                    if entry_id not in aggregated_rows:
                        aggregated_rows[entry_id] = {
                            "entry_id": entry_id,
                            "source_memory_id": int(row["source_memory_id"]),
                            "content": row["content"],
                            "metadata": safe_json_dict(row["metadata"]),
                            "entry_type": row["entry_type"],
                            "relation_type": row["relation_type"],
                        }
                    linked_by_entry.setdefault(entry_id, set()).add(nid)

        hits: list[dict[str, Any]] = []
        for entry_id, payload in aggregated_rows.items():
            linked_node_ids = linked_by_entry.get(entry_id, set())
            hit_count = len(linked_node_ids)
            penalty = max(
                (factors.get(node_id, 1.0) for node_id in linked_node_ids),
                default=1.0,
            )
            base_score = min(1.0, 0.35 + 0.15 * hit_count)
            hits.append(
                {
                    **payload,
                    "score": min(1.0, base_score * penalty),
                    "hit_count": hit_count,
                    "hub_penalty": round(penalty, 4),
                }
            )
        hits.sort(key=lambda hit: (hit["score"], hit["entry_id"]), reverse=True)
        return hits[: max(1, limit)]

    async def get_neighbor_node_ids(
        self,
        node_ids: list[int],
        limit: int,
        *,
        max_edges_per_node: int = DEFAULT_MAX_EDGES_PER_NODE,
        hub_degree_threshold: int = DEFAULT_HUB_DEGREE_THRESHOLD,
        hub_canonical_values: frozenset[str] | set[str] | tuple[str, ...] | None = None,
    ) -> list[int]:
        """Return graph nodes adjacent to ``node_ids`` through active edges.

        Skips global ultra-hub seed and neighbor nodes (matching
        ``hub_canonical_values`` or having active degree ``> hub_degree_threshold``)
        and caps each seed node's edge expansion to the top ``max_edges_per_node``
        active edges ordered by ``weight DESC, updated_at DESC``.
        """
        if not node_ids:
            return []

        normalized_ids = sorted({int(item) for item in node_ids})
        limit = max(1, min(int(limit), 500))
        edge_cap = max(1, int(max_edges_per_node))
        hub_canonicals = _normalize_hub_canonicals(hub_canonical_values)

        ownership, ownership_params = adapter_sql("metadata")
        owner_filter = (
            f"AND source_memory_id IN (SELECT source_memory_id FROM graph_entries WHERE {ownership})"
            if ownership_params
            else ""
        )
        seed_set = set(normalized_ids)
        seed_placeholders = ",".join("?" * len(normalized_ids))

        async with self._read_connect() as db:
            _, ultra_hub_seeds = await self._inspect_nodes_for_expansion(
                db,
                normalized_ids,
                hub_degree_threshold=hub_degree_threshold,
                hub_canonical_values=hub_canonicals,
            )
            expand_seed_ids = [
                nid for nid in normalized_ids if nid not in ultra_hub_seeds
            ]
            if not expand_seed_ids:
                return []

            neighbor_totals: dict[int, float] = {}
            per_seed_sql = f"""
                SELECT neighbor_id, edge_weight
                FROM (
                    SELECT target_node_id AS neighbor_id,
                           weight AS edge_weight,
                           updated_at AS edge_updated_at
                    FROM graph_edges
                    WHERE source_node_id = ?
                      AND status = 'active' {owner_filter}
                    UNION ALL
                    SELECT source_node_id AS neighbor_id,
                           weight AS edge_weight,
                           updated_at AS edge_updated_at
                    FROM graph_edges
                    WHERE target_node_id = ?
                      AND status = 'active' {owner_filter}
                )
                WHERE neighbor_id NOT IN ({seed_placeholders})
                ORDER BY edge_weight DESC, edge_updated_at DESC
                LIMIT ?
            """
            for seed_id in expand_seed_ids:
                cursor = await db.execute(
                    per_seed_sql,
                    (
                        seed_id,
                        *ownership_params,
                        seed_id,
                        *ownership_params,
                        *normalized_ids,
                        edge_cap,
                    ),
                )
                for row in await cursor.fetchall():
                    nid = int(row[0])
                    if nid in seed_set:
                        continue
                    neighbor_totals[nid] = neighbor_totals.get(nid, 0.0) + float(
                        row[1] or 0.0
                    )

            if not neighbor_totals:
                return []

            top_candidates = sorted(
                neighbor_totals.items(),
                key=lambda item: (-item[1], item[0]),
            )[: max(1, limit) * _EXPANSION_OVERFETCH]
            candidate_ids = [nid for nid, _ in top_candidates]

            (
                neighbor_degrees,
                ultra_hub_neighbors,
            ) = await self._inspect_nodes_for_expansion(
                db,
                candidate_ids,
                hub_degree_threshold=hub_degree_threshold,
                hub_canonical_values=hub_canonicals,
            )
            surviving = [
                (nid, weight)
                for nid, weight in top_candidates
                if nid not in ultra_hub_neighbors
            ]
            if not surviving:
                return []
            factors = await self._node_hub_factors(
                db,
                [nid for nid, _ in surviving],
                degrees=neighbor_degrees,
                hub_degree_threshold=hub_degree_threshold,
            )

        # 按“边权 × hub 惩罚”重排：邻居本身是 hub 时扩展噪声大，
        # 让更具体的邻居优先进入 limit，避免扩展名额被 hub 占满。
        ranked = sorted(
            ((weight * factors.get(nid, 1.0), nid) for nid, weight in surviving),
            key=lambda item: (-item[0], item[1]),
        )
        return [neighbor_id for _, neighbor_id in ranked[: max(1, limit)]]

    async def get_memory_entry_stats(self) -> dict[str, int]:
        """Return graph storage counts for status reporting."""
        ownership, ownership_params = adapter_sql("ge.metadata")
        if ownership_params:
            async with self._read_connect() as db:
                entries = await (
                    await db.execute(
                        f"SELECT COUNT(*) FROM graph_entries ge WHERE {ownership}",
                        ownership_params,
                    )
                ).fetchone()
                nodes = await (
                    await db.execute(
                        f"SELECT COUNT(DISTINCT gen.node_id) FROM graph_entry_nodes gen JOIN graph_entries ge ON ge.id=gen.entry_id WHERE {ownership}",
                        ownership_params,
                    )
                ).fetchone()
                edges = await (
                    await db.execute(
                        f"SELECT COUNT(DISTINCT ge.edge_id) FROM graph_entries ge WHERE {ownership}",
                        ownership_params,
                    )
                ).fetchone()
            return {
                "graph_nodes": nodes[0],
                "graph_edges": edges[0],
                "graph_entries": entries[0],
            }
        async with self._read_connect() as db:
            node_cursor = await db.execute("SELECT COUNT(*) FROM graph_nodes")
            edge_cursor = await db.execute("SELECT COUNT(*) FROM graph_edges")
            entry_cursor = await db.execute("SELECT COUNT(*) FROM graph_entries")
            node_count_row = await node_cursor.fetchone()
            edge_count_row = await edge_cursor.fetchone()
            entry_count_row = await entry_cursor.fetchone()
        return {
            "graph_nodes": int(node_count_row[0]) if node_count_row else 0,
            "graph_edges": int(edge_count_row[0]) if edge_count_row else 0,
            "graph_entries": int(entry_count_row[0]) if entry_count_row else 0,
        }

    # ==================== 图快照 ====================

    async def get_subgraph_for_memories(
        self,
        memory_ids: list[int],
        limit_entries: int = 36,
        limit_nodes: int = 48,
        limit_edges: int = 72,
    ) -> dict[str, Any]:
        """Return a compact graph snapshot for the provided memory identifiers."""
        normalized_memory_ids = self._normalize_snapshot_ids(memory_ids)
        if not normalized_memory_ids:
            return {"nodes": [], "edges": [], "entries": [], "memories": []}

        limit_entries = max(1, min(limit_entries, 400))
        limit_nodes = max(1, min(limit_nodes, 200))
        limit_edges = max(1, min(limit_edges, 400))

        entry_rows, node_rows, edge_rows = await self._read_snapshot_rows(
            normalized_memory_ids, limit_entries, limit_edges
        )
        if not entry_rows:
            return {"nodes": [], "edges": [], "entries": [], "memories": []}

        node_map, entries, edges, memory_base = self._build_snapshot_graph(
            node_rows, entry_rows, edge_rows
        )
        node_map, entries, edges, nodes_were_limited = self._limit_snapshot_nodes(
            node_map, entries, edges, limit_nodes
        )
        memories = self._build_snapshot_memories(
            memory_base, entries, edges, nodes_were_limited
        )

        nodes = sorted(
            node_map.values(),
            key=lambda item: (
                -safe_float(item.get("weight"), 0.0),
                -int(item.get("entry_count", 0)),
                -int(item.get("degree", 0)),
                str(item.get("label", "")),
            ),
        )
        memories.sort(
            key=lambda item: (
                -int(item.get("entry_count", 0)),
                -int(item.get("node_count", 0)),
                -int(item.get("edge_count", 0)),
                -safe_float(item.get("importance"), 0.0),
            )
        )

        return {
            "nodes": nodes,
            "edges": edges,
            "entries": entries,
            "memories": memories,
        }

    @staticmethod
    def _normalize_snapshot_ids(memory_ids: list[int]) -> list[int]:
        """去重并转成整数，非法 ID 直接跳过。"""
        normalized_memory_ids: list[int] = []
        seen_memory_ids: set[int] = set()
        for memory_id in memory_ids:
            try:
                normalized = int(memory_id)
            except (TypeError, ValueError):
                continue
            if normalized in seen_memory_ids:
                continue
            seen_memory_ids.add(normalized)
            normalized_memory_ids.append(normalized)
        return normalized_memory_ids

    async def _read_snapshot_rows(
        self,
        normalized_memory_ids: list[int],
        limit_entries: int,
        limit_edges: int,
    ) -> tuple[list[aiosqlite.Row], list[aiosqlite.Row], list[aiosqlite.Row]]:
        """一次连接内读取 entry / node / edge 三批快照行。"""
        ownership, ownership_params = adapter_sql("metadata")
        memory_placeholders = ",".join("?" * len(normalized_memory_ids))
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            entry_cursor = await db.execute(
                f"""
                SELECT id, source_memory_id, session_id, persona_id,
                       entry_type, relation_type, content, metadata, edge_id
                FROM graph_entries
                WHERE source_memory_id IN ({memory_placeholders}) AND {ownership}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*normalized_memory_ids, *ownership_params, limit_entries),
            )
            entry_rows = await entry_cursor.fetchall()

            if not entry_rows:
                return [], [], []

            entry_ids = [int(row["id"]) for row in entry_rows]
            entry_placeholders = ",".join("?" * len(entry_ids))
            node_cursor = await db.execute(
                f"""
                SELECT gen.entry_id,
                       gn.id AS node_id,
                       gn.node_key,
                       gn.node_type,
                       gn.node_value,
                       gn.canonical_value,
                       gn.metadata
                FROM graph_entry_nodes gen
                JOIN graph_nodes gn ON gn.id = gen.node_id
                WHERE gen.entry_id IN ({entry_placeholders})
                ORDER BY gn.id ASC
                """,
                tuple(entry_ids),
            )
            node_rows = await node_cursor.fetchall()

            node_ids = sorted({int(row["node_id"]) for row in node_rows})
            edge_rows: list[aiosqlite.Row] = []
            if node_ids:
                node_placeholders = ",".join("?" * len(node_ids))
                edge_cursor = await db.execute(
                    f"""
                    SELECT id, edge_key, source_node_id, target_node_id,
                           relation_type, source_memory_id, weight,
                           confidence, status, metadata
                    FROM graph_edges
                    WHERE source_memory_id IN ({memory_placeholders})
                      AND source_node_id IN ({node_placeholders})
                      AND target_node_id IN ({node_placeholders})
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (
                        *normalized_memory_ids,
                        *node_ids,
                        *node_ids,
                        limit_edges,
                    ),
                )
                edge_rows = await edge_cursor.fetchall()

        return entry_rows, node_rows, edge_rows

    @staticmethod
    def _build_snapshot_graph(
        node_rows: list[aiosqlite.Row],
        entry_rows: list[aiosqlite.Row],
        edge_rows: list[aiosqlite.Row],
    ) -> tuple[
        dict[int, dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        dict[int, dict[str, Any]],
    ]:
        """把快照行组装成节点/条目/边和按记忆聚合的基础视图。"""
        entry_node_map: dict[int, list[int]] = {}
        node_map: dict[int, dict[str, Any]] = {}
        memory_base: dict[int, dict[str, Any]] = {}

        for row in node_rows:
            entry_id = int(row["entry_id"])
            node_id = int(row["node_id"])
            entry_node_map.setdefault(entry_id, []).append(node_id)
            if node_id not in node_map:
                node_map[node_id] = {
                    "id": node_id,
                    "key": row["node_key"],
                    "type": row["node_type"],
                    "label": row["node_value"],
                    "canonical_value": row["canonical_value"],
                    "metadata": safe_json_dict(row["metadata"]),
                    "entry_count": 0,
                    "memory_count": 0,
                    "degree": 0,
                    "weight": 0.0,
                    "_memory_ids": set(),
                }

        entries: list[dict[str, Any]] = []
        for row in entry_rows:
            entry_id = int(row["id"])
            memory_id = int(row["source_memory_id"])
            metadata = safe_json_dict(row["metadata"])
            node_ids_for_entry = list(dict.fromkeys(entry_node_map.get(entry_id, [])))

            entries.append(
                {
                    "id": entry_id,
                    "memory_id": memory_id,
                    "entry_type": row["entry_type"],
                    "relation_type": row["relation_type"],
                    "content": row["content"],
                    "metadata": metadata,
                    "session_id": row["session_id"],
                    "persona_id": row["persona_id"],
                    "edge_id": int(row["edge_id"]) if row["edge_id"] else None,
                    "node_ids": node_ids_for_entry,
                }
            )

            base = memory_base.setdefault(
                memory_id,
                {
                    "memory_id": memory_id,
                    "summary": metadata.get("canonical_summary") or row["content"],
                    "session_id": metadata.get("session_id") or row["session_id"],
                    "persona_id": metadata.get("persona_id") or row["persona_id"],
                    "importance": safe_float(metadata.get("importance"), 0.0),
                    "entry_count": 0,
                    "edge_count": 0,
                    "node_ids": set(),
                    "entry_types": set(),
                },
            )
            base["entry_count"] += 1
            base["entry_types"].add(row["entry_type"])
            base["node_ids"].update(node_ids_for_entry)

            for node_id in node_ids_for_entry:
                node = node_map.get(node_id)
                if node is None:
                    continue
                node["entry_count"] += 1
                node["_memory_ids"].add(memory_id)

        edges: list[dict[str, Any]] = []
        for row in edge_rows:
            source_node_id = int(row["source_node_id"])
            target_node_id = int(row["target_node_id"])
            edge = {
                "id": int(row["id"]),
                "key": row["edge_key"],
                "source": source_node_id,
                "target": target_node_id,
                "relation_type": row["relation_type"],
                "memory_id": int(row["source_memory_id"]),
                "weight": float(row["weight"]),
                "confidence": float(row["confidence"]),
                "status": row["status"],
                "metadata": safe_json_dict(row["metadata"]),
            }
            edges.append(edge)

            if source_node_id in node_map:
                node_map[source_node_id]["degree"] += 1
            if target_node_id in node_map:
                node_map[target_node_id]["degree"] += 1
            if edge["memory_id"] in memory_base:
                memory_base[edge["memory_id"]]["edge_count"] += 1

        for node in node_map.values():
            memory_ids_for_node = node.pop("_memory_ids", set())
            node["memory_count"] = len(memory_ids_for_node)
            node["weight"] = round(
                node["entry_count"]
                + node["memory_count"] * 0.75
                + node["degree"] * 0.35,
                4,
            )

        return node_map, entries, edges, memory_base

    @staticmethod
    def _limit_snapshot_nodes(
        node_map: dict[int, dict[str, Any]],
        entries: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        limit_nodes: int,
    ) -> tuple[
        dict[int, dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        bool,
    ]:
        """节点数超限时按权重截断，并同步裁掉条目与边。"""
        nodes_were_limited = len(node_map) > limit_nodes
        if not nodes_were_limited:
            return node_map, entries, edges, False

        ranked_nodes = sorted(
            node_map.values(),
            key=lambda item: (
                -safe_float(item.get("weight"), 0.0),
                -int(item.get("entry_count", 0)),
                -int(item.get("degree", 0)),
                str(item.get("label", "")),
            ),
        )
        allowed_node_ids = {node["id"] for node in ranked_nodes[:limit_nodes]}
        node_map = {
            node_id: node
            for node_id, node in node_map.items()
            if node_id in allowed_node_ids
        }
        edges = [
            edge
            for edge in edges
            if edge["source"] in allowed_node_ids and edge["target"] in allowed_node_ids
        ]
        filtered_entries: list[dict[str, Any]] = []
        for entry in entries:
            entry["node_ids"] = [
                node_id for node_id in entry["node_ids"] if node_id in allowed_node_ids
            ]
            if entry["node_ids"] or entry["entry_type"] == "summary":
                filtered_entries.append(entry)
        return node_map, filtered_entries, edges, True

    @staticmethod
    def _build_snapshot_memories(
        memory_base: dict[int, dict[str, Any]],
        entries: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        nodes_were_limited: bool,
    ) -> list[dict[str, Any]]:
        """按（可选的）截断后条目/边重建记忆视图。"""
        memory_view: dict[int, dict[str, Any]] = {}
        for memory_id, base in memory_base.items():
            memory_view[memory_id] = {
                "memory_id": memory_id,
                "summary": base["summary"],
                "session_id": base["session_id"],
                "persona_id": base["persona_id"],
                "importance": base["importance"],
                "entry_count": base["entry_count"],
                "edge_count": base["edge_count"],
                "node_ids": set(base["node_ids"]),
                "entry_types": set(base["entry_types"]),
            }

        if nodes_were_limited:
            filtered_memory_map = {
                memory_id: {
                    **base,
                    "entry_count": 0,
                    "edge_count": 0,
                    "node_ids": set(),
                    "entry_types": set(),
                }
                for memory_id, base in memory_view.items()
            }
            for entry in entries:
                memory = filtered_memory_map.get(entry["memory_id"])
                if memory is None:
                    continue
                memory["entry_count"] += 1
                memory["node_ids"].update(entry["node_ids"])
                memory["entry_types"].add(entry["entry_type"])
            for edge in edges:
                memory = filtered_memory_map.get(edge["memory_id"])
                if memory is not None:
                    memory["edge_count"] += 1
        else:
            filtered_memory_map = memory_view

        memories: list[dict[str, Any]] = []
        for memory in filtered_memory_map.values():
            if memory["entry_count"] == 0 and memory["edge_count"] == 0:
                continue
            node_ids_for_memory = memory.pop("node_ids")
            entry_types = memory.pop("entry_types")
            memory["node_count"] = len(node_ids_for_memory)
            memory["entry_types"] = sorted(entry_types)
            memories.append(memory)
        return memories

    async def get_graph_snapshot(
        self,
        session_id: str | None = None,
        persona_id: str | None = None,
        limit_memories: int = 12,
        limit_entries: int = 36,
        limit_nodes: int = 48,
        limit_edges: int = 72,
    ) -> dict[str, Any]:
        """Return a recent graph snapshot for overview screens."""
        memory_ids = await self.get_recent_memory_ids(
            limit=limit_memories,
            session_id=session_id,
            persona_id=persona_id,
        )
        return await self.get_subgraph_for_memories(
            memory_ids,
            limit_entries=limit_entries,
            limit_nodes=limit_nodes,
            limit_edges=limit_edges,
        )

    async def get_full_graph_snapshot(
        self,
        session_id: str | None = None,
        persona_id: str | None = None,
        max_nodes: int = 5000,
        max_edges: int = 20000,
        max_memories: int | None = None,
    ) -> dict[str, Any]:
        """Return the scoped graph and memory-node associations under hard caps.

        Archived memories are skipped when the shared database also holds the
        engine's ``documents`` table; graph-only databases keep every entry.

        Args:
            session_id: Optional session scope.
            persona_id: Optional persona scope.
            max_nodes: Maximum nodes kept, most active first.
            max_edges: Maximum active relations kept, heaviest first.
            max_memories: Maximum memories kept; defaults to ``max_nodes``.

        Returns:
            Nodes, relations and memories with their associated node IDs.
        """
        if max_memories is None:
            max_memories = max_nodes

        filters: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            filters.append("ge.session_id = ?")
            params.append(session_id)
        if persona_id is not None:
            filters.append("ge.persona_id = ?")
            params.append(persona_id)
        ownership, ownership_params = adapter_sql("ge.metadata")
        filters.append(ownership)
        params.extend(ownership_params)

        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            # Graph and documents share one SQLite file in the engine; standalone
            # graph stores (shadow stores, tests) never create the documents table.
            probe = await db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
            )
            documents_available = await probe.fetchone() is not None

            entry_where = f"WHERE {' AND '.join(filters)}"
            edge_conditions = [
                "EXISTS (SELECT 1 FROM graph_entries ge "
                "WHERE ge.source_memory_id = edge.source_memory_id "
                f"AND {' AND '.join(filters)})",
                "edge.status = 'active'",
            ]
            if documents_available:
                active_memory_exists = (
                    "EXISTS (SELECT 1 FROM documents d WHERE d.id = {} "
                    "AND COALESCE(json_extract(d.metadata, '$.status'), 'active') "
                    "= 'active')"
                )
                entry_where += (
                    f" AND {active_memory_exists.format('ge.source_memory_id')}"
                )
                edge_conditions.append(
                    active_memory_exists.format("edge.source_memory_id")
                )
            edge_where = " AND ".join(edge_conditions)

            node_cursor = await db.execute(
                f"""
                SELECT gn.id, gn.node_key, gn.node_type, gn.node_value,
                       gn.canonical_value, gn.metadata,
                       COUNT(ge.id) AS entry_count,
                       GROUP_CONCAT(DISTINCT ge.source_memory_id) AS memory_ids
                FROM graph_nodes gn
                JOIN graph_entry_nodes gen ON gen.node_id = gn.id
                JOIN graph_entries ge ON ge.id = gen.entry_id
                {entry_where}
                GROUP BY gn.id
                ORDER BY COUNT(ge.id) DESC, gn.id ASC
                LIMIT ?
                """,
                (*params, max_nodes),
            )
            node_rows = await node_cursor.fetchall()

            edge_cursor = await db.execute(
                f"""
                SELECT edge.id, edge.source_node_id, edge.target_node_id,
                       edge.relation_type, edge.source_memory_id, edge.weight,
                       edge.confidence
                FROM graph_edges edge
                WHERE {edge_where}
                ORDER BY edge.weight DESC, edge.id ASC
                LIMIT ?
                """,
                (*params, max_edges),
            )
            edge_rows = await edge_cursor.fetchall()

            node_map: dict[int, dict[str, Any]] = {}
            memory_node_ids: dict[int, list[int]] = {}
            for row in node_rows:
                node_id = int(row["id"])
                memory_ids = row["memory_ids"].split(",")
                node_map[node_id] = {
                    "id": node_id,
                    "key": row["node_key"],
                    "type": row["node_type"],
                    "label": row["node_value"],
                    "canonical_value": row["canonical_value"],
                    "metadata": safe_json_dict(row["metadata"]),
                    "entry_count": int(row["entry_count"] or 0),
                    "memory_count": len(memory_ids),
                    "degree": 0,
                    "weight": 0.0,
                }
                for memory_id in memory_ids:
                    memory_node_ids.setdefault(int(memory_id), []).append(node_id)

            edges: list[dict[str, Any]] = []
            for row in edge_rows:
                source = int(row["source_node_id"])
                target = int(row["target_node_id"])
                if source not in node_map or target not in node_map:
                    continue
                edges.append(
                    {
                        "id": int(row["id"]),
                        "source": source,
                        "target": target,
                        "relation_type": row["relation_type"],
                        "memory_id": int(row["source_memory_id"]),
                        "weight": float(row["weight"]),
                        "confidence": float(row["confidence"]),
                    }
                )
                node_map[source]["degree"] += 1
                node_map[target]["degree"] += 1

            referenced_memory_ids = set(memory_node_ids)
            referenced_memory_ids.update(edge["memory_id"] for edge in edges)
            memory_rows: list[Any] = []
            if referenced_memory_ids and max_memories > 0:
                sorted_ref_ids = sorted(referenced_memory_ids)
                batch_size = max(1, int(getattr(self, "_SQLITE_BATCH_SIZE", 500)))
                for start in range(0, len(sorted_ref_ids), batch_size):
                    remaining = max_memories - len(memory_rows)
                    if remaining <= 0:
                        break
                    chunk = sorted_ref_ids[start : start + batch_size]
                    placeholders = ",".join("?" for _ in chunk)
                    memory_cursor = await db.execute(
                        f"""
                        SELECT ge.source_memory_id, ge.session_id, ge.persona_id,
                               ge.content, ge.metadata
                        FROM graph_entries ge
                        JOIN (
                            SELECT ge.source_memory_id, MAX(ge.id) AS latest_entry_id
                            FROM graph_entries ge
                            {entry_where} AND ge.source_memory_id IN ({placeholders})
                            GROUP BY ge.source_memory_id
                        ) latest ON latest.latest_entry_id = ge.id
                        ORDER BY ge.source_memory_id ASC
                        LIMIT ?
                        """,
                        (*params, *chunk, remaining),
                    )
                    memory_rows.extend(await memory_cursor.fetchall())

        for node in node_map.values():
            node["weight"] = round(
                node["entry_count"]
                + node["memory_count"] * 0.75
                + node["degree"] * 0.35,
                4,
            )

        memories: list[dict[str, Any]] = []
        for row in memory_rows:
            memory_id = int(row["source_memory_id"])
            if memory_id not in referenced_memory_ids:
                continue
            if len(memories) >= max_memories:
                break
            metadata = safe_json_dict(row["metadata"])
            summary = str(metadata.get("canonical_summary") or row["content"] or "")[
                :500
            ]
            memories.append(
                {
                    "memory_id": memory_id,
                    "summary": summary,
                    "session_id": metadata.get("session_id") or row["session_id"],
                    "persona_id": metadata.get("persona_id") or row["persona_id"],
                    "importance": safe_float(metadata.get("importance"), 0.0),
                    "node_ids": sorted(
                        node_id
                        for node_id in memory_node_ids.get(memory_id, [])
                        if node_id in node_map
                    ),
                }
            )

        nodes = sorted(
            node_map.values(),
            key=lambda item: (
                -safe_float(item.get("weight"), 0.0),
                -int(item.get("degree", 0)),
                str(item.get("label", "")),
            ),
        )
        return {
            "nodes": nodes,
            "edges": edges,
            "entries": [],
            "memories": memories,
        }

    # ==================== 最近记忆 ====================

    async def get_recent_memory_ids(
        self,
        limit: int = 12,
        session_id: str | None = None,
        persona_id: str | None = None,
    ) -> list[int]:
        """Return recently updated memory identifiers represented in the graph."""
        limit = max(1, min(limit, 200))
        filters: list[str] = []
        params: list[Any] = []

        if session_id is not None:
            filters.append("session_id = ?")
            params.append(session_id)
        if persona_id is not None:
            filters.append("persona_id = ?")
            params.append(persona_id)
        ownership, ownership_params = adapter_sql("metadata")
        filters.append(ownership)
        params.extend(ownership_params)

        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"""
                SELECT source_memory_id, MAX(id) AS latest_entry_id
                FROM graph_entries
                {where_clause}
                GROUP BY source_memory_id
                ORDER BY latest_entry_id DESC
                LIMIT ?
                """,
                (*params, limit),
            )
            rows = await cursor.fetchall()

        return [int(row["source_memory_id"]) for row in rows]
