"""GraphStore 的写入方法集合。

宿主契约：``_connect`` / ``_now_iso`` / ``_to_json`` / ``_chunked`` 由
``GraphStore`` 提供。
"""

from __future__ import annotations

from collections.abc import Sequence

import aiosqlite

from ..core.models.graph_models import GraphEdge, GraphEntry, GraphNode
from .sqlite_write import path_write_lock, settle, write_transaction


class GraphStoreWriteMixin:
    """GraphStore 的写入方法集合。"""

    async def upsert_node(self, node: GraphNode) -> int:
        """Insert or update one graph node and return its identifier."""
        now = self._now_iso()
        async with write_transaction(self, foreign_keys=True) as db:
            return await self._upsert_node(db, node, now)

    async def upsert_nodes(self, nodes: list[GraphNode]) -> dict[str, int]:
        """Insert or update nodes in one transaction."""
        if not nodes:
            return {}

        now = self._now_iso()
        node_key_to_id: dict[str, int] = {}
        async with write_transaction(self, foreign_keys=True) as db:
            for node in nodes:
                node_key_to_id[node.node_key] = await self._upsert_node(db, node, now)
        return node_key_to_id

    async def _upsert_node(
        self,
        db: aiosqlite.Connection,
        node: GraphNode,
        now: str,
    ) -> int:
        cursor = await db.execute(
            """
            INSERT INTO graph_nodes(
                node_key, node_type, node_value, canonical_value,
                metadata, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_key) DO UPDATE SET
                node_value = excluded.node_value,
                metadata = excluded.metadata,
                updated_at = excluded.updated_at
            """,
            (
                node.node_key,
                node.node_type,
                node.value,
                node.canonical_value,
                self._to_json(node.metadata),
                now,
                now,
            ),
        )
        cursor = await db.execute(
            "SELECT id FROM graph_nodes WHERE node_key = ?",
            (node.node_key,),
        )
        row = await cursor.fetchone()
        return int(row[0])

    async def add_edge(
        self,
        edge: GraphEdge,
        node_key_to_id: dict[str, int],
    ) -> int:
        """Insert or update one graph edge and return its identifier.

        Uses semantic_edge_key for cross-memory merging:
        when the same semantic edge already exists (from a different memory),
        confidence is updated via EMA and weight accumulates evidence.
        """
        source_node_id = node_key_to_id[edge.source_key]
        target_node_id = node_key_to_id[edge.target_key]
        now = self._now_iso()
        async with write_transaction(self, foreign_keys=True) as db:
            return await self._add_edge(
                db,
                edge,
                source_node_id,
                target_node_id,
                now,
            )

    async def add_edges(
        self,
        edges: list[GraphEdge],
        node_key_to_id: dict[str, int],
    ) -> dict[str, int]:
        """Insert or update edges in one transaction."""
        if not edges:
            return {}

        now = self._now_iso()
        edge_key_to_id: dict[str, int] = {}
        async with write_transaction(self, foreign_keys=True) as db:
            for edge in edges:
                source_node_id = node_key_to_id.get(edge.source_key)
                target_node_id = node_key_to_id.get(edge.target_key)
                if source_node_id is None or target_node_id is None:
                    continue
                edge_key_to_id[edge.edge_key] = await self._add_edge(
                    db,
                    edge,
                    source_node_id,
                    target_node_id,
                    now,
                )
        return edge_key_to_id

    async def _add_edge(
        self,
        db: aiosqlite.Connection,
        edge: GraphEdge,
        source_node_id: int,
        target_node_id: int,
        now: str,
    ) -> int:
        # Exact key match first (same memory, same edge)
        cursor = await db.execute(
            "SELECT id FROM graph_edges WHERE edge_key = ?",
            (edge.edge_key,),
        )
        row = await cursor.fetchone()
        if row:
            await db.execute(
                """
                UPDATE graph_edges
                SET weight = ?, confidence = ?, status = ?, metadata = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    edge.weight,
                    edge.confidence,
                    edge.status,
                    self._to_json(edge.metadata),
                    now,
                    row[0],
                ),
            )
            return int(row[0])

        # Cross-memory semantic merge: find same relation between same nodes.
        semantic_cursor = await db.execute(
            """
            SELECT id, confidence, weight FROM graph_edges
            WHERE source_node_id = ? AND target_node_id = ?
              AND relation_type = ?
            ORDER BY id ASC LIMIT 1
            """,
            (source_node_id, target_node_id, edge.relation_type),
        )
        semantic_row = await semantic_cursor.fetchone()

        if semantic_row:
            existing_id = int(semantic_row[0])
            old_conf = float(semantic_row[1] or 0.8)
            old_weight = float(semantic_row[2] or 1.0)
            merged_confidence = old_conf * 0.7 + edge.confidence * 0.3
            merged_weight = old_weight + edge.weight * 0.15
            await db.execute(
                """
                UPDATE graph_edges
                SET confidence = ?, weight = ?, updated_at = ?
                WHERE id = ?
                """,
                (merged_confidence, merged_weight, now, existing_id),
            )
            return existing_id

        cursor = await db.execute(
            """
            INSERT INTO graph_edges(
                edge_key, source_node_id, target_node_id, relation_type,
                source_memory_id, weight, confidence, status,
                metadata, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(edge_key) DO UPDATE SET
                weight = excluded.weight,
                confidence = excluded.confidence,
                status = excluded.status,
                metadata = excluded.metadata,
                updated_at = excluded.updated_at
            """,
            (
                edge.edge_key,
                source_node_id,
                target_node_id,
                edge.relation_type,
                edge.source_memory_id,
                edge.weight,
                edge.confidence,
                edge.status,
                self._to_json(edge.metadata),
                now,
                now,
            ),
        )
        cursor = await db.execute(
            "SELECT id FROM graph_edges WHERE edge_key = ?",
            (edge.edge_key,),
        )
        row = await cursor.fetchone()
        return int(row[0])

    async def add_entry(
        self,
        entry: GraphEntry,
        node_key_to_id: dict[str, int],
        edge_id: int | None = None,
    ) -> int:
        """Insert or update a searchable graph entry."""
        now = self._now_iso()
        async with write_transaction(self, foreign_keys=True) as db:
            return await self._add_entry(db, entry, node_key_to_id, edge_id, now)

    async def add_entries(
        self,
        entries: list[GraphEntry],
        node_key_to_id: dict[str, int],
        edge_key_to_id: dict[str, int],
    ) -> list[int]:
        """Insert or update searchable graph entries in one transaction."""
        if not entries:
            return []

        now = self._now_iso()
        entry_ids: list[int] = []
        async with write_transaction(self, foreign_keys=True) as db:
            for entry in entries:
                edge_id = None
                if entry.relation_type and len(entry.node_keys) >= 2:
                    edge_key = (
                        f"{entry.node_keys[0]}|{entry.relation_type}|"
                        f"{entry.node_keys[1]}|{entry.source_memory_id}"
                    )
                    edge_id = edge_key_to_id.get(edge_key)
                entry_ids.append(
                    await self._add_entry(db, entry, node_key_to_id, edge_id, now)
                )
        return entry_ids

    async def _add_entry(
        self,
        db: aiosqlite.Connection,
        entry: GraphEntry,
        node_key_to_id: dict[str, int],
        edge_id: int | None,
        now: str,
    ) -> int:
        cursor = await db.execute(
            "SELECT id FROM graph_entries WHERE entry_key = ?",
            (entry.entry_key,),
        )
        row = await cursor.fetchone()

        if row:
            entry_id = int(row[0])
            await db.execute(
                """
                UPDATE graph_entries
                SET session_id = ?, persona_id = ?, entry_type = ?, relation_type = ?,
                    content = ?, metadata = ?, edge_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    entry.session_id,
                    entry.persona_id,
                    entry.entry_type,
                    entry.relation_type,
                    entry.content,
                    self._to_json(entry.metadata),
                    edge_id,
                    now,
                    entry_id,
                ),
            )
            await db.execute(
                "DELETE FROM livingmemory_graph_entries_fts WHERE entry_id = ?",
                (entry_id,),
            )
            await db.execute(
                "DELETE FROM graph_entry_nodes WHERE entry_id = ?",
                (entry_id,),
            )
        else:
            cursor = await db.execute(
                """
                INSERT INTO graph_entries(
                    entry_key, source_memory_id, session_id, persona_id,
                    entry_type, relation_type, content, metadata,
                    edge_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_key,
                    entry.source_memory_id,
                    entry.session_id,
                    entry.persona_id,
                    entry.entry_type,
                    entry.relation_type,
                    entry.content,
                    self._to_json(entry.metadata),
                    edge_id,
                    now,
                    now,
                ),
            )
            entry_id = int(cursor.lastrowid)

        await db.execute(
            "INSERT INTO livingmemory_graph_entries_fts(entry_id, content) VALUES (?, ?)",
            (entry_id, entry.content),
        )
        entry_node_rows = [
            (entry_id, node_id)
            for node_id in (
                node_key_to_id.get(node_key) for node_key in entry.node_keys
            )
            if node_id is not None
        ]
        if entry_node_rows:
            await db.executemany(
                "INSERT OR IGNORE INTO graph_entry_nodes(entry_id, node_id) VALUES (?, ?)",
                entry_node_rows,
            )
        return entry_id

    async def update_entry_vector_doc_id(
        self, entry_id: int, vector_doc_id: int
    ) -> None:
        """Persist the vector-store identifier for one graph entry."""
        async with write_transaction(self, foreign_keys=True) as db:
            await db.execute(
                "UPDATE graph_entries SET vector_doc_id = ?, updated_at = ? WHERE id = ?",
                (vector_doc_id, self._now_iso(), entry_id),
            )

    async def update_entry_vector_doc_ids(
        self,
        entry_vector_doc_ids: dict[int, int],
    ) -> None:
        """Persist vector-store identifiers for graph entries in one transaction."""
        if not entry_vector_doc_ids:
            return

        now = self._now_iso()
        async with write_transaction(self, foreign_keys=True) as db:
            await db.executemany(
                "UPDATE graph_entries SET vector_doc_id = ?, updated_at = ? WHERE id = ?",
                [
                    (vector_doc_id, now, entry_id)
                    for entry_id, vector_doc_id in entry_vector_doc_ids.items()
                ],
            )

    async def clear_all(self) -> list[int]:
        """Clear every graph artifact and return referenced vector document IDs."""
        async with write_transaction(self, foreign_keys=True) as db:
            cursor = await db.execute(
                "SELECT DISTINCT vector_doc_id FROM graph_entries "
                "WHERE vector_doc_id IS NOT NULL"
            )
            vector_doc_ids = [int(row[0]) for row in await cursor.fetchall()]
            await db.execute("DELETE FROM livingmemory_graph_entries_fts")
            await db.execute("DELETE FROM graph_entry_nodes")
            await db.execute("DELETE FROM graph_entries")
            await db.execute("DELETE FROM graph_edges")
            await db.execute("DELETE FROM graph_nodes")
        return vector_doc_ids

    async def replace_all_from(self, shadow_db_path: str) -> None:
        """Atomically replace live graph tables from a fully built shadow DB.

        B10：本块改动会话级状态（``PRAGMA foreign_keys = OFF``）并 ``ATTACH`` 了 shadow
        库，因此用 ``discard=True`` 借出——块结束后该连接直接关闭、不放回池，
        避免状态泄漏给后续借用者；行为与旧的"每次新建连接"一致。
        """
        async with path_write_lock(self.db_path):
            async with self._connect(discard=True) as db:
                await db.execute("PRAGMA foreign_keys = OFF")
                await db.execute("ATTACH DATABASE ? AS shadow_graph", (shadow_db_path,))
                try:
                    await db.execute("BEGIN IMMEDIATE")
                    await db.execute("DELETE FROM livingmemory_graph_entries_fts")
                    await db.execute("DELETE FROM graph_entry_nodes")
                    await db.execute("DELETE FROM graph_entries")
                    await db.execute("DELETE FROM graph_edges")
                    await db.execute("DELETE FROM graph_nodes")

                    await db.execute(
                        """
                        INSERT INTO graph_nodes(
                            id, node_key, node_type, node_value, canonical_value,
                            metadata, created_at, updated_at
                        )
                        SELECT id, node_key, node_type, node_value, canonical_value,
                               metadata, created_at, updated_at
                        FROM shadow_graph.graph_nodes
                        """
                    )
                    await db.execute(
                        """
                        INSERT INTO graph_edges(
                            id, edge_key, source_node_id, target_node_id,
                            relation_type, source_memory_id, weight, confidence,
                            status, metadata, created_at, updated_at
                        )
                        SELECT id, edge_key, source_node_id, target_node_id,
                               relation_type, source_memory_id, weight, confidence,
                               status, metadata, created_at, updated_at
                        FROM shadow_graph.graph_edges
                        """
                    )
                    await db.execute(
                        """
                        INSERT INTO graph_entries(
                            id, entry_key, source_memory_id, session_id, persona_id,
                            entry_type, relation_type, content, metadata, edge_id,
                            vector_doc_id, created_at, updated_at
                        )
                        SELECT id, entry_key, source_memory_id, session_id, persona_id,
                               entry_type, relation_type, content, metadata, edge_id,
                               vector_doc_id, created_at, updated_at
                        FROM shadow_graph.graph_entries
                        """
                    )
                    await db.execute(
                        """
                        INSERT INTO graph_entry_nodes(entry_id, node_id)
                        SELECT entry_id, node_id
                        FROM shadow_graph.graph_entry_nodes
                        """
                    )
                    await db.execute(
                        """
                        INSERT INTO livingmemory_graph_entries_fts(content, entry_id)
                        SELECT content, entry_id
                        FROM shadow_graph.livingmemory_graph_entries_fts
                        """
                    )
                    await settle(db.commit())
                except BaseException:
                    await settle(db.rollback())
                    raise
                finally:
                    await db.execute("DETACH DATABASE shadow_graph")

    async def _delete_memories_in_tx(
        self, db: aiosqlite.Connection, normalized_ids: list[int]
    ) -> dict[int, list[int]]:
        """Delete graph entries/edges for ``normalized_ids`` safely inside a write tx.

        - Preserves shared edges still referenced by surviving memories by
          re-attributing ``graph_edges.source_memory_id`` before deleting
          unreferenced edges (prevents ON DELETE CASCADE from silently wiping
          another memory's ``graph_entries`` and leaving FTS/FAISS ghosts).
        - Cleans up only candidate orphan nodes touched by deleted entries/edges
          instead of scanning the entire ``graph_nodes`` table on every delete.
        """
        result: dict[int, list[int]] = {}
        candidate_node_ids: set[int] = set()
        now = self._now_iso()

        # Pass 1: delete all target memories' graph_entries (and FTS/links) first
        # so surviving-edge checks in Pass 2 never attribute an edge to another
        # memory being deleted in the same batch.
        for batch in self._chunked(normalized_ids, self._SQLITE_BATCH_SIZE):
            memory_placeholders = ",".join("?" * len(batch))
            cursor = await db.execute(
                f"""
                SELECT id, source_memory_id, vector_doc_id
                FROM graph_entries
                WHERE source_memory_id IN ({memory_placeholders})
                """,
                batch,
            )
            rows = await cursor.fetchall()
            entry_ids: list[int] = []
            for row in rows:
                entry_id = int(row[0])
                memory_id = int(row[1])
                vector_doc_id = row[2]
                entry_ids.append(entry_id)
                if vector_doc_id is not None:
                    result.setdefault(memory_id, []).append(int(vector_doc_id))

            if entry_ids:
                for entry_batch in self._chunked(entry_ids, self._SQLITE_BATCH_SIZE):
                    entry_placeholders = ",".join("?" * len(entry_batch))
                    node_cur = await db.execute(
                        f"SELECT DISTINCT node_id FROM graph_entry_nodes WHERE entry_id IN ({entry_placeholders})",
                        entry_batch,
                    )
                    candidate_node_ids.update(
                        int(row[0]) for row in await node_cur.fetchall()
                    )
                    await db.execute(
                        f"DELETE FROM livingmemory_graph_entries_fts WHERE entry_id IN ({entry_placeholders})",
                        entry_batch,
                    )
                    await db.execute(
                        f"DELETE FROM graph_entry_nodes WHERE entry_id IN ({entry_placeholders})",
                        entry_batch,
                    )
                    await db.execute(
                        f"DELETE FROM graph_entries WHERE id IN ({entry_placeholders})",
                        entry_batch,
                    )

        # Pass 2: inspect edges owned by deleted memories. Re-attribute edges
        # still referenced by surviving memories' graph_entries; delete only
        # unreferenced edges.
        for batch in self._chunked(normalized_ids, self._SQLITE_BATCH_SIZE):
            memory_placeholders = ",".join("?" * len(batch))
            edge_cur = await db.execute(
                f"""
                SELECT id, source_node_id, target_node_id
                FROM graph_edges
                WHERE source_memory_id IN ({memory_placeholders})
                """,
                batch,
            )
            edge_rows = await edge_cur.fetchall()
            if not edge_rows:
                continue

            edge_nodes_by_id = {
                int(row[0]): (int(row[1]), int(row[2])) for row in edge_rows
            }
            edge_ids = list(edge_nodes_by_id)
            reattribute_updates: list[tuple[int, str, int]] = []
            surviving_edge_ids: set[int] = set()

            for edge_batch in self._chunked(edge_ids, self._SQLITE_BATCH_SIZE):
                edge_placeholders = ",".join("?" * len(edge_batch))
                ref_cur = await db.execute(
                    f"""
                    SELECT edge_id, MIN(source_memory_id) AS next_owner
                    FROM graph_entries
                    WHERE edge_id IN ({edge_placeholders})
                    GROUP BY edge_id
                    """,
                    edge_batch,
                )
                for ref_row in await ref_cur.fetchall():
                    edge_id = int(ref_row[0])
                    next_owner = int(ref_row[1])
                    surviving_edge_ids.add(edge_id)
                    reattribute_updates.append((next_owner, now, edge_id))

            if reattribute_updates:
                await db.executemany(
                    "UPDATE graph_edges SET source_memory_id = ?, updated_at = ? WHERE id = ?",
                    reattribute_updates,
                )

            edges_to_delete = [
                edge_id for edge_id in edge_ids if edge_id not in surviving_edge_ids
            ]
            for edge_id in edges_to_delete:
                src_node, tgt_node = edge_nodes_by_id[edge_id]
                candidate_node_ids.add(src_node)
                candidate_node_ids.add(tgt_node)

            for del_batch in self._chunked(edges_to_delete, self._SQLITE_BATCH_SIZE):
                del_placeholders = ",".join("?" * len(del_batch))
                await db.execute(
                    f"DELETE FROM graph_edges WHERE id IN ({del_placeholders})",
                    del_batch,
                )

        # Pass 3: targeted orphan node cleanup only over touched candidate nodes.
        if candidate_node_ids:
            for node_batch in self._chunked(
                sorted(candidate_node_ids), self._SQLITE_BATCH_SIZE
            ):
                node_placeholders = ",".join("?" * len(node_batch))
                await db.execute(
                    f"""
                    DELETE FROM graph_nodes
                    WHERE id IN ({node_placeholders})
                      AND NOT EXISTS (
                          SELECT 1 FROM graph_edges e WHERE e.source_node_id = graph_nodes.id
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM graph_edges e WHERE e.target_node_id = graph_nodes.id
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM graph_entry_nodes gen WHERE gen.node_id = graph_nodes.id
                      )
                    """,
                    node_batch,
                )

        return result

    async def delete_memory(self, source_memory_id: int) -> list[int]:
        """Delete graph artifacts belonging to one source memory."""
        memory_id = int(source_memory_id)
        async with write_transaction(self, foreign_keys=True) as db:
            deleted = await self._delete_memories_in_tx(db, [memory_id])
        return deleted.get(memory_id, [])

    async def batch_delete_memories(
        self, source_memory_ids: list[int]
    ) -> dict[int, list[int]]:
        """Batch delete graph artifacts for multiple source memories."""
        if not source_memory_ids:
            return {}

        normalized_ids = sorted({int(item) for item in source_memory_ids})
        async with write_transaction(self, foreign_keys=True) as db:
            return await self._delete_memories_in_tx(db, normalized_ids)

    async def deactivate_edges_for_memories(
        self,
        memory_ids: Sequence[int],
    ) -> int:
        """Mark active graph edges owned by archived/superseded memories as inactive.

        Processes ``memory_ids`` in chunks of ``_SQLITE_BATCH_SIZE`` inside a single
        write transaction using ``idx_graph_edges_memory_id``.

        Args:
            memory_ids: Source memory identifiers whose active edges should be
                transitioned to ``status = 'inactive'``.

        Returns:
            Total number of edge rows transitioned from ``'active'`` to ``'inactive'``.
        """
        if not memory_ids:
            return 0

        normalized_ids: list[int] = []
        seen: set[int] = set()
        for raw_id in memory_ids:
            try:
                mid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if mid not in seen:
                seen.add(mid)
                normalized_ids.append(mid)
        if not normalized_ids:
            return 0

        normalized_ids.sort()
        now = self._now_iso()
        deactivated = 0
        async with write_transaction(self, foreign_keys=True) as db:
            for batch in self._chunked(normalized_ids, self._SQLITE_BATCH_SIZE):
                placeholders = ",".join("?" * len(batch))
                cursor = await db.execute(
                    f"""
                    UPDATE graph_edges
                    SET status = 'inactive', updated_at = ?
                    WHERE source_memory_id IN ({placeholders})
                      AND status = 'active'
                    """,
                    (now, *batch),
                )
                if cursor.rowcount and cursor.rowcount > 0:
                    deactivated += int(cursor.rowcount)
        return deactivated

    async def list_orphan_nodes(self, *, limit: int = 50) -> list[dict[str, object]]:
        """List graph nodes that have no edges and no entry links."""
        limit = max(1, min(int(limit), 500))
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, node_key, node_type, node_value, canonical_value, updated_at
                FROM graph_nodes
                WHERE NOT EXISTS (
                    SELECT 1 FROM graph_edges e WHERE e.source_node_id = graph_nodes.id
                )
                  AND NOT EXISTS (
                    SELECT 1 FROM graph_edges e WHERE e.target_node_id = graph_nodes.id
                )
                  AND NOT EXISTS (
                    SELECT 1 FROM graph_entry_nodes gen WHERE gen.node_id = graph_nodes.id
                )
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cursor.fetchall()
            return [
                {
                    "id": int(row["id"]),
                    "key": str(row["node_key"]),
                    "type": str(row["node_type"]),
                    "label": str(row["node_value"]),
                    "canonical_value": str(row["canonical_value"]),
                    "updated_at": str(row["updated_at"]),
                }
                for row in rows
            ]

    async def cleanup_orphan_nodes(
        self, node_ids: list[int] | None = None
    ) -> dict[str, object]:
        """Delete orphan nodes (zero edges and zero entry links)."""
        async with write_transaction(self, foreign_keys=True) as db:
            db.row_factory = aiosqlite.Row
            orphan_cond = """
                NOT EXISTS (
                    SELECT 1 FROM graph_edges e WHERE e.source_node_id = graph_nodes.id
                )
                AND NOT EXISTS (
                    SELECT 1 FROM graph_edges e WHERE e.target_node_id = graph_nodes.id
                )
                AND NOT EXISTS (
                    SELECT 1 FROM graph_entry_nodes gen WHERE gen.node_id = graph_nodes.id
                )
            """
            if node_ids:
                clean_ids = sorted({int(x) for x in node_ids})
                placeholders = ",".join("?" * len(clean_ids))
                cur = await db.execute(
                    f"SELECT id FROM graph_nodes WHERE id IN ({placeholders}) AND {orphan_cond}",
                    clean_ids,
                )
            else:
                cur = await db.execute(
                    f"SELECT id FROM graph_nodes WHERE {orphan_cond}"
                )
            to_delete = [int(row["id"]) for row in await cur.fetchall()]
            if to_delete:
                for batch in self._chunked(to_delete, self._SQLITE_BATCH_SIZE):
                    ph = ",".join("?" * len(batch))
                    await db.execute(
                        f"DELETE FROM graph_nodes WHERE id IN ({ph})", batch
                    )
            return {
                "deleted_count": len(to_delete),
                "deleted_ids": to_delete,
            }

    async def merge_nodes(
        self, target_node_id: int, source_node_ids: list[int]
    ) -> dict[str, object]:
        """Merge synonym/duplicate source nodes into target_node_id in one transaction."""
        import json

        target_id = int(target_node_id)
        sources = sorted({int(x) for x in source_node_ids if int(x) != target_id})
        if not sources:
            raise ValueError("至少需要一个不同的待合并节点")

        now = self._now_iso()
        relinked_edges = 0
        relinked_entries = 0

        async with write_transaction(self, foreign_keys=True) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT id, node_value, metadata FROM graph_nodes WHERE id = ?",
                (target_id,),
            )
            target_row = await cur.fetchone()
            if target_row is None:
                raise LookupError(f"目标节点 #{target_id} 不存在")

            ph = ",".join("?" * len(sources))
            cur_src = await db.execute(
                f"SELECT id, node_value, metadata FROM graph_nodes WHERE id IN ({ph})",
                sources,
            )
            src_rows = await cur_src.fetchall()
            if not src_rows:
                raise LookupError("待合并的源节点不存在")
            existing_sources = [int(r["id"]) for r in src_rows]
            src_set = set(existing_sources)
            src_ph = ",".join("?" * len(existing_sources))

            # 1. Reassign graph_entry_nodes to target_id
            cur_en = await db.execute(
                f"SELECT DISTINCT entry_id FROM graph_entry_nodes WHERE node_id IN ({src_ph})",
                existing_sources,
            )
            entry_ids = [int(r["entry_id"]) for r in await cur_en.fetchall()]
            for eid in entry_ids:
                await db.execute(
                    "INSERT OR IGNORE INTO graph_entry_nodes(entry_id, node_id) VALUES (?, ?)",
                    (eid, target_id),
                )
            relinked_entries = len(entry_ids)

            # 2. Relink edges referencing any source node
            cur_edges = await db.execute(
                f"""
                SELECT id, source_node_id, target_node_id, relation_type, weight, confidence
                FROM graph_edges
                WHERE source_node_id IN ({src_ph}) OR target_node_id IN ({src_ph})
                ORDER BY id ASC
                """,
                (*existing_sources, *existing_sources),
            )
            edges = await cur_edges.fetchall()
            for edge in edges:
                eid = int(edge["id"])
                old_src = int(edge["source_node_id"])
                old_dst = int(edge["target_node_id"])
                new_src = target_id if old_src in src_set else old_src
                new_dst = target_id if old_dst in src_set else old_dst

                if new_src == new_dst:
                    await db.execute(
                        "UPDATE graph_entries SET edge_id = NULL WHERE edge_id = ?",
                        (eid,),
                    )
                    await db.execute("DELETE FROM graph_edges WHERE id = ?", (eid,))
                    continue

                cur_dup = await db.execute(
                    """
                    SELECT id, weight, confidence FROM graph_edges
                    WHERE source_node_id = ? AND target_node_id = ?
                      AND relation_type = ? AND id != ?
                    ORDER BY id ASC LIMIT 1
                    """,
                    (new_src, new_dst, edge["relation_type"], eid),
                )
                dup = await cur_dup.fetchone()
                if dup is not None:
                    dup_id = int(dup["id"])
                    merged_weight = float(dup["weight"]) + float(edge["weight"])
                    merged_conf = max(
                        float(dup["confidence"]), float(edge["confidence"])
                    )
                    await db.execute(
                        "UPDATE graph_edges SET weight = ?, confidence = ?, updated_at = ? WHERE id = ?",
                        (merged_weight, merged_conf, now, dup_id),
                    )
                    await db.execute(
                        "UPDATE graph_entries SET edge_id = ? WHERE edge_id = ?",
                        (dup_id, eid),
                    )
                    await db.execute("DELETE FROM graph_edges WHERE id = ?", (eid,))
                else:
                    await db.execute(
                        """
                        UPDATE graph_edges
                        SET source_node_id = ?, target_node_id = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (new_src, new_dst, now, eid),
                    )
                relinked_edges += 1

            # 3. Record merged aliases on target node metadata
            try:
                target_meta = json.loads(target_row["metadata"] or "{}")
                if not isinstance(target_meta, dict):
                    target_meta = {}
            except Exception:
                target_meta = {}
            aliases = list(target_meta.get("aliases") or [])
            for r in src_rows:
                val = str(r["node_value"] or "").strip()
                if val and val != str(target_row["node_value"]) and val not in aliases:
                    aliases.append(val)
            target_meta["aliases"] = aliases[:20]
            await db.execute(
                "UPDATE graph_nodes SET metadata = ?, updated_at = ? WHERE id = ?",
                (self._to_json(target_meta), now, target_id),
            )

            # 4. Delete merged source nodes (CASCADE cleans graph_entry_nodes)
            await db.execute(
                f"DELETE FROM graph_nodes WHERE id IN ({src_ph})",
                existing_sources,
            )

        return {
            "target_node_id": target_id,
            "merged_node_ids": existing_sources,
            "relinked_edges": relinked_edges,
            "relinked_entries": relinked_entries,
        }
