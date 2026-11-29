"""SQLite-backed storage for time-aware memory atoms."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import aiosqlite

from astrbot.api import logger

from ..core.memory_scope import adapter_sql, normalize_interaction_types
from ..core.models.memory_atom import (
    AtomStatus,
    AtomType,
    DecayType,
    MemoryAtom,
    compute_ttl,
)
from ..core.utils.json_utils import safe_json_dict
from .sqlite_connection import open_connection
from .sqlite_write import write_transaction

if TYPE_CHECKING:
    from ..core.processors.text_processor import TextProcessor


class AtomStore:
    """Persist memory atoms with FTS search support."""

    _SQLITE_BATCH_SIZE = 500
    _READ_POOL_SIZE = 3
    # FTS 内容格式：raw=源文本原样（unicode61 会把连续中文当成单 token），
    # tokenized=与查询共用 TextProcessor 分词后的空格分隔文本。
    _FTS_FORMAT_RAW = "raw"
    _FTS_FORMAT_TOKENIZED = "tokenized"
    _FTS_STATE_TABLE = "atom_store_fts_state"

    def __init__(
        self,
        db_path: str,
        *,
        cache_reads: bool = False,
        text_processor: TextProcessor | None = None,
    ):
        self.db_path = db_path
        # 召回链路使用受控小型只读 WAL 连接池（默认 3 条），避免多作用域并发
        # 召回被单把读锁串行化，同时控制内存占用；写路径仍按操作独立建连。
        self._cache_reads = cache_reads
        # 写入与查询共用同一分词器，中文整句才能命中分词后的原子内容。
        self._text_processor = text_processor
        self._read_pool: list[aiosqlite.Connection] = []
        self._read_semaphore: asyncio.Semaphore | None = None
        self._read_pool_closed: bool = False
        self._closing_tasks: set[asyncio.Task[Any]] = set()
        # Backward-compat alias for callers/tests inspecting _read_conn.
        self._read_conn: aiosqlite.Connection | None = None
        self._read_lock: asyncio.Lock | None = None
        self._has_parent_documents: bool | None = None
        self._vector_sync: Any = None

    def set_vector_sync(self, vector_sync: Any) -> None:
        """Attach an optional AtomVectorRetriever to keep FAISS synced on deletes/expires."""
        self._vector_sync = vector_sync

    async def _notify_vector_deleted(self, atom_ids: list[int]) -> None:
        if not atom_ids or self._vector_sync is None:
            return
        delete_fn = getattr(self._vector_sync, "delete_atom_ids", None)
        if not callable(delete_fn):
            return
        try:
            await delete_fn(atom_ids)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "[AtomStore] 同步删除原子向量失败 (count=%d): %s",
                len(atom_ids),
                exc,
            )

    def _get_read_lock(self) -> asyncio.Lock:
        if self._read_lock is None:
            self._read_lock = asyncio.Lock()
        return self._read_lock

    def _get_read_semaphore(self) -> asyncio.Semaphore:
        if self._read_semaphore is None:
            self._read_semaphore = asyncio.Semaphore(self._READ_POOL_SIZE)
        return self._read_semaphore

    @staticmethod
    def _interrupt_conn_quietly(conn: aiosqlite.Connection) -> None:
        try:
            raw_conn = getattr(conn, "_conn", None)
            interrupt = getattr(raw_conn, "interrupt", None)
            if callable(interrupt):
                interrupt()
        except Exception:
            pass

    @staticmethod
    async def _close_conn_quietly(conn: aiosqlite.Connection) -> None:
        try:
            await conn.close()
        except Exception:
            pass

    def _schedule_close_conn(self, conn: aiosqlite.Connection) -> None:
        self._interrupt_conn_quietly(conn)
        try:
            task = asyncio.create_task(self._close_conn_quietly(conn))
        except RuntimeError:
            return
        self._closing_tasks.add(task)
        task.add_done_callback(self._closing_tasks.discard)

    @asynccontextmanager
    async def _connect(self, *, discard: bool = False):
        db = await open_connection(self.db_path)
        try:
            yield db
        finally:
            await db.close()

    @asynccontextmanager
    async def _read_connect(self):
        """Borrow a pooled read-only WAL connection for concurrent reads."""
        if not self._cache_reads:
            db = await open_connection(self.db_path, readonly=True)
            try:
                db.row_factory = aiosqlite.Row
                yield db
            finally:
                await db.close()
            return
        self._read_pool_closed = False
        sem = self._get_read_semaphore()
        async with sem:
            from_pool = bool(self._read_pool)
            conn = (
                self._read_pool.pop()
                if from_pool
                else await open_connection(self.db_path, readonly=True)
            )
            conn.row_factory = aiosqlite.Row
            self._read_conn = conn
            broken = False
            cancelled = False
            try:
                if not from_pool:
                    try:
                        cur = await conn.execute("PRAGMA query_only = ON")
                        await cur.close()
                    except Exception:
                        pass
                yield conn
            except BaseException as exc:
                broken = True
                cancelled = isinstance(exc, asyncio.CancelledError)
                raise
            finally:
                if (
                    broken
                    or self._read_pool_closed
                    or len(self._read_pool) >= self._READ_POOL_SIZE
                ):
                    if cancelled:
                        self._schedule_close_conn(conn)
                    else:
                        await self._close_conn_quietly(conn)
                else:
                    self._read_pool.append(conn)
                self._read_conn = self._read_pool[-1] if self._read_pool else None

    async def close(self) -> None:
        """关闭复用的只读连接池（插件卸载 / 重新初始化前调用，幂等）。"""
        self._read_pool_closed = True
        conns = list(self._read_pool)
        self._read_pool.clear()
        self._read_conn = None
        for conn in conns:
            await self._close_conn_quietly(conn)
        if self._closing_tasks:
            pending = list(self._closing_tasks)
            await asyncio.gather(*pending, return_exceptions=True)
        self._has_parent_documents = None

    def _fts_format(self) -> str:
        if self._text_processor is None:
            return self._FTS_FORMAT_RAW
        tokenizer = (
            str(getattr(self._text_processor, "tokenizer", "jieba") or "jieba")
            .strip()
            .lower()
        )
        return f"{self._FTS_FORMAT_TOKENIZED}:{tokenizer}"

    async def _fts_content(self, content: str) -> str:
        """Tokenize text for the FTS index with the query tokenizer."""
        if self._text_processor is None:
            return content
        tokens = await self._text_processor.tokenize_async(
            content, remove_stopwords=True
        )
        return " ".join(tokens)

    async def _query_tokens(self, query: str) -> list[str]:
        """Tokenize a search query exactly like indexed atom content."""
        if self._text_processor is None:
            return [token for token in query.strip().split() if token]
        return await self._text_processor.tokenize_async(query, remove_stopwords=True)

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _to_json(payload: Any) -> str:
        if isinstance(payload, str):
            return payload
        return json.dumps(payload if payload is not None else {}, ensure_ascii=False)

    async def initialize(self) -> None:
        """Create tables for memory atoms using serialized BEGIN IMMEDIATE write tx."""
        async with write_transaction(self, foreign_keys=True) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_atoms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_memory_id INTEGER NOT NULL,
                    atom_type TEXT NOT NULL DEFAULT 'unknown',
                    content TEXT NOT NULL,
                    entities TEXT DEFAULT '[]',
                    importance REAL NOT NULL DEFAULT 0.5,
                    confidence REAL NOT NULL DEFAULT 0.7,
                    created_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    last_reinforced_at REAL,
                    event_time REAL,
                    ttl_days REAL NOT NULL DEFAULT 30.0,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    reinforcement_count INTEGER NOT NULL DEFAULT 0,
                    decay_type TEXT NOT NULL DEFAULT 'exponential',
                    session_id TEXT,
                    persona_id TEXT,
                    metadata TEXT DEFAULT '{}'
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_atoms_parent ON memory_atoms(parent_memory_id)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_atoms_status ON memory_atoms(status)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_atoms_expires ON memory_atoms(expires_at)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_atoms_session ON memory_atoms(session_id)"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_atoms_persona ON memory_atoms(persona_id)"
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_atoms_scope_status
                ON memory_atoms(status, session_id, persona_id)
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_atoms_status_expires
                ON memory_atoms(status, expires_at)
                """
            )
            await db.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_atoms_fts
                USING fts5(content, atom_id UNINDEXED, tokenize='unicode61')
                """
            )
            await db.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._FTS_STATE_TABLE} (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            # FTS 表是后加能力：旧库存量原子没有对应 FTS 行，且历史格式是
            # 源文本原样写入。这里按当前分词格式与「非 forgotten」原子对账。
            await self._sync_fts_index(db)

    async def _sync_fts_index(self, db: aiosqlite.Connection) -> None:
        """Rebuild or repair the atom FTS index without resurrecting forgotten atoms.

        Args:
            db: Connection opened by ``initialize()``.
        """
        expected_format = self._fts_format()
        cursor = await db.execute(
            f"SELECT value FROM {self._FTS_STATE_TABLE} WHERE key = 'fts_format'"
        )
        row = await cursor.fetchone()
        stored_format = row[0] if row else None
        # forgotten 原子会被 forget_expired_atoms 有意移出 FTS，不能计入期望行数，
        # 否则每次启动都会误判不一致并全量重建（并把 forgotten 原子写回索引）。
        cursor = await db.execute(
            "SELECT COUNT(*) FROM memory_atoms WHERE status != ?",
            (AtomStatus.FORGOTTEN.value,),
        )
        expected_count = int((await cursor.fetchone())[0])

        legacy_jieba_compatible = (
            stored_format == self._FTS_FORMAT_TOKENIZED
            and expected_format == f"{self._FTS_FORMAT_TOKENIZED}:jieba"
        )
        if stored_format == expected_format or legacy_jieba_compatible:
            cursor = await db.execute("SELECT COUNT(*) FROM memory_atoms_fts")
            fts_count = int((await cursor.fetchone())[0])
            if fts_count == expected_count:
                if legacy_jieba_compatible:
                    await db.execute(
                        f"INSERT OR REPLACE INTO {self._FTS_STATE_TABLE}(key, value) "
                        "VALUES ('fts_format', ?)",
                        (expected_format,),
                    )
                return
            logger.info(
                f"[AtomStore] 原子 FTS 索引不一致（{fts_count}/{expected_count}），"
                "已按源表回填"
            )
        await self._rebuild_fts(db)
        await db.execute(
            f"INSERT OR REPLACE INTO {self._FTS_STATE_TABLE}(key, value) "
            "VALUES ('fts_format', ?)",
            (expected_format,),
        )

    async def _rebuild_fts(self, db: aiosqlite.Connection) -> None:
        """Rewrite FTS rows for all non-forgotten atoms in the current format."""
        await db.execute("DELETE FROM memory_atoms_fts")
        cursor = await db.execute(
            "SELECT id, content FROM memory_atoms WHERE status != ? ORDER BY id",
            (AtomStatus.FORGOTTEN.value,),
        )
        rows = await cursor.fetchall()
        batch: list[tuple[int, str]] = []
        for atom_id, content in rows:
            batch.append((int(atom_id), await self._fts_content(str(content))))
            if len(batch) >= self._SQLITE_BATCH_SIZE:
                await db.executemany(
                    "INSERT INTO memory_atoms_fts(atom_id, content) VALUES (?, ?)",
                    batch,
                )
                batch.clear()
        if batch:
            await db.executemany(
                "INSERT INTO memory_atoms_fts(atom_id, content) VALUES (?, ?)", batch
            )

    async def insert(self, atom: MemoryAtom) -> int:
        """Insert a new atom and return its id. Updates atom.atom_id in place."""
        self._prepare_atom_for_insert(atom)

        async with write_transaction(self) as db:
            return await self._insert_atom(db, atom)

    async def insert_many(self, atoms: list[MemoryAtom]) -> list[int]:
        """Insert atoms in chunked transactions and return their ids."""
        if not atoms:
            return []

        atom_ids: list[int] = []
        for index in range(0, len(atoms), self._SQLITE_BATCH_SIZE):
            batch = atoms[index : index + self._SQLITE_BATCH_SIZE]
            batch_atom_ids: list[int] = []
            prepared_batch: list[MemoryAtom] = []
            try:
                async with write_transaction(self) as db:
                    for atom in batch:
                        self._prepare_atom_for_insert(atom)
                        prepared_batch.append(atom)
                        batch_atom_ids.append(await self._insert_atom(db, atom))
            except Exception:
                for atom in prepared_batch:
                    atom.atom_id = 0
                raise
            atom_ids.extend(batch_atom_ids)
        return atom_ids

    def _prepare_atom_for_insert(self, atom: MemoryAtom) -> None:
        """Populate time-derived fields before persistence."""
        now = time.time()
        atom.created_at = now
        atom.last_accessed_at = now
        ttl, decay = compute_ttl(
            atom.atom_type, atom.importance, atom.reinforcement_count, atom.event_time
        )
        atom.ttl_days = ttl
        atom.decay_type = decay
        atom.expires_at = now + ttl * 86400.0

    async def _insert_atom(
        self,
        db: aiosqlite.Connection,
        atom: MemoryAtom,
    ) -> int:
        cursor = await db.execute(
            """
            INSERT INTO memory_atoms (
                parent_memory_id, atom_type, content, entities,
                importance, confidence, created_at, last_accessed_at,
                last_reinforced_at, event_time, ttl_days, expires_at,
                status, reinforcement_count, decay_type,
                session_id, persona_id, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                atom.parent_memory_id,
                atom.atom_type.value,
                atom.content,
                json.dumps(atom.entities, ensure_ascii=False),
                atom.importance,
                atom.confidence,
                atom.created_at,
                atom.last_accessed_at,
                atom.last_reinforced_at,
                atom.event_time,
                atom.ttl_days,
                atom.expires_at,
                atom.status.value,
                atom.reinforcement_count,
                atom.decay_type.value,
                atom.session_id,
                atom.persona_id,
                self._to_json(atom.metadata),
            ),
        )
        atom_id = int(cursor.lastrowid)
        atom.atom_id = atom_id

        await db.execute(
            "INSERT INTO memory_atoms_fts(atom_id, content) VALUES (?, ?)",
            (atom_id, await self._fts_content(atom.content)),
        )
        return atom_id

    async def get(self, atom_id: int) -> MemoryAtom | None:
        """Retrieve a single atom by id."""
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM memory_atoms WHERE id = ?", (atom_id,)
            )
            row = await cursor.fetchone()
        return self._row_to_atom(row) if row else None

    async def get_by_parent(self, parent_memory_id: int) -> list[MemoryAtom]:
        """Retrieve all atoms belonging to a parent memory document."""
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM memory_atoms WHERE parent_memory_id = ? ORDER BY id ASC",
                (parent_memory_id,),
            )
            rows = await cursor.fetchall()
        return [self._row_to_atom(row) for row in rows]

    async def get_rows_by_parent_ids(
        self, parent_memory_ids: Sequence[int]
    ) -> dict[int, list[tuple[Any, ...]]]:
        """Batch-fetch lightweight atom policy tuples using the read-only WAL pool.

        Returns ``{parent_memory_id: [(id, parent_memory_id, content, status, expires_at), ...]}``
        matching ``_agentic_atom_rows`` without blocking on the single write connection.
        """
        unique_ids = list(
            dict.fromkeys(int(pid) for pid in parent_memory_ids if int(pid) > 0)
        )
        if not unique_ids:
            return {}
        grouped: dict[int, list[tuple[Any, ...]]] = {}
        async with self._read_connect() as db:
            for start in range(0, len(unique_ids), self._SQLITE_BATCH_SIZE):
                chunk = unique_ids[start : start + self._SQLITE_BATCH_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                cursor = await db.execute(
                    "SELECT id, parent_memory_id, content, status, expires_at "
                    f"FROM memory_atoms WHERE parent_memory_id IN ({placeholders}) "
                    "ORDER BY id ASC",
                    chunk,
                )
                for row in await cursor.fetchall():
                    tuple_row = (
                        int(row[0]),
                        int(row[1]),
                        row[2],
                        row[3],
                        float(row[4]),
                    )
                    grouped.setdefault(tuple_row[1], []).append(tuple_row)
        return grouped

    @staticmethod
    def _normalize_scope_ids(values: Sequence[str] | None) -> tuple[str, ...] | None:
        if values is None:
            return None
        return tuple(
            dict.fromkeys(str(v).strip() for v in values if str(v or "").strip())
        )

    @classmethod
    def _build_scope_filters(
        cls,
        *,
        parent_metadata: str,
        has_parent_documents: bool,
        session_id: str | None = None,
        session_ids: Sequence[str] | None = None,
        persona_id: str | None = None,
        interaction_type: str | tuple[str, ...] | None = None,
        source_platform: str | None = None,
        source_session_id: str | None = None,
        source_session_ids: Sequence[str] | None = None,
        excluded_session_ids: tuple[str, ...] | None = None,
        require_active_parent: bool = True,
    ) -> tuple[list[str], list[Any], bool]:
        """Build shared SQL filter clauses/params for atom queries.

        Returns ``(filters, params, impossible)``.
        """
        norm_session_ids = cls._normalize_scope_ids(session_ids)
        norm_source_session_ids = cls._normalize_scope_ids(source_session_ids)
        if (
            norm_session_ids is not None
            and not norm_session_ids
            and not norm_source_session_ids
        ) or (
            norm_source_session_ids is not None
            and not norm_source_session_ids
            and not norm_session_ids
        ):
            return [], [], True

        allowed_types = normalize_interaction_types(interaction_type)
        if allowed_types is not None and not allowed_types:
            return [], [], True

        filters: list[str] = []
        params: list[Any] = []

        if has_parent_documents and require_active_parent:
            filters.append(
                f"COALESCE(json_extract({parent_metadata}, '$.status'), 'active') = 'active'"
            )
        if session_id is not None:
            filters.append("ma.session_id = ?")
            params.append(session_id)
        if norm_session_ids and norm_source_session_ids:
            s_ph = ",".join("?" for _ in norm_session_ids)
            src_ph = ",".join("?" for _ in norm_source_session_ids)
            filters.append(
                f"(ma.session_id IN ({s_ph}) OR "
                f"COALESCE(NULLIF(json_extract({parent_metadata}, '$.source_session_id'), ''), ma.session_id) IN ({src_ph}))"
            )
            params.extend(norm_session_ids)
            params.extend(norm_source_session_ids)
        elif norm_session_ids:
            s_ph = ",".join("?" for _ in norm_session_ids)
            filters.append(f"ma.session_id IN ({s_ph})")
            params.extend(norm_session_ids)
        elif norm_source_session_ids:
            src_ph = ",".join("?" for _ in norm_source_session_ids)
            filters.append(
                f"COALESCE(NULLIF(json_extract({parent_metadata}, '$.source_session_id'), ''), ma.session_id) IN ({src_ph})"
            )
            params.extend(norm_source_session_ids)

        if persona_id is not None:
            filters.append("ma.persona_id = ?")
            params.append(persona_id)
        if allowed_types is not None:
            if len(allowed_types) == 1:
                filters.append(
                    f"json_extract({parent_metadata}, '$.interaction_type') = ?"
                )
                params.append(allowed_types[0])
            else:
                placeholders = ",".join("?" for _ in allowed_types)
                filters.append(
                    f"json_extract({parent_metadata}, '$.interaction_type') IN ({placeholders})"
                )
                params.extend(allowed_types)
            if set(allowed_types).issubset({"group_chat", "unknown"}):
                filters.append(
                    f"COALESCE(json_extract({parent_metadata}, '$.memory_visibility'), '') != 'private'"
                )
        if source_session_id is not None:
            filters.append(
                f"json_extract({parent_metadata}, '$.source_session_id') = ?"
            )
            params.append(source_session_id)
        if excluded_session_ids:
            excl = tuple(excluded_session_ids)
            placeholders = ",".join("?" for _ in excl)
            filters.append(
                f"COALESCE(json_extract({parent_metadata}, '$.session_id'), '') NOT IN ({placeholders})"
            )
            filters.append(
                f"COALESCE(json_extract({parent_metadata}, '$.source_session_id'), '') NOT IN ({placeholders})"
            )
            params.extend(excl)
            params.extend(excl)
        if source_platform:
            prefix = source_platform.casefold() + ":groupmessage:"
            filters.append(
                f"(lower(json_extract({parent_metadata}, '$.source_platform')) = ? "
                f"OR substr(lower(json_extract({parent_metadata}, '$.source_session_id')), 1, length(?)) = ? "
                f"OR substr(lower(json_extract({parent_metadata}, '$.session_id')), 1, length(?)) = ?)"
            )
            params.extend([source_platform.casefold(), prefix, prefix, prefix, prefix])

        ownership, ownership_params = adapter_sql("ma.metadata")
        filters.append(ownership)
        params.extend(ownership_params)
        return filters, params, False

    async def list_active_atoms(
        self, *, include_expired: bool = False
    ) -> list[MemoryAtom]:
        """Return all active atoms ordered by id ASC (for batch vector indexing)."""
        now = time.time()
        conditions = ["status = 'active'"]
        params: list[Any] = []
        if not include_expired:
            conditions.append("expires_at > ?")
            params.append(now)
        where_clause = " AND ".join(conditions)
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"SELECT * FROM memory_atoms WHERE {where_clause} ORDER BY id ASC",
                params,
            )
            rows = await cursor.fetchall()
        return [self._row_to_atom(row) for row in rows]

    async def get_by_ids_filtered(
        self,
        atom_ids: list[int],
        *,
        session_id: str | None = None,
        session_ids: Sequence[str] | None = None,
        persona_id: str | None = None,
        include_expired: bool = False,
        interaction_type: str | tuple[str, ...] | None = None,
        source_platform: str | None = None,
        source_session_id: str | None = None,
        source_session_ids: Sequence[str] | None = None,
        excluded_session_ids: tuple[str, ...] | None = None,
    ) -> list[MemoryAtom]:
        """Fetch active atoms by ID with PK lookup and full scope/ownership filters."""
        unique_ids = list(dict.fromkeys(int(aid) for aid in atom_ids if int(aid) > 0))
        if not unique_ids:
            return []

        if self._has_parent_documents is None:
            async with self._read_connect() as check_db:
                cursor = await check_db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
                )
                self._has_parent_documents = await cursor.fetchone() is not None
        has_parent_documents = self._has_parent_documents
        parent_metadata = (
            "CASE WHEN json_valid(d.metadata) THEN d.metadata ELSE '{}' END"
            if has_parent_documents
            else "CASE WHEN json_valid(ma.metadata) THEN ma.metadata ELSE '{}' END"
        )
        parent_join = (
            "JOIN documents d ON d.id = ma.parent_memory_id"
            if has_parent_documents
            else ""
        )

        scope_filters, scope_params, impossible = self._build_scope_filters(
            parent_metadata=parent_metadata,
            has_parent_documents=has_parent_documents,
            session_id=session_id,
            session_ids=session_ids,
            persona_id=persona_id,
            interaction_type=interaction_type,
            source_platform=source_platform,
            source_session_id=source_session_id,
            source_session_ids=source_session_ids,
            excluded_session_ids=excluded_session_ids,
            require_active_parent=True,
        )
        if impossible:
            return []

        # Unary `+` on status/expires_at prevents SQLite from choosing
        # idx_atoms_status_expires (full active-table scan) over INTEGER PRIMARY KEY
        # lookup on `ma.id IN (...)`.
        base_filters: list[str] = []
        base_params: list[Any] = []
        if not include_expired:
            base_filters.extend(["+ma.status = 'active'", "+ma.expires_at > ?"])
            base_params.append(time.time())
        base_filters.extend(scope_filters)
        base_params.extend(scope_params)

        atoms: list[MemoryAtom] = []
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            for start in range(0, len(unique_ids), self._SQLITE_BATCH_SIZE):
                chunk = unique_ids[start : start + self._SQLITE_BATCH_SIZE]
                id_placeholders = ",".join("?" for _ in chunk)
                where_sql = f"ma.id IN ({id_placeholders})"
                if base_filters:
                    where_sql += " AND " + " AND ".join(base_filters)
                cursor = await db.execute(
                    f"SELECT ma.* FROM memory_atoms ma {parent_join} WHERE {where_sql}",
                    (*chunk, *base_params),
                )
                rows = await cursor.fetchall()
                atoms.extend(self._row_to_atom(row) for row in rows)
        return atoms

    async def search_fts(
        self,
        query: str,
        limit: int = 20,
        session_id: str | None = None,
        persona_id: str | None = None,
        include_expired: bool = False,
        interaction_type: str | tuple[str, ...] | None = None,
        source_platform: str | None = None,
        source_session_id: str | None = None,
        excluded_session_ids: tuple[str, ...] | None = None,
        *,
        session_ids: Sequence[str] | None = None,
        source_session_ids: Sequence[str] | None = None,
    ) -> list[MemoryAtom]:
        """Full-text search over atom content, returning time-scored results."""
        if not query or not query.strip():
            return []

        # 与写入侧共用同一分词器：中文整句必须先切成词，否则 unicode61
        # 会把整段中文当成一个 token，用户查询永远匹配不到。
        tokens = await self._query_tokens(query)
        if not tokens:
            return []
        escaped = [token.replace('"', '""') for token in tokens]
        fts_query = " OR ".join(f'"{token}"' for token in escaped)

        if self._has_parent_documents is None:
            async with self._read_connect() as check_db:
                cursor = await check_db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
                )
                self._has_parent_documents = await cursor.fetchone() is not None
        has_parent_documents = self._has_parent_documents
        parent_metadata = (
            "CASE WHEN json_valid(d.metadata) THEN d.metadata ELSE '{}' END"
            if has_parent_documents
            else "CASE WHEN json_valid(ma.metadata) THEN ma.metadata ELSE '{}' END"
        )
        parent_join = (
            "JOIN documents d ON d.id = ma.parent_memory_id"
            if has_parent_documents
            else ""
        )

        scope_filters, scope_params, impossible = self._build_scope_filters(
            parent_metadata=parent_metadata,
            has_parent_documents=has_parent_documents,
            session_id=session_id,
            session_ids=session_ids,
            persona_id=persona_id,
            interaction_type=interaction_type,
            source_platform=source_platform,
            source_session_id=source_session_id,
            source_session_ids=source_session_ids,
            excluded_session_ids=excluded_session_ids,
            require_active_parent=True,
        )
        if impossible:
            return []

        filters: list[str] = []
        params: list[Any] = [fts_query]
        if not include_expired:
            filters.extend(["+ma.status = 'active'", "+ma.expires_at > ?"])
            params.append(time.time())
        filters.extend(scope_filters)
        params.extend(scope_params)
        where_clause = f"AND {' AND '.join(filters)}" if filters else ""

        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            # Try FTS first
            fts_errored = False
            try:
                cursor = await db.execute(
                    f"""
                    SELECT ma.*, bm25(memory_atoms_fts) AS bm25_score
                    FROM memory_atoms_fts
                    JOIN memory_atoms ma ON ma.id = memory_atoms_fts.atom_id
                    {parent_join}
                    WHERE memory_atoms_fts MATCH ? {where_clause}
                    ORDER BY bm25_score ASC
                    LIMIT ?
                    """,
                    (*params, limit),
                )
                rows = await cursor.fetchall()
            except Exception:
                fts_errored = True
                rows = []

            # Bounded LIKE fallback when FTS errors or finds no hits.
            # Cap tokens to the top 4 longest terms and guide SQLite to use
            # idx_atoms_scope_status when session filtering is active.
            if not rows and (
                fts_errored
                or self._fts_format() == self._FTS_FORMAT_RAW
                or session_id is not None
                or bool(self._normalize_scope_ids(session_ids))
            ):
                like_tokens = sorted(dict.fromkeys(tokens), key=len, reverse=True)[:4]
                like_clauses = " OR ".join(["ma.content LIKE ?" for _ in like_tokens])
                like_filters: list[str] = [f"({like_clauses})"]
                like_params_full: list[Any] = [f"%{t}%" for t in like_tokens]
                if not include_expired:
                    if session_id is not None or bool(
                        self._normalize_scope_ids(session_ids)
                    ):
                        # Keep ma.status indexed with ma.session_id via idx_atoms_scope_status
                        like_filters.extend(
                            ["ma.status = 'active'", "+ma.expires_at > ?"]
                        )
                    else:
                        like_filters.extend(
                            ["ma.status = 'active'", "ma.expires_at > ?"]
                        )
                    like_params_full.append(time.time())
                like_filters.extend(scope_filters)
                like_params_full.extend(scope_params)
                cursor = await db.execute(
                    f"""
                    SELECT ma.*, 0.5 AS bm25_score
                    FROM memory_atoms ma
                    {parent_join}
                    WHERE {" AND ".join(like_filters)}
                    ORDER BY ma.id DESC
                    LIMIT ?
                    """,
                    (*like_params_full, limit),
                )
                rows = await cursor.fetchall()

        if not rows:
            return []

        scores = [float(row["bm25_score"]) for row in rows]
        max_score = max(scores)
        min_score = min(scores)
        score_range = max_score - min_score

        atoms: list[MemoryAtom] = []
        now = time.time()
        for row in rows:
            atom = self._row_to_atom(row)
            raw_bm25 = float(row["bm25_score"])
            if score_range == 0:
                # Avoid saturating a single/tied Atom hit to 1.0 (which would
                # overpower the 0.65 primary document route). FTS5 bm25() is
                # negative (more negative = stronger); LIKE fallback uses 0.5.
                if raw_bm25 < 0:
                    normalized = min(0.85, abs(raw_bm25) / (abs(raw_bm25) + 2.0))
                else:
                    normalized = min(0.5, max(0.0, raw_bm25)) if raw_bm25 > 0 else 0.5
            else:
                normalized = (max_score - raw_bm25) / score_range
            atom.metadata["bm25_score"] = normalized
            atom.metadata["temporal_score"] = atom.compute_temporal_score(now)
            atoms.append(atom)

        atoms.sort(
            key=lambda a: (
                float(a.metadata.get("bm25_score", 0))
                * float(a.metadata.get("temporal_score", 1))
            ),
            reverse=True,
        )
        return atoms

    async def touch(self, atom_id: int) -> None:
        """Update last_accessed_at for an atom."""
        now = time.time()
        async with write_transaction(self) as db:
            await db.execute(
                "UPDATE memory_atoms SET last_accessed_at = ? WHERE id = ?",
                (now, atom_id),
            )

    async def reinforce(
        self, atom_id: int, new_confidence: float | None = None
    ) -> None:
        """Record a reinforcement event, extending TTL and optionally boosting confidence."""
        now = time.time()
        async with write_transaction(self) as db:
            cursor = await db.execute(
                "SELECT reinforcement_count, importance, confidence, atom_type, event_time FROM memory_atoms WHERE id = ?",
                (atom_id,),
            )
            row = await cursor.fetchone()
            if not row:
                return

            new_count = int(row["reinforcement_count"]) + 1
            importance = float(row["importance"])
            atom_type = AtomType(row["atom_type"])
            event_time = float(row["event_time"]) if row["event_time"] else None
            new_ttl, decay = compute_ttl(atom_type, importance, new_count, event_time)

            confidence = (
                new_confidence
                if new_confidence is not None
                else float(row["confidence"])
            )
            # EMA update if new_confidence provided
            if new_confidence is not None:
                confidence = float(row["confidence"]) * 0.7 + new_confidence * 0.3

            await db.execute(
                """
                UPDATE memory_atoms
                SET reinforcement_count = ?, confidence = ?,
                    ttl_days = ?, expires_at = ?, decay_type = ?,
                    last_reinforced_at = ?
                WHERE id = ?
                """,
                (
                    new_count,
                    confidence,
                    new_ttl,
                    now + new_ttl * 86400.0,
                    decay.value,
                    now,
                    atom_id,
                ),
            )

    async def expire_stale_atoms(self) -> int:
        """Mark atoms whose expires_at has passed as EXPIRED. Returns count."""
        now = time.time()
        expired_ids: list[int] = []
        async with write_transaction(self) as db:
            cursor = await db.execute(
                "SELECT id FROM memory_atoms WHERE status = 'active' AND expires_at < ?",
                (now,),
            )
            rows = await cursor.fetchall()
            expired_ids = [int(row[0]) for row in rows]
            if expired_ids:
                for start in range(0, len(expired_ids), self._SQLITE_BATCH_SIZE):
                    batch = expired_ids[start : start + self._SQLITE_BATCH_SIZE]
                    placeholders = ",".join("?" * len(batch))
                    await db.execute(
                        f"UPDATE memory_atoms SET status = ? WHERE id IN ({placeholders})",
                        (AtomStatus.EXPIRED.value, *batch),
                    )
        if expired_ids:
            await self._notify_vector_deleted(expired_ids)
        return len(expired_ids)

    async def _delete_atom_ids_chunked(
        self, db: aiosqlite.Connection, atom_ids: list[int], *, hard_delete: bool
    ) -> None:
        for index in range(0, len(atom_ids), self._SQLITE_BATCH_SIZE):
            batch = atom_ids[index : index + self._SQLITE_BATCH_SIZE]
            placeholders = ",".join("?" * len(batch))
            await db.execute(
                f"DELETE FROM memory_atoms_fts WHERE atom_id IN ({placeholders})",
                batch,
            )
            if hard_delete:
                await db.execute(
                    f"DELETE FROM memory_atoms WHERE id IN ({placeholders})",
                    batch,
                )
            else:
                await db.execute(
                    f"""
                    UPDATE memory_atoms
                    SET status = ?
                    WHERE id IN ({placeholders})
                    """,
                    (AtomStatus.FORGOTTEN.value, *batch),
                )

    async def cleanup_forgotten(self, older_than_days: float = 7.0) -> int:
        """Remove FORGOTTEN atoms older than the threshold from FTS. Returns count."""
        cutoff = time.time() - older_than_days * 86400.0
        atom_ids: list[int] = []
        async with write_transaction(self) as db:
            cursor = await db.execute(
                "SELECT id FROM memory_atoms WHERE status = 'forgotten' AND expires_at < ?",
                (cutoff,),
            )
            rows = await cursor.fetchall()
            atom_ids = [int(row[0]) for row in rows]
            if atom_ids:
                await self._delete_atom_ids_chunked(db, atom_ids, hard_delete=True)
        if atom_ids:
            await self._notify_vector_deleted(atom_ids)
        return len(atom_ids)

    async def forget_expired_atoms(self, older_than_days: float = 7.0) -> int:
        """Soft-delete old expired atoms and remove them from the FTS index."""
        cutoff = time.time() - older_than_days * 86400.0
        atom_ids: list[int] = []
        async with write_transaction(self) as db:
            cursor = await db.execute(
                "SELECT id FROM memory_atoms WHERE status = 'expired' AND expires_at < ?",
                (cutoff,),
            )
            rows = await cursor.fetchall()
            atom_ids = [int(row[0]) for row in rows]
            if atom_ids:
                await self._delete_atom_ids_chunked(db, atom_ids, hard_delete=False)
        if atom_ids:
            await self._notify_vector_deleted(atom_ids)
        return len(atom_ids)

    async def delete_by_parent(self, parent_memory_id: int) -> int:
        """Delete all atoms belonging to a parent memory. Returns count."""
        atom_ids: list[int] = []
        async with write_transaction(self) as db:
            cursor = await db.execute(
                "SELECT id FROM memory_atoms WHERE parent_memory_id = ?",
                (parent_memory_id,),
            )
            rows = await cursor.fetchall()
            atom_ids = [int(row[0]) for row in rows]
            if atom_ids:
                await self._delete_atom_ids_chunked(db, atom_ids, hard_delete=True)
        if atom_ids:
            await self._notify_vector_deleted(atom_ids)
        return len(atom_ids)

    async def batch_delete_by_parent(self, parent_memory_ids: list[int]) -> int:
        """Delete atoms for multiple parent memories in bulk."""
        normalized_ids = sorted({int(item) for item in parent_memory_ids})
        if not normalized_ids:
            return 0

        deleted_count = 0
        deleted_atom_ids: list[int] = []
        async with write_transaction(self) as db:
            for index in range(0, len(normalized_ids), self._SQLITE_BATCH_SIZE):
                batch = normalized_ids[index : index + self._SQLITE_BATCH_SIZE]
                parent_placeholders = ",".join("?" * len(batch))
                cursor = await db.execute(
                    f"""
                    SELECT id
                    FROM memory_atoms
                    WHERE parent_memory_id IN ({parent_placeholders})
                    """,
                    batch,
                )
                rows = await cursor.fetchall()
                atom_ids = [int(row[0]) for row in rows]
                if not atom_ids:
                    continue

                atom_placeholders = ",".join("?" * len(atom_ids))
                await db.execute(
                    f"DELETE FROM memory_atoms_fts WHERE atom_id IN ({atom_placeholders})",
                    atom_ids,
                )
                cursor = await db.execute(
                    f"DELETE FROM memory_atoms WHERE id IN ({atom_placeholders})",
                    atom_ids,
                )
                deleted_count += cursor.rowcount
                deleted_atom_ids.extend(atom_ids)

        if deleted_atom_ids:
            await self._notify_vector_deleted(deleted_atom_ids)
        return deleted_count

    async def get_stats(self) -> dict[str, int]:
        """Return per-status atom counts."""
        ownership, ownership_params = adapter_sql("metadata")
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"SELECT status, COUNT(*) AS cnt FROM memory_atoms WHERE {ownership} GROUP BY status",
                ownership_params,
            )
            rows = await cursor.fetchall()
        stats: dict[str, int] = {s.value: 0 for s in AtomStatus}
        for row in rows:
            stats[row["status"]] = int(row["cnt"])
        return stats

    async def count_atoms(self) -> int:
        """Return the total number of atoms."""
        ownership, ownership_params = adapter_sql("metadata")
        async with self._read_connect() as db:
            cursor = await db.execute(
                f"SELECT COUNT(*) FROM memory_atoms WHERE {ownership}", ownership_params
            )
            row = await cursor.fetchone()
        return int(row[0]) if row else 0

    async def count_by_type(self) -> dict[str, int]:
        """Return per-type atom counts for frontend display."""
        ownership, ownership_params = adapter_sql("metadata")
        async with self._read_connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                f"SELECT atom_type, COUNT(*) AS cnt FROM memory_atoms WHERE {ownership} GROUP BY atom_type",
                ownership_params,
            )
            rows = await cursor.fetchall()
        breakdown: dict[str, int] = {}
        for row in rows:
            breakdown[row["atom_type"]] = int(row["cnt"])
        return breakdown

    def _row_to_atom(self, row: aiosqlite.Row) -> MemoryAtom:
        """Map a database row to a MemoryAtom instance."""
        return MemoryAtom(
            atom_id=int(row["id"]),
            parent_memory_id=int(row["parent_memory_id"]),
            atom_type=AtomType(row["atom_type"]),
            content=row["content"],
            entities=json.loads(row["entities"]) if row["entities"] else [],
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            created_at=float(row["created_at"]),
            last_accessed_at=float(row["last_accessed_at"]),
            last_reinforced_at=float(row["last_reinforced_at"])
            if row["last_reinforced_at"]
            else None,
            event_time=float(row["event_time"]) if row["event_time"] else None,
            ttl_days=float(row["ttl_days"]),
            expires_at=float(row["expires_at"]),
            status=AtomStatus(row["status"]),
            reinforcement_count=int(row["reinforcement_count"]),
            decay_type=DecayType(row["decay_type"]),
            session_id=row["session_id"],
            persona_id=row["persona_id"],
            metadata=safe_json_dict(row["metadata"]),
        )


__all__ = ["AtomStore"]
