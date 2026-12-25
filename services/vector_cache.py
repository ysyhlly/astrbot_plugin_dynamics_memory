"""Bounded LRU float16 vector matrix cache for fast off-loop memory similarity search."""

from __future__ import annotations

import array
import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..models import MemoryRecord

_NUMPY_MOD: Any = None
_NUMPY_CHECKED = False
_CHUNK_ROWS = 2048


def _lazy_numpy() -> Any:
    """Lazy-import numpy so importing dynamics_memory keeps heavy libraries unloaded."""
    global _NUMPY_MOD, _NUMPY_CHECKED
    if not _NUMPY_CHECKED:
        _NUMPY_CHECKED = True
        try:
            import numpy as np  # type: ignore[import-not-found]

            _NUMPY_MOD = np
        except ImportError:
            _NUMPY_MOD = None
    return _NUMPY_MOD


@dataclass(slots=True)
class _CacheEntry:
    version: tuple[int, int]
    memory_ids: list[int]
    norm_matrix: Any  # np.ndarray[float16] | None
    fallback_vecs: list[tuple[int, tuple[float, ...]]] | None
    byte_size: int
    dim: int = 0
    extra_buckets: dict[int, tuple[list[int], Any]] = field(default_factory=dict)


def _empty_entry(version: tuple[int, int]) -> _CacheEntry:
    return _CacheEntry(version=version, memory_ids=[], norm_matrix=None, fallback_vecs=None, byte_size=64)


def _build_entry(rows: list[tuple[int, bytes]], version: tuple[int, int], *, np_mod: Any) -> _CacheEntry:
    if not rows:
        return _empty_entry(version)

    if np_mod is not None:
        by_dim: dict[int, tuple[list[int], list[bytes]]] = {}
        for mid, blob in rows:
            nbytes = len(blob)
            if nbytes < 4 or (nbytes & 3) != 0:
                continue
            bucket = by_dim.setdefault(nbytes >> 2, ([], []))
            bucket[0].append(mid)
            bucket[1].append(blob)
        built: dict[int, tuple[list[int], Any]] = {}
        for dim, (ids, blobs) in by_dim.items():
            mat = np_mod.frombuffer(b"".join(blobs), dtype=np_mod.float32).reshape(len(ids), dim)
            norms = np_mod.linalg.norm(mat, axis=1)
            valid = norms > 1e-12
            if not bool(valid.any()):
                continue
            if bool(valid.all()):
                valid_ids = ids
                norm_f16 = (mat / norms[:, np_mod.newaxis]).astype(np_mod.float16)
            else:
                valid_ids = [mid for mid, keep in zip(ids, valid.tolist(), strict=False) if keep]
                norm_f16 = (mat[valid] / norms[valid, np_mod.newaxis]).astype(np_mod.float16)
            built[dim] = (valid_ids, norm_f16)
        if not built:
            return _empty_entry(version)
        primary_dim = max(built, key=lambda d: len(built[d][0]))
        primary_ids, primary_mat = built.pop(primary_dim)
        total_bytes = int(primary_mat.nbytes) + len(primary_ids) * 16 + 128
        for e_ids, e_mat in built.values():
            total_bytes += int(e_mat.nbytes) + len(e_ids) * 16
        return _CacheEntry(version, primary_ids, primary_mat, None, total_bytes, primary_dim, built)

    fb_vecs: list[tuple[int, tuple[float, ...]]] = []
    byte_size = 128
    for mid, blob in rows:
        if len(blob) < 4 or (len(blob) & 3) != 0:
            continue
        arr = array.array("f")
        arr.frombytes(blob)
        v_norm = math.sqrt(sum(v * v for v in arr))
        if v_norm <= 1e-12:
            continue
        unit = tuple(v / v_norm for v in arr)
        fb_vecs.append((mid, unit))
        byte_size += len(unit) * 28 + 80
    return _CacheEntry(version, [mid for mid, _ in fb_vecs], None, fb_vecs, byte_size, len(fb_vecs[0][1]) if fb_vecs else 0)


def _score_entry(entry: _CacheEntry, query_vec: Sequence[float], *, limit: int, min_sim: float, np_mod: Any) -> list[tuple[int, float]]:
    q_dim = len(query_vec)
    if q_dim <= 0 or limit <= 0:
        return []
    eff_min = min(0.95, max(0.0, float(min_sim)))

    if entry.norm_matrix is not None and np_mod is not None:
        if q_dim == entry.dim:
            ids, mat = entry.memory_ids, entry.norm_matrix
        elif q_dim in entry.extra_buckets:
            ids, mat = entry.extra_buckets[q_dim]
        else:
            return []
        if not ids:
            return []
        q = np_mod.asarray(query_vec, dtype=np_mod.float32)
        q_norm = float(np_mod.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q_unit = q / q_norm
        n_rows = mat.shape[0]
        if n_rows <= _CHUNK_ROWS:
            sims = mat.astype(np_mod.float32) @ q_unit
        else:
            sims = np_mod.empty(n_rows, dtype=np_mod.float32)
            for start in range(0, n_rows, _CHUNK_ROWS):
                end = min(start + _CHUNK_ROWS, n_rows)
                sims[start:end] = mat[start:end].astype(np_mod.float32) @ q_unit
        idxs = np_mod.flatnonzero(sims > eff_min)
        if idxs.size == 0:
            return []
        keep_k = max(limit * 4, 256)
        cand_idxs = idxs[np_mod.argpartition(-sims[idxs], keep_k - 1)[:keep_k]] if idxs.size > keep_k else idxs
        scored = [(ids[int(i)], max(0.0, float(sims[int(i)]))) for i in cand_idxs.tolist()]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]

    if entry.fallback_vecs:
        q_list = [float(x) for x in query_vec]
        q_norm = math.sqrt(sum(x * x for x in q_list))
        if q_norm <= 1e-12:
            return []
        q_unit_list = [x / q_norm for x in q_list]
        scored = [
            (mid, max(0.0, float(sim)))
            for mid, unit in entry.fallback_vecs
            if len(unit) == q_dim and (sim := sum(a * b for a, b in zip(q_unit_list, unit, strict=False))) > eff_min
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]
    return []


class MemoryVectorCache:
    """Thread-safe bounded LRU cache of normalized memory vector matrices keyed by (umos, persona_id)."""

    def __init__(self, *, max_mb: float = 64.0, force_fallback: bool = False) -> None:
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[tuple[str, ...], str, tuple | None], _CacheEntry] = OrderedDict()
        self._total_bytes: int = 0
        self._max_bytes: int = max(0, int(float(max_mb) * 1024 * 1024))
        self._force_fallback = bool(force_fallback)
        self._hits = self._misses = self._evictions = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def configure(self, *, max_mb: Any = None) -> None:
        if max_mb is None or max_mb == "":
            return
        try:
            new_max = max(0, int(float(max_mb) * 1024 * 1024))
        except (TypeError, ValueError):
            return
        with self._lock:
            if new_max != self._max_bytes:
                self._max_bytes = new_max
                self._evict_to_budget(0)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits, "misses": self._misses, "evictions": self._evictions,
                "entries": len(self._entries), "total_bytes": self._total_bytes, "max_bytes": self._max_bytes,
            }

    def _evict_to_budget(self, incoming_bytes: int) -> None:
        while self._entries and (self._total_bytes + incoming_bytes) > self._max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - evicted.byte_size)
            self._evictions += 1

    def _put(self, key: tuple[tuple[str, ...], str, tuple | None], entry: _CacheEntry) -> None:
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes = max(0, self._total_bytes - old.byte_size)
            if self._max_bytes <= 0 or entry.byte_size > self._max_bytes:
                return
            self._evict_to_budget(entry.byte_size)
            self._entries[key] = entry
            self._total_bytes += entry.byte_size

    def search(
        self, store: Any, umo: str | Sequence[str], query_vec: Sequence[float], *,
        persona_id: str = "", limit: int = 24, min_sim: float = 0.05, fetch_limit: int = 20000,
    ) -> list[tuple[MemoryRecord, float]]:
        """Run cached matrix-vector search (inside `store.arun`), then load full records only for Top-K IDs."""
        if not query_vec:
            return []
        umos = [str(umo).strip()] if isinstance(umo, str) else [str(u).strip() for u in dict.fromkeys(umo) if str(u).strip()]
        umos = [u for u in umos if u]
        if not umos:
            return []

        space = getattr(query_vec, "space", None)
        key = (tuple(sorted(umos)), str(persona_id or ""), space)
        priv_fn = getattr(store, "get_privacy_revision", None)
        version = (int(getattr(store, "vector_version", 0)), int(priv_fn(umos)) if callable(priv_fn) else 0)
        np_mod = None if self._force_fallback else _lazy_numpy()

        entry: _CacheEntry | None = None
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached.version == version:
                self._entries.move_to_end(key)
                self._hits += 1
                entry = cached
        if entry is None:
            with self._lock:
                self._misses += 1
            rows = store.fetch_memory_vector_rows(umos, persona_id=persona_id, limit=fetch_limit, space=space)
            entry = _build_entry(rows, version, np_mod=np_mod)
            self._put(key, entry)

        top_pairs = _score_entry(entry, query_vec, limit=max(1, int(limit)), min_sim=min_sim, np_mod=np_mod)
        if not top_pairs:
            return []
        records = store.get_memories_by_ids([mid for mid, _ in top_pairs])
        rec_by_id = {r.id: r for r in records}
        return [(rec_by_id[mid], score) for mid, score in top_pairs if mid in rec_by_id]
