"""Rate-limited idle backfill. The database, not the queue, owns unfinished work."""
from __future__ import annotations

import asyncio
import logging
import time
from contextvars import Context

from ..store import raw_index
from .memory_mode import index_space, lean_enabled, raw_enabled, raw_space, source_allowed

logger = logging.getLogger(__name__)
_BATCH = 10
_INTERVAL = 10.0
_PASSES = 6
_EMPTY_RECHECK = 900.0
_SIGNATURE = "raw_index_last_signature"


class RawIndexer:
    def __init__(self, store, handle, config):
        self.store = store
        self.handle = handle
        self.config = config
        self._lock = asyncio.Lock()
        self._scheduled = False
        self._next_run = 0.0
        self._last_room = ""
        self._rooms = set()
        self._fresh = {}
        self._quiet_until = {}
        self._older_before = {}
        self._history_next = set()
        self._round = 0
        self._remaining = 0
        self._renew_at = 0.0
        self._timer = None
        self._closed = False

    def _allowed(self, turn):
        return not self._closed and not self.handle.disposed and source_allowed(self.handle.hub, self.config, turn, store=self.store)

    def _enabled(self, umo):
        return (not self._closed and not self.handle.disposed and self.config.get("enable_vectors", True)
                and raw_enabled(self.config, umo))

    def notify(self, umo):
        """Wake a quiet room without reserving a worker on the ingestion path."""
        if self._enabled(umo):
            self._rooms.add(umo)
            self._quiet_until.pop(umo, None)
            self._fresh[umo] = self._fresh.get(umo, 0) + 1
            self._arm()

    def close(self):
        self._closed = True
        self._remaining = 0
        self._scheduled = False
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _route(self):
        provider = str(self.config.get("embedding_provider_id") or "").strip()
        signature = self.handle.llm.embedding_signature(provider)
        return provider, signature

    def _space(self, signature):
        if not signature[-1]:
            last = self.store.get_setting(_SIGNATURE)
            if isinstance(last, list) and len(last) == 4 and tuple(last[:3]) == signature[:3]:
                return index_space(last)
        return index_space(signature)

    async def status(self, umo):
        data = {"enabled": raw_enabled(self.config, umo), "lean": lean_enabled(self.config, umo),
                "indexing": self._enabled(umo)}
        if not data["indexing"]:
            return data
        try:
            _, signature = self._route()
        except Exception as exc:
            return {**data, "indexing": False, "error": type(exc).__name__}
        counts = await self.store.arun(lambda: raw_index.counts(
            self.store, umo, self._space(signature), allowed=self._allowed,
        ))
        return {**data, **counts}

    async def run_once(self, umo):
        """Commit at most one bounded batch, checking source policy and model identity after each wait."""
        async with self._lock:
            if not self._enabled(umo):
                return 0
            provider, signature = self._route()
            before = self._older_before.get(umo) if umo in self._history_next else None

            def read():
                space = self._space(signature)
                # Newest-first alone can starve the tail of a room with continuous arrivals.
                if before is not None:
                    older = raw_index.pending(self.store, umo, space, _BATCH,
                                              allowed=lambda t: t.id < before and self._allowed(t))
                    if older:
                        return space, older, True
                return space, raw_index.pending(self.store, umo, space, _BATCH, allowed=self._allowed), False

            space, turns, historical = await self.store.arun(read)
            if not self._enabled(umo):
                return 0
            if before is not None and not historical:
                self._older_before.pop(umo, None)
                self._history_next.discard(umo)
            if not turns:
                retry = await self.store.arun(lambda: self.store.fetchone(
                    "SELECT min(retry_at) AS due FROM raw_inputs WHERE umo=? AND space=? AND retry_at>?",
                    (umo, space, time.time()),
                ))
                if umo not in self._fresh:
                    delay = min(_EMPTY_RECHECK, retry["due"] - time.time()) if retry["due"] else _EMPTY_RECHECK
                    self._quiet_until[umo] = time.monotonic() + max(_INTERVAL, delay)
                return 0
            if not await self.store.arun(lambda: raw_index.current(self.store, turns, allowed=self._allowed)):
                return 0
            if not self._enabled(umo) or (provider, signature) != self._route():
                return 0
            if self._scheduled:
                self._next_run = time.monotonic() + _INTERVAL
            try:
                vectors = await self.handle.llm.embed([turn.text for turn in turns], provider_id=provider,
                                                      timeout=20.0, umo=umo)
                if not self._enabled(umo) or (provider, signature) != self._route():
                    return 0
                if not vectors or len(vectors) != len(turns):
                    raise ValueError("incomplete embedding result")
                actual = (*signature[:3], len(vectors[0]))
                actual_space = index_space(actual)
                if (signature[-1] and signature != actual) or any(
                    raw_space(v, provider) != actual_space for v in vectors
                ):
                    raise ValueError("embedding route or dimension changed")

                def commit():
                    if not self._enabled(umo):
                        return 0
                    with self.store.transaction() as db:
                        if not db.in_transaction:
                            db.execute("BEGIN IMMEDIATE")
                        written = raw_index.put(self.store, turns, vectors, actual_space, allowed=self._allowed)
                        if written and actual_space != space:
                            raw_index.resolve_dimension(db, index_space(signature), actual_space)
                            self.store.set_setting(_SIGNATURE, actual)
                        return written

                written = await self.store.arun(commit)
            except Exception as exc:
                if self._enabled(umo):
                    await self.store.arun(lambda: raw_index.failed(self.store, turns, space, allowed=self._allowed))
                logger.warning("Original message indexing deferred (%s)", type(exc).__name__)
                return 0
            if historical:
                self._older_before[umo] = min(turn.id for turn in turns)
                self._history_next.discard(umo)
            elif len(turns) == _BATCH:
                self._older_before.setdefault(umo, min(turn.id for turn in turns))
                self._history_next.add(umo)
            return written

    async def schedule(self, event):
        # One bounded series per host heartbeat. A new tick refreshes, never stacks, the allowance.
        if self._closed or self.handle.disposed or (event.metadata or {}).get("idle_batch_end") is False:
            return
        if not self.config.get("raw_memory_groups") or not self.config.get("enable_vectors", True):
            self._remaining = 0
            self._renew_at = 0.0
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            return
        rows = await self.store.arun(lambda: self.store.fetchall("SELECT DISTINCT umo FROM evidence ORDER BY umo"))
        if self._closed or self.handle.disposed:
            return
        self._rooms = {row["umo"] for row in rows if self._enabled(row["umo"])}
        self._rooms.update(room for room in self._fresh if self._enabled(room))
        now = time.monotonic()
        if now >= self._renew_at:
            self._remaining = _PASSES
            self._renew_at = now + (_PASSES - 1) * _INTERVAL
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._dispatch()

    def _ready(self):
        now = time.monotonic()
        return [room for room in self._rooms if now >= self._quiet_until.get(room, 0) and self._enabled(room)]

    def _arm(self):
        if self._timer is None and self._remaining and not self._scheduled and self._ready():
            delay = max(0.0, self._next_run - time.monotonic())
            self._timer = asyncio.get_running_loop().call_later(delay, self._dispatch, context=Context())

    def _dispatch(self):
        self._timer = None
        if self._scheduled or not self._remaining:
            return
        if time.monotonic() < self._next_run:
            self._arm()
            return
        ready = sorted(self._ready())
        if not ready:
            return
        # Reserve every third pass for the historical rotation even under continuous load.
        urgent = [u for u in ready if u in self._fresh]
        if urgent and self._round % 3 != 2:
            room = max(urgent, key=self._fresh.get)
        else:
            room = next((u for u in ready if u > self._last_room), ready[0])
            self._last_room = room
        self._round += 1
        self._remaining -= 1
        self._next_run = time.monotonic() + _INTERVAL
        self._scheduled = True
        reserved = True

        def release():
            nonlocal reserved
            if reserved:
                reserved = False
                self._scheduled = False
                self._arm()

        async def process():
            if not reserved or not self._enabled(room):
                release()
                return
            self._fresh.pop(room, None)
            try:
                await self.run_once(room)
            except asyncio.CancelledError:
                # The gateway may requeue a preempted job. Only on_drop releases it on cancellation.
                raise
            except Exception as exc:
                logger.warning("Original message backfill suspended for this tick (%s)", type(exc).__name__)
            release()

        queued = False
        try:
            queued = self.handle.llm.submit_background(
                process, name=f"memory-index:{room}", timeout=30.0, on_drop=release, deferrable_umo=room,
            )
        finally:
            if not queued:
                release()
