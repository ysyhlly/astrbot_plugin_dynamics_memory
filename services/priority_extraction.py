"""Coalesce durable group-extraction hints. Only the SDK queue runs the model."""
from __future__ import annotations

import asyncio
import time
from contextvars import Context

from .extraction_batches import eligible_batch
from .extraction_commit import local_batch
from .extraction_lean import is_priority_turn
from .extraction_policy import TAIL_SECONDS
from .memory_mode import lean_enabled
from .runtime_bg import _local_route, background_paused, enqueue_idle, enqueue_priority, find_ready_extraction_umos

_MERGE_SECONDS = 20.0
_ROOM_INTERVAL = 30.0
_SWEEP_INTERVAL = 55.0
_LOOKBACK = 64


class PriorityExtractionScheduler:
    def __init__(self, runtime):
        self.rt = runtime
        self.closed = False
        self._timers = {}
        self._next = {}
        self._swept = {}
        self._urgent = set()
        self._waiting = {}

    def close(self):
        self.closed = True
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()
        self._next.clear()
        self._swept.clear()
        self._urgent.clear()
        self._waiting.clear()

    def _enabled(self, umo):
        return (not self.closed and not self.rt.handle.disposed and lean_enabled(self.rt.config, umo)
                and not _local_route(self.rt))

    def _candidate(self, turn):
        service = self.rt.extraction_service
        return (turn is not None and is_priority_turn(turn)
                and service._deferred_until.get(turn.id, 0) <= time.monotonic() and eligible_batch(service, [turn]))

    def notify(self, turn):
        if turn is None or not self._enabled(turn.umo) or turn.umo in self._timers:
            return
        if (turn.id > 0 and is_priority_turn(turn)
                and self.rt._is_umo_allowed(turn.umo, turn.group_id, sender_id=turn.sender_id)):
            self._arm(turn.umo, turn.id, _MERGE_SECONDS)

    def _arm(self, room, eid, delay):
        # A burst must not move the first deadline. Keep only the evidence ID in the timer.
        delay = max(delay, self._next.get(room, 0) - time.monotonic())
        self._timers[room] = asyncio.get_running_loop().call_later(
            delay, self._fire, room, eid, context=Context(),
        )

    def _fire(self, room, eid):
        self._timers.pop(room, None)
        if not self._enabled(room) or background_paused(self.rt):
            return
        if room in self.rt._inflight_extractions:
            # Preserve the hint for a message that arrived while an older batch was in flight.
            self._arm(room, eid, 10.0)
            return
        if time.time() < self.rt._extract_cooldown_until.get(room, 0):
            return
        if enqueue_priority(self.rt, room, eid):
            self._urgent.add(room)
            self._next[room] = time.monotonic() + _ROOM_INTERVAL

    def missed_idle(self, room, now):
        if room in self._urgent:
            self._waiting[room] = now

    def release(self, room):
        self._urgent.discard(room)
        return self._waiting.pop(room, None)

    def _recent(self, room):
        rows = self.rt.store.fetchall(
            "SELECT * FROM evidence WHERE umo=? AND extracted=0 AND hidden=0 AND role='user' "
            "ORDER BY id DESC LIMIT ?", (room, _LOOKBACK),
        )
        return [self.rt.store._row_to_evidence(row) for row in rows]

    async def pending(self, room, eid):
        def resolve():
            turn = self.rt.store.get_evidence(eid)
            if turn and turn.umo == room and self._candidate(turn):
                return eid
            # The original may have been recalled or processed during the coalescing window.
            return next((t.id for t in self._recent(room) if self._candidate(t)), 0)

        selected = await self.rt.store.arun(resolve)
        return selected if self._enabled(room) and not background_paused(self.rt) else 0

    async def resume_idle(self, room, now):
        """A long priority job must not absorb every regular tick in a busy room."""
        if not self._enabled(room) or background_paused(self.rt):
            return
        threshold = max(1, int(self.rt.config.get("extraction_min_turns", 6) or 6))
        turns = await self.rt.store.arun(
            lambda: local_batch(self.rt.extraction_service, room, threshold, lean=True)
        )
        if not turns or not self._enabled(room) or background_paused(self.rt):
            return
        if len(turns) >= threshold or turns[0].timestamp <= now - TAIL_SECONDS:
            enqueue_idle(self.rt, room, now, threshold, len(turns) < threshold)

    def _discover(self, account, threshold, now):
        # Apply the same visibility rules as the worker before counting the oldest eligible turns.
        rooms = find_ready_extraction_umos(self.rt, "", 1, now, include_tail=False)
        targets, hints = [], []
        for room, _ in rooms:
            if (account and room.partition(":")[0] != account) or not self._enabled(room):
                continue
            turns = local_batch(self.rt.extraction_service, room, max(_LOOKBACK, threshold), lean=True)
            if len(turns) >= threshold:
                targets.append((room, threshold))
            elif turns and turns[0].timestamp <= now - TAIL_SECONDS:
                targets.append((room, 1))
            if len(turns) >= _LOOKBACK:
                turns = self._recent(room)
            candidate = next((turn for turn in turns if self._candidate(turn)), None)
            if candidate:
                hints.append((room, candidate.id, max(0, candidate.timestamp + _MERGE_SECONDS - now)))
        return targets, hints

    async def sweep(self, event, now):
        """Find cold rooms even when the host sends only active per-session heartbeats."""
        account = str(event.umo or "").partition(":")[0]
        if self.closed or now < self._swept.get(account, -_SWEEP_INTERVAL) + _SWEEP_INTERVAL:
            return []
        self._next = {u: at for u, at in self._next.items() if at > time.monotonic()}
        self._swept[account] = now
        threshold = max(1, int(self.rt.config.get("extraction_min_turns", 6) or 6))
        targets, hints = await self.rt.store.arun(lambda: self._discover(account, threshold, now))
        for room, eid, delay in hints:
            if self._enabled(room) and room not in self._timers and room not in self.rt._inflight_extractions:
                self._arm(room, eid, min(_MERGE_SECONDS, delay))
        return [(room, minimum) for room, minimum in targets if self._enabled(room)]
