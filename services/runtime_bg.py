"""Background task scheduling helpers for DynamicsMemoryRuntime (extraction, feedback, impression, correction)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from chat_dynamics.sdk import IdleTickEvent, TurnEvent
from chat_dynamics.sdk.model_profiles import supports as supports_local

from .command_helpers import normalize_persona_id
from .extraction_policy import BASE_BATCH, BUSY_BATCH, TAIL_SECONDS
from .feedback_batches import select_batch

MAINTENANCE_INTERVAL_S = 3600.0
EXTRACT_FAILURE_COOLDOWN_S = 300.0
EXTRACT_BG_TIMEOUT_S = 110.0
MAX_EXTRACT_PER_TICK = 1
# Keep one reservation. A short local job can yield to the queue and request at
# most two extra bounded passes before the next regular heartbeat.
_BACKLOG_MIN = 42
_BACKLOG_EXTRA = 2
_BACKLOG_WINDOW = 45.0

IMPRESSION_BG_TIMEOUT_S = 95.0
IMPRESSION_FAILURE_COOLDOWN_S = 300.0
FEEDBACK_BG_TIMEOUT_S = 110.0
FEEDBACK_FAILURE_COOLDOWN_S = 300.0
CORRECTION_BG_TIMEOUT_S = 60.0


def cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return float(default)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _local_route(rt):
    route = (rt.config.get("provider_settings_background_llm_provider_id") or rt.config.get("learning_analysis_provider")
             or rt.config.get("provider_settings_llm_provider_id"))
    return supports_local(route, "structured")


def find_ready_extraction_umos(rt, event_umo, min_turns, now=None, *, include_tail=True):
    """Admit old small batches at idle and rotate only among eligible conversations."""
    local = _local_route(rt)
    now = time.time() if now is None else now
    clause, params = (" AND umo=?", [event_umo]) if event_umo else ("", [])
    # The extraction job rechecks this cutoff, even when a newer turn arrived while queued.
    age = now - TAIL_SECONDS if local and include_tail else None
    rows = rt.store.fetchall(
        "SELECT umo, COUNT(*) AS n FROM evidence "
        "WHERE extracted=0 AND hidden=0" + clause + " GROUP BY umo HAVING COUNT(*) >= ? OR MIN(timestamp) <= ? "
        "ORDER BY MIN(timestamp), umo", (*params, min_turns, age),
    )
    return [(str(r["umo"]), 1 if r["n"] < min_turns else min_turns) for r in rows if r["umo"]]


async def schedule_extractions(rt, event, now, *, _followup=0, _until=0.0):
    if rt.handle.disposed:
        return 0
    threshold = max(1, int(rt.config.get("extraction_min_turns", 6) or 6))
    local = _local_route(rt)
    if _followup and (not local or time.monotonic() >= _until or _followup > _BACKLOG_EXTRA):
        return 0
    if local and rt._inflight_extractions:
        return 0
    # Active sessions can suppress the global heartbeat. Once per minute include old conversations on
    # this account only. Do not let a heartbeat for one sender supply the persona for a different one.
    origin = str(event.umo or "")
    account, sep, _ = origin.partition(":")
    if _followup and not (account and sep):
        return 0
    sweep = local and bool(_followup or not origin or (sep and now - rt._last_extract_sweep.get(account, 0) >= 55))
    if sweep and origin and not _followup:
        rt._last_extract_sweep[account] = now
    floor = max(threshold, _BACKLOG_MIN if _followup == 1 else 28)
    if _followup:
        # Never use the small/old-tail exception for catch-up. Do not import
        # another session's persona, even from the event that funded the pass.
        targets = await rt.store.arun(lambda: find_ready_extraction_umos(rt, "", floor, now, include_tail=False))
        targets = [(u, threshold) for u, minimum in targets if minimum == floor]
    else:
        targets = await rt.store.arun(lambda: find_ready_extraction_umos(rt, "" if sweep else origin, threshold, now))
    if sweep and origin:
        targets = [row for row in targets if row[0].partition(":")[0] == account]
    if rt.handle.disposed or (local and rt._inflight_extractions) or local != _local_route(rt):
        return 0
    if _followup and time.monotonic() >= _until:
        return 0
    targets.sort(key=lambda row: rt._last_extract_run.get(row[0], 0.0))
    for umo, minimum in targets:
        if not rt._is_umo_allowed(umo) or umo in rt._inflight_extractions or now < rt._extract_cooldown_until.get(umo, 0.0):
            continue
        rt._inflight_extractions.add(umo)
        persona = normalize_persona_id(event.persona_id, rt.config) if not _followup and (not local or origin == umo) else ""
        remaining = [2 if local and not _followup else 1]
        reserved = [True]

        def release(u=umo, owned=reserved):
            if owned[0]:
                owned[0] = False
                rt._inflight_extractions.discard(u)

        async def run(u=umo, p=persona, min_turns=minimum, allowance=remaining, release_job=release):
            retry_after = 0.0
            cancelled = False
            attempted = False
            try:
                if (rt.handle.disposed or not rt._is_umo_allowed(u) or allowance[0] <= 0
                        or local != _local_route(rt) or (_followup and time.monotonic() >= _until)):
                    return
                # A queued catch-up may outlive a policy change, a manual extraction
                # or a quiet period. Never turn it into a normal tiny tail job.
                if _followup:
                    count = await rt.store.arun(lambda: rt.store.fetchone(
                        "SELECT COUNT(*) AS n FROM evidence WHERE umo=? AND hidden=0 AND extracted=0", (u,)))
                    if (rt.handle.disposed or not _local_route(rt) or not rt._is_umo_allowed(u)
                            or time.monotonic() >= _until or not count or count["n"] < floor
                            or int(rt.config.get("extraction_min_turns", 6) or 6) != threshold
                            or time.time() < rt._extract_cooldown_until.get(u, 0.0)):
                        return
                began = time.monotonic()
                attempted = True
                tail = local and min_turns < threshold
                kwargs = {"tail_before": now - TAIL_SECONDS} if tail else {}
                result = await rt.extraction_service.extract_pending_turns(u, persona_id=p, min_turns=min_turns, **kwargs)
                allowance[0] -= 1
                # One extra short batch for a large backlog. Foreground work still preempts the job.
                # Do not extend a tail batch or hold up a waiting background task.
                if (allowance[0] > 0 and _local_route(rt) and not rt.handle.disposed and not result.get("error")
                        and result.get("processed_turns", 0) in (BASE_BATCH, BUSY_BATCH) and time.monotonic() - began < 20
                        and min_turns == threshold and rt._is_umo_allowed(u)
                        and not rt.handle.llm.stats().get("bg_pending")):
                    pending = await rt.store.arun(lambda: rt.store.fetchone(
                        "SELECT COUNT(*) AS n FROM evidence WHERE umo=? AND hidden=0 AND extracted=0", (u,)))
                    if (pending and pending["n"] >= max(28, threshold) and not rt.handle.disposed
                            and _local_route(rt) and rt._is_umo_allowed(u) and not rt.handle.llm.stats().get("bg_pending")):
                        result = await rt.extraction_service.extract_pending_turns(u, persona_id=p, min_turns=threshold)
                        allowance[0] -= 1
                if result.get("error"):
                    retry_after = 12.0 if result.get("split") or result.get("deferred") else EXTRACT_FAILURE_COOLDOWN_S
                elif result.get("reason") == "below_min_turns":
                    retry_after = 60.0
            except asyncio.CancelledError:
                # The gateway owns a preempted job until re-run or on_drop. Keep its reservation.
                cancelled = True
                raise
            except Exception:
                retry_after = EXTRACT_FAILURE_COOLDOWN_S
                raise
            finally:
                if not cancelled:
                    release_job()
                    if retry_after:
                        rt._extract_cooldown_until[u] = time.time() + retry_after
                    elif attempted:
                        rt._extract_cooldown_until.pop(u, None)

            # Grant a fresh place at the back of the queue, never keep a slot
            # through another plugin's turn. The next job must pass admission again.
            if (local and min_turns == threshold and not retry_after and not result.get("error")
                    and result.get("processed_turns") in (BASE_BATCH, BUSY_BATCH) and not rt.handle.disposed
                    and _followup < _BACKLOG_EXTRA and time.monotonic() - began < 20
                    and rt._is_umo_allowed(u) and _local_route(rt)):
                # If preempted during the lookup, the completed pass cannot run again.
                allowance[0] = 0
                cutoff = _until if _followup else began + _BACKLOG_WINDOW
                next_tick = IdleTickEvent(umo=u, persona_id="", now=time.time(), idle_seconds=0.0)
                await schedule_extractions(rt, next_tick, next_tick.now, _followup=_followup + 1, _until=cutoff)

        try:
            ok = rt.handle.llm.submit_background(run, name=f"memory-extract:{umo}", timeout=EXTRACT_BG_TIMEOUT_S,
                                                 on_drop=release)
        except BaseException:
            release()
            raise
        if ok:
            rt._last_extract_run[umo] = time.monotonic()
            if len(rt._last_extract_run) > 2048:
                oldest = min(rt._last_extract_run, key=rt._last_extract_run.get)
                rt._last_extract_run.pop(oldest, None)
            return 1
        release()
        if local:
            return 0
    return 0


def find_ready_feedback_target(rt: Any, event_umo: str, persona_id: str, now: float) -> tuple[str, bool, bool]:
    min_w = max(0.0, cfg_float(rt.config, "feedback_window_min_seconds", 60.0))
    max_w = max(min_w, cfg_float(rt.config, "feedback_window_max_seconds", 300.0))
    fup_n = max(1, int(cfg_float(rt.config, "feedback_window_followup_count", 6.0)))
    min_distill = max(1, int(cfg_float(rt.config, "feedback_distill_min_cases", 10.0)))

    def allowed(u: str) -> bool:
        return rt._is_umo_allowed(u) and u not in rt._inflight_feedback and now >= rt._feedback_cooldown_until.get(u, 0.0)

    matured = rt.store.feedback.find_matured_pending(
        event_umo, persona_id=persona_id, now=now, min_wait_s=min_w, max_wait_s=max_w,
        followup_trigger_count=fup_n, limit=1, accept_umo=allowed,
    )
    if matured:
        return matured[0]["feedback"].umo, True, False

    ready = select_batch(rt.store, event_umo, persona_id, min_distill, now=now, ready_only=True, accept_umo=allowed)
    if ready.content:
        return ready.content[0].umo, False, True
    return "", False, False


async def schedule_feedback_cycle(rt: Any, event: IdleTickEvent, now: float) -> bool:
    is_heartbeat = bool((event.metadata or {}).get("heartbeat")) or not str(event.umo or "").strip()
    eff_p = "" if is_heartbeat else normalize_persona_id(event.persona_id, rt.config)
    target_umo, has_eval, has_distill = await rt.store.arun(
        lambda: find_ready_feedback_target(rt, event.umo, eff_p, now)
    )
    if not target_umo:
        return False
    rt._inflight_feedback.add(target_umo)
    min_distill = max(1, int(cfg_float(rt.config, "feedback_distill_min_cases", 10.0)))

    async def _run_feedback(u: str = target_umo, p: str = eff_p, do_eval: bool = has_eval, do_distill: bool = has_distill) -> None:
        if rt.handle.disposed or not rt._is_umo_allowed(u) or rt.config.get("feedback_learning_enabled", True) is False:
            rt._inflight_feedback.discard(u)
            return
        failed = cancelled = False
        try:
            if do_eval:
                res = await rt.feedback_eval.evaluate_matured_batch(u, persona_id=p)
                failed = bool(res.get("error"))
            if not failed and not rt.handle.disposed:
                should_distill = do_distill
                if not should_distill:
                    ready = await rt.store.arun(lambda: select_batch(rt.store, u, p, min_distill, ready_only=True))
                    should_distill = bool(ready.content)
                if should_distill and not rt.handle.disposed:
                    # Distillation has durable per-case backoff. Keep evaluation available.
                    await rt.feedback_distill.distill_lessons(u, persona_id=p)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except BaseException:
            failed = True
            raise
        finally:
            if not cancelled and not rt.handle.disposed:
                if failed:
                    rt._feedback_cooldown_until[u] = time.time() + FEEDBACK_FAILURE_COOLDOWN_S
                else:
                    rt._feedback_cooldown_until.pop(u, None)
            if not cancelled:
                rt._inflight_feedback.discard(u)

    ok = rt.handle.llm.submit_background(
        _run_feedback,
        name=f"feedback:{target_umo}",
        timeout=FEEDBACK_BG_TIMEOUT_S,
        on_drop=lambda u=target_umo: rt._inflight_feedback.discard(u),
    )
    if not ok:
        rt._inflight_feedback.discard(target_umo)
    return ok


def schedule_impression_refresh(
    rt: Any, umo: str, member_id: str, *, persona_id: str = "", member_name: str = "", reason: str = ""
) -> bool:
    if (not umo or not member_id or rt.handle.disposed or rt.config.get("impression_enabled", True) is False
            or rt.config.get("learning_enabled") is False):
        return False
    key = (umo, str(member_id))
    now = time.time()
    if key in rt._inflight_impressions or now < rt._impression_cooldown_until.get(key, 0.0):
        return False
    rt._inflight_impressions.add(key)

    async def _run(u: str = umo, m: str = str(member_id), p: str = persona_id, n: str = member_name, r: str = reason) -> None:
        if rt.handle.disposed:
            rt._inflight_impressions.discard((u, m))
            return
        failed = cancelled = False
        try:
            res = await rt.impression_service.refresh_member_impression(
                u, m, persona_id=p, member_name=n, reason=r, actor="system"
            )
            failed = not bool(res.get("ok"))
        except asyncio.CancelledError:
            cancelled = True
            raise
        except BaseException:
            failed = True
            raise
        finally:
            if not cancelled and not rt.handle.disposed:
                if failed:
                    rt._impression_cooldown_until[(u, m)] = time.time() + IMPRESSION_FAILURE_COOLDOWN_S
                else:
                    rt._impression_cooldown_until.pop((u, m), None)
            if not cancelled:
                rt._inflight_impressions.discard((u, m))

    ok = rt.handle.llm.submit_background(
        _run,
        name=f"impression:{umo}:{member_id}",
        timeout=IMPRESSION_BG_TIMEOUT_S,
        on_drop=lambda k=key: rt._inflight_impressions.discard(k),
    )
    if not ok:
        rt._inflight_impressions.discard(key)
    return ok


def schedule_memory_correction(rt: Any, event: TurnEvent, *, evidence_id: int, detection: dict[str, Any]) -> bool:
    if rt.handle.disposed:
        return False
    key = f"{event.umo}:{evidence_id or event.message_id}"
    if key in rt._inflight_corrections:
        return False
    rt._inflight_corrections.add(key)

    async def _run(ev: TurnEvent = event, eid: int = evidence_id, det: dict[str, Any] = detection, k: str = key) -> None:
        cancelled = False
        try:
            if not rt.handle.disposed:
                await rt.memory_correction.process_quoted_correction(ev, evidence_id=eid, detection=det)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if not cancelled:
                rt._inflight_corrections.discard(k)

    ok = rt.handle.llm.submit_background(
        _run,
        name=f"memory-correct:{event.umo}",
        timeout=CORRECTION_BG_TIMEOUT_S,
        on_drop=lambda k=key: rt._inflight_corrections.discard(k),
    )
    if not ok:
        rt._inflight_corrections.discard(key)
    return ok
