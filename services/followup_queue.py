"""Lightweight Natural Follow-Up Queue (`followup_cues`: group=purely reactive, private=ultra-low-freq proactive)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from chat_dynamics.sdk import ExtensionHandle
from chat_dynamics.sdk.followup import matches_topic

from ..defaults import DEFAULT_CONFIG
from ..models import EvidenceTurn, MemoryRecord
from ..store import UnifiedMemoryStore
from ..store.cue_sources import VISIBLE_CUE, cue_origin
from . import continuation
from .command_helpers import normalize_persona_id
from .cue_context import dated_source, inspect_cue, progress_report, reactive_match, referenced, render_cue
from .decision_context import compute_speaker_familiarity
from .preference_access import get_preferences
from .speaker_recall import is_group_umo
from .speaker_recall import is_private_umo as private_scope

logger = logging.getLogger("dynamics_memory.followup_queue")

CORE_OUTREACH_DISPATCH_PATH = "/api/dynamics/core/outreach/dispatch"
_PROACTIVE_SETTING_KEY = "followup_proactive_last_sent"

_MIN_DELAY_HOURS = 12.0
_MAX_TTL_HOURS = 72.0
_PRIVATE_COOLDOWN_HOURS = 72.0
_DAYTIME_START_HOUR = 9
_DAYTIME_END_HOUR = 22
_MAX_PENDING_PER_MEMBER = 2

_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("exam", re.compile(r"(?:考试|期末|期中|面试|答辩|笔试|考公|考研|四六级|雅思|托福|测验|体检|比赛)")),
    ("gacha", re.compile(r"(?:抽卡|十连|池子|保底|大保底|小保底|抽池|捞卡|出金|歪了|up池)", re.IGNORECASE)),
    ("game", re.compile(r"(?:开黑|排位|上分|打本|副本|联机|通关|冲分|打(?:游戏|尖塔|瓦|cs|lol|团)|新版本|发售)", re.IGNORECASE)),
    ("promise", re.compile(r"(?:答应|约定|说好|回头(?:给|发|看|写|做)|到时候(?:再|去|发|看)|改天(?:一起|去)|下次(?:带|一起))")),
)
_TIME_BOUND_RE = re.compile(
    r"(?:明天|明早|明晚|今晚|今天下午|今天晚上|后天|周末|周[一二三四五六日天]|下周|等会|待会|马上|过两天|这几天|准备去|打算去|要去|准备)"
)


def is_private_umo(umo: str, *, group_id: str = "", is_private: bool | None = None) -> bool:
    """Strictly determine whether a session is private chat (NEVER classify group chats as private)."""
    return not str(group_id or "").strip() and is_private is not False and private_scope(umo)


def _match_cue_category(text: str, *, atom_type: str = "") -> str:
    raw = str(text or "").strip()
    if not raw or len(raw) < 4:
        return ""
    for cat, pat in _CUE_PATTERNS:
        if pat.search(raw):
            return cat
    if atom_type == "planned" and _TIME_BOUND_RE.search(raw):
        return "event"
    return ""


def _build_cue_key(category: str, summary: str) -> str:
    norm = re.sub(r"[\s，。！？!?、；;：:\"'（）()\[\]【】]+", "", summary.casefold())
    digest = hashlib.sha1(f"{category}:{norm[:80]}".encode()).hexdigest()[:12]
    return f"{category}_{digest}"


class FollowupQueueService:
    """Manages `followup_cues` capture, reactive group injection, and ultra-low-frequency private proactive outreach."""

    def __init__(self, store: UnifiedMemoryStore, config: dict[str, Any] | None = None, *, allowed=None, hub=None) -> None:
        self.store = store
        self._hub = hub
        self._allowed = allowed
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)

    def _cfg_hours(self, key: str, default: float, *, low: float, high: float) -> float:
        raw = self.config.get(key, default)
        try:
            val = float(raw) if raw not in (None, "") else float(default)
        except (TypeError, ValueError):
            val = float(default)
        return max(low, min(high, val))

    def _is_hidden(self, umo: str, member_id: str) -> bool:
        if self._allowed and not self._allowed(umo, sender_id=member_id):
            return True
        if self._hub and not get_preferences(umo, member_id, hub=self._hub)["remember"]:
            return True
        return self.store.fetchone(
            "SELECT 1 FROM privacy_hides WHERE umo = ? AND target_type = 'member' AND target_id = ?",
            (umo, str(member_id)),
        ) is not None

    def enqueue_cue(
        self,
        *,
        umo: str,
        member_id: str,
        summary: str,
        category: str = "event",
        member_name: str = "",
        persona_id: str = "",
        is_private: bool | None = None,
        group_id: str = "",
        source_evidence_ids: Sequence[int] = (),
        source_memory_id: int | None = None,
        delay_hours: float | None = None,
        ttl_hours: float | None = None,
        now: float | None = None,
    ) -> int:
        """Insert or dedup a low-noise time-bound followup cue with TTL clamped to 12-72h."""
        if self.config.get("followup_queue_enabled", True) is False:
            return 0
        mid = str(member_id or "").strip()
        clean_sum = str(summary or "").strip()[:140]
        if not umo or not mid or mid in {"bot", "system"} or not clean_sum:
            return 0
        if self._is_hidden(umo, mid):
            return 0

        ref_now = time.time() if now is None else float(now)
        min_d = self._cfg_hours("followup_min_delay_hours", _MIN_DELAY_HOURS, low=12.0, high=48.0)
        eff_delay = min_d if delay_hours is None else max(12.0, min(48.0, float(delay_hours)))
        max_ttl = self._cfg_hours("followup_ttl_hours", _MAX_TTL_HOURS, low=12.0, high=72.0)
        eff_ttl = max_ttl if ttl_hours is None else min(72.0, float(ttl_hours))
        eff_ttl = max(eff_delay + 1.0, eff_ttl)
        private = private_scope(umo)
        if (private and group_id) or (is_private is not None and is_private is not private):
            return 0
        if not private and not (is_group_umo(umo) or umo.startswith("group:")):
            return 0
        priv_flag = int(private)
        cue_key = _build_cue_key(category or "event", clean_sum)
        try:
            ev_ids = list(dict.fromkeys(int(i) for i in source_evidence_ids))
        except (TypeError, ValueError, OverflowError):
            return 0
        if any(i <= 0 or i >= 2**63 for i in ev_ids):
            return 0

        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            anchor = ref_now
            if ev_ids:
                sources = self.store.get_evidence_by_ids(umo, ev_ids)
                if len(sources) != len(ev_ids) or any(e.persona_id not in ("", persona_id) for e in sources):
                    return 0
                owner = [e for e in sources if e.sender_id == mid and e.role == "user"]
                statement = dated_source(owner, clean_sum)
                if not statement:
                    return 0
                anchor = min(ref_now, statement.timestamp)
            origin = cue_origin(self.store, umo, persona_id, ev_ids, source_memory_id, clean_sum, anchor, eff_ttl)
            if not origin:
                return 0
            revision, digest, anchor, eff_ttl = origin
            due_at = anchor + eff_delay * 3600.0
            expires_at = anchor + eff_ttl * 3600.0
            conn.execute(
                "UPDATE followup_cues AS f SET status='expired', updated_at=? "
                "WHERE umo=? AND member_id=? AND persona_id=? AND status='pending' "
                f"AND (expires_at<=? OR expires_at<=due_at OR NOT ({VISIBLE_CUE}))",
                (ref_now, umo, mid, persona_id, ref_now),
            )
            if expires_at <= max(due_at, ref_now) or self._is_hidden(umo, mid):
                return 0
            existing = conn.execute(
                "SELECT id FROM followup_cues WHERE umo=? AND member_id=? AND persona_id=? "
                "AND COALESCE(series_key, cue_key)=? AND status IN ('pending','dispatching','unconfirmed') "
                "AND expires_at>? ORDER BY id DESC LIMIT 1",
                (umo, mid, persona_id, cue_key, ref_now),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            if ev_ids and conn.execute(
                "SELECT 1 FROM followup_cues WHERE umo=? AND member_id=? AND persona_id=? "
                "AND COALESCE(series_key, cue_key)=? AND EXISTS (SELECT 1 FROM json_each("
                "CASE WHEN json_valid(source_evidence_ids_json) THEN source_evidence_ids_json ELSE '[]' END) "
                "WHERE value IN (SELECT value FROM json_each(?))) LIMIT 1",
                (umo, mid, persona_id, cue_key, self.store.dumps_json(ev_ids)),
            ).fetchone():
                return 0
            # Keep pending queue low-noise per member (max 2 active pending cues)
            pending_rows = conn.execute(
                "SELECT id FROM followup_cues WHERE umo = ? AND member_id = ? AND persona_id = ? AND status = 'pending' ORDER BY created_at DESC, id DESC",
                (umo, mid, persona_id),
            ).fetchall()
            if len(pending_rows) >= _MAX_PENDING_PER_MEMBER:
                drop_ids = [int(r["id"]) for r in pending_rows[_MAX_PENDING_PER_MEMBER - 1 :]]
                conn.execute(
                    f"UPDATE followup_cues SET status = 'superseded', updated_at = ? WHERE id IN ({','.join('?' for _ in drop_ids)})",
                    (ref_now, *drop_ids),
                )
            cur = conn.execute(
                """
                INSERT INTO followup_cues(
                    umo, persona_id, member_id, member_name, is_private, cue_key, series_key, category, summary,
                    source_evidence_ids_json, source_memory_id, source_memory_revision, source_evidence_digest,
                    due_at, expires_at, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    umo, persona_id, mid, str(member_name or "").strip()[:80], priv_flag, f"{cue_key}:{uuid.uuid4().hex}", cue_key,
                    str(category or "event")[:32], clean_sum, self.store.dumps_json(ev_ids),
                    source_memory_id or None, revision, digest, due_at, expires_at, ref_now, ref_now,
                ),
            )
            return int(cur.lastrowid or 0)

    def capture_from_extraction(
        self,
        umo: str,
        turns: Sequence[EvidenceTurn],
        memories: Sequence[MemoryRecord],
        *,
        persona_id: str = "",
        now: float | None = None,
    ) -> int:
        """Capture low-noise time-bound cues from newly extracted planned/event memories & turns."""
        if self.config.get("followup_queue_enabled", True) is False or not umo:
            return 0
        turn_map = {t.id: t for t in turns if t.id > 0}
        group_id = next((t.group_id for t in turns if t.group_id), "")
        is_priv = any(bool((t.metadata or {}).get("is_private")) for t in turns) or None
        added = 0
        for mem in memories:
            if mem.umo != umo or (persona_id and mem.persona_id and persona_id != mem.persona_id):
                continue
            if continuation.link_extraction(self.store, mem, turn_map, persona_id):
                continue
            cat = _match_cue_category(mem.content, atom_type=mem.atom_type)
            if not cat:
                continue
            if mem.atom_type != "planned" and not _TIME_BOUND_RE.search(mem.content):
                continue
            authors = [turn_map[eid] for eid in mem.evidence_ids if eid in turn_map and turn_map[eid].role == "user"]
            grounded = [turn for turn in authors if matches_topic(mem.content, turn.text)]
            if len({turn.sender_id for turn in authors}) > 1 and len({t.sender_id for t in grounded}) != 1:
                continue
            owner_turn = max(grounded or authors, key=lambda t: t.timestamp, default=None)
            if owner_turn is None or owner_turn.hidden or owner_turn.umo != umo:
                continue
            cid = self.enqueue_cue(
                umo=umo,
                member_id=owner_turn.sender_id,
                member_name=owner_turn.sender_name,
                summary=mem.content,
                category=cat,
                persona_id=persona_id or mem.persona_id or owner_turn.persona_id,
                is_private=is_priv,
                group_id=group_id,
                source_evidence_ids=mem.evidence_ids,
                source_memory_id=mem.id or None,
                now=now,
            )
            if cid > 0:
                added += 1
        return added

    def capture_from_impression(
        self,
        umo: str,
        member_id: str,
        member_name: str,
        materials: dict[str, Any],
        *,
        persona_id: str = "",
        now: float | None = None,
    ) -> int:
        """Optionally capture at most 1 fresh time-bound cue during impression refresh."""
        from .impression_cues import capture

        return capture(self, umo, member_id, member_name, materials, persona_id, time.time() if now is None else now)

    # ---- Group Chat (and Private Chat) Reactive Injection -----------------

    def context_offer(self, ctx, persona_id: str, *, minimal: bool = False):
        """Apply recipient and scope checks to all reply tiers before consulting the queue."""
        from chat_dynamics.sdk.growth import group_scope

        from .runtime_helpers import message_body

        extra = ctx.extra
        if (not ctx.sender_id or self.config.get("followup_queue_enabled") is False
                or (ctx.group_id and (not group_scope(ctx.umo, ctx.group_id)
                                      or not continuation.addressed(extra, required=False)))
                or (not ctx.group_id and (minimal or not private_scope(ctx.umo)))
                or any(extra.get(k) for k in ("peek_mode", "multi_speaker_ambient", "no_learning", "at_all",
                                               "image_attachments", "reply_image_attachments", "forwarded"))
                or (extra.get("decision") or {}).get("action") in {"close", "ignore"}):
            return "", 0
        directed = bool(ctx.group_id and continuation.addressed(extra, required=True))
        query = message_body(ctx.trigger_text, extra.get("mentioned_ids"))
        if minimal and not (progress_report(query) or directed and continuation.resume(query)):
            return "", 0
        return self.build_reactive_followup_block(ctx.umo, ctx.sender_id, persona_id=persona_id,
                                                  query=query, minimal=minimal, directed=directed)

    def build_reactive_followup_block(
        self,
        umo: str,
        member_id: str,
        *,
        persona_id: str = "",
        now: float | None = None,
        query: str | None = None,
        minimal: bool = False,
        directed: bool = False,
    ) -> tuple[str, int]:
        """Purely reactive: ONLY when cue owner speaks within 12-72h and bot is replying, return at most 1 cue."""
        if self.config.get("followup_queue_enabled", True) is False or not umo or not member_id:
            return "", 0
        if not (private_scope(umo) or is_group_umo(umo) or umo.startswith("group:")):
            return "", 0
        if self._is_hidden(umo, member_id):
            return "", 0
        ref_now = time.time() if now is None else float(now)
        # Selection is also used by speculative context builds. Defer all writes to delivery.
        rows = self.store.fetchall(
            f"""
            SELECT * FROM followup_cues AS f
            WHERE {VISIBLE_CUE} AND umo = ? AND member_id = ? AND status = 'pending' AND is_private=?
              AND due_at <= ? AND expires_at > ?
              AND (persona_id = '' OR persona_id = ?)
            ORDER BY due_at ASC, id ASC
            LIMIT 4
            """,
            (umo, str(member_id), int(private_scope(umo)), ref_now, ref_now, persona_id),
        )
        selected = None
        for row in rows:
            summary = str(row["summary"] or "").strip()
            passive = row["category"] == continuation.CATEGORY
            if passive:
                if not (directed and query and self.config.get("learning_enabled") is not False):
                    continue
            elif query is not None and not reactive_match(summary, query, minimal=minimal):
                continue
            facts = inspect_cue(self.store, row, ref_now, proactive=False, persona_id=persona_id)
            if not facts:
                continue
            if passive and not continuation.applies(row, persona_id, query, ref_now, facts):
                continue
            if selected:
                # Do not guess which of two pending events the member just finished.
                return "", 0
            progress = bool(query and reactive_match(summary, query, minimal=True))
            block = render_cue(facts, summary, ref_now, progress=progress, passive=passive)
            selected = block, int(row["id"])
            if query is None:
                break
        return selected or ("", 0)

    def mark_consumed(self, cue_id: int, *, now: float | None = None, umo: str = "",
                      member_id: str = "", persona_id: str = "", reply_text: str | None = None,
                      trigger_text: str = "") -> bool:
        """Mark an injected follow-up cue as consumed after the bot reply is sent."""
        cid = int(cue_id or 0)
        if cid <= 0 or cid >= 2**63 or self.config.get("followup_queue_enabled") is False:
            return False
        ref_now = time.time() if now is None else float(now)
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"SELECT * FROM followup_cues f WHERE id=? AND status='pending' AND due_at<=? AND expires_at>? AND {VISIBLE_CUE}",
                (cid, ref_now, ref_now),
            ).fetchone()
            if not row or self._is_hidden(row["umo"], row["member_id"]):
                return False
            if umo and (row["umo"] != umo or row["persona_id"] not in ("", persona_id)
                        or (not member_id and not is_group_umo(umo))
                        or bool(row["is_private"]) != private_scope(umo)
                        or (member_id and row["member_id"] != member_id)):
                return False
            facts = inspect_cue(self.store, row, ref_now, proactive=False, persona_id=persona_id)
            if not facts:
                return False
            trigger = trigger_text if umo and member_id else ""
            if row["category"] == continuation.CATEGORY and (
                    self.config.get("learning_enabled") is False or not reply_text
                    or not continuation.applies(row, persona_id, trigger, ref_now, facts)):
                return False
            if reply_text is not None and not referenced(str(row["summary"]), reply_text, trigger,
                                                         passive=row["category"] == continuation.CATEGORY):
                conn.execute("UPDATE followup_cues SET injected_at=?, updated_at=? WHERE id=? AND status='pending'",
                             (ref_now, ref_now, cid))
                return False
            return bool(conn.execute(
                "UPDATE followup_cues SET status='consumed', injected_at=?, consumed_at=?, updated_at=? WHERE id=?",
                (ref_now, ref_now, ref_now, cid),
            ).rowcount)

    # ---- High-Familiarity Private Chat Ultra-Low-Frequency Proactive ------

    async def maybe_dispatch_private_proactive(
        self,
        handle: ExtensionHandle,
        *,
        umo: str = "",
        persona_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Ultra-low-frequency proactive followup ONLY in high-familiarity private chats (NEVER group!)."""
        if (
            self.config.get("followup_queue_enabled", True) is False
            or self.config.get("learning_enabled") is False
            or self.config.get("followup_private_proactive_enabled", True) is False
        ):
            return {"dispatched": False, "reason": "disabled"}

        ref_now = time.time() if now is None else float(now)
        local_hour = datetime.fromtimestamp(ref_now).hour
        if not (_DAYTIME_START_HOUR <= local_hour < _DAYTIME_END_HOUR):
            return {"dispatched": False, "reason": "outside_daytime_hours"}

        if handle.panel.resolve_route("POST", CORE_OUTREACH_DISPATCH_PATH) is None:
            return {"dispatched": False, "reason": "outreach_unavailable"}

        if not is_private_umo(umo):
            return {"dispatched": False, "reason": "no_eligible_private_cue"}

        active_persona = normalize_persona_id(persona_id, self.config)
        started = time.monotonic()
        cooldown_s = self._cfg_hours("followup_private_cooldown_hours", _PRIVATE_COOLDOWN_HOURS, low=72.0, high=720.0) * 3600.0

        def _eligible(row) -> bool:
            member = row["member_id"]
            from .preference_access import proactive_allowed
            if not proactive_allowed(getattr(handle, "hub", None), self.store, row):
                return False
            if not member or self._is_hidden(umo, member) or not row["summary"].strip():
                return False
            if row["persona_id"] and row["persona_id"] != active_persona:
                return False
            if not inspect_cue(self.store, row, ref_now + time.monotonic() - started,
                               proactive=True, persona_id=active_persona):
                return False
            # A QQ FriendMessage can only be addressed to the originating member.
            parts = umo.split(":", 2)
            if not all(part.strip() for part in parts) or (parts[1].lower() == "friendmessage" and parts[2] != member):
                return False
            return compute_speaker_familiarity(self.store, umo, member, persona_id=row["persona_id"])["level"] == "high"

        def _claim() -> dict[str, Any] | None:
            # Serialize selection, cooldown and claim across tasks, instances and restarts.
            # An interrupted attempt remains unavailable, without holding a lock during I/O.
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                last = self.store.get_setting(_PROACTIVE_SETTING_KEY, {})
                previous = float(last.get(umo) or 0) if isinstance(last, dict) else 0.0
                if previous and ref_now - previous < cooldown_s:
                    return None
                # A crash can leave a durable reservation. Do not try it again.
                conn.execute(
                    "UPDATE followup_cues SET status='unconfirmed' WHERE umo=? AND is_private=1 "
                    "AND status='dispatching' AND updated_at<=?", (umo, ref_now-cooldown_s),
                )
                if conn.execute(
                    "SELECT 1 FROM followup_cues WHERE umo=? AND is_private=1 "
                    "AND status IN ('dispatching','unconfirmed') AND updated_at>? LIMIT 1", (umo, ref_now-cooldown_s),
                ).fetchone():
                    return None
                conn.execute(
                    "UPDATE followup_cues SET status='expired',updated_at=? WHERE umo=? AND status='pending' AND expires_at<=?",
                    (ref_now, umo, ref_now),
                )
                rows = conn.execute(
                    f"SELECT * FROM followup_cues f WHERE umo=? AND is_private=1 AND status='pending' "
                    f"AND due_at<=? AND expires_at>? AND {VISIBLE_CUE} ORDER BY due_at,id", (umo, ref_now, ref_now),
                )
                for row in rows:
                    if not _eligible(row):
                        continue
                    claimed = conn.execute(
                        "UPDATE followup_cues SET status='dispatching',updated_at=? WHERE id=? AND status='pending'",
                        (ref_now, row["id"]),
                    ).rowcount
                    return dict(row) if claimed else None
            return None

        cand = await self.store.arun(_claim)
        if cand is None:
            return {"dispatched": False, "reason": "no_eligible_private_cue"}

        def _current() -> bool:
            check_at = ref_now + time.monotonic() - started
            if not (_DAYTIME_START_HOUR <= datetime.fromtimestamp(check_at).hour < _DAYTIME_END_HOUR):
                return False
            if (self.config.get("followup_queue_enabled") is False
                    or self.config.get("learning_enabled") is False
                    or self.config.get("followup_private_proactive_enabled") is False or handle.disposed):
                return False
            row = self.store.fetchone(
                f"SELECT * FROM followup_cues f WHERE id=? AND umo=? AND is_private=1 AND status='dispatching' "
                f"AND due_at<=? AND expires_at>? AND {VISIBLE_CUE}", (cand["id"], umo, check_at, check_at),
            )
            return bool(row and all(row[k] == cand[k] for k in (
                "member_id", "persona_id", "summary", "category", "source_evidence_ids_json",
                "source_memory_id", "source_memory_revision", "source_evidence_digest",
            )) and _eligible(row))

        async def _before_segment() -> bool:
            return await self.store.arun(_current)

        def _settle(status: str) -> None:
            stamp = ref_now + time.monotonic() - started
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                sent = stamp if status == "consumed" else 0.0
                changed = conn.execute(
                    "UPDATE followup_cues SET status=?, consumed_at=?, updated_at=? "
                    "WHERE id=? AND umo=? AND status='dispatching'", (status, sent, stamp, cand["id"], umo),
                ).rowcount
                if not sent or not changed:
                    return
                last_map = self.store.get_setting(_PROACTIVE_SETTING_KEY, {})
                if not isinstance(last_map, dict):
                    last_map = {}
                last_map[umo] = stamp
                self.store.set_setting(_PROACTIVE_SETTING_KEY, last_map)

        if not await _before_segment():
            await self.store.arun(lambda: _settle("pending"))
            return {"dispatched": False, "reason": "cue_unavailable"}

        text = f"想起你之前提过的事：{cand['summary']}，后来怎么样啦？"
        try:
            dispatch_res = await handle.panel.dispatch(
                "POST", CORE_OUTREACH_DISPATCH_PATH,
                body={"umo": umo, "group_id": "", "persona_id": persona_id or "",
                      "text": text, "reason": f"memory_followup:{cand['category']}"},
                before_segment=_before_segment,
            )
        except asyncio.CancelledError:
            # The durable claim is still protective if shutdown interrupts the update.
            if not handle.disposed:
                try:
                    await self.store.arun(lambda: _settle("unconfirmed"))
                except Exception as exc:
                    logger.warning("Follow-up cancellation retained its claim (%s)", type(exc).__name__)
            raise
        except Exception as exc:
            logger.debug("Private followup outcome unknown (%s)", type(exc).__name__)
            await self.store.arun(lambda: _settle("unconfirmed"))
            return {"dispatched": False, "reason": "outreach_error"}

        sent = dispatch_res.get("sent") if isinstance(dispatch_res, dict) else None
        safe_refusal = sent is False and dispatch_res.get("reason") in {
            "cooldown_active", "hourly_quota_exceeded", "scope_disabled", "shadow_mode", "delivery_interrupted",
            "sender_unavailable", "suppressed_by_middleware", "non_public_draft",
        }
        state = "consumed" if sent is True else "pending" if safe_refusal else "unconfirmed"
        await self.store.arun(lambda: _settle(state))
        if sent is True:
            return {"dispatched": True, "cue_id": cand["id"], "umo": umo, "dispatch_result": dispatch_res}
        return {"dispatched": False, "reason": "outreach_blocked", "cue_id": cand["id"], "dispatch_result": dispatch_res}
