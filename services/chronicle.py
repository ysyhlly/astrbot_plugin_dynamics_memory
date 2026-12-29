"""Group Chronicle service: multi-source verification, biographies (小记/小传/列传), culture, volumes, instant privacy."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

from chat_dynamics.sdk import ExtensionHandle

from ..defaults import (
    BIOGRAPHY_SYSTEM_PROMPT,
    BIOGRAPHY_TIERS,
    CHRONICLE_EVENT_KINDS,
    CHRONICLE_RISK_WORDS,
    CHRONICLE_STYLE_INSTRUCTIONS,
    CULTURE_KINDS,
    VOLUME_SYSTEM_PROMPT,
)
from ..models import (
    BiographyResult,
    ChronicleEvent,
    ChronicleVolume,
    CultureEntry,
    EvidenceTurn,
    ReviewItem,
)
from ..store import ChronicleStore, UnifiedMemoryStore, chronicle_sources, culture_reviews, event_reviews, member_events
from .preference_access import contributors

logger = logging.getLogger("dynamics_memory.chronicle")


def _contains_risk_word(text: str) -> bool:
    return any(w in text for w in CHRONICLE_RISK_WORDS)


def _to_int(value: Any, default: int | None = None) -> int | None:
    if isinstance(value, bool) or value is None or (isinstance(value, float) and not value.is_integer()):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def count_independent_authors(turns: list[EvidenceTurn], sources: list[dict[str, Any]] | None = None) -> int:
    """Count distinct non-hidden human authors providing independent non-quoted support."""
    by_id = {t.id: t for t in turns if not t.hidden and t.role == "user"}
    authors: set[str] = set()
    if sources:
        for src in sources:
            if not isinstance(src, dict):
                continue
            eid = _to_int(src.get("evidence_id", src.get("id")), 0) or 0
            turn = by_id.get(eid)
            if turn is None:
                continue
            if src.get("support", "independent") != "independent":
                continue
            quote = str(src.get("quote", "")).strip()
            if quote and quote not in turn.text:
                continue
            authors.add(turn.sender_id)
        return len(authors)
    for turn in by_id.values():
        authors.add(turn.sender_id)
    return len(authors)


class ChronicleService:
    """Compiles group chronicles, biographies, and culture directly from the unified evidence store."""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        chronicle_store: ChronicleStore,
        handle: ExtensionHandle,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.cstore = chronicle_store
        self.handle = handle
        self.config: dict[str, Any] = config if config is not None else {}

    # ---- Multi-Source Verification & Admission ----------------------------

    def submit_event(
        self,
        umo: str,
        raw: dict[str, Any],
        batch_turns: list[EvidenceTurn],
    ) -> dict[str, Any]:
        """Validate evidence traceability & corroboration; admit safe corroborated events or enqueue review."""
        kind = str(raw.get("kind", "activity")).strip()
        if kind not in CHRONICLE_EVENT_KINDS:
            kind = "activity"
        title = str(raw.get("title", "")).strip()[:80]
        detail = str(raw.get("detail", "")).strip()[:400]
        if not title or not detail:
            raise ValueError("Chronicle event requires title and detail.")

        excluded = self.cstore.excluded(umo)
        if excluded and any(
            str(p.get("uid") if isinstance(p, dict) else p).strip() in excluded for p in (raw.get("participants") or [])
        ):
            return {"status": "excluded"}
        batch_map = {t.id: t for t in batch_turns if not t.hidden and t.umo == umo}
        cited_ids = chronicle_sources.citations(raw.get("evidence_ids"))
        if not cited_ids or not set(cited_ids) <= batch_map.keys():
            raise ValueError("Chronicle event must cite valid evidence_ids from the batch.")
        cited_turns = [batch_map[i] for i in dict.fromkeys(cited_ids)]
        if any(excluded & contributors(t.sender_id, t.metadata) for t in cited_turns):
            return {"status": "excluded"}
        distinct_authors = count_independent_authors(cited_turns)

        flags_valid = all(type(raw.get(k, False)) is bool for k in ("risk", "positive", "corroborated"))
        risk = raw.get("risk", False) is not False or kind in {"dispute", "discipline"} or _contains_risk_word(title + detail)
        positive = not risk and raw.get("positive", True) is True
        corroborated = raw.get("corroborated") is True and distinct_authors >= 2
        importance = max(1, min(3, _to_int(raw.get("importance"), 1) or 1))
        participants = [
            {"uid": str(p["uid"]), "role": max(1, min(3, _to_int(p.get("role"), 1) or 1))}
            for p in (raw.get("participants") if isinstance(raw.get("participants"), list) else [])
            if isinstance(p, dict) and p.get("uid")
        ]
        if not participants:
            participants = [{"uid": uid, "role": 1} for uid in dict.fromkeys(t.sender_id for t in cited_turns)]

        authors = {t.sender_id for t in cited_turns if t.role == "user" and t.sender_id.strip()}
        supplied = raw.get("participants", [])
        grounded = (isinstance(supplied, list) and (not supplied or len(supplied) == len(participants))
                    and all(p["uid"] in authors for p in participants))
        admitted_directly = corroborated and not risk and flags_valid and grounded
        event = self.cstore.add_event(
            ChronicleEvent(
                umo=umo,
                kind=kind,
                title=title,
                detail=detail,
                importance=importance,
                positive=positive,
                risk=risk,
                corroborated=corroborated,
                participants=participants,
                evidence_ids=[t.id for t in cited_turns],
                status="admitted" if admitted_directly else "pending",
                event_at=min(t.timestamp for t in cited_turns),
            ),
            expected_digest=chronicle_sources.digest(self.cstore, cited_turns),
        )
        if admitted_directly:
            return {"status": "admitted", "event": event.to_dict()}

        review = self.store.enqueue_review(
            ReviewItem(
                umo=umo,
                domain="chronicle",
                kind="chronicle_event",
                target_id=str(event.id),
                title=f"[群史事件] {event.title}",
                payload=event.to_dict(),
                before={"status": "pending"},
                evidence_ids=event.evidence_ids,
                reason="risk_flagged" if risk else (
                    "requires_identity_or_flag_review" if not grounded or not flags_valid
                    else "requires_multi_source_or_human_review"),
            )
        )
        return {"status": "pending_review", "event": event.to_dict(), "review": review.to_dict()}

    def submit_culture(
        self,
        umo: str,
        raw: dict[str, Any],
        batch_turns: list[EvidenceTurn],
    ) -> dict[str, Any]:
        """Validate verbatim quotes & independent sources for group memes/slang/nicknames/scenes."""
        if not umo.strip() or not isinstance(raw.get("name"), str) or not isinstance(raw.get("meaning"), str):
            raise ValueError("Culture entry requires group, name and meaning.")
        name = raw["name"].strip()
        meaning = raw["meaning"].strip()[:400]
        usage = str(raw.get("usage") or "").strip()[:200]
        kind = str(raw.get("kind", "slang")).strip()
        if kind not in CULTURE_KINDS:
            kind = "slang"
        if not name or len(name) > 80 or not meaning:
            raise ValueError("Invalid culture name or meaning.")
        for field in ("aliases", "timeline", "subjects"):
            if raw.get(field) is not None and not isinstance(raw[field], list):
                raise ValueError(f"Culture {field} must be a list.")
        if raw.get("origin") is not None and not isinstance(raw["origin"], dict):
            raise ValueError("Culture origin must be an object.")
        aliases = [a.strip() for a in (raw.get("aliases") or []) if isinstance(a, str) and a.strip()][:10]
        excluded = self.cstore.excluded(umo)
        if excluded.intersection(
            str(uid) for uid in raw.get("subjects") or []
        ):
            return {"status": "excluded"}
        batch_map = {t.id: t for t in batch_turns if not t.hidden and t.umo == umo and 0 < t.id < 2**63}
        raw_sources = list(raw.get("sources") or []) if isinstance(raw.get("sources"), list) else []
        valid_eids: list[int] = []
        for src in raw_sources:
            if not isinstance(src, dict):
                continue
            eid = _to_int(src.get("evidence_id", src.get("id")), 0) or 0
            turn = batch_map.get(eid)
            quote = str(src.get("quote", "")).strip()
            if turn is not None and (not quote or quote in turn.text):
                valid_eids.append(eid)
        if not valid_eids:
            fallback_ids = raw.get("evidence_ids") if isinstance(raw.get("evidence_ids"), list) else []
            valid_eids = [eid for item in fallback_ids if (eid := _to_int(item)) is not None and eid in batch_map]
        if not valid_eids:
            raise ValueError("Culture entry must cite valid evidence_ids from the batch.")

        cited_turns = [batch_map[i] for i in dict.fromkeys(valid_eids)]
        if any(excluded & contributors(t.sender_id, t.metadata) for t in cited_turns):
            return {"status": "excluded"}
        indep = count_independent_authors(cited_turns, raw_sources if raw_sources else None)
        risk = bool(raw.get("risk")) or kind == "nickname" or _contains_risk_word(name + meaning + usage + "".join(aliases))
        origin = raw.get("origin")
        approved_directly = indep >= 2 and not risk and origin is None
        entry = CultureEntry(
            umo=umo, name=name, kind=kind, meaning=meaning, usage=usage, aliases=aliases, origin=origin,
            timeline=list(raw.get("timeline") or [])[:10],
            subjects=[str(s) for s in (raw.get("subjects") or [])][:20],
            evidence_ids=[t.id for t in cited_turns], independent_count=indep, risk=risk,
            status="approved" if approved_directly else "pending",
        )
        reason = "risk_or_origin_review" if risk or origin is not None else "needs_independent_corroboration"
        return culture_reviews.propose(
            self.cstore, entry, "existing_culture" if approved_directly else reason, cited_turns
        )

    def apply_review(self, review: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
        if review.kind == "chronicle_culture":
            return culture_reviews.decide(self.cstore, review, "approved", actor)
        return event_reviews.decide(self.cstore, review, "approved", actor)

    def reject_review(self, review: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
        if review.kind == "chronicle_culture":
            return culture_reviews.decide(self.cstore, review, "rejected", actor)
        return event_reviews.decide(self.cstore, review, "rejected", actor)

    def rollback_review(self, review: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
        if review.kind == "chronicle_culture":
            return culture_reviews.decide(self.cstore, review, "rolled_back", actor)
        return event_reviews.decide(self.cstore, review, "rolled_back", actor)

    # ---- Member Biography Tiers (小记 / 小传 / 列传) ------------------------

    def evaluate_member_tier(self, umo: str, member_id: str) -> dict[str, Any]:
        """Compute contribution points, span days, and biography tier (小记/小传/列传)."""
        events = self.cstore.list_events(umo, status="admitted", member_id=member_id, limit=200)
        return self._grade_events(member_id, events)

    def grade_member_page(self, profiles: list[dict[str, Any]]) -> None:
        rooms: dict[str, set[str]] = {}
        for profile in profiles:
            rooms.setdefault(profile["umo"], set()).add(profile["member_id"])
        events = member_events.for_page(self.cstore, rooms, limit=200)
        for profile in profiles:
            uid = profile["member_id"]
            grade = self._grade_events(uid, events[profile["umo"], uid])
            profile.update(biography_tier=grade["tier"], points=grade["points"], event_count=grade["event_count"])

    def _grade_events(self, member_id: str, events: list[ChronicleEvent]) -> dict[str, Any]:
        positive_events = [e for e in events if e.positive and e.kind not in {"dispute", "discipline"}]
        points = 0
        major_core = 0
        times: list[float] = []
        for ev in positive_events:
            role = max(
                (int(p.get("role", 1)) for p in ev.participants if isinstance(p, dict) and str(p.get("uid")) == member_id),
                default=1,
            )
            points += ev.importance * role * 2
            if ev.importance >= 2 and role >= 3:
                major_core += 1
            times.append(ev.event_at)
        span_days = round((max(times) - min(times)) / 86400.0, 1) if len(times) >= 2 else 0.0

        bio_pts = max(1, int(self.config.get("chronicle_history_bio_points", 12) or 12))
        bio_evs = max(1, int(self.config.get("chronicle_history_bio_events", 3) or 3))
        full_pts = max(1, int(self.config.get("chronicle_history_full_points", 40) or 40))
        full_evs = max(1, int(self.config.get("chronicle_history_full_events", 8) or 8))
        full_span = float(self.config.get("chronicle_history_full_span_days", 90) or 90)
        full_core = max(1, int(self.config.get("chronicle_history_full_major_core", 2) or 2))

        tier = "小记"
        if major_core >= 1 or (points >= bio_pts and len(positive_events) >= bio_evs):
            tier = "小传"
        if points >= full_pts and len(positive_events) >= full_evs and span_days >= full_span and major_core >= full_core:
            tier = "列传"
        return {
            "tier": tier,
            "max_chars": BIOGRAPHY_TIERS[tier]["max_chars"],
            "points": points,
            "event_count": len(positive_events),
            "major_core": major_core,
            "span_days": span_days,
            "events": positive_events,
        }

    async def compile_biography(
        self,
        umo: str,
        member_id: str,
        *,
        member_name: str = "",
        style: str = "official",
        force: bool = False,
    ) -> BiographyResult:
        """Compile or return cached biography (小记/小传/列传), honoring instant privacy hiding."""
        def _prepare() -> tuple[int, bool, BiographyResult | None, list[dict[str, Any]], dict[str, Any] | None]:
            rev_val = self.cstore.privacy_revision(umo)
            if member_id in self.cstore.excluded(umo) or self.cstore.is_hidden(umo, "member", member_id):
                return rev_val, True, None, [], None
            if not force:
                cached_bio = self.cstore.get_cached_biography(umo, member_id, style, rev_val)
                if cached_bio is not None:
                    return rev_val, False, cached_bio, [], None
            turns_page = self.store.list_evidence(umo, sender_id=member_id, limit=20)
            excluded = self.cstore.excluded(umo) | self.cstore.hidden_ids(umo, "member")
            turns_page["items"] = [t for t in turns_page["items"]
                                   if not chronicle_sources.revoked(t.get("metadata"))
                                   and not excluded & contributors(t["sender_id"], t.get("metadata"))]
            grade_info = self.evaluate_member_tier(umo, member_id)
            return rev_val, False, None, turns_page["items"], grade_info

        rev, is_hidden, cached, turns, grade = await self.store.arun(_prepare)
        if is_hidden:
            return BiographyResult(
                umo=umo, member_id=member_id, member_name=member_name or member_id,
                tier="小记", points=0, event_count=0, span_days=0.0,
                style=style, content="该成员档案已隐藏。", hidden=True, privacy_revision=rev,
            )
        if cached is not None:
            return cached

        assert grade is not None
        resolved_name = member_name or (turns[0]["sender_name"] if turns else "") or member_id
        max_chars = int(grade["max_chars"])
        events: list[ChronicleEvent] = grade["events"]

        header = (
            f"## {resolved_name}·{grade['tier']}\n"
            f"贡献 {grade['points']} 分，正式入史 {grade['event_count']} 件，时间跨度 {grade['span_days']} 天。\n"
        )
        has_materials = bool(turns or events)
        if not has_materials:
            content = header + "该成员暂无可用发言与正式事件记录，暂保留基础小记。"
        else:
            content = await self._compose_biography_text(
                resolved_name, grade["tier"], max_chars, style, events, turns, header, umo=umo
            )

        result = BiographyResult(
            umo=umo,
            member_id=member_id,
            member_name=resolved_name,
            tier=str(grade["tier"]),
            points=int(grade["points"]),
            event_count=int(grade["event_count"]),
            span_days=float(grade["span_days"]),
            style=style,
            content=content[:max_chars],
            hidden=False,
            privacy_revision=rev,
        )
        if has_materials:
            await self.store.arun(lambda: self.cstore.save_biography(result))
        return result

    def _chronicle_provider_id(self) -> str:
        return str(
            self.config.get("chronicle_llm_provider_id")
            or self.config.get("provider_settings_llm_provider_id")
            or ""
        ).strip()

    async def _compose_biography_text(
        self,
        name: str,
        tier: str,
        max_chars: int,
        style: str,
        events: list[ChronicleEvent],
        turns: list[dict[str, Any]],
        header: str,
        *,
        umo: str = "",
    ) -> str:
        ev_lines = [f"- [{datetime.fromtimestamp(e.event_at).strftime('%Y-%m-%d')}] {e.title}：{e.detail}" for e in events[:15]]
        msg_lines = [f"- [{datetime.fromtimestamp(t['timestamp']).strftime('%m-%d %H:%M')}] {str(t['text'])[:140]}" for t in turns[:8]]
        style_note = CHRONICLE_STYLE_INSTRUCTIONS.get(style, CHRONICLE_STYLE_INSTRUCTIONS["official"])
        prompt = (
            f"请为群成员「{name}」撰写一份「{tier}」（不超过 {max_chars} 字）。\n"
            "正式事件：\n" + ("\n".join(ev_lines) if ev_lines else "(无)") + "\n"
            "代表发言：\n" + ("\n".join(msg_lines) if msg_lines else "(无)")
        )
        try:
            text = await self.handle.llm.chat(
                prompt,
                system=f"{BIOGRAPHY_SYSTEM_PROMPT}\n{style_note}",
                call_type="chronicle_biography",
                provider_id=self._chronicle_provider_id(),
                umo=umo,
            )
            if text and text.strip():
                return text.strip()[:max_chars]
        except Exception as exc:
            logger.debug("Biography LLM unavailable; using deterministic composition: %s", exc)
        body = "\n".join(ev_lines) if ev_lines else "\n".join(msg_lines[:3])
        return (header + body)[:max_chars]

    # ---- Chronicle Volume Compilation -------------------------------------

    async def compile_volume(
        self,
        umo: str,
        *,
        title: str = "",
        since: float = 0.0,
        style: str = "official",
    ) -> ChronicleVolume:
        """Compile admitted events for a group into a persistent ChronicleVolume."""
        def _load_inputs() -> tuple[list[ChronicleEvent], int]:
            rev = self.cstore.privacy_revision(umo)
            evs = list(reversed(self.cstore.list_events(umo, status="admitted", since=since, limit=80)))
            return evs, rev

        events, rev = await self.store.arun(_load_inputs)
        now = time.time()
        p_start = events[0].event_at if events else (since or now)
        p_end = events[-1].event_at if events else now
        vol_title = title.strip() or f"群史卷宗（{datetime.fromtimestamp(p_start).strftime('%Y-%m-%d')}）"

        if not events:
            content = f"# {vol_title}\n本卷暂无正式入史事件。"
        else:
            ev_lines = [f"- [{datetime.fromtimestamp(e.event_at).strftime('%Y-%m-%d')}] ({e.kind}) {e.title}：{e.detail}" for e in events]
            style_note = CHRONICLE_STYLE_INSTRUCTIONS.get(style, CHRONICLE_STYLE_INSTRUCTIONS["official"])
            prompt = f"卷名：{vol_title}\n正式入史事件（按时间升序）：\n" + "\n".join(ev_lines)
            try:
                llm_text = await self.handle.llm.chat(
                    prompt,
                    system=f"{VOLUME_SYSTEM_PROMPT}\n{style_note}",
                    call_type="chronicle_volume",
                    provider_id=self._chronicle_provider_id(),
                    umo=umo,
                )
                content = llm_text.strip() if llm_text and llm_text.strip() else f"# {vol_title}\n" + "\n".join(ev_lines)
            except Exception:
                content = f"# {vol_title}\n" + "\n".join(ev_lines)

        vol = ChronicleVolume(
            umo=umo,
            volume_no=0,
            title=vol_title,
            period_start=p_start,
            period_end=p_end,
            style=style,
            content=content,
            event_ids=[e.id for e in events],
            privacy_revision=rev,
            created_at=now,
        )
        return await self.store.arun(lambda: self.cstore.save_volume(vol))

    # ---- Instant Privacy API ----------------------------------------------

    def hide_privacy_target(
        self, umo: str, target_type: str, target_id: str, *, actor: str = "admin", note: str = ""
    ) -> dict[str, Any]:
        rev = self.cstore.hide_target(umo, target_type, target_id, actor=actor, note=note)
        return {"umo": umo, "target_type": target_type, "target_id": str(target_id), "hidden": True, "privacy_revision": rev}

    def unhide_privacy_target(self, umo: str, target_type: str, target_id: str) -> dict[str, Any]:
        rev = self.cstore.unhide_target(umo, target_type, target_id)
        return {"umo": umo, "target_type": target_type, "target_id": str(target_id), "hidden": False, "privacy_revision": rev}
