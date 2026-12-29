"""Quoted-reply memory self-correction (strict self-correction vs third-party hearsay split)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from chat_dynamics.sdk import ExtensionHandle, ReplySentEvent, TurnEvent

from ..defaults import DEFAULT_CONFIG
from ..models import MemoryRecord, ReviewItem, compute_ttl
from ..store import UnifiedMemoryStore
from ..store.chronicle_sources import revoked
from ..store.memory_conflicts import expired_plan, memory_revision, source_digest
from .command_helpers import normalize_persona_id
from .impression import ImpressionService
from .memory_correction_links import (
    DEFAULT_LINK_TTL_DAYS,
    HEARSAY_CONFIDENCE,
    MEMORY_CORRECTION_SYSTEM_PROMPT,
    SELF_CORRECTION_CONFIDENCE,
    find_reply_link,
    format_hearsay_content,
    has_correction_cue,
    mentions_any,
    purge_expired_links,
    record_reply_memory_link,
    safe_int,
)
from .preference_access import contributors
from .speaker_recall import resolve_speaker_identities
from .text_utils import build_fts_query, index_text, parse_json_object, tokenize

logger = logging.getLogger("dynamics_memory.memory_correction")

_CORRECTION_CHAT_TIMEOUT_S = 45.0
_CORRECTION_EMBED_TIMEOUT_S = 10.0


class MemoryCorrectionService:
    """Manages bot-reply->memory link table and async quoted-reply memory self-correction."""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        handle: ExtensionHandle,
        config: dict[str, Any] | None = None,
        *,
        impression: ImpressionService | None = None,
    ) -> None:
        self.store = store
        self.handle = handle
        self.impression = impression
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)

    def _link_ttl_seconds(self) -> float:
        raw = self.config.get("memory_correction_link_ttl_days", DEFAULT_LINK_TTL_DAYS)
        try:
            days = float(raw) if raw not in (None, "") else DEFAULT_LINK_TTL_DAYS
        except (TypeError, ValueError):
            days = DEFAULT_LINK_TTL_DAYS
        return max(1.0, days) * 86400.0

    # ---- 1. Short-Lived Bot Reply <-> Memory Link Persistence -------------

    def record_reply_memory_link(
        self, event: ReplySentEvent, *, fallback_memory_ids: Sequence[int] = (), now: float | None = None
    ) -> int:
        return record_reply_memory_link(
            self.store, self.config, event, ttl_seconds=self._link_ttl_seconds(),
            fallback_memory_ids=fallback_memory_ids, now=now,
        )

    def find_reply_link(
        self, umo: str, *, reply_to_id: str = "", reply_to_text: str = "", now: float | None = None
    ) -> dict[str, Any] | None:
        return find_reply_link(self.store, umo, reply_to_id=reply_to_id, reply_to_text=reply_to_text, now=now)

    def purge_expired_links(self, now: float | None = None) -> int:
        return purge_expired_links(self.store, now=now)

    # ---- 2. Quoted-Reply Correction Trigger Detection ---------------------

    def detect_quoted_correction(self, event: TurnEvent, *, now: float | None = None) -> dict[str, Any] | None:
        """Fast pure-SQLite check: user quotes a bot reply AND contains a correction cue."""
        if self.config.get("memory_correction_enabled", True) is False:
            return None
        if not event.umo or event.is_bot or not str(event.text or "").strip() or not has_correction_cue(event.text):
            return None
        meta = event.metadata if isinstance(event.metadata, dict) else {}
        reply_to_id = str(meta.get("reply_to_id") or meta.get("reply_to_msg_id") or meta.get("reply_msg_id") or "").strip()
        reply_to_sender_id = str(meta.get("reply_to_sender_id") or meta.get("reply_sender_id") or "").strip()
        reply_to_text = str(meta.get("reply_to_text") or meta.get("reply_text") or "").strip()
        bot_id = str(meta.get("bot_id") or meta.get("self_id") or "").strip()

        link = self.find_reply_link(event.umo, reply_to_id=reply_to_id, reply_to_text=reply_to_text, now=now)
        if reply_to_id and not link:
            return None
        if link and link["persona_id"] != normalize_persona_id(event.persona_id, self.config):
            return None
        is_bot_quote = (
            link is not None
            or bool(meta.get("reply_to_bot") or meta.get("explicit_reply_to_bot"))
            or reply_to_sender_id.lower() in {"bot", "self"}
            or bool(bot_id and reply_to_sender_id and reply_to_sender_id == bot_id)
        )
        if not is_bot_quote:
            return None
        quoted_text = (str(link["reply_text"]) if link else "") or reply_to_text
        if not quoted_text and not (link and link.get("injected_memory_ids")):
            return None
        return {
            "link": link,
            "reply_to_id": reply_to_id,
            "quoted_text": quoted_text[:1000],
            "linked_memory_ids": list(link["injected_memory_ids"]) if link else [],
        }

    # ---- 3. Async Structured Extraction & Strict Ownership Resolution -----

    def _select_provider_id(self) -> str:
        return str(
            self.config.get("provider_settings_background_llm_provider_id")
            or self.config.get("learning_analysis_provider")
            or self.config.get("provider_settings_llm_provider_id")
            or ""
        ).strip()

    def _load_candidates(
        self, umo: str, *, persona_id: str, sender_id: str, sender_name: str,
        quoted_text: str, correction_text: str, linked_memory_ids: Sequence[int],
    ) -> dict[str, Any]:
        tok = str(self.config.get("tokenizer", "builtin"))
        speaker_idents = resolve_speaker_identities(
            self.store, [umo], sender_id=sender_id, sender_name=sender_name, config=self.config, max_identities=8, persona_id=persona_id
        )
        by_id: dict[int, MemoryRecord] = {}
        for mid in linked_memory_ids:
            rec = self.store.get_memory(int(mid))
            if rec is not None and rec.umo == umo and rec.status == "active":
                by_id[rec.id] = rec

        search_src = f"{quoted_text} {correction_text} {' '.join(speaker_idents[:3])}"
        if fts_q := build_fts_query(search_src, tokenizer=tok, max_terms=16):
            for rec, _ in self.store.search_memories_fts(umo, fts_q, persona_id=persona_id, limit=12):
                by_id.setdefault(rec.id, rec)

        mentioned: list[dict[str, Any]] = []
        if self.impression is not None:
            mentioned = self.impression.resolve_mentioned_members(
                umo, correction_text, exclude_member_ids=(sender_id,) if sender_id else (), persona_id=persona_id, max_members=4
            )
        for m in mentioned:
            m_terms = " ".join(x for x in (m.get("member_name"), *(m.get("aliases") or ())) if x)
            if mq := build_fts_query(m_terms, tokenizer=tok, max_terms=8):
                for rec, _ in self.store.search_memories_fts(umo, mq, persona_id=persona_id, limit=5):
                    by_id.setdefault(rec.id, rec)

        candidates = []
        versions = {}
        for rec in by_id.values():
            if rec.persona_id != persona_id or rec.superseded_by is not None or expired_plan(rec):
                continue
            try:
                digest = source_digest(self.store, umo, persona_id, rec.evidence_ids)
            except ValueError:
                continue
            versions[rec.id] = (memory_revision(self.store, rec.id), digest)
            candidates.append(rec)
            if len(candidates) == 18:
                break
        return {"speaker_identities": speaker_idents, "mentioned_members": mentioned,
                "memories": candidates, "versions": versions}

    def _is_memory_owned_by_speaker(
        self, mem: MemoryRecord, *, sender_id: str, speaker_idents: Sequence[str], third_party_terms: Sequence[str]
    ) -> bool:
        # Names (including an alias collision) and model-selected IDs cannot establish ownership.
        if not sender_id.strip() or sender_id in {"bot", "self", "system"} or not mem.evidence_ids or not isinstance(mem.metadata, dict):
            return False
        if mem.metadata.get("hearsay") or any(
            str(mem.metadata[key]) != sender_id
            for key in ("corrected_by", "subject_member_id", "owner_id", "reported_by") if mem.metadata.get(key)
        ):
            return False
        original = f"{mem.content} {' '.join(mem.entities)}"
        if mentions_any(original, third_party_terms):
            return False
        if self.impression is not None and self.impression.resolve_mentioned_members(
            mem.umo, original, exclude_member_ids=(sender_id,), persona_id=mem.persona_id, max_members=1,
        ):
            return False
        sources = self.store.get_evidence_by_ids(mem.umo, mem.evidence_ids)
        if {t.id for t in sources} != set(mem.evidence_ids):
            return False
        for turn in sources:
            meta = turn.metadata
            if (turn.role != "user" or turn.sender_id != sender_id or turn.persona_id not in ("", mem.persona_id)
                    or revoked(meta)):
                return False
            # A prior correction can itself quote the bot, but not another member.
            bot_ids = {"bot", "self", str(meta.get("bot_id") or meta.get("self_id") or "")}
            if contributors(turn.sender_id, meta) - bot_ids - {sender_id}:
                return False
        # A sole reporter can still be talking about somebody else. Look for a
        # corresponding self-statement or an explicit attribution in the record.
        return bool(
            mem.metadata.get("corrected_by") == sender_id
            or mem.metadata.get("subject_member_id") == sender_id
            or mentions_any(mem.content, [*speaker_idents, *(t.sender_name for t in sources)])
            or any(re.search(r"(?:^|[\s，,。！!？?])(?:其实|以前|现在|之前)?我(?!们)|\b(?:I|my)\b", t.text, re.I)
                   for t in sources)
        )

    def _find_third_party_conflict(
        self, umo: str, *, persona_id: str, subject_name: str, subject_member_id: str,
        claim_text: str, hint_memory_id: int, exclude_memory_id: int,
    ) -> MemoryRecord | None:
        subject_terms = [x for x in (subject_name, subject_member_id) if len(str(x or "").strip()) >= 2]
        if hint_memory_id > 0 and hint_memory_id != exclude_memory_id:
            hint = self.store.get_memory(hint_memory_id)
            if (
                hint is not None and hint.umo == umo and hint.persona_id == persona_id and hint.status == "active" and not hint.metadata.get("hearsay")
                and (not subject_terms or mentions_any(f"{hint.content} {' '.join(hint.entities)}", subject_terms))
            ):
                return hint
        if not subject_terms:
            return None
        tok = str(self.config.get("tokenizer", "builtin"))
        subj_cf = {s.casefold() for s in subject_terms}
        claim_tokens = {t for t in tokenize(claim_text, tokenizer=tok, remove_stopwords=True) if len(t) >= 2 and t.casefold() not in subj_cf}
        if not (q := build_fts_query(f"{' '.join(subject_terms)} {claim_text}", tokenizer=tok, max_terms=12)):
            return None
        for rec, _ in self.store.search_memories_fts(umo, q, persona_id=persona_id, limit=8):
            if rec.persona_id != persona_id or rec.id == exclude_memory_id or rec.status != "active" or rec.metadata.get("hearsay"):
                continue
            if not mentions_any(f"{rec.content} {' '.join(rec.entities)}", subject_terms):
                continue
            if claim_tokens & {t for t in tokenize(rec.content, tokenizer=tok, remove_stopwords=True) if len(t) >= 2}:
                return rec
        return None

    async def _embed_best_effort(self, umo: str, text: str) -> list[float] | None:
        if not self.config.get("enable_vectors", True) or not text.strip():
            return None
        try:
            vecs = await self.handle.llm.embed(
                [text], provider_id=str(self.config.get("embedding_provider_id", "")).strip(),
                timeout=_CORRECTION_EMBED_TIMEOUT_S, umo=umo,
            )
            return vecs[0] if vecs and vecs[0] else None
        except Exception:
            return None

    async def process_quoted_correction(
        self, event: TurnEvent, *, evidence_id: int = 0, detection: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Extract & apply self-corrections (immediate supersede + rollback audit) and third-party hearsay."""
        det = detection if detection is not None else await self.store.arun(lambda: self.detect_quoted_correction(event))
        if not det:
            return {"ok": True, "triggered": False, "self_corrected": 0, "hearsay_added": 0, "conflicts_queued": 0}

        eff_persona = normalize_persona_id(event.persona_id, self.config)

        def load_snapshot():
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN")
                return self._load_candidates(
                    event.umo, persona_id=eff_persona, sender_id=event.sender_id, sender_name=event.sender_name,
                    quoted_text=det["quoted_text"], correction_text=event.text, linked_memory_ids=det["linked_memory_ids"],
                )

        ctx_data = await self.store.arun(load_snapshot)
        speaker_label = (event.sender_name or event.sender_id or "用户").strip()

        def commit_if_current(write, old=None):
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                if link := det.get("link"):
                    if not self.store.fetchone(
                        "SELECT id FROM bot_reply_memory_links WHERE id=? AND umo=? AND persona_id=? AND expires_at>?",
                        (link["id"], event.umo, eff_persona, time.time()),
                    ):
                        return None
                if evidence_id:
                    source = self.store.get_evidence(evidence_id)
                    if (not source or source.hidden or source.role != "user" or revoked(source.metadata)
                            or source.umo != event.umo or source.persona_id != eff_persona
                            or source.sender_id != event.sender_id or source.text != event.text[:4000]):
                        return None
                if old:
                    try:
                        digest = source_digest(self.store, event.umo, eff_persona, old.evidence_ids)
                    except ValueError:
                        return None
                    if expired_plan(old) or (memory_revision(self.store, old.id), digest) != ctx_data["versions"].get(old.id):
                        return None
                return write()

        payload = {
            "speaker": {"sender_id": event.sender_id, "sender_name": speaker_label, "identities": ctx_data["speaker_identities"]},
            "quoted_bot_reply": det["quoted_text"],
            "user_correction_text": event.text[:1000],
            "linked_memory_ids": [i for i in det["linked_memory_ids"] if i in ctx_data["versions"]],
            "mentioned_members": [
                {"member_id": m["member_id"], "member_name": m["member_name"], "aliases": m.get("aliases", [])[:4]}
                for m in ctx_data["mentioned_members"]
            ],
            "candidate_memories": [
                {"id": m.id, "atom_type": m.atom_type, "content": m.content[:300], "entities": m.entities[:8], "confidence": m.confidence}
                for m in ctx_data["memories"]
            ],
        }
        try:
            raw_reply = await self.handle.llm.chat(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                system=MEMORY_CORRECTION_SYSTEM_PROMPT, provider_id=self._select_provider_id(),
                call_type="memory_correction",
                timeout=_CORRECTION_CHAT_TIMEOUT_S, umo=event.umo,
            )
            parsed = parse_json_object(raw_reply)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.warning("Quoted memory correction LLM failed (%s): %s", event.umo, err)
            return {"ok": False, "triggered": True, "error": err[:240], "self_corrected": 0, "hearsay_added": 0, "conflicts_queued": 0}

        if not parsed.get("is_correction", True):
            return {"ok": True, "triggered": True, "self_corrected": 0, "hearsay_added": 0, "conflicts_queued": 0}

        raw_self = parsed.get("self_corrections") if isinstance(parsed.get("self_corrections"), list) else []
        raw_hearsay = parsed.get("third_party_hearsay") if isinstance(parsed.get("third_party_hearsay"), list) else []
        third_terms = [
            t for m in ctx_data["mentioned_members"]
            for t in (m.get("member_name"), m.get("member_id"), *(m.get("aliases") or ())) if t and str(t).strip()
        ]
        for h in raw_hearsay:
            if isinstance(h, dict):
                third_terms.extend(v for k in ("subject_name", "subject_member_id") if (v := str(h.get(k) or "").strip()))

        tok = str(self.config.get("tokenizer", "builtin"))
        ev_ids = [int(evidence_id)] if int(evidence_id or 0) > 0 else []
        self_results: list[dict[str, Any]] = []
        hearsay_queue: list[tuple[dict[str, Any], MemoryRecord | None]] = [
            (h, None) for h in raw_hearsay if isinstance(h, dict)
        ]

        for item in raw_self:
            if not isinstance(item, dict) or not (corrected := str(item.get("corrected_content") or "").strip()[:1000]):
                continue
            old_id = safe_int(item.get("old_memory_id"))
            old_mem = next((m for m in ctx_data["memories"] if m.id == old_id), None)
            if old_id and old_mem is None:
                continue

            # Ownership guard: never allow self-correction to overwrite a third party's memory!
            not_owned = old_mem is not None and not await self.store.arun(
                lambda om=old_mem: self._is_memory_owned_by_speaker(
                    om, sender_id=event.sender_id, speaker_idents=ctx_data["speaker_identities"], third_party_terms=third_terms
                )
            )
            about_other = third_terms and mentions_any(corrected, third_terms) and not mentions_any(corrected, ctx_data["speaker_identities"])
            if not_owned or about_other:
                hearsay_queue.append(({
                    "subject_name": next((t for t in third_terms if t.casefold() in corrected.casefold()), ""),
                    "claim_content": corrected, "atom_type": item.get("atom_type") or "factual",
                    "entities": item.get("entities") or [], "importance": item.get("importance", 0.6),
                    "conflicting_memory_id": old_mem.id if old_mem else 0,
                }, old_mem))
                continue

            if not evidence_id or (not old_mem and det.get('linked_memory_ids')):
                continue
            atom_type = str(item.get("atom_type") or (old_mem.atom_type if old_mem else "factual")).strip().lower()
            try:
                imp = max(0.75, min(1.0, float(item.get("importance", 0.8))))
            except (TypeError, ValueError):
                imp = 0.8
            if old_mem is not None:
                imp = max(imp, float(old_mem.importance))
            ttl_days, decay = compute_ttl(atom_type, imp)
            raw_ent = item.get("entities") if isinstance(item.get("entities"), list) else []
            entities = list(dict.fromkeys([*(str(e).strip() for e in raw_ent if str(e or "").strip()), speaker_label]))[:12]
            emb = await self._embed_best_effort(event.umo, corrected)
            new_rec = MemoryRecord(
                umo=event.umo, persona_id=eff_persona, atom_type=atom_type, content=corrected,
                entities=entities, evidence_ids=ev_ids, importance=imp, confidence=SELF_CORRECTION_CONFIDENCE,
                decay_type=decay.value, ttl_days=ttl_days,
                metadata={
                    "source": "quoted_self_correction", "tags": ["self_correction"],
                    "corrected_by": event.sender_id, "corrected_by_name": speaker_label,
                    "supersedes_memory_id": old_mem.id if old_mem else None, "quoted_reply": det["quoted_text"][:240],
                },
            )

            def _commit_self(
                rec: MemoryRecord = new_rec, om: MemoryRecord | None = old_mem, vec: list[float] | None = emb,
                rsn: str = str(item.get("reason") or ""),
            ) -> dict[str, Any] | None:
                if om and not self._is_memory_owned_by_speaker(
                    om, sender_id=event.sender_id, speaker_idents=ctx_data["speaker_identities"], third_party_terms=third_terms,
                ):
                    return None
                saved = self.store.add_memory(rec, indexed_tokens=index_text(rec.content, tokenizer=tok), embedding=vec)
                audit_id = 0
                if om is not None:
                    before = {"status": om.status, "superseded_by": om.superseded_by}
                    self.store.update_memory_status(om.id, "superseded", superseded_by=saved.id)
                    audit = self.store.enqueue_review(ReviewItem(
                        umo=event.umo, persona_id=eff_persona, domain="memory", kind="memory_self_correction",
                        target_id=str(om.id), title=f"本人引用纠错 #{om.id} -> #{saved.id}",
                        payload={
                            "old_memory_id": om.id, "new_memory_id": saved.id, "old_content": om.content,
                            "new_content": saved.content, "correction_type": "self_correction",
                            "sender_id": event.sender_id, "sender_name": speaker_label,
                        },
                        before=before, evidence_ids=ev_ids,
                        reason=rsn or "本人引用回复纠错，已即时取代旧记忆（支持回滚）",
                        status="approved", actor=f"self:{event.sender_id}",
                    ))
                    audit_id = audit.id
                return {"new_memory_id": saved.id, "superseded_memory_id": om.id if om else None, "audit_review_id": audit_id}

            result = await self.store.arun(lambda fn=_commit_self, om=old_mem: commit_if_current(fn, om))
            if result:
                self_results.append(result)

        hearsay_results: list[dict[str, Any]] = []
        conflicts_queued = 0
        for item, disputed in hearsay_queue:
            claim = str(item.get("claim_content") or "").strip()
            if not claim:
                continue
            subj_name, subj_mid = str(item.get("subject_name") or "").strip()[:64], str(item.get("subject_member_id") or "").strip()[:64]
            if not subj_mid and subj_name:
                matched_m = next((m for m in ctx_data["mentioned_members"] if subj_name.casefold() in {str(x).casefold() for x in (m.get("member_name"), *(m.get("aliases") or ()))}), None)
                if matched_m:
                    subj_mid = str(matched_m["member_id"])
            framed = format_hearsay_content(speaker_label, claim)
            atom_type = str(item.get("atom_type") or "factual").strip().lower()
            try:
                imp = max(0.35, min(0.65, float(item.get("importance", 0.55))))
            except (TypeError, ValueError):
                imp = 0.55
            ttl_days, decay = compute_ttl(atom_type, imp)
            raw_ent = item.get("entities") if isinstance(item.get("entities"), list) else []
            entities = list(dict.fromkeys([*(str(e).strip() for e in raw_ent if str(e or "").strip()), *([subj_name] if subj_name else [])]))[:12]
            emb = await self._embed_best_effort(event.umo, framed)
            h_rec = MemoryRecord(
                umo=event.umo, persona_id=eff_persona, atom_type=atom_type, content=framed,
                entities=entities, evidence_ids=ev_ids, importance=imp, confidence=HEARSAY_CONFIDENCE,
                decay_type=decay.value, ttl_days=ttl_days, status="pending" if disputed else "active",
                metadata={
                    "source": "quoted_hearsay", "hearsay": True, "tags": ["hearsay", "third_party"],
                    "reported_by": event.sender_id, "reported_by_name": speaker_label,
                    "subject_name": subj_name, "subject_member_id": subj_mid,
                },
            )
            hint_cid = safe_int(item.get("conflicting_memory_id"))

            def _commit_hearsay(
                rec: MemoryRecord = h_rec, vec: list[float] | None = emb, sn: str = subj_name,
                smid: str = subj_mid, cl: str = claim, hc: int = hint_cid, target: MemoryRecord | None = disputed,
            ) -> dict[str, Any]:
                saved = self.store.add_memory(rec, indexed_tokens=index_text(rec.content, tokenizer=tok), embedding=vec)
                conflict = target or self._find_third_party_conflict(
                    event.umo, persona_id=eff_persona, subject_name=sn, subject_member_id=smid,
                    claim_text=cl, hint_memory_id=hc, exclude_memory_id=saved.id,
                )
                review_id = 0
                if conflict is not None:
                    rev = self.store.enqueue_review(ReviewItem(
                        umo=event.umo, persona_id=eff_persona, domain="memory", kind="memory_conflict",
                        target_id=str(conflict.id),
                        title=f"{'纠错归属待核实' if target else '第三方转述冲突'} #{conflict.id} <-> #{saved.id}",
                        payload={
                            "old_memory_id": conflict.id, "new_memory_id": saved.id, "new_content": saved.content,
                            "hearsay": True, "reported_by": event.sender_id, "reported_by_name": speaker_label,
                            "subject_name": sn, "subject_member_id": smid,
                            "ownership_unverified": target is not None,
                        },
                        before={"status": conflict.status, "superseded_by": conflict.superseded_by},
                        evidence_ids=ev_ids,
                        reason=("原记忆归属无法核实，请核对双方来源后再决定是否替换。" if target else
                                f"第三方转述记忆冲突（由 {speaker_label} 转述，不直接覆盖原记忆，待审阅确认）"),
                    ))
                    review_id = rev.id
                return {"hearsay_memory_id": saved.id, "conflict_memory_id": conflict.id if conflict else None, "review_id": review_id}

            h_res = await self.store.arun(lambda fn=_commit_hearsay, om=disputed: commit_if_current(fn, om))
            if not h_res:
                continue
            hearsay_results.append(h_res)
            if h_res["review_id"] > 0:
                conflicts_queued += 1

        return {
            "ok": True, "triggered": True, "self_corrected": len(self_results),
            "hearsay_added": len(hearsay_results), "conflicts_queued": conflicts_queued,
            "self_results": self_results, "hearsay_results": hearsay_results,
        }
