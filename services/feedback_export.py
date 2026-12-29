"""RL dataset export service (DPO / KTO / SFT / RL Trajectory) with privacy anonymization."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterable, Iterator
from typing import Any

from ..models import UtteranceFeedback
from ..store import UnifiedMemoryStore
from ..store.feedback_candidates import decode_visible
from .feedback_lineage import is_group_umo
from .feedback_quality import grade, uncertain
from .feedback_utils import classify_feedback_layer, is_timing_miss
from .feedback_verdict import effective_signal

SUPPORTED_EXPORT_FORMATS: frozenset[str] = frozenset({"dpo", "kto", "sft", "rl_trajectory", "decision_timing"})

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\]\)]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.ASCII)
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_QQ_ID_RE = re.compile(r"(?<!\d)\d{6,12}(?!\d)")


class _Anonymizer:
    """Deterministic per-export pseudonymizer and PII scrubber."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._umos: dict[str, str] = {}
        self._groups: dict[str, str] = {}
        self._senders: dict[str, str] = {}
        self._names: dict[str, str] = {}
        self._literal_map: dict[str, str] = {}
        self._literal_re: re.Pattern[str] | None = None

    def _map(self, table: dict[str, str], raw: str, prefix: str) -> str:
        clean = str(raw or "").strip()
        if not self.enabled or not clean:
            return clean
        if clean not in table:
            table[clean] = f"{prefix}_{len(table) + 1}"
        return table[clean]

    def umo(self, raw: str) -> str:
        return self._map(self._umos, raw, "session")

    def group_id(self, raw: str) -> str:
        return self._map(self._groups, raw, "group")

    def sender_id(self, raw: str) -> str:
        return self._map(self._senders, raw, "user")

    def sender_name(self, raw: str) -> str:
        return self._map(self._names, raw, "User")

    user_id = sender_id
    user_name = sender_name

    def prime(self, records: Iterable[UtteranceFeedback]) -> None:
        """Pre-register all known identifiers and names so text scrubbing is globally consistent."""
        if not self.enabled:
            return
        for rec in records:
            self.umo(rec.umo)
            self.group_id(rec.group_id)
            self.sender_id(rec.target_member_id)
            self.sender_name(rec.target_member_name)
            for row in rec.history_messages:
                if not isinstance(row, dict):
                    continue
                if bool(row.get("is_bot")) or str(row.get("role") or "").strip().lower() == "assistant":
                    continue
                self.sender_id(str(row.get("sender_id") or row.get("user_id") or ""))
                self.sender_name(str(row.get("sender_name") or ""))
            for entry in rec.reaction_window:
                if isinstance(entry, dict):
                    self.sender_id(str(entry.get("sender_id") or entry.get("user_id") or ""))
                    self.sender_name(str(entry.get("sender_name") or ""))
            for emoji in rec.emoji_reactions:
                if isinstance(emoji, dict):
                    self.user_id(str(emoji.get("reactor_id") or emoji.get("user_id") or ""))
                    self.user_name(str(emoji.get("reactor_name") or ""))

        literals: dict[str, str] = {}
        for mapping, min_len in ((self._umos, 2), (self._groups, 4), (self._senders, 4), (self._names, 2)):
            for raw, pseudo in mapping.items():
                if len(raw) >= min_len and raw not in literals:
                    literals[raw] = pseudo
        self._literal_map = literals
        ordered = sorted(literals.keys(), key=len, reverse=True)
        self._literal_re = re.compile("|".join(re.escape(k) for k in ordered)) if ordered else None

    def text(self, raw: str) -> str:
        val = str(raw or "")
        if not self.enabled or not val:
            return val
        val = _URL_RE.sub("[URL]", val)
        val = _EMAIL_RE.sub("[EMAIL]", val)
        val = _PHONE_RE.sub("[PHONE]", val)
        if self._literal_re is not None:
            val = self._literal_re.sub(lambda m: self._literal_map[m.group(0)], val)
        return _QQ_ID_RE.sub("[ID]", val)

    def scrub_fields(self, value):
        if not self.enabled:
            return value
        if isinstance(value, dict):
            return {key: self.scrub_fields(v) for key, v in value.items()}
        if isinstance(value, list):
            return [self.scrub_fields(v) for v in value]
        return self.text(value) if isinstance(value, str) else value

    def reaction_window(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            if self.enabled:
                if item.get("sender_id"):
                    item["sender_id"] = self.sender_id(str(item["sender_id"]))
                if item.get("user_id"):
                    item["user_id"] = self.sender_id(str(item["user_id"]))
                if item.get("sender_name"):
                    item["sender_name"] = self.sender_name(str(item["sender_name"]))
            out.append(self.scrub_fields(item))
        return out


def _sanitize_reactions(reactions: list[dict[str, Any]], anon: _Anonymizer) -> list[dict[str, Any]]:
    """Sanitize QQ emoji reaction entries so raw reactor IDs/nicknames never leak when anonymizing."""
    out: list[dict[str, Any]] = []
    for entry in reactions:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        if anon.enabled:
            if item.get("reactor_id"):
                item["reactor_id"] = anon.user_id(str(item["reactor_id"]))
            if item.get("user_id"):
                item["user_id"] = anon.user_id(str(item["user_id"]))
            if item.get("reactor_name"):
                item["reactor_name"] = anon.user_name(str(item["reactor_name"]))
        out.append(anon.scrub_fields(item))
    return out


def _prefix_speaker(speaker: str, content: str) -> str:
    if speaker and not content.startswith(f"{speaker}:") and not content.startswith(f"{speaker}："):
        return f"{speaker}: {content}"
    return content


def _build_prompt_messages(
    rec: UtteranceFeedback, *, persona_prompt: str, system_prompt: str, anon: _Anonymizer
) -> list[dict[str, str]]:
    """Build standard OpenAI / TRL / LLaMA-Factory chat messages list."""
    messages: list[dict[str, str]] = []
    p_clean, s_clean = persona_prompt.strip(), system_prompt.strip()
    sys_parts = [p for p in (p_clean if p_clean and p_clean not in s_clean else "", s_clean) if p]
    if sys_parts:
        messages.append({"role": "system", "content": anon.text("\n\n".join(sys_parts))})

    for row in (() if "[Recent Conversation]" in rec.user_prompt else rec.history_messages):
        if not isinstance(row, dict):
            continue
        is_bot = bool(row.get("is_bot")) or str(row.get("role") or "").strip().lower() == "assistant"
        body = str(row.get("content") or row.get("text") or "").strip()
        if not body:
            continue
        clean_body = anon.text(body)
        if not is_bot:
            clean_body = _prefix_speaker(anon.sender_name(str(row.get("sender_name") or "")), clean_body)
        messages.append({"role": "assistant" if is_bot else "user", "content": clean_body})

    final_user = str(rec.user_prompt or "").strip()
    if final_user:
        user_content = anon.text(final_user)
    else:
        trigger = str(rec.trigger_text or "").strip() or str(rec.context_summary or "").strip()
        user_content = anon.text(trigger)
        if trigger and rec.trigger_text.strip() and rec.target_member_name.strip():
            user_content = _prefix_speaker(anon.sender_name(rec.target_member_name), user_content)

    if user_content and not (messages and messages[-1]["role"] == "user" and messages[-1]["content"] == user_content):
        messages.append({"role": "user", "content": user_content})
    return messages


def _prompt_digest(prompt_messages: list[dict[str, str]]) -> str:
    blob = json.dumps(prompt_messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


_READY_FIELDS = {"dpo": "rl_dpo_ready", "kto": "rl_kto_ready", "sft": "rl_sft_ready",
                 "decision_timing": "rl_decision_ready"}


def _training_exclusion(rec: UtteranceFeedback, timing_miss: bool) -> str:
    manual = rec.reward_breakdown.get("manual_layer")
    if manual == "discard" or (manual == "timing" and timing_miss):
        return "manual_exclusion"
    if uncertain(rec):
        return "insufficient_evidence"
    if "[Recent Conversation]" in rec.user_prompt and "[Current Turn]" not in rec.user_prompt:
        return "missing_turn"
    if rec.reply_text.strip() in ("[SKIP]", "", "[图片]", "[表情]"):
        return "invalid_completion"
    return ""


class FeedbackExportService:
    """Exports evaluated utterance feedback into DPO, KTO, SFT, or RL Trajectory JSONL datasets."""

    def __init__(self, store: UnifiedMemoryStore) -> None:
        self.store = store

    def export_dataset(
        self,
        *,
        fmt: str = "dpo",
        umo: str = "",
        persona_id: str = "",
        min_confidence: float = 0.55,
        include_cold_room: bool = True,
        human_verified_only: bool = False,
        human_signal_only: bool = False,
        allow_synthetic_rewrite: bool = False,
        reviewed_only: bool = True,
        split: str = "all",
        include_private: bool = False,
        anonymize: bool = True,
        dedup: bool = True,
        since_ts: float = 0.0,
        until_ts: float = 0.0,
        limit: int = 5000,
    ) -> dict[str, Any]:
        fmt_norm = str(fmt or "dpo").strip().lower()
        if fmt_norm not in SUPPORTED_EXPORT_FORMATS:
            raise ValueError(f"Unsupported export format '{fmt}'. Expected one of {sorted(SUPPORTED_EXPORT_FORMATS)}.")

        rows = self.store.feedback._query_rl_rows(
            umo=str(umo or "").strip(),
            persona_id=str(persona_id or "").strip(),
            min_confidence=max(0.0, min(1.0, float(min_confidence))),
            include_cold_room=bool(include_cold_room),
            human_verified_only=bool(human_verified_only),
            human_signal_only=bool(human_signal_only),
            since_ts=max(0.0, float(since_ts or 0.0)),
            until_ts=max(0.0, float(until_ts or 0.0)),
            limit=max(1, min(int(limit), 20000)),
        )
        scanned = len(rows)
        skipped: dict[str, int] = {}
        records = list(decode_visible(self.store, rows))
        samples = self._samples(
            records, (fmt_norm,), skipped, scanned=scanned, reviewed_only=reviewed_only, split=split, include_private=include_private,
            allow_synthetic_rewrite=allow_synthetic_rewrite, anonymize=anonymize, dedup=dedup,
        )
        lines = [json.dumps(sample, ensure_ascii=False, separators=(",", ":")) for _, sample in samples]

        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        return {
            "format": fmt_norm,
            "count": len(lines),
            "filename": f"dynamics_rl_{fmt_norm}_{ts}.jsonl",
            "jsonl": "\n".join(lines),
            "stats": {"scanned": scanned, "exported": len(lines), "skipped_by_reason": skipped},
        }

    def ready_counts(self, records: list[UtteranceFeedback], *, reviewed_only: bool = True) -> dict[str, int]:
        """Count the same four projections on already source-checked rows without serializing training data."""
        counts = dict.fromkeys(_READY_FIELDS.values(), 0)
        for fmt, _ in self._samples(records, tuple(_READY_FIELDS), {}, scanned=len(records),
                                    reviewed_only=reviewed_only, allow_synthetic_rewrite=not reviewed_only):
            counts[_READY_FIELDS[fmt]] += 1
        return counts

    def _samples(
        self, records: list[UtteranceFeedback], formats: tuple[str, ...], skipped: dict[str, int], *, scanned: int,
        reviewed_only: bool, allow_synthetic_rewrite: bool, split: str = "all", include_private: bool = False,
        anonymize: bool = True, dedup: bool = True,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        if not include_private:
            records = [rec for rec in records if is_group_umo(rec.umo)]
        hashes = [h for r in records for h in (r.persona_prompt_hash, r.system_prompt_hash) if h]
        snapshots = self.store.feedback.get_prompt_snapshots(hashes) if hashes else {}
        anon = _Anonymizer(enabled=bool(anonymize))
        anon.prime(records)

        if scanned > len(records):
            skipped["privacy_or_disabled"] = scanned - len(records)
        seen: set[tuple[str, str, str]] = set()

        for rec in records:
            level = grade(rec)
            partition = "validation" if hashlib.sha256(rec.umo.encode()).digest()[0] < 26 else "train"
            if reviewed_only and level not in ("S", "A"):
                skipped["needs_review"] = skipped.get("needs_review", 0) + 1
                continue
            timing_miss = is_timing_miss(rec)
            exclusion = _training_exclusion(rec, timing_miss)
            p_prompt = snapshots.get(rec.persona_prompt_hash, "")
            s_prompt = snapshots.get(rec.system_prompt_hash, "")
            prompt_msgs = _build_prompt_messages(rec, persona_prompt=p_prompt, system_prompt=s_prompt, anon=anon)
            digest = _prompt_digest(prompt_msgs) if dedup else ""
            eff_verdict = rec.effective_verdict.strip().lower()
            feedback_layer = classify_feedback_layer(rec)
            sanitized_emoji = _sanitize_reactions(rec.emoji_reactions, anon)
            emoji_bonus = float(rec.emoji_reaction_bonus)
            meta = {
                "grade": level, "reply_source": "postprocessed" if rec.draft_text and rec.draft_text != rec.reply_text else "sent",
                "feedback_id": rec.id, "session": anon.umo(rec.umo), "group_id": anon.group_id(rec.group_id),
                "persona_id": anon.text(rec.persona_id), "is_private": rec.is_private, "provider_id": anon.text(rec.provider_id),
                "model_name": anon.text(rec.model_name), "verdict": eff_verdict, "signal_type": effective_signal(rec),
                "is_cold_room": rec.is_cold_room, "is_timing_miss": timing_miss, "feedback_layer": feedback_layer,
                "confidence": float(rec.confidence), "reward": float(rec.reward),
                "human_verified": rec.human_verified, "has_emoji_reaction": bool(rec.emoji_reactions),
                "emoji_reactions": sanitized_emoji, "emoji_reaction_bonus": emoji_bonus,
                "replied_at": float(rec.replied_at),
            }
            for fmt in formats:
                if exclusion and fmt in ("dpo", "sft", "kto"):
                    skipped[exclusion] = skipped.get(exclusion, 0) + 1
                    continue
                sample, dedup_comp, reason = self._build_sample(
                    fmt, rec=rec, eff_verdict=eff_verdict, timing_miss=timing_miss, feedback_layer=feedback_layer,
                    persona_prompt=p_prompt, system_prompt=s_prompt, prompt_messages=prompt_msgs, meta=meta,
                    sanitized_emoji=sanitized_emoji, emoji_bonus=emoji_bonus,
                    allow_synthetic_rewrite=bool(allow_synthetic_rewrite and not reviewed_only), anon=anon,
                )
                if sample is None:
                    key = reason or "filtered"
                    skipped[key] = skipped.get(key, 0) + 1
                    continue
                if dedup:
                    dedup_key = (fmt, digest, dedup_comp)
                    if dedup_key in seen:
                        skipped["duplicate"] = skipped.get("duplicate", 0) + 1
                        continue
                    seen.add(dedup_key)
                # Choose the same first occurrence on every export, even across different sessions.
                if split not in ("all", partition):
                    continue
                sample.get("meta", sample).update(split=partition, grade=level)
                yield fmt, sample

    def _build_sample(
        self, fmt: str, *, rec: UtteranceFeedback, eff_verdict: str, timing_miss: bool, feedback_layer: str,
        persona_prompt: str, system_prompt: str, prompt_messages: list[dict[str, str]], meta: dict[str, Any],
        sanitized_emoji: list[dict[str, Any]], emoji_bonus: float, allow_synthetic_rewrite: bool, anon: _Anonymizer,
    ) -> tuple[dict[str, Any] | None, str, str]:
        reply_clean = anon.text(rec.reply_text.strip())
        if fmt == "decision_timing":
            if not timing_miss:
                return None, "", "not_timing_miss"
            return {
                "feedback_id": rec.id, "session": anon.umo(rec.umo), "group_id": anon.group_id(rec.group_id),
                "persona_id": anon.text(rec.persona_id), "is_private": rec.is_private, "vibe_mode": anon.text(rec.vibe_mode),
                "is_direct": rec.is_direct, "is_ongoing": rec.is_ongoing,
                "trigger_text": anon.text(rec.trigger_text), "reply_text": reply_clean,
                "prompt_messages": prompt_messages, "reaction_window": anon.reaction_window(rec.reaction_window),
                "verdict": eff_verdict, "signal_type": effective_signal(rec), "is_cold_room": rec.is_cold_room,
                "is_timing_miss": True, "feedback_layer": feedback_layer, "tags": [anon.text(t) for t in rec.tags],
                "diagnosis": anon.text(rec.diagnosis), "confidence": float(rec.confidence),
                "reward": float(rec.reward), "replied_at": float(rec.replied_at),
            }, reply_clean, ""
        if fmt == "rl_trajectory":
            return {
                "feedback_id": rec.id, "session": anon.umo(rec.umo), "persona_id": anon.text(rec.persona_id),
                "is_private": rec.is_private, "provider_id": anon.text(rec.provider_id), "model_name": anon.text(rec.model_name),
                "persona_prompt": anon.text(persona_prompt), "system_prompt": anon.text(system_prompt),
                "prompt_messages": prompt_messages, "user_prompt": anon.text(rec.user_prompt),
                "completion": reply_clean, "draft_text": anon.text(rec.draft_text),
                "segments": [anon.text(s) for s in rec.sent_segments],
                "reaction_window": anon.reaction_window(rec.reaction_window),
                "emoji_reactions": sanitized_emoji, "emoji_reaction_bonus": emoji_bonus,
                "verdict": eff_verdict, "signal_type": effective_signal(rec), "is_cold_room": rec.is_cold_room,
                "is_timing_miss": timing_miss, "feedback_layer": feedback_layer,
                "confidence": float(rec.confidence), "reward": float(rec.reward),
                "reward_breakdown": anon.scrub_fields({k: v for k, v in rec.reward_breakdown.items() if k != "review"}), "diagnosis": anon.text(rec.diagnosis),
                "suggested_rewrite": anon.text(rec.suggested_rewrite), "human_verdict": rec.human_verdict,
                "human_rewrite": anon.text(rec.human_rewrite), "human_verified": rec.human_verified,
                "injected_case_ids": list(rec.injected_case_ids), "injected_lesson_ids": list(rec.injected_lesson_ids),
                "replied_at": float(rec.replied_at),
            }, reply_clean, ""
        if timing_miss:
            return None, "", "timing_miss"
        if not prompt_messages:
            return None, "", "empty_prompt"
        if fmt == "dpo":
            if eff_verdict != "negative" and not (rec.human_rewrite.strip() and not rec.human_verdict):
                return None, "", "verdict_not_negative"
            if not reply_clean:
                return None, "", "empty_reply"
            raw_rw = rec.effective_rewrite.strip() if allow_synthetic_rewrite else rec.human_rewrite.strip()
            if not raw_rw:
                return None, "", "missing_rewrite" if allow_synthetic_rewrite else "missing_human_rewrite"
            chosen = anon.text(raw_rw)
            if chosen == reply_clean:
                return None, "", "identical_rewrite"
            return {
                "prompt": prompt_messages, "chosen": chosen, "rejected": reply_clean,
                "score_chosen": 1.0 if rec.human_verified else 0.85, "score_rejected": float(rec.reward), "meta": meta,
            }, f"{chosen}\x00{reply_clean}", ""
        if fmt == "kto":
            if eff_verdict not in {"positive", "negative"}:
                return None, "", "neutral_or_unrated"
            if not reply_clean:
                return None, "", "empty_reply"
            return {
                "prompt": prompt_messages, "completion": reply_clean,
                "label": eff_verdict == "positive", "reward": float(rec.reward), "meta": meta,
            }, reply_clean, ""
        # fmt == "sft"
        completion, source = "", ""
        if rec.human_rewrite.strip():
            completion, source = anon.text(rec.human_rewrite.strip()), "human_rewrite"
        elif eff_verdict == "positive" and reply_clean:
            completion, source = reply_clean, "positive_reply"
        elif eff_verdict == "negative" and allow_synthetic_rewrite and rec.suggested_rewrite.strip():
            completion, source = anon.text(rec.suggested_rewrite.strip()), "suggested_rewrite"
        if not completion:
            return None, "", "not_sft_eligible"
        return {
            "messages": [*prompt_messages, {"role": "assistant", "content": completion}],
            "meta": {**meta, "completion_source": source},
        }, completion, ""
