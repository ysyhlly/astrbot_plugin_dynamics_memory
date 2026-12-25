"""Social & expression learning service with persona redlines and versioned rollback."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from ..defaults import (
    LEARNING_CATEGORIES,
    PERSONA_REDLINE_FORBIDDEN_PHRASES,
    PERSONA_REDLINE_POLICY,
)
from ..models import EvidenceTurn, LearningTrait, ReviewItem
from ..store import UnifiedMemoryStore
from ..store.learning_signals import collect
from .address_preferences import current, impression_head
from .learning_reviews import locked_review, undo_approval
from .member_identity import PREVIEW_USER
from .speaker_recall import is_group_umo
from .text_utils import jargon_matches

_EXPRESSION_PREFIX = "仅在轻松闲聊且意思已说清楚时，可参考："
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF]|\[(?:表情|Emoji|Face:[^\]]+)\]")
_PUNCT_RE = re.compile(r"[，。！？!?~～….,;；]")
_OPAQUE_KEY_RE = re.compile(r"^(?:(?:pref|rel|scene|style|trait):)?[0-9a-f]{16,}$", re.IGNORECASE)
_LEGACY_ENVELOPE_KEYS = frozenset({"category", "proposal_id", "provenance_complete", "host_version", "baseline", "imported"})
_STANCE_LABELS = {"like": "偏好", "dislike": "不喜欢", "boundary": "边界"}
_MEMBER_CAT_PRIORITY = ("relationship", "affection", "preference", "style", "typing_habit")
_MEMBER_CAT_CAPS = {"relationship": 2, "affection": 1, "preference": 3, "style": 3, "typing_habit": 1}


def _clip(text: str, limit: int = 160) -> str:
    clean = " ".join(str(text or "").split())
    return clean if len(clean) <= limit else clean[: max(1, limit - 1)].rstrip() + "…"


def _unwrap_trait_value(raw: Any) -> Any:
    if isinstance(raw, dict) and "value" in raw and (_LEGACY_ENVELOPE_KEYS & raw.keys()):
        return raw["value"]
    return raw


def _clean_trait_key(key: str, *, skip_keys: frozenset[str] = frozenset()) -> str:
    clean = str(key or "").strip()
    if not clean or clean in skip_keys or _OPAQUE_KEY_RE.fullmatch(clean):
        return ""
    return clean


def _format_member_trait_line(trait: LearningTrait) -> str:
    """Format a single member-scoped trait into concise readable text; returns '' for opaque/noisy payloads."""
    cat = str(trait.category or "").strip().lower()
    if cat not in _MEMBER_CAT_CAPS:
        return ""
    val = _unwrap_trait_value(trait.value)
    summary = ""
    if cat == "affection":
        if isinstance(val, str):
            summary = _clip(val, 140)
        elif isinstance(val, dict):
            if str(val.get("text") or "").strip():
                summary = _clip(str(val["text"]), 140)
            elif val.get("affection_level") is not None:
                try:
                    lvl = float(val["affection_level"])
                    ref = val.get("reference_affection")
                    ref_s = f"/基准{int(float(ref))}" if ref is not None and str(ref).strip() else ""
                    parts = [f"好感等级 {lvl:.1f}{ref_s}"]
                    tone_raw = val.get("relationship_tone", val.get("tone"))
                    if tone_raw is not None and str(tone_raw).strip():
                        tone = float(tone_raw)
                        label = "偏亲近" if tone >= 0.2 else ("友好" if tone > 0.05 else ("偏冷淡" if tone <= -0.15 else "中性"))
                        parts.append(f"互动基调{label}({tone:+.2f})")
                    summary = "，".join(parts)
                except (TypeError, ValueError):
                    summary = ""
        return f"- 成员({trait.member_id})[好感关系]: {summary}" if summary else ""

    if cat == "typing_habit":
        if isinstance(val, str):
            summary = _clip(val, 140)
        elif isinstance(val, dict):
            txt = str(val.get("text") or val.get("summary") or "").strip()
            if txt:
                summary = _clip(txt, 140)
            elif val.get("mean_chars") is not None:
                try:
                    parts = [f"平均约{float(val['mean_chars']):.0f}字/句"]
                    if val.get("short_rate") is not None:
                        parts.append(f"短句占比{int(round(float(val['short_rate']) * 100))}%")
                    if val.get("consecutive_rate") is not None and float(val["consecutive_rate"]) >= 0.15:
                        parts.append(f"连发率{int(round(float(val['consecutive_rate']) * 100))}%")
                    if val.get("emoji_rate") is not None and float(val["emoji_rate"]) >= 0.05:
                        parts.append(f"表情率{int(round(float(val['emoji_rate']) * 100))}%")
                    summary = "，".join(parts)
                except (TypeError, ValueError):
                    summary = ""
        k = _clean_trait_key(trait.trait_key, skip_keys=frozenset({"observed_typing"}))
        return f"- 成员({trait.member_id})[typing_habit]{f' {k}' if k else ''}: {summary}" if summary else ""

    if cat == "preference":
        if isinstance(val, str):
            summary = _clip(val, 140)
        elif isinstance(val, dict):
            stance = _STANCE_LABELS.get(str(val.get("stance") or "").strip().lower(), "")
            txt = str(val.get("text") or val.get("summary") or "").strip()
            topic = str(val.get("topic") or "").strip()
            cond = str(val.get("condition") or "").strip()
            core = txt or topic
            if core:
                prefix = f"{stance}：" if stance else ""
                suffix = f"（{cond}）" if cond and not txt else ""
                summary = _clip(f"{prefix}{core}{suffix}", 150)
        k = _clean_trait_key(trait.trait_key)
        return f"- 成员({trait.member_id})[preference]{f' {k}' if k else ''}: {summary}" if summary else ""

    # style / relationship
    if isinstance(val, str):
        summary = _clip(val, 150)
    elif isinstance(val, dict):
        for field in ("text", "summary", "description", "relation", "guidance", "topic"):
            if str(val.get(field) or "").strip():
                summary = _clip(str(val[field]), 150)
                break
    k = _clean_trait_key(trait.trait_key)
    return f"- 成员({trait.member_id})[{cat}]{f' {k}' if k else ''}: {summary}" if summary else ""


def _extract_expression_guidances(raw_value: Any) -> list[str]:
    val = _unwrap_trait_value(raw_value)
    if isinstance(val, str) and val.strip():
        return [_clip(val, 220)]
    if not isinstance(val, dict):
        return []
    direct = str(val.get("guidance") or val.get("text") or "").strip()
    if direct:
        return [_clip(direct, 220)]
    out: list[str] = []
    for item in val.get("traits") or ():
        if isinstance(item, dict):
            g = str(item.get("guidance") or item.get("observation") or "").strip()
            if g:
                out.append(_clip(g, 220))
        if len(out) >= 2:
            break
    return out


def _extract_jargon_meaning(raw_value: Any) -> str:
    val = _unwrap_trait_value(raw_value)
    if isinstance(val, str):
        return _clip(val, 140)
    if isinstance(val, dict):
        for field in ("meaning", "text", "summary", "description"):
            if str(val.get(field) or "").strip():
                return _clip(str(val[field]), 140)
    return ""


def _has_raw_json_leak(text: str) -> bool:
    s = str(text or "").strip()
    return "```" in s or (s.startswith("{") and s.endswith("}")) or '"highlights"' in s


def _validate_impression_value(cleaned: dict[str, Any]) -> dict[str, Any]:
    raw_hl = cleaned.get("highlights")
    if not isinstance(raw_hl, list):
        raise PersonaRedlineError("impression requires 'highlights' list (3-5 items).")
    highlights: list[dict[str, str]] = []
    seen_hl: set[tuple[str, str]] = set()
    for item in raw_hl:
        tag, detail = "", ""
        if isinstance(item, dict):
            tag = _clip(str(item.get("tag") or item.get("label") or ""), 24)
            detail = _clip(str(item.get("detail") or item.get("text") or ""), 140)
        elif isinstance(item, str) and (sep := next((s for s in ("：", ":") if s in item), "")):
            a, b = item.strip().split(sep, 1)
            tag, detail = _clip(a, 24), _clip(b, 140)
        if not tag or not detail or _has_raw_json_leak(tag) or _has_raw_json_leak(detail):
            continue
        key = (tag.casefold(), detail.casefold())
        if key not in seen_hl:
            seen_hl.add(key)
            highlights.append({"tag": tag, "detail": detail})
    if not (3 <= len(highlights) <= 5):
        raise PersonaRedlineError(f"impression highlights must have 3-5 valid items (got {len(highlights)}).")
    summary = _clip(str(cleaned.get("summary") or ""), 260)
    if not summary or _has_raw_json_leak(summary):
        raise PersonaRedlineError("impression requires a clean non-empty 'summary'.")
    raw_aliases = cleaned.get("aliases")
    aliases = list(dict.fromkeys(_clip(str(a), 32) for a in raw_aliases if str(a or "").strip()))[:8] if isinstance(raw_aliases, list) else []
    out: dict[str, Any] = {"highlights": highlights, "summary": summary, "aliases": aliases}
    if str(cleaned.get("member_name") or "").strip():
        out["member_name"] = _clip(str(cleaned["member_name"]), 48)
    for k, cast in (("evidence_count", int), ("source_msg_count", int), ("last_msg_count_at_refresh", int), ("updated_at", float)):
        if cleaned.get(k) is not None:
            try:
                v = cast(cleaned[k])
                out[k] = max(0, v) if cast is int else v
            except (TypeError, ValueError):
                pass
    return out


def format_impression_compact(trait: LearningTrait, *, title: str = "", address=None) -> str:
    """Format an impression trait into concise natural text for prompt injection."""
    val = _unwrap_trait_value(trait.value)
    if not isinstance(val, dict):
        return ""
    summary = _clip(str(val.get("summary") or ""), 220)
    hls = [
        f"{_clip(str(h.get('tag') or ''), 20)}：{_clip(str(h.get('detail') or ''), 90)}"
        for h in (val.get("highlights") or ())
        if isinstance(h, dict) and str(h.get("tag") or "").strip() and str(h.get("detail") or "").strip()
    ][:5]
    if address:
        aliases = [val.get("member_name") or "", *(val.get("aliases") or ())]
        summary = summary if address.allows(summary, aliases) else ""
        hls = [h for h in hls if address.allows(h, aliases)]
    if not summary and not hls:
        return ""
    head = impression_head(trait, val, title, address)
    parts = [f"- {head}：{summary}" if summary else f"- {head}"]
    if hls:
        parts.append("  特点：" + "；".join(hls))
    return "\n".join(parts)


class PersonaRedlineError(ValueError):
    """Raised when a proposed learning trait violates core persona immutability redlines."""


def validate_persona_redlines(
    category: str,
    trait_key: str,
    value: dict[str, Any],
    *,
    extra_forbidden: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Enforce persona redlines and qualify expression guidance."""
    if category not in LEARNING_CATEGORIES:
        raise PersonaRedlineError(f"Unsupported learning category '{category}'.")
    if not str(trait_key or "").strip() or len(str(trait_key)) > 80:
        raise PersonaRedlineError("trait_key must be 1..80 characters.")
    if not isinstance(value, dict):
        raise PersonaRedlineError("Learning trait value must be a JSON object.")

    blob = json.dumps(value, ensure_ascii=False).casefold()
    for phrase in (*PERSONA_REDLINE_FORBIDDEN_PHRASES, *extra_forbidden):
        clean_p = str(phrase or "").strip()
        if clean_p and clean_p.casefold() in blob:
            raise PersonaRedlineError(f"Persona redline violated by forbidden directive '{clean_p}'.")

    cleaned = dict(value)
    if category == "impression":
        return _validate_impression_value(cleaned)
    if category == "expression_style":
        guidance = str(cleaned.get("guidance") or cleaned.get("text") or "").strip()
        if not guidance:
            raise PersonaRedlineError("expression_style requires non-empty guidance.")
        if not guidance.startswith(_EXPRESSION_PREFIX):
            guidance = _EXPRESSION_PREFIX + guidance
        if len(guidance) > 260:
            raise PersonaRedlineError("expression_style guidance exceeds 260 characters.")
        cleaned["guidance"] = guidance
        cleaned["applicability"] = {"group_chat": True, "task_support_correction": "excluded", "optional_not_every_turn": True}
    elif category == "preference":
        stance = str(cleaned.get("stance", "like")).strip().lower()
        if stance not in {"like", "dislike", "boundary"}:
            raise PersonaRedlineError("preference stance must be like, dislike, or boundary.")
        cleaned["stance"] = stance
    return cleaned


def compute_member_balanced_stats(turns: list[EvidenceTurn]) -> dict[str, Any]:
    """Compute member-balanced typing & expression statistics so flooding cannot dominate."""
    by_member: dict[str, list[EvidenceTurn]] = defaultdict(list)
    for t in turns:
        if t.role == "user" and not t.hidden and t.text.strip():
            by_member[t.sender_id].append(t)
    if not by_member:
        return {"members": 0, "messages": 0, "balanced": {}}
    per_member_stats: list[dict[str, float]] = []
    used_msgs = 0
    for msgs in by_member.values():
        sample = msgs[-10:]  # Cap 10 messages per contributor (balanced)
        used_msgs += len(sample)
        n = len(sample)
        per_member_stats.append({
            "mean_chars": sum(len(m.text.strip()) for m in sample) / n,
            "short_rate": sum(1 for m in sample if len(m.text.strip()) <= 12) / n,
            "punctuation_rate": sum(1 for m in sample if _PUNCT_RE.search(m.text)) / n,
            "emoji_rate": sum(1 for m in sample if _EMOJI_RE.search(m.text)) / n,
        })
    dims = ("mean_chars", "short_rate", "punctuation_rate", "emoji_rate")
    balanced = {d: round(sum(s[d] for s in per_member_stats) / len(per_member_stats), 4) for d in dims}
    return {"members": len(by_member), "messages": used_msgs, "balanced": balanced}


class LearningService:
    """Manages redline-checked social/expression traits, unified review submission, and rollback."""

    def __init__(self, store: UnifiedMemoryStore, config: dict[str, Any] | None = None) -> None:
        self.store = store
        self.config = config if config is not None else {}
        self.impression_service: Any = None

    def get_redlines(self) -> dict[str, Any]:
        saved = self.store.get_setting("persona_redlines", {}) or {}
        policy = str(saved.get("policy") or PERSONA_REDLINE_POLICY)
        custom = [str(p).strip() for p in (saved.get("custom_phrases") or []) if str(p).strip()]
        builtin = list(PERSONA_REDLINE_FORBIDDEN_PHRASES)
        return {
            "policy": policy, "builtin_phrases": builtin, "custom_phrases": custom,
            "forbidden_phrases": list(dict.fromkeys([*builtin, *custom])),
        }

    def update_redlines(self, *, policy: str | None = None, custom_phrases: list[str] | None = None) -> dict[str, Any]:
        cur = self.get_redlines()
        new_policy = cur["policy"] if policy is None else (str(policy).strip() or PERSONA_REDLINE_POLICY)
        new_custom = cur["custom_phrases"] if custom_phrases is None else list(dict.fromkeys(str(p).strip()[:80] for p in custom_phrases if str(p).strip()))[:50]
        self.store.set_setting("persona_redlines", {"policy": new_policy, "custom_phrases": new_custom})
        return self.get_redlines()

    def _extra_forbidden(self) -> tuple[str, ...]:
        saved = self.store.get_setting("persona_redlines", {}) or {}
        return tuple(str(p).strip() for p in (saved.get("custom_phrases") or []) if str(p).strip())

    def _enqueue_trait_review(self, trait: LearningTrait, *, reason: str) -> dict[str, Any]:
        review = self.store.enqueue_review(
            ReviewItem(
                umo=trait.umo,
                persona_id=trait.persona_id,
                domain="learning",
                kind="learning_trait",
                title=f"[{trait.category}] {trait.trait_key}",
                payload={
                    "category": trait.category,
                    "member_id": trait.member_id,
                    "trait_key": trait.trait_key,
                    "value": trait.value,
                    "evidence_ids": trait.evidence_ids,
                },
                evidence_ids=trait.evidence_ids,
                reason=reason,
            )
        )
        return {"status": "pending_review", "review": review.to_dict()}

    def create_manual_trait(
        self,
        *,
        umo: str,
        persona_id: str,
        category: str,
        trait_key: str,
        value: dict[str, Any],
        member_id: str = "",
        evidence_ids: list[int] | None = None,
        reason: str = "admin_manual",
        auto_approve: bool = True,
        actor: str = "admin",
        insert_only: bool = False,
    ) -> dict[str, Any]:
        """Admin-facing trait creation enforcing persona redlines while allowing optional evidence_ids."""
        checked_value = validate_persona_redlines(category, trait_key, value, extra_forbidden=self._extra_forbidden())
        clean_eids = [int(i) for i in dict.fromkeys(evidence_ids or []) if int(i) > 0]
        if category in {"slang", "expression_style"}:
            member_id = ""
        trait = LearningTrait(
            umo=umo, persona_id=persona_id, member_id=member_id, category=category,
            trait_key=trait_key.strip(), value=checked_value, evidence_ids=clean_eids,
        )
        if auto_approve:
            saved, _ = self.store.upsert_trait(trait, reason=reason, actor=actor, insert_only=insert_only)
            return {"status": "active", "trait": saved.to_dict()}
        return self._enqueue_trait_review(trait, reason=reason or self.get_redlines()["policy"])

    def update_trait(
        self, trait_id: int, *,
        value: dict[str, Any] | None = None,
        status: str | None = None,
        reason: str = "manual_edit", actor: str = "admin", **expected: Any,
    ) -> dict[str, Any]:
        existing = self.store.get_trait(trait_id)
        if existing is None:
            if expected:
                raise ValueError("学习特质冲突：特质已删除，请刷新后重试。")
            raise KeyError(f"Learning trait {trait_id} not found.")
        checked_value = (
            validate_persona_redlines(existing.category, existing.trait_key, value, extra_forbidden=self._extra_forbidden())
            if value is not None else None
        )
        updated = self.store.traits.update_trait(trait_id, value=checked_value, status=status, reason=reason, actor=actor, **expected)
        if updated is None:
            raise KeyError(f"Learning trait {trait_id} not found.")
        return {"trait": updated.to_dict(), "revisions": self.store.list_trait_revisions(trait_id)}

    def propose_trait(
        self,
        *,
        umo: str,
        persona_id: str,
        category: str,
        trait_key: str,
        value: dict[str, Any],
        evidence_ids: list[int],
        member_id: str = "",
        reason: str = "",
        auto_approve: bool = False,
    ) -> dict[str, Any]:
        if self.config.get("learning_enabled") is False:
            return {"status": "skipped", "reason": "learning_disabled"}
        clean_eids = list(dict.fromkeys(evidence_ids))
        if any(type(i) is not int or not 0 < i < 2**63 for i in clean_eids):
            raise ValueError("Invalid evidence reference")
        valid_turns = self.store.get_evidence_by_ids(umo, clean_eids)
        if any(t.metadata.get("social_learning_disabled") for t in valid_turns):
            return {"status": "skipped", "reason": "learning_disabled"}
        if not clean_eids or len(valid_turns) != len(clean_eids) or any(t.persona_id not in ("", persona_id) for t in valid_turns):
            raise ValueError("Missing or out-of-scope learning evidence.")
        checked_value = validate_persona_redlines(category, trait_key, value, extra_forbidden=self._extra_forbidden())
        if category in {"typing_habit", "preference", "relationship", "impression"} and not member_id:
            member_id = valid_turns[0].sender_id
        if category in {"slang", "expression_style"} and member_id:
            raise ValueError("Member proposals cannot become group traits")
        if category == "expression_style":
            checked_value["statistics"] = compute_member_balanced_stats(valid_turns)

        trait = LearningTrait(
            umo=umo, persona_id=persona_id, member_id=member_id, category=category,
            trait_key=trait_key.strip(), value=checked_value, evidence_ids=[t.id for t in valid_turns])
        if category in {"slang", "expression_style"} and is_group_umo(umo):
            return collect(self.store, trait, reason)
        if auto_approve:
            saved, _ = self.store.upsert_trait(trait, reason=reason or "auto", actor="system")
            return {"status": "active", "trait": saved.to_dict()}
        return self._enqueue_trait_review(trait, reason=reason or PERSONA_REDLINE_POLICY)

    def apply_review(self, review: ReviewItem, *, actor: str = "admin") -> LearningTrait:
        with locked_review(self.store, review, "pending"):
            payload = review.payload
            checked_value = validate_persona_redlines(
                str(payload["category"]), str(payload["trait_key"]), dict(payload["value"]),
                extra_forbidden=self._extra_forbidden(),
            )
            trait = LearningTrait(
                umo=review.umo,
                persona_id=review.persona_id,
                member_id=str(payload.get("member_id", "")),
                category=str(payload["category"]),
                trait_key=str(payload["trait_key"]),
                value=checked_value,
                evidence_ids=[int(i) for i in payload.get("evidence_ids", review.evidence_ids)],
            )
            saved, before = self.store.upsert_trait(trait, reason=review.reason, actor=actor)
            self.store.set_review_status(review.id, "approved", actor=actor, before=before, target_id=str(saved.id))
            return saved

    def rollback_review(self, review: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
        """Roll back an approved learning_trait review using its recorded trait_id/revision."""
        return undo_approval(self.store, review, actor)

    def rollback_trait(self, trait_id: int, *, target_revision: int | None = None, actor: str = "admin", **expected: Any) -> dict[str, Any]:
        rolled = self.store.rollback_trait(trait_id, target_revision=target_revision, actor=actor, **expected)
        if rolled is None:
            raise KeyError(f"Learning trait {trait_id} not found.")
        return rolled.to_dict()

    def build_reply_context_block(
        self,
        umo: str,
        *,
        persona_id: str = "",
        sender_id: str = "",
        query: str = "",
        config: dict[str, Any] | None = None,
        include_impression: bool = True,
        address=...,
    ) -> str:
        """Project active redline-safe learning traits into ReplyContext respecting runtime config."""
        cfg = config if config is not None else getattr(self.impression_service, "config", self.config)
        if cfg.get("learning_enabled") is False:
            return ""
        allow_jargon = cfg.get("learning_jargon_enabled", True) is not False
        allow_expr = cfg.get("learning_expression_style_enabled", True) is not False
        raw_max_jargon = cfg.get("learning_max_jargon_per_turn")
        max_jargon = max(0, 4 if raw_max_jargon is None or raw_max_jargon == "" else int(raw_max_jargon))
        budget = max(200, int(cfg.get("learning_reply_projection_budget", 4000) or 4000))
        traits = self.store.list_traits(umo, persona_id=persona_id, status="active")
        if address is ...:
            address = current(self.store, umo, persona_id, sender_id, cfg, getattr(self.impression_service, "handle", None))
        if not traits and not address:
            return ""
        hidden_members = {
            str(r["target_id"])
            for r in self.store.fetchall("SELECT target_id FROM privacy_hides WHERE umo = ? AND target_type = 'member'", (umo,))
        }
        lines: list[str] = []
        used_chars = 0
        max_lines = 12 if sender_id else 10

        def _append(line: str) -> bool:
            nonlocal used_chars
            if not line or len(lines) >= max_lines or used_chars + len(line) > budget:
                return False
            lines.append(line)
            used_chars += len(line) + 1
            return True

        if sender_id and sender_id != PREVIEW_USER and sender_id not in hidden_members:
            if address and include_impression:
                _append(address.guidance(sender_id))
            if include_impression:
                for t in traits:
                    if t.member_id == sender_id and str(t.category or "").strip().lower() == "impression":
                        imp_line = format_impression_compact(t, title=f"成员({sender_id})核心印象", address=address)
                        if imp_line:
                            _append(imp_line)
                        break
            by_cat: dict[str, list[LearningTrait]] = defaultdict(list)
            seen_member_keys: set[tuple[str, str]] = set()
            for t in traits:
                if t.member_id != sender_id:
                    continue
                cat = str(t.category or "").strip().lower()
                if cat not in _MEMBER_CAT_CAPS:
                    continue
                dedup_k = (cat, str(t.trait_key or "").strip())
                if dedup_k in seen_member_keys:
                    continue
                seen_member_keys.add(dedup_k)
                by_cat[cat].append(t)
            speaker_lines = 0
            for cat in _MEMBER_CAT_PRIORITY:
                cap = _MEMBER_CAT_CAPS[cat]
                added_cat = 0
                for t in by_cat.get(cat, ()):
                    if speaker_lines >= 6 or added_cat >= cap:
                        break
                    line = _format_member_trait_line(t)
                    if line and (not address or address.allows(line)) and _append(line):
                        speaker_lines += 1
                        added_cat += 1

        # 2. Query-matched group slang / jargon
        if allow_jargon and max_jargon > 0:
            jargon_used = 0
            seen_jargon: set[str] = set()
            for t in traits:
                if jargon_used >= max_jargon:
                    break
                if str(t.category or "").strip().lower() not in {"slang", "jargon"}:
                    continue
                key = str(t.trait_key or "").strip()
                if not key or key.casefold() in seen_jargon:
                    continue
                if query and not jargon_matches(key, query):
                    continue
                meaning = _extract_jargon_meaning(t.value)
                if meaning and _append(f"- 群黑话「{key}」: {meaning}"):
                    seen_jargon.add(key.casefold())
                    jargon_used += 1

        # 3. Group-level expression style guidance
        if allow_expr:
            expr_used = 0
            seen_expr: set[str] = set()
            for t in traits:
                if expr_used >= 2:
                    break
                if str(t.category or "").strip().lower() != "expression_style":
                    continue
                for guidance in _extract_expression_guidances(t.value):
                    if expr_used >= 2:
                        break
                    if guidance in seen_expr:
                        continue
                    if _append(f"- 群聊表达参考: {guidance}"):
                        seen_expr.add(guidance)
                        expr_used += 1

        # 4. Fallback member traits only when no specific sender_id is targeted
        if not sender_id:
            seen_any: set[tuple[str, str, str]] = set()
            for t in traits:
                if len(lines) >= max_lines:
                    break
                if not t.member_id or t.member_id == PREVIEW_USER or t.member_id in hidden_members:
                    continue
                dedup_k = (t.member_id, str(t.category or "").strip().lower(), str(t.trait_key or "").strip())
                if dedup_k in seen_any:
                    continue
                line = _format_member_trait_line(t)
                if line and _append(line):
                    seen_any.add(dedup_k)

        return "\n".join(lines)
