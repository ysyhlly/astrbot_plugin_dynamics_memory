"""QQ emoji reaction (group_msg_emoji_like) catalog, anti-spam scorer, and delayed reward updater."""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import replace
from typing import Any

from ..defaults import DEFAULT_CONFIG
from ..models import UtteranceFeedback
from ..store import UnifiedMemoryStore
from .feedback_lineage import FeedbackLineage
from .feedback_scoring import reconcile, score_reactions
from .feedback_verdict import needs_review

logger = logging.getLogger("dynamics_memory.feedback_emoji")

# 3-tier built-in catalog: Unicode codepoints + QQ face IDs
_POSITIVE_EMOJIS: dict[str, str] = {
    "128077": "👍", "10084": "❤️", "128293": "🔥", "128079": "👏", "127881": "🎉",
    "128525": "😍", "128175": "💯", "129392": "🥰", "128516": "😄", "128513": "😁",
    "76": "赞", "66": "爱心", "319": "比心", "99": "鼓掌", "320": "庆祝",
    "298": "666", "297": "拜谢", "424": "续火", "63": "玫瑰", "79": "胜利",
    "144": "喝彩", "201": "点赞", "318": "崇拜", "338": "大拇指",
}
_SARCASTIC_NEG_EMOJIS: dict[str, str] = {
    "128517": "😅", "129313": "🤡", "10067": "❓", "128579": "🙃", "128128": "💀",
    "129300": "🤔", "128580": "🙄", "128530": "😒", "128529": "😑",
    "178": "斜眼笑", "265": "裂开", "176": "小纠结", "312": "无语", "277": "狗头",
    "317": "菜汪", "26": "流汗", "97": "擦汗", "314": "仔细分析", "285": "摸鱼", "287": "吃瓜",
}
_MILD_SARCASTIC_EMOJIS: dict[str, str] = {"128514": "😂", "182": "笑哭"}
_NEGATIVE_EMOJIS: dict[str, str] = {
    "128078": "👎", "128169": "💩", "129326": "🤮", "128545": "😡", "128548": "😤",
    "128074": "👊", "128148": "💔",
    "77": "踩", "59": "便便", "100": "吐", "38": "敲打", "11": "发怒",
    "22": "白眼", "48": "鄙视", "36": "衰", "326": "生气", "105": "鄙视", "9": "大哭",
}

_WEIGHT_POS = 0.20
_WEIGHT_SARC = -0.15
_WEIGHT_MILD_SARC = -0.06
_WEIGHT_NEG = -0.25


def _cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return float(default)
    try:
        val = float(raw)
        return val if math.isfinite(val) else float(default)
    except (TypeError, ValueError):
        return float(default)


def parse_custom_weights(raw: Any) -> dict[str, float]:
    """Parse `emoji_id=weight` lines (or dict) into normalized `{emoji_id: float}` overrides."""
    out: dict[str, float] = {}
    if not raw:
        return out
    pairs = raw.items() if isinstance(raw, dict) else (
        line.split("#", 1)[0].strip().split("=", 1)
        for line in str(raw).replace("，", "\n").replace(",", "\n").replace(";", "\n").splitlines()
        if "=" in line.split("#", 1)[0]
    )
    for k, v in pairs:
        eid = str(k or "").strip()
        if not eid:
            continue
        try:
            num = float(str(v).strip())
            if math.isfinite(num):
                out[eid] = max(-1.0, min(1.0, num))
        except (TypeError, ValueError):
            continue
    return out


def parse_trusted_ids(raw: Any) -> set[str]:
    """Parse trusted reactor QQ IDs from list/set or delimited string."""
    if not raw:
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {str(x).strip() for x in raw if str(x).strip()}
    parts = str(raw).replace("，", ",").replace("；", ",").replace(";", ",").replace("\n", ",").split(",")
    return {p.strip() for p in parts if p.strip()}


def _display_name_for_id(eid: str) -> str:
    for table in (_POSITIVE_EMOJIS, _SARCASTIC_NEG_EMOJIS, _MILD_SARCASTIC_EMOJIS, _NEGATIVE_EMOJIS):
        if eid in table:
            return table[eid]
    if eid.isdigit():
        cp = int(eid)
        if 0x2000 <= cp <= 0x1FFFF:
            try:
                return chr(cp)
            except ValueError:
                pass
    return f"表情#{eid}"


def resolve_emoji_meta(emoji_id: str, custom_weights: dict[str, float] | None = None) -> tuple[str, str, float]:
    """Return `(display_name_or_glyph, polarity, base_weight)` for a QQ face ID or Unicode codepoint."""
    eid = str(emoji_id or "").strip()
    if not eid:
        return "表情#", "neutral", 0.0
    name = _display_name_for_id(eid)
    if custom_weights and eid in custom_weights:
        w = float(custom_weights[eid])
        if w == 0.0:
            return name, "neutral", 0.0
        if w > 0.0:
            return name, "positive", w
        return name, ("sarcastic_neg" if w >= -0.18 else "negative"), w
    if eid in _POSITIVE_EMOJIS:
        return name, "positive", _WEIGHT_POS
    if eid in _SARCASTIC_NEG_EMOJIS:
        return name, "sarcastic_neg", _WEIGHT_SARC
    if eid in _MILD_SARCASTIC_EMOJIS:
        return name, "sarcastic_neg", _WEIGHT_MILD_SARC
    if eid in _NEGATIVE_EMOJIS:
        return name, "negative", _WEIGHT_NEG
    return name, "neutral", 0.0


def _diminishing_mult(index: int) -> float:
    if index <= 0:
        return 1.0
    if index == 1:
        return 0.6
    return 0.3 / float(index - 1)


def compute_emoji_score(
    reactions: list[dict[str, Any]] | None,
    *,
    custom_weights: dict[str, float] | None = None,
    trusted_ids: set[str] | None = None,
    trusted_mult: float = 1.8,
) -> dict[str, Any]:
    """Aggregate real-human emoji reactions with per-reactor dedup and diminishing returns."""
    if not reactions:
        return {
            "bonus": 0.0, "pos_reactors": 0, "sarc_reactors": 0, "neg_reactors": 0,
            "trusted_hits": 0, "has_clear_positive": False, "has_clear_negative": False, "summary": "",
        }

    t_ids = trusted_ids or set()
    t_mult = max(1.0, float(trusted_mult or 1.0))
    by_reactor: dict[str, list[tuple[str, str, float, bool]]] = defaultdict(list)
    display_counts: dict[str, int] = defaultdict(int)
    display_trusted: set[str] = set()

    for idx, r in enumerate(reactions):
        if not isinstance(r, dict):
            continue
        eid = str(r.get("emoji_id") or "").strip()
        if not eid:
            continue
        rid = str(r.get("reactor_id") or "").strip() or f"_anon_{idx}"
        name, pol, base_w = resolve_emoji_meta(eid, custom_weights)
        is_trusted = bool(r.get("is_trusted")) or (rid in t_ids)
        by_reactor[rid].append((name, pol, base_w, is_trusted))
        display_counts[name] += 1
        if is_trusted:
            display_trusted.add(name)

    pos_vals: list[float] = []
    neg_vals: list[float] = []
    pos_reactors = sarc_reactors = neg_reactors = trusted_hits = 0
    trusted_neg = False

    for items in by_reactor.values():
        # Per-reactor dedup: pick max abs(weight), tie-break negative over positive
        items.sort(key=lambda x: (abs(x[2]), 1 if x[2] < 0 else 0), reverse=True)
        _, pol, base_w, is_trusted = items[0]
        if base_w == 0.0:
            continue
        eff_w = base_w * (t_mult if is_trusted else 1.0)
        if is_trusted:
            trusted_hits += 1
        if eff_w > 0.0:
            pos_reactors += 1
            pos_vals.append(eff_w)
        else:
            if pol == "sarcastic_neg":
                sarc_reactors += 1
            else:
                neg_reactors += 1
            if is_trusted:
                trusted_neg = True
            neg_vals.append(eff_w)

    pos_vals.sort(reverse=True)
    neg_vals.sort(key=abs, reverse=True)
    pos_sum = sum(v * _diminishing_mult(i) for i, v in enumerate(pos_vals))
    neg_sum = sum(v * _diminishing_mult(i) for i, v in enumerate(neg_vals))
    bonus = max(-0.45, min(0.35, round(pos_sum + neg_sum, 4)))

    has_clear_pos = bool(pos_sum > abs(neg_sum) and pos_reactors >= 1)
    has_clear_neg = bool(
        abs(neg_sum) > pos_sum
        and (neg_reactors >= 1 or sarc_reactors >= 2 or (sarc_reactors >= 1 and trusted_neg))
    )

    parts = [
        f"{nm}×{cnt}{'(含可信)' if nm in display_trusted else ''}"
        for nm, cnt in sorted(display_counts.items(), key=lambda kv: -kv[1])[:6]
    ]
    summary = f"{', '.join(parts)} [bonus={bonus:+.2f}]" if parts else ""
    return {
        "bonus": bonus, "pos_reactors": pos_reactors, "sarc_reactors": sarc_reactors,
        "neg_reactors": neg_reactors, "trusted_hits": trusted_hits,
        "has_clear_positive": has_clear_pos, "has_clear_negative": has_clear_neg, "summary": summary,
    }


def compute_emoji_score_for_config(reactions: list[dict[str, Any]] | None, config: dict[str, Any]) -> dict[str, Any]:
    """Convenience wrapper extracting emoji custom weights & trusted reactors from runtime config."""
    return compute_emoji_score(
        reactions,
        custom_weights=parse_custom_weights(config.get("feedback_emoji_custom_weights")),
        trusted_ids=parse_trusted_ids(config.get("feedback_trusted_reactor_ids")),
        trusted_mult=_cfg_float(config, "feedback_trusted_reactor_multiplier", 1.8),
    )


def _extract_plain_text_from_onebot_msg(msg_data: Any) -> str:
    if not isinstance(msg_data, dict):
        return ""
    raw_msg = msg_data.get("message")
    if isinstance(raw_msg, list):
        chunks = [
            str((seg.get("data") or {}).get("text") or "")
            for seg in raw_msg
            if isinstance(seg, dict) and seg.get("type") == "text"
        ]
        joined = "".join(chunks).strip()
        if joined:
            return joined
    if isinstance(raw_msg, str) and raw_msg.strip():
        return raw_msg.strip()
    return str(msg_data.get("raw_message") or "").strip()


def _resolve_onebot_client(event: Any, context: Any, umo: str) -> Any:
    bot = getattr(event, "bot", None)
    if bot is not None and any(hasattr(bot, attr) for attr in ("api", "call_action", "get_msg")):
        return bot
    if context is None:
        return None
    plat_id = umo.split(":", 1)[0].strip() if ":" in umo else ""
    if callable(get_inst := getattr(context, "get_platform_inst", None)) and plat_id:
        try:
            if (inst := get_inst(plat_id)) is not None and getattr(inst, "bot", None) is not None:
                return inst.bot
        except Exception:
            pass
    pm = getattr(context, "platform_manager", None)
    insts = getattr(pm, "platform_insts", None) if pm is not None else None
    if not insts and pm is not None and callable(getattr(pm, "get_insts", None)):
        try:
            insts = pm.get_insts()
        except Exception:
            insts = None
    for inst in insts or ():
        if (b := getattr(inst, "bot", None)) is None:
            continue
        meta_fn = getattr(inst, "meta", None)
        inst_id = str(getattr(meta_fn(), "id", "") or "") if callable(meta_fn) else ""
        if not plat_id or inst_id == plat_id:
            return b
    return None


class FeedbackEmojiService:
    """Ingests OneBot `group_msg_emoji_like` notices and updates pending/evaluated utterance feedback."""

    def __init__(self, store: UnifiedMemoryStore, config: dict[str, Any] | None = None) -> None:
        self.store = store
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)

    def _lookup_reactor_name(self, umo: str, reactor_id: str, event: Any) -> str:
        get_name = getattr(event, "get_sender_name", None)
        if callable(get_name):
            try:
                nm = str(get_name() or "").strip()
                if nm and nm != reactor_id:
                    return nm[:64]
            except Exception:
                pass
        row = self.store.fetchone(
            "SELECT member_name FROM social_members WHERE umo = ? AND member_id = ? LIMIT 1", (umo, reactor_id)
        )
        if row and str(row["member_name"] or "").strip():
            return str(row["member_name"]).strip()[:64]
        row2 = self.store.fetchone(
            "SELECT sender_name FROM evidence WHERE umo = ? AND sender_id = ? AND sender_name != '' ORDER BY id DESC LIMIT 1",
            (umo, reactor_id),
        )
        return str(row2["sender_name"]).strip()[:64] if row2 else ""

    async def _fallback_match_via_get_msg(
        self, event: Any, context: Any, umo: str, msg_id: str, self_id: str, window_s: float, now: float
    ) -> UtteranceFeedback | None:
        bot = _resolve_onebot_client(event, context, umo)
        if bot is None:
            return None
        try:
            mid_arg: Any = int(msg_id) if msg_id.lstrip("-").isdigit() else msg_id
            if callable(getattr(bot, "get_msg", None)):
                res = await bot.get_msg(message_id=mid_arg)
            elif callable(getattr(bot, "call_action", None)):
                res = await bot.call_action("get_msg", message_id=mid_arg)
            elif getattr(bot, "api", None) is not None and callable(getattr(bot.api, "call_action", None)):
                res = await bot.api.call_action("get_msg", message_id=mid_arg)
            else:
                return None
        except Exception as exc:
            logger.debug("OneBot get_msg fallback failed for %s: %s", msg_id, exc)
            return None
        data = res.get("data") if isinstance(res, dict) and isinstance(res.get("data"), dict) else res
        if not isinstance(data, dict):
            return None
        sender = data.get("sender") if isinstance(data.get("sender"), dict) else {}
        sender_uid = str(sender.get("user_id") or data.get("user_id") or "").strip()
        if self_id and sender_uid and sender_uid != self_id:
            return None
        text = _extract_plain_text_from_onebot_msg(data)
        if not text:
            return None
        return await self.store.arun(lambda: self.store.feedback.find_recent_by_text(umo, text, max_age_s=window_s, now=now))

    async def handle_notice_event(self, event: Any, context: Any = None) -> dict[str, Any] | None:
        """Process an AstrBot/OneBot `group_msg_emoji_like` notice and persist updated reaction score."""
        if self.config.get("feedback_learning_enabled", True) is False or self.config.get("feedback_emoji_enabled", True) is False:
            return None
        raw = event if isinstance(event, dict) else getattr(getattr(event, "message_obj", None), "raw_message", None)
        if not isinstance(raw, dict) or raw.get("post_type") != "notice" or raw.get("notice_type") != "group_msg_emoji_like":
            return None

        reactor_id = str(raw.get("user_id") or "").strip()
        self_id = str(raw.get("self_id") or "").strip()
        msg_id = str(raw.get("message_id") or "").strip()
        group_id = str(raw.get("group_id") or "").strip()
        if not reactor_id or not msg_id or (self_id and reactor_id == self_id):
            return None

        umo = str(getattr(event, "unified_msg_origin", "") or raw.get("umo") or "").strip()
        if not umo and group_id:
            umo = f"aiocqhttp:GroupMessage:{group_id}"
        if not umo:
            return None

        is_hidden = await self.store.arun(
            lambda: self.store.fetchone(
                "SELECT 1 FROM privacy_hides WHERE umo = ? AND target_type = 'member' AND target_id = ?",
                (umo, reactor_id),
            ) is not None
        )
        if is_hidden:
            return None

        now = time.time()
        window_s = max(60.0, _cfg_float(self.config, "feedback_emoji_window_hours", 24.0) * 3600.0)
        fb = await self.store.arun(lambda: self.store.feedback.find_by_platform_msg_id(umo, msg_id))
        if fb is None:
            fb = await self._fallback_match_via_get_msg(event, context, umo, msg_id, self_id, window_s, now)
        if fb is None or (now - fb.replied_at) > window_s:
            return None

        likes = raw.get("likes")
        if not isinstance(likes, list) or not likes:
            return None
        is_add = bool(raw.get("is_add", True))
        custom_w = parse_custom_weights(self.config.get("feedback_emoji_custom_weights"))
        trusted_ids = parse_trusted_ids(self.config.get("feedback_trusted_reactor_ids"))
        trusted_mult = _cfg_float(self.config, "feedback_trusted_reactor_multiplier", 1.8)
        reactor_name = await self.store.arun(lambda: self._lookup_reactor_name(umo, reactor_id, event))

        def commit() -> dict[str, Any] | None:
            with self.store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                current = self.store.feedback.get_feedback(fb.id)
                lineage = FeedbackLineage(self.store)
                if (not current or current.umo != umo or now - current.replied_at > window_s
                        or reactor_id in lineage.visibility.hidden(umo) or not lineage.case(current, allow_conflict=True)):
                    return None

                updated = list(current.emoji_reactions)
                for like in likes:
                    if not isinstance(like, dict) or not (eid := str(like.get("emoji_id") or "").strip()):
                        continue
                    updated = [r for r in updated if not (
                        str(r.get("reactor_id") or "") == reactor_id and str(r.get("emoji_id") or "") == eid
                    )]
                    if is_add:
                        name, polarity, _ = resolve_emoji_meta(eid, custom_w)
                        updated.append({
                            "emoji_id": eid, "emoji_name": name, "polarity": polarity,
                            "reactor_id": reactor_id, "reactor_name": reactor_name,
                            "is_trusted": reactor_id in trusted_ids, "timestamp": now,
                        })

                emoji = compute_emoji_score(updated, custom_weights=custom_w, trusted_ids=trusted_ids,
                                            trusted_mult=trusted_mult)
                result = {"feedback_id": current.id, "umo": umo, "is_add": is_add, "bonus": emoji["bonus"],
                          "reaction_count": len(updated), "verdict_changed": False}
                if current.window_status != "evaluated":
                    self.store.feedback.update_emoji_reactions(
                        current.id, emoji_reactions=updated, emoji_reaction_bonus=emoji["bonus"],
                    )
                    return result

                if needs_review(current):
                    self.store.feedback.update_emoji_reactions(
                        current.id, emoji_reactions=updated, emoji_reaction_bonus=current.emoji_reaction_bonus,
                    )
                    return {**result, "reward": current.reward, "rating_conflict": True}
                if current.human_verdict or (current.human_verified and not current.human_rewrite):
                    # Reactions can change during review. Only an operator may change a manual rating.
                    bd = dict(current.reward_breakdown, reactions_during_review=True, emoji_reaction_bonus=emoji["bonus"],
                              emoji_summary=emoji["summary"], final=current.reward)
                    self.store.feedback.update_emoji_reactions(
                        current.id, emoji_reactions=updated, emoji_reaction_bonus=emoji["bonus"], reward_breakdown=bd,
                    )
                    return {**result, "reward": current.reward}

                scored = score_reactions(replace(current, emoji_reactions=updated), emoji)
                self.store.feedback.update_emoji_reactions(
                    current.id, emoji_reactions=updated, emoji_reaction_bonus=scored.emoji_reaction_bonus,
                    reward=scored.reward, reward_breakdown=scored.reward_breakdown, verdict=scored.verdict,
                    signal_type=scored.signal_type, is_cold_room=scored.is_cold_room, confidence=scored.confidence,
                )
                reconcile(self.store.feedback, current, scored)
                return {**result, "reward": scored.reward, "bonus": scored.emoji_reaction_bonus,
                        "verdict_changed": current.verdict != scored.verdict}

        return await self.store.arun(commit)
