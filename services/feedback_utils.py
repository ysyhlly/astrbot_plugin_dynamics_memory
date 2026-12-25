"""Shared feedback utilities: structured user_prompt compaction, timing-vs-content split, and lesson dedup."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from ..defaults import PERSONA_REDLINE_FORBIDDEN_PHRASES
from ..models import ExpressionLesson, UtteranceFeedback
from .text_utils import tokenize

SIGNAL_BASE_REWARD: dict[str, float] = {
    "explicit_positive": 0.90, "continued_engagement": 0.55, "natural_closure": 0.0,
    "cold_room_ignored": -0.45, "topic_shift": -0.40, "explicit_correction": -0.80, "explicit_negative": -0.95,
}
SIGNAL_TO_VERDICT: dict[str, str] = {
    "explicit_positive": "positive", "continued_engagement": "positive", "natural_closure": "neutral",
    "cold_room_ignored": "negative", "topic_shift": "negative", "explicit_correction": "negative", "explicit_negative": "negative",
}
_PUNCT_STRIP_RE = re.compile(r"[\s，。！？!?~～….,;；、·]+")
_PERFUNCTORY_RE = re.compile(
    r"^(?:嗯+|哦+|噢+|啊+|额+|呃+|好+|好的|行+|行吧|好吧|可以|收到|了解|知道了|ok+|kk+|k+|"
    r"哈哈+|呵呵+|嘿嘿+|6+|233+|草|典|确实|对+|是+|是的|没毛病|可以的|牛|赞|\+1|[？?。.!！~～…\s]+)$",
    re.IGNORECASE,
)
_META_ADVICE_PREFIX_RE = re.compile(
    r"^(?:建议|可以|应该|应当|需要|最好|尽量|改成|改为|不要|别再|避免|下次|回复时|表达上)"
    r".{0,16}(?:简短|简洁|精简|语气|回复|表达|说教|端水|客服|玩梗|接梗|节奏|字数|少说|多用|直接|自然|口语|改写|示范|回应)"
)
_META_ADVICE_CONTAINS_RE = re.compile(
    r"(?:建议改为|建议改成|建议回复|建议用|可以回复为|可以改为|可以改成|可以这样回复|应该回复|更适合回复|改为更|改写为|推荐回复)"
)


def is_perfunctory_followup(fup: dict[str, Any]) -> bool:
    """Return True if a followup message is lukewarm/perfunctory without substantive engagement."""
    raw = str(fup.get("text") or "").strip()
    if not raw:
        return True
    core = _PUNCT_STRIP_RE.sub("", raw)
    if not core:
        return True
    if ("?" in raw or "？" in raw) and len(core) >= 2 and not _PERFUNCTORY_RE.fullmatch(core):
        return False
    return len(core) <= 3 or bool(_PERFUNCTORY_RE.fullmatch(core))


def is_meta_advice_rewrite(text: str) -> bool:
    """Return True if suggested_rewrite is coaching meta-advice instead of a sendable utterance."""
    raw = str(text or "").strip()
    return bool(raw and (_META_ADVICE_PREFIX_RE.search(raw) or _META_ADVICE_CONTAINS_RE.search(raw)))


def cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return float(default)
    try:
        val = float(raw)
        return val if math.isfinite(val) else float(default)
    except (TypeError, ValueError):
        return float(default)


def cfg_int(cfg: dict[str, Any], key: str, default: int) -> int:
    return int(cfg_float(cfg, key, float(default)))


def safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def coerce_int_list(raw: Any) -> list[int]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    out: list[int] = []
    for item in raw:
        parsed = safe_int(item)
        if parsed is not None and parsed > 0 and parsed not in out:
            out.append(parsed)
    return out


def sanitize_history(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw[-12:]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("content") or "").strip()[:400]
        if not text:
            continue
        out.append({
            "role": str(item.get("role") or ("assistant" if item.get("is_bot") else "user")).strip()[:20],
            "user_id": str(item.get("user_id") or item.get("sender_id") or "").strip()[:64],
            "sender_name": str(item.get("sender_name") or item.get("name") or "").strip()[:64],
            "is_bot": bool(item.get("is_bot", False)),
            "text": text,
            "timestamp": cfg_float(item, "timestamp", 0.0),
        })
    return out


def find_redline_violation(text: str, forbidden_phrases: Sequence[str] = ()) -> str | None:
    """Return the first matched persona redline phrase in text, or None if safe."""
    raw = str(text or "").strip()
    if not raw:
        return None
    lower = raw.casefold()
    for phrase in (*PERSONA_REDLINE_FORBIDDEN_PHRASES, *forbidden_phrases):
        clean = str(phrase or "").strip()
        if clean and clean.casefold() in lower:
            return clean
    return None


def compute_reward(
    verdict: str, signal_type: str, is_cold_room: bool, confidence: float, *, human_override: bool = False
) -> tuple[float, dict[str, Any]]:
    """Compute scalar RL reward in [-1.0, 1.0] and an auditable breakdown dict."""
    v, sig = str(verdict or "").strip().lower(), str(signal_type or "").strip().lower()
    try:
        conf = float(confidence)
        conf = conf if math.isfinite(conf) else 0.7
    except (TypeError, ValueError):
        conf = 0.7
    conf = max(0.0, min(1.0, conf))
    if sig in SIGNAL_TO_VERDICT and SIGNAL_TO_VERDICT[sig] != v:
        if not human_override:
            return 0.0, dict(verdict=v, signal_type=sig, rating_conflict=True, insufficient=True,
                             confidence=conf, base=0.0, final=0.0)
        sig = {"positive": "explicit_positive", "negative": "explicit_negative",
               "neutral": "natural_closure"}.get(v, "")
    if sig in SIGNAL_BASE_REWARD:
        base = SIGNAL_BASE_REWARD[sig]
    else:
        base = 0.65 if v == "positive" else (0.0 if v == "neutral" else ((-0.60 if is_cold_room else -0.80) if v == "negative" else 0.0))
    scale = 1.0 if human_override else (0.5 + 0.5 * conf)
    reward = round(max(-1.0, min(1.0, base * scale)), 4)
    return reward, {
        "verdict": v, "signal_type": sig, "is_cold_room": bool(is_cold_room),
        "base": base, "confidence": round(conf, 4), "scale": round(scale, 4),
        "human_override": bool(human_override), "final": reward,
    }

TIMING_MISS_TAGS: frozenset[str] = frozenset(
    {"不应插话", "误插话", "插话跑偏", "话题绕开", "timing_miss"}
)
CONTENT_FAIL_TAGS: frozenset[str] = frozenset(
    {"机械复读", "空泛附和", "AI腔", "客服腔", "说教", "答非所问", "人设跑偏", "OOC", "ooc", "事实错误", "记错"}
)
TIMING_MISS_SIGNALS: frozenset[str] = frozenset({"cold_room_ignored", "topic_shift"})
CONTENT_FAIL_SIGNALS: frozenset[str] = frozenset({"explicit_correction", "explicit_negative"})

_SECTION_HEAD_RE = re.compile(r"(?m)^(?=\[[^\]\n]{1,64}\])")
_CURRENT_TURN_MARKER_RE = re.compile(r"(?m)^\[Current Turn\]")
_QUOTED_MARKER_RE = re.compile(r"(?m)^\[Quoted [^\]]+\]")
_RECENT_CONV_MARKER = "[Recent Conversation]"
_OMIT_CTX_SEP = "\n...[已精简前序上下文]...\n"
_OMIT_TURNS_LINE = "...(已省略较早对话)..."
_OMIT_MID_SEP = "\n...[中间已精简]...\n"


def _compact_recent_section(section_text: str, budget: int) -> str:
    """Keep `[Recent Conversation]` header plus the newest trailing lines within budget."""
    raw = section_text.strip()
    if len(raw) <= budget:
        return raw
    lines = raw.splitlines()
    if not lines:
        return ""
    header = lines[0] if lines[0].startswith(_RECENT_CONV_MARKER) else _RECENT_CONV_MARKER
    body = lines[1:] if lines[0].startswith(_RECENT_CONV_MARKER) else lines
    min_needed = len(header) + len(_OMIT_TURNS_LINE) + 4
    if budget < min_needed:
        return ""
    kept_rev: list[str] = []
    used = len(header) + 1 + len(_OMIT_TURNS_LINE) + 1
    for line in reversed(body):
        ln = line.strip()
        if not ln:
            continue
        if len(ln) > max(80, budget - used):
            if not kept_rev:
                ln = ln[: max(20, budget - used - 1)].rstrip() + "…"
            else:
                break
        if used + len(ln) + 1 > budget:
            break
        kept_rev.append(ln)
        used += len(ln) + 1
    if not kept_rev:
        return ""
    kept_rev.reverse()
    out_lines = [header]
    if len(kept_rev) < len([b for b in body if b.strip()]):
        out_lines.append(_OMIT_TURNS_LINE)
    out_lines.extend(kept_rev)
    return "\n".join(out_lines)[:budget]


def compact_user_prompt(raw: str, max_chars: int = 4000) -> str:
    """Compact a rollout user_prompt without ever chopping `[Current Turn]` or recent turns at the tail."""
    text = str(raw or "").strip()
    limit = max(200, int(max_chars or 4000))
    if len(text) <= limit:
        return text

    ct_match = _CURRENT_TURN_MARKER_RE.search(text)
    if ct_match is None:
        # Unstructured prompt: preserve head (~35%) + tail (~65%) so the current turn at tail survives.
        sep = _OMIT_MID_SEP
        avail = max(40, limit - len(sep))
        head_len = int(avail * 0.35)
        tail_len = avail - head_len
        return (text[:head_len].rstrip() + sep + text[-tail_len:].lstrip())[:limit]

    # Locate critical tail: include immediately preceding `[Quoted ...]` if present right before `[Current Turn]`.
    tail_start = ct_match.start()
    prefix_before_ct = text[:tail_start]
    quoted_matches = list(_QUOTED_MARKER_RE.finditer(prefix_before_ct))
    if quoted_matches:
        last_q = quoted_matches[-1]
        between = prefix_before_ct[last_q.end():]
        if "\n[" not in between:
            tail_start = last_q.start()

    critical_tail = text[tail_start:].strip()
    head_raw = text[:tail_start].strip()

    if len(critical_tail) >= limit:
        # Extreme case: `[Current Turn]` alone exceeds max_chars -> preserve header + head/tail of current turn.
        avail = max(40, limit - len(_OMIT_MID_SEP))
        h_len = int(avail * 0.55)
        t_len = avail - h_len
        return (critical_tail[:h_len].rstrip() + _OMIT_MID_SEP + critical_tail[-t_len:].lstrip())[:limit]

    remaining = limit - len(critical_tail) - 2  # "\n\n" separator
    if remaining <= 40 or not head_raw:
        return critical_tail[:limit]

    # Split head_raw into `[Recent Conversation]` (high priority) and earlier context blocks (lower priority).
    recent_idx = head_raw.rfind(_RECENT_CONV_MARKER)
    recent_raw = ""
    earlier_raw = head_raw
    if recent_idx >= 0:
        earlier_raw = head_raw[:recent_idx].strip()
        recent_raw = head_raw[recent_idx:].strip()

    recent_part = ""
    if recent_raw:
        recent_budget = min(len(recent_raw), max(int(remaining * 0.65), min(1600, remaining)))
        recent_part = _compact_recent_section(recent_raw, recent_budget)

    used_recent = (len(recent_part) + 2) if recent_part else 0
    earlier_budget = remaining - used_recent
    earlier_part = ""
    if earlier_raw and earlier_budget > len(_OMIT_CTX_SEP) + 40:
        if len(earlier_raw) <= earlier_budget:
            earlier_part = earlier_raw
        else:
            # Keep as many leading section blocks cleanly as fit, then append compaction marker.
            sections = [s.strip() for s in _SECTION_HEAD_RE.split(earlier_raw) if s.strip()]
            kept: list[str] = []
            acc = 0
            cap = earlier_budget - len(_OMIT_CTX_SEP)
            for sec in sections:
                if acc + len(sec) + 2 <= cap:
                    kept.append(sec)
                    acc += len(sec) + 2
                else:
                    left = cap - acc
                    if left >= 120:
                        kept.append(sec[:left].rstrip())
                    break
            if kept:
                earlier_part = "\n\n".join(kept).rstrip() + _OMIT_CTX_SEP.rstrip()

    parts = [p for p in (earlier_part, recent_part, critical_tail) if p]
    result = "\n\n".join(parts)
    if len(result) <= limit:
        return result
    # Final safety guard: never truncate the tail; trim from the front if needed.
    keep_tail = "\n\n".join(p for p in (recent_part, critical_tail) if p)
    if len(keep_tail) <= limit:
        return keep_tail
    return critical_tail[:limit]


def has_negative_emoji(
    emoji_reactions: Sequence[dict[str, Any]] | None, emoji_reaction_bonus: float = 0.0
) -> bool:
    """Return True if human emoji reactions indicate negative content/attitude feedback."""
    if float(emoji_reaction_bonus or 0.0) < -0.05:
        return True
    for r in emoji_reactions or ():
        if isinstance(r, dict) and str(r.get("polarity") or "").strip().lower() == "negative":
            return True
    return False


def is_timing_miss_values(
    *,
    verdict: str,
    signal_type: str,
    is_cold_room: bool = False,
    tags: Sequence[str] = (),
    emoji_reactions: Sequence[dict[str, Any]] | None = None,
    emoji_reaction_bonus: float = 0.0,
) -> bool:
    """Strictly separate decision-layer `timing_miss` from reply-side content/style/OOC mistakes."""
    v = str(verdict or "").strip().lower()
    if v != "negative":
        return False
    sig = str(signal_type or "").strip().lower()
    tag_set = {str(t or "").strip() for t in (tags or ()) if str(t or "").strip()}
    if tag_set & TIMING_MISS_TAGS:
        return True
    if sig in CONTENT_FAIL_SIGNALS:
        return False
    if tag_set & CONTENT_FAIL_TAGS:
        return False
    if has_negative_emoji(emoji_reactions, emoji_reaction_bonus):
        return False
    if sig in TIMING_MISS_SIGNALS:
        return True
    return bool(is_cold_room and not sig)


def is_timing_miss(fb: UtteranceFeedback) -> bool:
    """Classify whether an UtteranceFeedback record is a decision-layer timing miss."""
    if fb.effective_verdict.strip().lower() != "negative":
        return False
    # Older ordinary edits could leave the previous layer after undoing a rating.
    layer = fb.reward_breakdown.get("manual_layer") if fb.human_verdict else None
    if layer == "timing":
        return True
    if fb.human_rewrite.strip() or layer in ("content", "discard"):
        return False
    return is_timing_miss_values(
        verdict=fb.effective_verdict,
        signal_type=fb.signal_type,
        is_cold_room=fb.is_cold_room,
        tags=fb.tags,
        emoji_reactions=fb.emoji_reactions,
        emoji_reaction_bonus=fb.emoji_reaction_bonus,
    )


def classify_feedback_layer(fb: UtteranceFeedback) -> str:
    """Return 'timing_miss' | 'content_mistake' | 'positive' | 'neutral' | 'unrated'."""
    v = fb.effective_verdict.strip().lower()
    if not v:
        return "unrated"
    if v == "positive":
        return "positive"
    if v == "neutral":
        return "neutral"
    return "timing_miss" if is_timing_miss(fb) else "content_mistake"


def _norm_clean(text: str) -> str:
    return re.sub(r"[\s，。！？!?、；;：:\"'（）()\[\]【】\-_]+", "", str(text or "").casefold())


def lesson_similarity(a_text: str, b_text: str) -> float:
    """Compute lightweight semantic/token overlap similarity in [0.0, 1.0] for lesson deduplication."""
    na, nb = _norm_clean(a_text), _norm_clean(b_text)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(shorter) >= 8 and shorter in longer:
        return max(0.85, len(shorter) / len(longer))
    ta = set(tokenize(a_text, remove_stopwords=True))
    tb = set(tokenize(b_text, remove_stopwords=True))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    jaccard = inter / union if union else 0.0
    overlap = inter / min(len(ta), len(tb))
    return round(max(jaccard, 0.5 * jaccard + 0.5 * overlap), 4)


def find_duplicate_lesson(
    candidate: ExpressionLesson,
    existing: Sequence[ExpressionLesson],
    *,
    threshold: float = 0.60,
) -> ExpressionLesson | None:
    """Return an existing active lesson in the same scope if candidate is semantically redundant."""
    cand_text = f"{candidate.situation} {candidate.guidance}".strip()
    best: tuple[float, ExpressionLesson] | None = None
    for ex in existing:
        if ex.status != "active":
            continue
        if (ex.scope_type, ex.umo, ex.persona_id, ex.member_id) != (
            candidate.scope_type,
            candidate.umo,
            candidate.persona_id,
            candidate.member_id,
        ):
            continue
        if ex.lesson_key == candidate.lesson_key:
            return ex
        ex_text = f"{ex.situation} {ex.guidance}".strip()
        sim = lesson_similarity(cand_text, ex_text)
        req = threshold if ex.kind == candidate.kind else max(threshold + 0.12, 0.72)
        if sim >= req and (best is None or sim > best[0]):
            best = (sim, ex)
    return best[1] if best is not None else None
