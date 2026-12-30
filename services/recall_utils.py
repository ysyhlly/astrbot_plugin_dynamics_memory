"""Pure scoring helpers for the hybrid recall engine."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from ..models import DecayType, MemoryRecord, RecallHit, compute_decay_score
from .text_utils import tokenize

logger = logging.getLogger("dynamics_memory.recall")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

def pick_supporting_evidence(
    evidence: list[dict[str, Any]], *, body: str, query: str = "",
) -> dict[str, Any]:
    """Pick the evidence quote with the strongest token overlap with the memory and question."""
    if len(evidence) == 1:
        return evidence[0]
    ref_tokens = {t for t in tokenize(f"{body} {query}") if len(t) >= 2}

    def score(ev):
        return len(ref_tokens.intersection(tokenize(str(ev.get("text") or ""))))

    return max(evidence, key=score)


def estimate_tokens(text: str) -> int:
    """Fast bilingual token estimate (~0.7 tok/CJK char, ~0.25 tok/other char)."""
    if not text:
        return 0
    cjk = len(_CJK_CHAR_RE.findall(text))
    other = len(text) - cjk
    return max(1, int(round(cjk * 0.7 + other * 0.25)))


def normalize_bm25_scores(rows: list[tuple[MemoryRecord, float]]) -> list[tuple[MemoryRecord, float]]:
    """Normalize SQLite FTS5 bm25() scores (lower/more-negative is better) into [0, 1]."""
    if not rows:
        return []
    raw_scores = [score for _, score in rows]
    max_s, min_s = max(raw_scores), min(raw_scores)
    if abs(max_s - min_s) < 1e-9:
        out: list[tuple[MemoryRecord, float]] = []
        for rec, raw in rows:
            val = max(0.05, min(0.85, abs(raw) / (abs(raw) + 2.0))) if raw < 0 else 0.5
            out.append((rec, val))
        return out
    span = max_s - min_s
    return [(rec, 0.2 + 0.8 * (max_s - raw) / span) for rec, raw in rows]


def fuse_scores(
    bm25_hits: list[tuple[MemoryRecord, float]],
    vector_hits: list[tuple[MemoryRecord, float]],
    *,
    top_k: int = 8,
    bm25_weight: float = 0.5,
    vector_weight: float | None = None,
    agreement_bonus: float = 0.15,
    temporal_weight: float = 0.12,
    decay_half_life_days: float | None = None,
    protected_importance_threshold: float = 0.0,
    now: float | None = None,
) -> list[RecallHit]:
    """Score-level hybrid fusion with cross-route agreement bonus and temporal decay."""
    if not bm25_hits and not vector_hits:
        return []
    bw = max(0.0, float(bm25_weight))
    if vector_weight is not None:
        vw = max(0.0, float(vector_weight))
        tot_w = bw + vw
        weight = (bw / tot_w) if tot_w > 1e-9 else 0.5
    else:
        weight = min(1.0, bw)
    t_weight = min(1.0, max(0.0, float(temporal_weight)))
    bm25_rank = {rec.id: idx for idx, (rec, _) in enumerate(bm25_hits)}
    vec_rank = {rec.id: idx for idx, (rec, _) in enumerate(vector_hits)}
    bm25_map = {rec.id: score for rec, score in bm25_hits}
    vec_map = {rec.id: score for rec, score in vector_hits}
    records: dict[int, MemoryRecord] = {rec.id: rec for rec, _ in bm25_hits}
    for rec, _ in vector_hits:
        records.setdefault(rec.id, rec)

    def _norm(items: list[tuple[MemoryRecord, float]]) -> dict[int, float]:
        if not items:
            return {}
        vals = {r.id: float(s) for r, s in items}
        lo, hi = min(vals.values()), max(vals.values())
        if 0.0 <= lo and hi <= 1.0:
            return vals
        if hi - lo < 1e-9:
            return {k: (v / (v + 1.0) if v > 0 else 0.5) for k, v in vals.items()}
        return {k: 0.15 + 0.85 * (v - lo) / (hi - lo) for k, v in vals.items()}

    b_norm, v_norm = _norm(bm25_hits), _norm(vector_hits)
    span = max(len(bm25_hits), len(vector_hits), 1)
    ref_time = time.time() if now is None else now
    fused: list[RecallHit] = []

    both_routes = bool(b_norm) and bool(v_norm)
    for mid, rec in records.items():
        if both_routes:
            base = weight * b_norm.get(mid, 0.0) + (1.0 - weight) * v_norm.get(mid, 0.0)
        elif mid in b_norm:
            base = b_norm[mid]
        else:
            base = v_norm.get(mid, 0.0)
        if agreement_bonus > 0 and mid in bm25_rank and mid in vec_rank:
            gap = abs(bm25_rank[mid] - vec_rank[mid])
            base += agreement_bonus * (1.0 - gap / span)
        if decay_half_life_days is not None and float(decay_half_life_days) > 0:
            anchor_ts = rec.created_at if rec.created_at and rec.created_at > 0 else rec.last_accessed_at
            age_days = max(0.0, (ref_time - anchor_ts) / 86400.0)
            t_score = compute_decay_score(DecayType.EXPONENTIAL, float(decay_half_life_days) * 2.0, age_days)
        else:
            t_score = rec.temporal_score(ref_time)
        if protected_importance_threshold > 0 and rec.importance >= protected_importance_threshold and t_score < 0.7:
            t_score = 0.7
        final = base * ((1.0 - t_weight) + t_weight * t_score) * (0.85 + 0.3 * max(0.0, min(1.0, rec.importance)))
        fused.append(
            RecallHit(
                memory_id=mid,
                content=rec.content,
                score=round(final, 6),
                bm25_score=round(bm25_map[mid], 6) if mid in bm25_map else None,
                vector_score=round(vec_map[mid], 6) if mid in vec_map else None,
                temporal_score=round(t_score, 6),
                atom_type=rec.atom_type,
                evidence_ids=list(rec.evidence_ids),
                metadata=dict(rec.metadata),
                created_at=float(rec.created_at or 0.0),
            )
        )

    fused.sort(key=lambda h: (-h.score, h.memory_id))
    return fused[: max(1, int(top_k))]


def _sole_user_quote(hit: RecallHit) -> tuple[str, str, str] | None:
    if len(hit.evidence) != 1:
        return None
    ev = hit.evidence[0]
    author = str(ev.get("sender_id") or "").strip()
    if (not author or author == "bot" or ev.get("role") != "user" or ev.get("hidden")
            or not ev.get("id") or hit.evidence_ids != [ev["id"]]):
        return None
    return author, str(ev.get("sender_name") or "").strip(), str(ev.get("text") or "").strip()


def explicit_preference_owner(hit: RecallHit) -> str:
    """Only disambiguate short preferences explicitly spoken and attributed to their author."""
    quote = _sole_user_quote(hit) if hit.atom_type == "preference" else None
    if not quote:
        return ""
    author, name, text = quote
    match = re.fullmatch(r"我((?:不?喜欢|讨厌|偏爱|偏好|不喝|不吃)[\w ]{1,48})[。！!]?", text)
    if match and any(who and hit.content.strip().rstrip("。！!") == who + match[1] for who in (name, author)):
        return author
    return ""


_SELF_LOOKUP = re.compile(
    r"(?:\w{1,8}[，, ]+)?你?还?(?:记得|记不记得)我(?!们)((\w{2,42}?)(?:叫|是|在|用的|选的|买的|定的))"
    r"(?:什么|啥|多少[钱元]?|哪[个里天种儿]?)(?:名字|牌子|颜色)?[呀啊呢吗嘛？?。！! ]*"
)


def self_lookup_topic(query: str) -> str:
    """Extract a specific subject when the speaker asks for a remembered attribute."""
    match = _SELF_LOOKUP.fullmatch(query.strip())
    if not match:
        return ""
    topic = re.sub(r"的?(?:名字|昵称|名称)$", "", match[2])
    topic = re.sub(r"^(?:家里?的?|的|之前|上次|以前|当时)", "", topic).strip("的")
    return topic if len(topic) >= 2 else ""


def direct_self_match(hit: RecallHit, query: str, sender_id: str) -> bool:
    """Require both a literal topic and an answer in one first-person source, never an alias alone."""
    if (not sender_id or hit.conflicts or hit.atom_type not in {"factual", "preference"}
            or hit.metadata.get("recent_echo_suppressed") or hit.bm25_score is None):
        return False
    match = _SELF_LOOKUP.fullmatch(query.strip())
    if not match or len(match[1]) < 4 or match[1] not in hit.content:
        return False
    quote = _sole_user_quote(hit)
    if not quote or quote[0] != str(sender_id):
        return False
    statement = quote[2]
    anchor = "我" + match[1]
    if not statement.startswith(anchor) or re.search(r'[？?「」“”"《》]|转述|引用|听说', statement):
        return False
    answer = re.split(r"[，。；！,;!\n]", statement[len(anchor):], maxsplit=1)[0].strip()
    return bool(answer and match[1] + answer in hit.content and not re.search(r"什么|多少|啥|哪|不知|不清楚|忘了|吗$", answer))


def passes_group_threshold(hit: RecallHit, query: str, sender_id: str) -> bool:
    if hit.score >= 0.40 or (hit.rerank_score or 0) >= 0.35:
        return True
    # A flat FTS5 result set can give a verbatim answer the same floor as incidental mentions.
    if (hit.vector_score is None and hit.bm25_score is not None and 0 < hit.bm25_score <= 0.20
            and direct_self_match(hit, query, sender_id)):
        return True
    # Narrow rescue only when the speaker's own words overlap the question.
    if hit.score < 0.35 or not sender_id or "我" not in query:
        return False
    terms = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", query)) - {"我上", "上次", "的是", "我说", "我的", "之前"}
    return any(str(e.get("sender_id")) == str(sender_id)
               and len([t for t in terms if t in str(e.get("text") or "")]) >= 2
               for e in hit.evidence)
