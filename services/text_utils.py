"""Text tokenization, CJK bigrams, rerank excerpts, signal filters, and lazy vector cosine math."""

from __future__ import annotations

import array
import json
import math
import re
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from ..defaults import DEFAULT_STOPWORDS

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_URL_RE = re.compile(r"https?://\S+")
_MEDIA_PLACEHOLDER_RE = re.compile(
    r"\[(?:图片|表情|动画表情|语音|视频|文件|转发|回复|合并转发|戳一戳|"
    r"Image|Sticker|Emoji|Audio|Voice|Video|File|"
    r"At:[^\]]*|Face:[^\]]*|Reply:[^\]]*|Forward:[^\]]*)\]",
    re.IGNORECASE,
)
_MEANINGFUL_CHAR_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")
_TRIVIAL_FILLER_RE = re.compile(
    r"^(?:哈+|呵+|嘿+|嘻+|呜+|啊+|哦+|噢+|嗯+|额+|呃+|诶+|唉+|哇+|呀+|哟+|嘛+|啦+|咯+|"
    r"h+|ha+|he+|hh+|233+|666+|www+|lol+|lmao+|xd+|ok+|okk+|k+|"
    r"嗯嗯+|好好+|行行+|对对+|是的+|好的+|收到+|谢谢+|感谢+|"
    r"早安|晚安|早|晚|拜拜|再见|加油|确实|可以|行|好|是|对|不|没|有|"
    r"牛|强|赞|顶|草|典|绷|急|寄|赢|麻|乐|润|溜|\+1|[0-9]{1,2})$",
    re.IGNORECASE,
)
_QUALIFIERS_RE = re.compile(
    r"不|没|未|否|以前|后来|现在|曾经|更正|补充|改为|取消|引用|转述|承诺|答应|"
    r"\b(?:not|never|no|before|after|now|correction|instead|cancelled|quoted|promised)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|\n+")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_NORM_STRIP_RE = re.compile(r"[^A-Za-z0-9\u4e00-\u9fff]+")
_CLAUSE_BREAK_CHARS = frozenset("，,、；;。！？!?：: \t")
_NEGATION_BENIGN_RE = re.compile(
    r"不错|没问题|不用谢|不用客气|不客气|不止|不仅|不光|不少|不过|差不多|忍不住|了不起|不愧|不得不|没事|没关系|周末|未来",
)
_NEGATION_RE = re.compile(
    r"不再|讨厌|取消|改为|拒绝|否认|并非|不是|没有|不喝|不吃|不去|不做|不喜欢|\b(?:not|never|no|cancel|hate)\b",
    re.IGNORECASE,
)


def has_negation_polarity(text: str) -> bool:
    """Return True if text carries substantive negation polarity (ignoring benign phrases)."""
    cleaned = _NEGATION_BENIGN_RE.sub("", str(text or ""))
    return bool(_NEGATION_RE.search(cleaned))

_JIEBA_MOD: Any = None
_JIEBA_CHECKED = False


def _lazy_jieba() -> Any:
    global _JIEBA_MOD, _JIEBA_CHECKED
    if not _JIEBA_CHECKED:
        _JIEBA_CHECKED = True
        try:
            import jieba  # type: ignore[import-not-found]

            _JIEBA_MOD = jieba
        except ImportError:
            _JIEBA_MOD = None
    return _JIEBA_MOD


def with_cjk_bigrams(tokens: list[str], text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Append CJK character bigrams so proper nouns and short queries match reliably in FTS5."""
    merged = list(tokens)
    for match in _CJK_RUN_RE.finditer(str(text or "")):
        run = match.group(0)
        if len(run) == 1:
            if not (remove_stopwords and run in DEFAULT_STOPWORDS):
                merged.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if remove_stopwords and bg in DEFAULT_STOPWORDS:
                    continue
                merged.append(bg)
    return list(dict.fromkeys(merged))


def tokenize(text: str, *, tokenizer: str = "builtin", remove_stopwords: bool = True) -> list[str]:
    """Tokenize text with zero-jieba default (2G RAM safe) and optional lazy jieba."""
    cleaned = _URL_RE.sub(" ", str(text or "")).strip()
    if not cleaned:
        return []
    raw_tokens: list[str] = []
    if tokenizer == "jieba":
        jb = _lazy_jieba()
        if jb is not None:
            raw_tokens = [t.strip().casefold() for t in jb.cut(cleaned) if t.strip()]
    if not raw_tokens:
        for match in _TOKEN_RE.findall(cleaned.casefold()):
            if _CJK_RUN_RE.fullmatch(match):
                raw_tokens.append(match)
                if len(match) <= 4:
                    raw_tokens.extend(list(match))
            elif len(match) >= 2:
                raw_tokens.append(match)
    out: list[str] = []
    for tok in raw_tokens:
        if not tok or all(not c.isalnum() for c in tok):
            continue
        if remove_stopwords and tok in DEFAULT_STOPWORDS:
            continue
        out.append(tok)
    return with_cjk_bigrams(out, cleaned, remove_stopwords=remove_stopwords)


def index_text(text: str, *, tokenizer: str = "builtin") -> str:
    """Build space-delimited FTS5 indexed content."""
    return " ".join(tokenize(text, tokenizer=tokenizer, remove_stopwords=True))


def build_fts_query(query: str, *, tokenizer: str = "builtin", max_terms: int = 24) -> str:
    """Build a safe FTS5 OR query string from user query text."""
    tokens = tokenize(query, tokenizer=tokenizer, remove_stopwords=True)[:max_terms]
    if not tokens:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), chr(34) * 2)}"' for t in tokens)


def _window_around_terms(text: str, priority_terms: Sequence[str], max_chars: int) -> str:
    """Extract a bounded window centered around the highest-priority term match in a long string."""
    limit = max(16, int(max_chars))
    if len(text) <= limit:
        return text
    low = text.casefold()
    hit_pos = -1
    hit_len = 0
    for term in priority_terms:
        t = str(term or "").strip().casefold()
        if not t:
            continue
        pos = low.find(t)
        if pos != -1:
            hit_pos = pos
            hit_len = len(t)
            break
    if hit_pos == -1:
        return text[: max(1, limit - 1)].rstrip() + "…"

    inner = max(8, limit - 2)
    start = max(0, hit_pos - inner // 3)
    end = min(len(text), start + inner)
    if end - start < inner:
        start = max(0, end - inner)
    # Nudge start/end to nearby punctuation/space without dropping the matched term
    if start > 0:
        for idx in range(start, min(hit_pos, start + 24)):
            if text[idx] in _CLAUSE_BREAK_CHARS:
                start = idx + 1
                break
    if end < len(text):
        match_end = min(len(text), hit_pos + hit_len)
        for idx in range(end, max(match_end, end - 24), -1):
            if text[idx - 1] in _CLAUSE_BREAK_CHARS:
                end = idx
                break
    snippet = text[start:end].strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    avail = max(1, limit - len(prefix) - len(suffix))
    if len(snippet) > avail:
        snippet = snippet[:avail].rstrip()
    return f"{prefix}{snippet}{suffix}"


def scoring_excerpt(query: str, content: str, *, target_chars: int = 400) -> str:
    """Build a bounded qualifier-preserving excerpt for rerank scoring."""
    text = str(content or "").strip()
    if len(text) <= target_chars:
        return text
    terms = tokenize(query, remove_stopwords=True)
    term_set = set(terms)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return _window_around_terms(text, terms, target_chars)
    scored: list[tuple[int, int, int, str]] = []
    for idx, sent in enumerate(sentences):
        low = sent.casefold()
        hit = sum(1 for t in term_set if t in low) if term_set else 0
        qual = 1 if _QUALIFIERS_RE.search(sent) else 0
        scored.append((hit, qual, -idx, sent))
    chosen: set[int] = set()
    used = 0
    for _hit, _qual, neg_idx, sent in sorted(scored, reverse=True):
        idx = -neg_idx
        extra = len(sent) + (1 if chosen else 0)
        if used + extra > target_chars:
            if not chosen:
                return _window_around_terms(sent, terms, target_chars)
            continue
        chosen.add(idx)
        used += extra
    if not chosen:
        return _window_around_terms(text, terms, target_chars)
    joined = " ".join(sentences[i] for i in sorted(chosen))
    return joined if len(joined) <= target_chars else joined[: max(1, target_chars - 1)].rstrip() + "…"


def context_excerpt(
    content: str,
    *,
    query: str = "",
    focus_terms: Sequence[str] = (),
    max_chars: int = 260,
) -> str:
    """Extract 1-2 most relevant sentence segments from long narratives within max_chars."""
    text = str(content or "").strip()
    limit = max(40, int(max_chars))
    if len(text) <= limit:
        return text
    focus_list = [str(t).strip() for t in dict.fromkeys(focus_terms) if str(t).strip()]
    focus_cf = [t.casefold() for t in focus_list]
    query_terms = tokenize(query, remove_stopwords=True) if query else []
    query_set = set(query_terms)
    priority_terms = [*focus_list, *query_terms]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return _window_around_terms(text, priority_terms, limit)

    scores: list[float] = []
    for sent in sentences:
        low = sent.casefold()
        f_hit = sum(1 for t in focus_cf if t in low) if focus_cf else 0
        q_hit = sum(1 for t in query_set if t in low) if query_set else 0
        qual = 0.4 if _QUALIFIERS_RE.search(sent) else 0.0
        scores.append(f_hit * 3.0 + q_hit * 1.0 + qual)

    best_idx = max(range(len(sentences)), key=lambda i: (scores[i], -i))
    if scores[best_idx] <= 0.4 and not focus_cf and not query_set:
        best_idx = 0

    if len(sentences[best_idx]) > limit - 2:
        return _window_around_terms(sentences[best_idx], priority_terms, limit)

    chosen: list[int] = [best_idx]
    used = len(sentences[best_idx])
    # Reserve up to 6 chars for ellipsis markers
    budget = max(20, limit - 6)

    # Consider immediate neighbors first for natural reading continuity, then other high-scoring sentences
    candidate_order: list[int] = []
    for nb in (best_idx + 1, best_idx - 1):
        if 0 <= nb < len(sentences) and nb not in chosen:
            candidate_order.append(nb)
    rest = sorted(
        (i for i in range(len(sentences)) if i != best_idx and i not in candidate_order),
        key=lambda i: (-scores[i], i),
    )
    # Only include non-neighbor sentences if they carry relevance or we had no query terms
    for idx in candidate_order + rest:
        if len(chosen) >= 3:
            break
        if idx not in candidate_order and scores[idx] <= 0.4 and (focus_cf or query_set):
            continue
        extra = len(sentences[idx]) + 3
        if used + extra <= budget:
            chosen.append(idx)
            used += extra

    chosen.sort()
    parts: list[str] = []
    for pos, idx in enumerate(chosen):
        if pos > 0 and idx > chosen[pos - 1] + 1:
            parts.append("…")
        parts.append(sentences[idx])
    body = " ".join(parts).replace(" … ", "… ")
    prefix = "…" if chosen[0] > 0 else ""
    suffix = "…" if chosen[-1] < len(sentences) - 1 else ""
    out = f"{prefix}{body}{suffix}"
    if len(out) > limit:
        out = out[: max(1, limit - 1)].rstrip() + "…"
    elif "…" not in out:
        out = out[: max(1, limit - 1)].rstrip() + "…"
    return out


def format_memory_time_tag(created_at: float, *, now: float | None = None) -> str:
    """Format a compact time label such as '[2026-10-15 · 7周前]' or '[2026-12-04 · 今天]'."""
    if not created_at or float(created_at) <= 0:
        return ""
    ref = time.time() if now is None else float(now)
    ts = float(created_at)
    dt = datetime.fromtimestamp(ts)
    ref_dt = datetime.fromtimestamp(ref)
    date_str = dt.strftime("%Y-%m-%d")
    delta_s = max(0.0, ref - ts)
    cal_days = max(0, (ref_dt.date() - dt.date()).days)
    if cal_days == 0 and delta_s < 86400.0:
        rel = "今天"
    elif cal_days == 1:
        rel = "昨天"
    elif cal_days < 14:
        rel = f"{cal_days}天前"
    elif cal_days < 60:
        rel = f"{max(2, round(cal_days / 7.0))}周前"
    elif cal_days < 365:
        rel = f"{max(2, round(cal_days / 30.0))}个月前"
    else:
        rel = f"{max(1, round(cal_days / 365.0))}年前"
    return f"[{date_str} · {rel}]"


def is_near_duplicate(text_a: str, text_b: str, *, jaccard_threshold: float = 0.55) -> bool:
    """Detect near-duplicate memory texts via normalized prefix/substring and bigram Jaccard."""
    na = _NORM_STRIP_RE.sub("", str(text_a or "").casefold())
    nb = _NORM_STRIP_RE.sub("", str(text_b or "").casefold())
    if not na or not nb:
        return False
    if na == nb:
        return True
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(shorter) >= 18 and shorter in longer:
        return True
    if len(shorter) >= 28 and na[:28] == nb[:28]:
        return True
    ta = _echo_units(text_a)
    tb = _echo_units(text_b)
    if len(ta) < 4 or len(tb) < 4:
        return False
    inter = len(ta & tb)
    if inter == 0:
        return False
    jacc = inter / len(ta | tb)
    if jacc >= jaccard_threshold:
        return True
    min_len = min(len(ta), len(tb))
    return min_len >= 6 and (inter / min_len) >= 0.80


_ECHO_STOP_CHARS = frozenset("的了在是我有和就不人都一上也很到说要去你会着看这那吗呢吧啊呀哦嗯啦嘛哈")


def _echo_units(text: str) -> set[str]:
    """Extract content bigrams and ASCII words for paraphrase-tolerant echo detection."""
    raw = str(text or "").casefold()
    units: set[str] = set()
    for w in re.findall(r"[a-z0-9_]{2,}", raw):
        if w not in DEFAULT_STOPWORDS:
            units.add(w)
    chunks: list[str] = []
    cur: list[str] = []
    for ch in raw:
        if "\u4e00" <= ch <= "\u9fff" and ch not in _ECHO_STOP_CHARS:
            cur.append(ch)
        elif cur:
            chunks.append("".join(cur))
            cur = []
    if cur:
        chunks.append("".join(cur))
    for chunk in chunks:
        if len(chunk) == 1:
            continue
        for i in range(len(chunk) - 1):
            bg = chunk[i : i + 2]
            if bg not in DEFAULT_STOPWORDS:
                units.add(bg)
    return units


def query_overlap_ratio(query: str, content: str) -> tuple[float, float, bool]:
    """Return (query_unit_coverage, jaccard, is_substring_echo) between query and memory content."""
    nq = _NORM_STRIP_RE.sub("", str(query or "").casefold())
    nc = _NORM_STRIP_RE.sub("", str(content or "").casefold())
    sub_echo = bool(len(nq) >= 6 and nq in nc and len(nc) <= max(80, len(nq) * 5))
    qt = _echo_units(query)
    ct = _echo_units(content)
    if not qt or not ct:
        return (0.0, 0.0, sub_echo)
    inter = len(qt & ct)
    return (inter / len(qt), inter / len(qt | ct), sub_echo)


def assemble_balanced_hits(
    hits: Sequence[Any],
    *,
    query: str,
    limit: int,
    echo_window_seconds: float = 1800.0,
    now: float | None = None,
) -> list[Any]:
    """Suppress recent short-term echoes, deduplicate near-duplicates, and enforce aged soft floor."""
    if not hits:
        return []
    ref_now = time.time() if now is None else float(now)
    pool = list(hits)

    # 1. Suppress recent (<= 30m) episodic/unknown echoes heavily overlapping current query
    q_units = _echo_units(query)
    if echo_window_seconds > 0 and (len(q_units) >= 2 or len(_NORM_STRIP_RE.sub("", str(query or ""))) >= 6):
        echo_flags: list[bool] = []
        for h in pool:
            is_recent = (
                str(h.atom_type).lower() in {"episodic", "unknown"}
                and h.created_at > 0
                and 0.0 <= (ref_now - h.created_at) <= echo_window_seconds
            )
            if is_recent:
                q_cov, jacc, sub_echo = query_overlap_ratio(query, h.content)
                matched = round(q_cov * len(q_units)) if q_units else 0
                echo_flags.append(sub_echo or (q_cov >= 0.65 and (jacc >= 0.22 or matched >= 3)))
            else:
                echo_flags.append(False)
        non_echo_cnt = sum(1 for f in echo_flags if not f)
        if any(echo_flags) and non_echo_cnt > 0:
            if non_echo_cnt >= limit:
                pool = [h for h, is_e in zip(pool, echo_flags, strict=False) if not is_e]
            else:
                for h, is_e in zip(pool, echo_flags, strict=False):
                    if is_e:
                        h.score = round(h.score * 0.25, 6)
                        h.metadata["recent_echo_suppressed"] = True
                pool.sort(key=lambda h: (-h.score, h.memory_id))

    # 2. Near-duplicate content deduplication (preserve opposite-polarity conflict pairs)
    deduped: list[Any] = []
    deduped_neg: list[bool] = []
    for h in pool:
        h_neg = has_negation_polarity(h.content)
        if any(h_neg == k_neg and is_near_duplicate(h.content, kept.content) for kept, k_neg in zip(deduped, deduped_neg, strict=False)):
            continue
        deduped.append(h)
        deduped_neg.append(h_neg)

    if limit < 6 or len(deduped) <= limit:
        return deduped[:limit]

    # 3. Aged-memory soft floor (>= 7d, prioritizing >= 30d) with strict relevance gate
    min_aged = min(max(2, limit // 3), 5)
    selected = list(deduped[:limit])
    overflow = list(deduped[limit:])
    top_score = selected[0].score if selected else 0.0
    max_rerank = max((x.rerank_score for x in selected if x.rerank_score is not None), default=0.0)

    def _age_days(h: Any) -> float:
        return max(0.0, (ref_now - h.created_at) / 86400.0) if (h.created_at and h.created_at > 0) else 0.0

    def _qualified(h: Any) -> bool:
        if h.rerank_score is not None:
            if max_rerank >= 0.45:
                return h.rerank_score >= max(0.28, max_rerank * 0.45) and h.score >= max(0.22, top_score * 0.35)
            return h.rerank_score >= max(0.05, max_rerank * 0.50) and h.score >= max(0.20, top_score * 0.30)
        return h.score >= max(0.25, top_score * 0.35)

    deep_pool = [h for h in overflow if _age_days(h) >= 30.0 and _qualified(h)]
    mid_pool = [h for h in overflow if 7.0 <= _age_days(h) < 30.0 and _qualified(h)]
    aged_cnt = sum(1 for h in selected if _age_days(h) >= 7.0)
    deep_cnt = sum(1 for h in selected if _age_days(h) >= 30.0)

    def _evict_recent_idx(min_idx: int = 1) -> int | None:
        for idx in range(len(selected) - 1, min_idx - 1, -1):
            if _age_days(selected[idx]) < 7.0:
                return idx
        return None

    while aged_cnt < min_aged and (deep_pool or mid_pool):
        ev_idx = _evict_recent_idx(1)
        if ev_idx is None:
            break
        if deep_pool and (deep_cnt < max(1, min_aged // 2) or not mid_pool or deep_pool[0].score >= mid_pool[0].score * 0.92):
            cand = deep_pool.pop(0)
            deep_cnt += 1
        else:
            cand = mid_pool.pop(0)
        cand.metadata["temporal_balance_promoted"] = True
        selected[ev_idx] = cand
        aged_cnt += 1

    if deep_cnt == 0 and deep_pool:
        ev_idx = _evict_recent_idx(2)
        if ev_idx is not None:
            cand = deep_pool.pop(0)
            cand.metadata["temporal_balance_promoted"] = True
            selected[ev_idx] = cand

    selected.sort(key=lambda h: (-h.score, h.memory_id))
    return selected[:limit]


def has_substantive_signal(turns: Sequence[Any]) -> bool:
    """Return False for pure filler/laughter/placeholder batches to save LLM calls."""
    if not turns:
        return False
    speakers: set[str] = set()
    chars = 0
    for item in turns:
        raw = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
        uid = item.get("sender_id", "") if isinstance(item, dict) else getattr(item, "sender_id", "")
        stripped = _MEDIA_PLACEHOLDER_RE.sub("", str(raw or "")).strip()
        if not stripped:
            continue
        meaningful = "".join(_MEANINGFUL_CHAR_RE.findall(stripped))
        if not meaningful:
            continue
        if _TRIVIAL_FILLER_RE.fullmatch(stripped) or _TRIVIAL_FILLER_RE.fullmatch(meaningful):
            continue
        if len(meaningful) >= 2:
            return True
        chars += len(meaningful)
        if uid:
            speakers.add(str(uid))
        if len(speakers) >= 2 and chars >= 2:
            return True
    return False


def parse_json_object(raw: str) -> dict[str, Any]:
    """Strip <think> blocks and markdown code fences, then parse a JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.IGNORECASE | re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from LLM output.")
    return data


def jargon_matches(term: str, query: str) -> bool:
    """Case-insensitive term match with ASCII word-boundary protection."""
    clean_term = str(term or "").strip()
    if not clean_term or not query:
        return False
    is_ascii = all(ord(ch) < 128 for ch in clean_term)
    if is_ascii and len(clean_term) < 2:
        return False
    t_cf, q_cf = clean_term.casefold(), query.casefold()
    prefix = r"(?<![A-Za-z0-9])" if _ASCII_ALNUM_RE.match(t_cf[0]) else ""
    suffix = r"(?![A-Za-z0-9])" if _ASCII_ALNUM_RE.match(t_cf[-1]) else ""
    if prefix or suffix:
        return re.search(prefix + re.escape(t_cf) + suffix, q_cf) is not None
    return t_cf in q_cf


def cosine_similarities(query_vec: Sequence[float], blobs: Sequence[bytes]) -> list[float]:
    """Compute cosine similarities between query_vec and float32 BLOBs (lazy-imports numpy)."""
    if not query_vec or not blobs:
        return []
    dim = len(query_vec)
    try:
        import numpy as np  # type: ignore[import-not-found]

        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return [0.0] * len(blobs)
        scores: list[float] = []
        for blob in blobs:
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape[0] != dim:
                scores.append(0.0)
                continue
            v_norm = float(np.linalg.norm(vec))
            scores.append(float(np.dot(q, vec) / (q_norm * v_norm)) if v_norm > 1e-12 else 0.0)
        return scores
    except ImportError:
        pass

    q_list = [float(x) for x in query_vec]
    q_norm = math.sqrt(sum(x * x for x in q_list))
    if q_norm <= 1e-12:
        return [0.0] * len(blobs)
    out: list[float] = []
    for blob in blobs:
        arr = array.array("f")
        arr.frombytes(blob)
        if len(arr) != dim:
            out.append(0.0)
            continue
        v_norm = math.sqrt(sum(v * v for v in arr))
        if v_norm <= 1e-12:
            out.append(0.0)
            continue
        dot = sum(a * b for a, b in zip(q_list, arr, strict=False))
        out.append(dot / (q_norm * v_norm))
    return out
