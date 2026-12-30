"""Group-only recall of original, attributable messages independent of summaries."""

from __future__ import annotations

import logging
import re
import time
from contextvars import ContextVar
from datetime import datetime

from chat_dynamics.sdk.growth import plain

from ..models import EvidenceTurn, RecallHit
from ..store import raw_index
from ..store.schema import CONFLICT_FILTER, NEW_MEMORY_ID
from .evidence_recall import graded_hits
from .feedback_utils import find_redline_violation
from .growth_sources import _SENSITIVE
from .member_identity import PREVIEW_USER, usable_name
from .memory_mode import raw_enabled, raw_space, scope_allowed, source_allowed
from .preference_access import get_preferences
from .raw_query import LOCAL as _LOCAL
from .raw_query import Lookup, parse
from .recall_utils import self_lookup_topic
from .runtime_helpers import message_body
from .text_utils import (
    build_fts_query,
    context_excerpt,
    has_negation_polarity,
    has_substantive_signal,
    is_near_duplicate,
    query_overlap_ratio,
    tokenize,
)

logger = logging.getLogger(__name__)
# Only collect the initial query vector, never a speaker/alias expansion. Slot
# providers retain their original signature, including when falling back.
query_vector: ContextVar[list | None] = ContextVar("raw_query_vector", default=None)
_FILLER = re.compile(
    r"的时候(?:就)?|(?:今天|昨天|前天|现在|最近|以前|之前|上次)的?|(?:上|下|这)个?星期|前段时间|"
    r"有没有人|为什么|不小心|准备去|突然想|终于等到|我觉得|我家|记得|知道|怎么|说过|说了|原话|还有|我说|"
    r"我想|我又|我的|这个|那个|一下|提过|关于|群里|就能|好像|真的|还是|感觉|应该|可以|已经|大家|朋友"
)


def lookup(store, umo: str, persona: str, query: str, sender_id: str, *, tool: bool = False,
           status: dict | None = None) -> Lookup | None:
    return parse(store, umo, persona, query, sender_id, now=time.time(), tool=tool, status=status)


def requester_allowed(service, umo, sender):
    return bool(sender and sender not in {PREVIEW_USER, "None", "bot"} and raw_enabled(service.config, umo)
                and not service.handle.disposed
                and scope_allowed(service.config, umo, sender_id=sender)
                and get_preferences(umo, sender, hub=service.handle.hub).get("remember") is True)


def _safe_quote(turn: EvidenceTurn, role: str) -> bool:
    meta = turn.metadata
    if (turn.role != role or turn.sender_id in {"", "None"} or not isinstance(meta, dict)
            or any(meta.get(k) for k in ("is_private", "forwarded", "is_forward", "is_forwarded"))):
        return False
    if role == "user" and (turn.sender_id in {"bot", "self"} or meta.get("is_bot")):
        return False
    if role == "assistant" and turn.sender_id != "bot":
        return False
    raw = message_body(turn.text, meta.get("mentioned_ids"))
    if not plain(raw, 4000) or _SENSITIVE.search(raw) or find_redline_violation(raw):
        return False
    if re.search(r"\[SKIP\]|\[ev:|\[回复|\[转发|已撤回|消息已删除|^转述|^引用", raw, re.I):
        return False
    # A forwarded/embedded quotation is not the speaker's own statement. The
    # plain response body of a platform reply is still attributable to them.
    for key in ("reply_text", "reply_to_text", "quoted_text"):
        quoted = str(meta.get(key) or "").strip()
        if quoted and quoted in raw:
            return False
    return True


def _lexical(store, umo, persona, request, tokenizer, limit):
    where, args = raw_index.visible_sql(umo)
    where += " AND e.persona_id=? AND e.role=? AND e.timestamp>=? AND e.timestamp<?"
    args = [*args, persona, request.role, request.start, request.end]
    if request.sender:
        where += " AND e.sender_id=?"
        args.append(request.sender)
    source = "evidence e"
    order = "e.timestamp DESC,e.id DESC"
    if request.topic:
        fts = build_fts_query(_FILLER.sub(" ", request.topic), tokenizer=tokenizer, max_terms=14)
        if not fts:
            return []
        source = "evidence_fts JOIN evidence e ON e.id=evidence_fts.evidence_id"
        where += " AND evidence_fts MATCH ?"
        args.append(fts)
        order = "rank," + order
    rows = store.fetchall(f"SELECT e.* FROM {source} WHERE {where} ORDER BY {order} LIMIT ?", [*args, limit])
    return [store._row_to_evidence(row) for row in rows]


def _as_hit(turn, request, score, query):
    text = message_body(turn.text, turn.metadata.get("mentioned_ids"))
    if len(text) > 240:
        text = context_excerpt(text, query=query, max_chars=240)
    name = plain(turn.sender_name, 32) if usable_name(turn.sender_name) else ""
    evidence = {"id": turn.id, "sender_id": turn.sender_id, "sender_name": name,
                "role": turn.role, "text": text, "timestamp": turn.timestamp}
    return RecallHit(memory_id=0, content=text, atom_type="原话", score=score, created_at=turn.timestamp,
                     evidence_ids=[turn.id], evidence=[evidence],
                     metadata={"source": "raw_evidence", "direct_lookup": request.explicit})


def is_raw(hit):
    return hit.memory_id == 0 and hit.metadata.get("source") == "raw_evidence"


def format_line(hit):
    ev = hit.evidence[0]
    when = datetime.fromtimestamp(ev["timestamp"], _LOCAL).strftime("%Y-%m-%d %H:%M")
    name = "机器人自身发言" if ev["role"] == "assistant" else ev["sender_name"] or ev["sender_id"]
    return f"- [{when}] 原话[{name}]:「{' '.join(ev['text'].split())}」 [ev:{ev['id']}]"


def _duplicates(hits, turn):
    for hit in hits:
        if turn.id in hit.evidence_ids:
            return True
        for ev in hit.evidence:
            text = ev.get("text", "")
            if (ev.get("sender_id") == turn.sender_id and has_negation_polarity(text) == has_negation_polarity(turn.text)
                    and is_near_duplicate(text, turn.text)):
                return True
    return False


def _rank(candidates, request, sender, minimum, *, model=""):
    if not request.topic:
        return [(turn, 1.0) for turn, _ in candidates]
    topic = _FILLER.sub(" ", request.topic)
    terms = {t for t in tokenize(topic) if len(t) >= 2}
    if not terms:
        return []
    ranked = []
    best = sorted({turn.text: score for turn, score in candidates if score}.values(), reverse=True)
    margin = best[0] - best[1] if len(best) > 1 else None
    # Cosine scores vary across encoders. Only relax the same-speaker cutoff when
    # Qwen has enough distinct alternatives and a clear winner on a non-template query.
    own_floor = 0.58
    if model == "qwen3.7-text-embedding-flash" and len(best) >= 4 and margin is not None:
        own_floor = 0.50 if margin >= 0.08 else 0.52
    for turn, sim in candidates:
        low = _FILLER.sub(" ", turn.text).casefold()
        matched = [t for t in terms if t in low]
        # Shared openings often identify a sentence pattern rather than a
        # topic. A match confined to that prefix needs independent support.
        prefix = 0
        for a, b in zip(request.topic, turn.text, strict=False):
            if a != b:
                break
            prefix += 1
        template = (prefix >= 3 and min(len(request.topic), len(turn.text)) - prefix >= 2
                    and not any(token in turn.text[prefix:] for token in matched))
        exact = (any(len(token) >= 3 for token in matched) or len(matched) >= 2
                 or (bool(matched) and len(terms) <= 1)) and not template
        if not exact:
            # Dense-only matches need a clear margin over the next distinct
            # utterance. Generic small talk must not pull up a random episode.
            floor = max(minimum, own_floor if turn.sender_id == sender and not template else 0.70)
            if not best or sim < floor or sim < best[0] or (margin is not None and margin < 0.05):
                continue
        lexical = len(matched) / max(1, len(terms))
        ranked.append((turn, max(sim, 0.6 + 0.3 * lexical if exact else 0.0)))
    return sorted(ranked, key=lambda item: (item[1], item[0].timestamp, item[0].id), reverse=True)


def _outdated(store, umo, persona, *, historical=False):
    """An old plan remains quotable by date, but must not become a current fact again."""
    rows = store.fetchall(f"""
        WITH disputed(id) AS (
            SELECT CAST(target_id AS INTEGER) FROM review_queue WHERE {CONFLICT_FILTER} AND umo=? AND persona_id=?
            UNION SELECT {NEW_MEMORY_ID} FROM review_queue WHERE {CONFLICT_FILTER} AND umo=? AND persona_id=?
            UNION SELECT {NEW_MEMORY_ID} FROM review_queue WHERE NOT ? AND domain='memory' AND kind='memory_conflict'
                AND status IN ('rejected','rolled_back') AND umo=? AND persona_id=?
        )
        SELECT DISTINCT e.value AS eid FROM memories m,
            json_each(CASE WHEN json_valid(m.evidence_ids_json) THEN m.evidence_ids_json ELSE '[]' END) e
        WHERE m.umo=? AND m.persona_id=? AND e.type='integer' AND (
            m.status IN ('pending','rejected','rolled_back','needs_review') OR m.id IN disputed OR
            (NOT ? AND (m.status='superseded' OR
                        (m.atom_type='planned' AND m.created_at + m.ttl_days * 86400 <= ?))))
    """, (umo, persona, umo, persona, historical, umo, persona, umo, persona, historical, time.time()))
    return {r["eid"] for r in rows}


def retrieve(service, umo, persona, request, sender, query, trigger_id, vector, summaries, limit):
    """Runs on the DB executor. Never mingle evidence IDs with memory IDs."""
    if not requester_allowed(service, umo, sender):
        return []
    if not request.explicit and not has_substantive_signal([{"text": query, "sender_id": sender}]):
        return []
    cfg = service.config
    echo = float(cfg.get("recent_echo_suppress_seconds", 1800) or 0)
    now = time.time()
    subject = self_lookup_topic(query).casefold()
    store = service.store
    outdated = _outdated(store, umo, persona, historical=request.explicit and request.start > 0)

    def allowed(turn):
        if turn.id in outdated:
            return False
        if turn.sender_id == sender:
            if trigger_id and turn.message_id == trigger_id:
                return False
            if message_body(turn.text, turn.metadata.get("mentioned_ids")) == query.strip() and now - turn.timestamp < max(60, echo):
                return False
        if turn.persona_id != persona or turn.umo != umo or not _safe_quote(turn, request.role):
            return False
        if subject and subject not in turn.text.casefold():
            return False
        if not request.explicit:
            if not has_substantive_signal([turn]) or _duplicates(summaries, turn):
                return False
            if now - turn.timestamp < echo:
                coverage, jaccard, echoed = query_overlap_ratio(query, turn.text)
                if echoed or (coverage >= 0.65 and jaccard >= 0.22):
                    return False
        return source_allowed(service.handle.hub, cfg, turn, store=store)

    pool = {}
    if vector and request.topic:
        space = raw_space(vector, str(cfg.get("embedding_provider_id") or "").strip())
        try:
            matches = raw_index.search(store, umo, persona, vector, space, 12, allowed=allowed, distinct_text=True,
                                       sender_id=request.sender, start=request.start, end=request.end)
            pool.update((turn.id, (turn, score)) for turn, score in matches)
        except (ValueError, RuntimeError) as exc:
            logger.debug("Raw vector lookup unavailable (%s), using lexical matches", type(exc).__name__)
    for turn in _lexical(store, umo, persona, request, str(cfg.get("tokenizer", "builtin")), max(36, limit * 4)):
        if turn.id not in pool and allowed(turn):
            pool[turn.id] = (turn, 0.0)
    minimum = float(cfg.get("recall_engine_min_similarity_for_retrieval") or 0.0)
    result = []
    signature = getattr(vector, "space", None)
    model = signature[1] if signature else ""
    for turn, score in _rank(pool.values(), request, sender, minimum, model=model):
        if _duplicates(result, turn):
            continue
        result.append(_as_hit(turn, request, score, query))
        if len(result) >= limit:
            break
    return result


def visible_hits(service, umo, persona, hits, *, trigger_id="", sender=""):
    """Apply one batched live check to originals and summaries derived from them."""
    hits = graded_hits(service, hits)
    ids = {eid for hit in hits for eid in hit.evidence_ids}
    if not ids:
        return hits
    where, args = raw_index.visible_sql(umo)
    marks = ",".join("?" for _ in ids)
    rows = service.store.fetchall(f"SELECT e.* FROM evidence e WHERE {where} AND e.persona_id=? AND e.id IN ({marks})",
                                   [*args, persona, *ids])
    permitted = set()
    for row in rows:
        turn = service.store._row_to_evidence(row)
        if trigger_id and sender == turn.sender_id and trigger_id == turn.message_id:
            continue
        if source_allowed(service.handle.hub, service.config, turn, store=service.store):
            permitted.add(turn.id)
    return [hit for hit in hits if permitted.issuperset(hit.evidence_ids)]


def revalidate(service, umo, persona, sender, hits, revision):
    """Recheck mutable source policies after awaits, including tool side work."""
    if not requester_allowed(service, umo, sender) or service.store.get_privacy_revision(umo) != revision:
        return False
    return len(visible_hits(service, umo, persona, hits)) == len(hits)


async def originals(service, umo, persona, request, sender, query, trigger, vector, summaries, limit, revision):
    def read():
        hits = retrieve(service, umo, persona, request, sender, query, trigger, vector, summaries, limit)
        return hits if hits and revalidate(service, umo, persona, sender, hits, revision) else []

    return await service.store.arun(read)


async def direct(service, umo, persona, request, sender, query, trigger, limit, revision, use_vector):
    """Try a local lookup first. Only embed an unresolved topic, not the speaker or the date."""
    hits = await originals(service, umo, persona, request, sender, query, trigger, None, [], limit, revision)
    enabled = service.config.get("enable_vectors", True) if use_vector is None else use_vector
    if hits or not request.topic or not enabled or not requester_allowed(service, umo, sender):
        return hits
    vector = await service._query_embedding(request.topic, umo)
    if not vector:
        return []
    return await originals(service, umo, persona, request, sender, query, trigger, vector, [], limit, revision)
