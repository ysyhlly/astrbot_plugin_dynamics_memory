"""Accumulate weak proposals without changing pending or reviewed records."""

from __future__ import annotations

import json
import re
import time

from ..models import ReviewItem
from ..services.feedback_quality import FeedbackVisibility
from ..services.preference_access import contributors
from ..services.speaker_recall import is_group_umo
from . import chronicle_sources, trait_sources

DIRECT = re.compile(r"更正|纠正|改口|说错|记错|不对|不是|别再|不要|别叫|确认|确实是|意思是|就是指|请记住|叫我|改成|correction|confirm", re.I)


def install(conn):
    trait_sources.install(conn)
    # Each observation keeps its original evidence and reason. An assigned review
    # is terminal here, even after rejection, archiving or rollback.
    conn.execute("""CREATE TABLE IF NOT EXISTS learning_signals(
        id INTEGER PRIMARY KEY AUTOINCREMENT, umo TEXT NOT NULL, persona_id TEXT NOT NULL,
        category TEXT NOT NULL, trait_key TEXT NOT NULL, value_json TEXT NOT NULL,
        evidence_json TEXT NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL,
        review_id INTEGER, UNIQUE(umo, persona_id, category, trait_key, value_json, evidence_json))""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_signal_review ON learning_signals(review_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_signal_room ON learning_signals(umo,review_id,id)")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class LearningVisibility(FeedbackVisibility):
    """Cache compact versions per synchronous review scan, without retaining raw conversations."""

    def prefetch(self, ids):
        missing = [i for i in ids.difference(self._evidence) if type(i) is int and 0 < i < 2**63]
        for start in range(0, len(missing), 500):
            batch = missing[start:start + 500]
            marks = ",".join("?" for _ in batch)
            self._evidence.update(dict.fromkeys(batch))
            for row in self.store.fetchall(f"SELECT * FROM evidence WHERE id IN ({marks}) AND hidden=0", batch):
                meta = self.store.loads_json(row["metadata_json"])
                if (chronicle_sources.revoked(meta) or meta.get("social_learning_disabled")
                        or type(meta.get(trait_sources.EDIT_KEY, 0)) is not int
                        or self.hidden(row["umo"]) & contributors(row["sender_id"], meta)):
                    continue
                turn = self.store._row_to_evidence(row)
                row["digest"] = trait_sources.snapshot([turn])[str(turn.id)]
                row["edited"] = meta.get(trait_sources.EDIT_KEY, 0)
                del row["text"], row["metadata_json"]
                self._evidence[turn.id] = row

    def available(self, room, persona, ids, *, observed_at=None, payload=None):
        if not ids or not self.evidence(room, persona, set(ids)):
            return False
        rows = [self._evidence[i] for i in ids]
        if any(r["role"] != "user" or not r["sender_id"].strip() for r in rows):
            return False
        if payload is not None and "source_digest" in payload:
            return payload["source_digest"] == {str(r["id"]): r["digest"] for r in rows}
        return all(r["edited"] <= (observed_at or 0) * 1_000_000_000 for r in rows)


def enqueue_trait(store, trait, *, reason, sources=None):
    if sources is None:
        sources = trait_sources.check_sources(
            store, trait.umo, trait.persona_id, trait.member_id, trait.evidence_ids, category=trait.category,
        )
    review = store.enqueue_review(ReviewItem(
        umo=trait.umo, persona_id=trait.persona_id, domain="learning", kind="learning_trait",
        title=f"[{trait.category}] {trait.trait_key}", reason=reason, evidence_ids=trait.evidence_ids,
        payload={
            "category": trait.category, "member_id": trait.member_id, "trait_key": trait.trait_key,
            "value": trait.value, "evidence_ids": trait.evidence_ids, "source_digest": sources,
        },
    ))
    return {"status": "pending_review", "review": review.to_dict()}


def _enqueue(store, rows, *, individual=False):
    from ..services.learning import compute_member_balanced_stats

    ref = rows[0]
    room, persona = ref["umo"], ref["persona_id"]
    ids = sorted({i for r in rows for i in json.loads(r["evidence_json"])})
    # An aggregate can contain observations made before and after different edits.
    visibility = LearningVisibility(store)
    visibility.prefetch(set(ids))
    if any(not visibility.available(room, persona, json.loads(r["evidence_json"]), observed_at=r["created_at"])
           for r in rows):
        raise ValueError("学习候选来源不可用或已变更，请重新提取")
    turns = store.get_evidence_by_ids(room, ids)
    value = json.loads(ref["value_json"])
    if ref["category"] == "expression_style":
        value["statistics"] = compute_member_balanced_stats(turns)
    payload = dict(category=ref["category"], trait_key=ref["trait_key"], member_id="", value=value, evidence_ids=ids)
    payload["source_digest"] = trait_sources.snapshot(turns)
    if individual:
        payload["individual_review"] = True
    review = store.enqueue_review(ReviewItem(
        umo=room, persona_id=persona, domain="learning", kind="learning_trait",
        title=f"[{ref['category']}] {ref['trait_key']}", payload=payload, evidence_ids=ids,
        reason=rows[-1]["reason"] or "群内学习候选，需核查证据",
    ))
    for row in rows:
        store.execute("UPDATE learning_signals SET review_id=? WHERE id=? AND review_id IS NULL", (review.id, row["id"]))
    return review


def collect(store, trait, reason):
    from .review_board import CATEGORY, KEY, RISK

    room, persona = trait.umo, trait.persona_id
    if not is_group_umo(room) or not all(part.strip() for part in room.split(":", 2)):
        raise ValueError("需要完整的群会话")
    value = dict(trait.value)
    if trait.category == "expression_style":
        value.pop("statistics", None)
    ids = sorted(set(trait.evidence_ids))
    scope = room, persona, trait.category, trait.trait_key
    key = (*scope, _canonical(value), _canonical(ids))
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        visibility = LearningVisibility(store)
        observed_at = time.time()
        if not visibility.available(room, persona, ids, observed_at=observed_at):
            raise ValueError("学习候选来源不可用或已变更，请重新提取")
        turns = store.get_evidence_by_ids(room, ids)
        # A re-extraction after an edit can refresh only an unsubmitted observation.
        # A prior approval, rejection, or pending review remains terminal for this key.
        last_edit = max(t.metadata.get(trait_sources.EDIT_KEY, 0) for t in turns)
        inserted = conn.execute("""INSERT INTO learning_signals
            (umo,persona_id,category,trait_key,value_json,evidence_json,reason,created_at)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(umo,persona_id,category,trait_key,value_json,evidence_json)
            DO UPDATE SET reason=excluded.reason,created_at=excluded.created_at
            WHERE review_id IS NULL AND created_at*1000000000<?""", (*key, reason, observed_at, last_edit))
        if not inserted.rowcount:
            return {"status": "duplicate"}
        rows = store.fetchall("""SELECT * FROM learning_signals WHERE umo=? AND persona_id=?
            AND category=? AND trait_key=? AND review_id IS NULL ORDER BY created_at,id""", scope)
        visibility.prefetch({i for row in rows for i in json.loads(row["evidence_json"])})
        rows = [r for r in rows if visibility.available(room, persona, json.loads(r["evidence_json"]),
                                                       observed_at=r["created_at"])]
        # On re-extraction the current observation may have an older row ID.
        current = next(r for r in rows if r["value_json"] == key[4] and r["evidence_json"] == key[5])
        text = reason + _canonical({k: v for k, v in value.items() if k != "applicability"})
        risk = bool(RISK.search(trait.trait_key + text) or DIRECT.search(text)
                    or any(DIRECT.search(t.text) or RISK.search(t.text) for t in turns))
        old = store.fetchone("""SELECT 1 FROM learning_traits WHERE umo=? AND persona_id=? AND category=?
            AND trait_key=? AND member_id=''""", scope)
        pending = store.fetchall(f"""SELECT payload_json FROM review_queue WHERE umo=? AND persona_id=?
            AND kind='learning_trait' AND status='pending' AND {CATEGORY}=? AND {KEY}=?""", scope)
        conflict = any(r["value_json"] != key[4] for r in rows)
        for row in pending:
            other = json.loads(row["payload_json"]).get("value")
            if trait.category == "expression_style" and isinstance(other, dict):
                other.pop("statistics", None)
            conflict |= _canonical(other) != key[4]
        if conflict or risk or old:
            # Never merge a correction into the proposition it may contradict.
            review = _enqueue(store, [current], individual=True)
            count = 1
            if conflict:
                for previous in rows:
                    if previous is current:
                        continue
                    _enqueue(store, [previous], individual=True)
                    count += 1
            return {"status": "pending_review", "review": review.to_dict(), "queued": count}
        combined = {i for row in rows for i in json.loads(row["evidence_json"])}
        if len(combined) < 2:
            return {"status": "accumulating", "signal_id": current["id"]}
        review = _enqueue(store, rows)
        return {"status": "pending_review", "review": review.to_dict()}


def validate_review(store, item):
    payload = item.payload
    refs = payload.get("evidence_ids", item.evidence_ids)
    if (refs != item.evidence_ids or payload.get("umo", item.umo) != item.umo
            or payload.get("persona_id", item.persona_id) != item.persona_id):
        raise ValueError("学习提案与原始证据不一致")
    expected = payload.get("source_digest")
    if "source_digest" in payload and not isinstance(expected, dict):
        raise ValueError("学习提案缺少有效的证据版本")
    trait_sources.check_sources(store, item.umo, item.persona_id, payload.get("member_id", ""), refs,
                                expected=expected, category=payload.get("category"), legacy=expected is None)
    rows = store.fetchall("SELECT * FROM learning_signals WHERE review_id=?", (item.id,))
    if not rows:
        return
    refs = sorted({i for r in rows for i in json.loads(r["evidence_json"])})
    value = dict(payload["value"])
    if payload["category"] == "expression_style":
        value.pop("statistics", None)
    if (payload.get("member_id") or payload.get("evidence_ids") != refs or item.evidence_ids != refs
            or any(r["umo"] != item.umo or r["persona_id"] != item.persona_id
                   or r["category"] != payload["category"] or r["trait_key"] != payload["trait_key"]
                   or r["value_json"] != _canonical(value) for r in rows)):
        raise ValueError("聚合候选与证据不一致")
    if not LearningVisibility(store).available(item.umo, item.persona_id, refs, payload=payload):
        raise ValueError("学习候选来源已失效")


def status(store, q):
    from .review_board import _scope

    room = _scope(q)
    cursor = int(q.get("cursor") or 0)
    if not 0 <= cursor < 2**63:
        raise ValueError("无效游标")
    now = time.time()
    where = "umo=?"
    params = [room]
    if "persona_id" in q:
        where += " AND persona_id=?"
        params.append(str(q["persona_id"]))
    stats = store.fetchone(f"""SELECT COUNT(*) AS incoming,COUNT(DISTINCT review_id) AS submitted
        FROM learning_signals WHERE {where} AND created_at>=?""", (*params, now - 7 * 86400))
    waiting = store.fetchone(f"""SELECT count(*) AS waiting,min(created_at) AS oldest
        FROM learning_signals WHERE {where} AND review_id IS NULL""", params)
    rows = store.fetchall(f"""SELECT id,persona_id,category,evidence_json,created_at FROM learning_signals
        WHERE {where} AND review_id IS NULL AND id>? ORDER BY id LIMIT 51""", (*params, cursor))
    items = []
    visibility = LearningVisibility(store)
    visibility.prefetch({i for row in rows[:50] for i in json.loads(row["evidence_json"])})
    for r in rows[:50]:
        ids = json.loads(r["evidence_json"])
        available = visibility.available(room, r["persona_id"], ids, observed_at=r["created_at"])
        items.append(dict(id=r["id"], persona_id=r["persona_id"], category=r["category"], available=available,
                          evidence=len(ids) if available else 0, created_at=r["created_at"]))
    return dict(**stats, **waiting, items=items, cursor=items[-1]["id"] if len(rows) > 50 else 0)


def submit(store, q):
    """Explicitly put a singleton before a reviewer. No approval or source substitution."""
    from .review_board import _scope

    room = _scope(q)
    sid = q.get("signal_id")
    if q.get("confirm") is not True or type(sid) is not int or not 0 < sid < 2**63:
        raise ValueError("请确认单条提审")
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        row = store.fetchone("""SELECT * FROM learning_signals WHERE id=? AND umo=? AND persona_id=?
                              AND review_id IS NULL""", (sid, room, q.get("persona_id")))
        if not row:
            raise ValueError("候选范围或审核状态已变化")
        return {"review_id": _enqueue(store, [row], individual=True).id}
