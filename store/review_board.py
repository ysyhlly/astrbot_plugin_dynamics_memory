"""Bounded, metadata-only review projections and reversible administrative actions."""

import hashlib
import json
import re
import secrets
import time
import unicodedata
from collections import OrderedDict

from ..defaults import PERSONA_REDLINE_POLICY
from ..services.feedback_quality import FeedbackVisibility
from ..services.speaker_recall import is_group_umo

WINDOW = 120
AGE = 30 * 86400
RISK = re.compile(r"隐私|冲突|敏感|私聊|手机号|住址|邮箱|身份证|电话|privacy|private|conflict|sensitive|"
                  r"risk|secret|https?://|@|\d{6,}", re.I)
KEY = "CASE WHEN json_valid(payload_json) THEN json_extract(payload_json,'$.trait_key') END"
CATEGORY = KEY.replace("$.trait_key", "$.category")
VALUE = KEY.replace("$.trait_key", "$.value")


def install(conn):
    from . import learning_signals
    learning_signals.install(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_review_board ON review_queue(umo,status,domain,id)")
    conn.execute(f"""CREATE INDEX IF NOT EXISTS idx_review_trait_key
        ON review_queue(umo,persona_id,{KEY},{CATEGORY},{VALUE}) WHERE kind='learning_trait' AND status='pending'""")


def _scope(q):
    umo = str(q.get("umo") or "").strip()
    if not is_group_umo(umo) or not all(part.strip() for part in umo.split(":", 2)):
        raise ValueError("请先选择一个群")
    return umo


def _normalized(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())[:96]


def _key(item):
    p = item.payload
    return str(p.get("trait_key") or p.get("lesson_key") or "")


def _manual(store, item, visibility, *, structural_only=False):
    p = item.payload
    if (item.domain != "learning" or item.kind != "learning_trait" or not is_group_umo(item.umo)
            or not isinstance(p, dict) or item.before or item.target_id or p.get("member_id")
            or p.get("category") not in ("slang", "expression_style") or not isinstance(p.get("value"), dict)
            or not isinstance(p.get("trait_key"), str) or not _normalized(_key(item))
            or not p["value"] or not item.evidence_ids or len(item.evidence_ids) > 64
            or p.get("evidence_ids", item.evidence_ids) != item.evidence_ids
            or p.get("persona_id", item.persona_id) != item.persona_id or p.get("umo", item.umo) != item.umo
            or RISK.search(item.title + item.reason.replace(PERSONA_REDLINE_POLICY, "")
                           + json.dumps(p["value"], ensure_ascii=False) + _key(item))
            or set(p) - {"category", "member_id", "value", "trait_key", "evidence_ids", "persona_id", "umo"}):
        return True
    if not visibility.evidence(item.umo, item.persona_id, set(item.evidence_ids)):
        return True
    if structural_only:
        return False
    if _normalized_conflict(store, item, visibility):
        return True
    if store.fetchone("""SELECT 1 FROM learning_traits WHERE umo=? AND persona_id=? AND member_id=''
                         AND category=? AND trait_key=?""", (item.umo, item.persona_id, p["category"], _key(item))):
        return True
    # An existing competing meaning is a human decision even across cursor windows.
    # Indexed extremes detect differing values even with thousands of equal proposals.
    for order in ("ASC", "DESC"):
        row = store.fetchone(f"""SELECT payload_json FROM review_queue WHERE kind='learning_trait'
            AND status='pending' AND umo=? AND persona_id=? AND {KEY}=? AND {CATEGORY}=?
            ORDER BY {VALUE} {order} LIMIT 1""", (item.umo, item.persona_id, _key(item), p["category"]))
        if row and json.loads(row["payload_json"]).get("value") != p["value"]:
            return True
    return False


def _normalized_conflict(store, item, visibility):
    """Use the same normalized boundary for individual actions as for daily ranking."""
    cache = getattr(visibility, "review_conflicts", None)
    if cache is None:
        cache = visibility.review_conflicts = {}
    room = item.umo
    if room not in cache:
        conflicts = {(r["persona_id"], r["category"], _normalized(r["trait_key"])) for r in store.fetchall(
            "SELECT persona_id,category,trait_key FROM learning_traits WHERE umo=? AND member_id=''", (room,)
        )}
        values = {}
        for row in store.fetchall(f"""SELECT persona_id,{CATEGORY} AS category,{KEY} AS key,{VALUE} AS value
            FROM review_queue WHERE umo=? AND status='pending' AND kind='learning_trait'""", (room,)):
            scope = row["persona_id"], row["category"], _normalized(str(row["key"] or ""))
            if values.setdefault(scope, row["value"]) != row["value"]:
                conflicts.add(scope)
        cache[room] = conflicts
    return (item.persona_id, item.payload["category"], _normalized(_key(item))) in cache[room]


def manual_only(store, item, visibility=None):
    if not item or not is_group_umo(item.umo):
        return True
    visibility = visibility or FeedbackVisibility(store)
    if item.domain != "learning":
        return (item.domain != "chronicle" or item.kind not in ("chronicle_event", "chronicle_culture")
                or bool(RISK.search(item.title + item.reason + json.dumps(item.payload, ensure_ascii=False)))
                or not _visible(item, visibility))
    return _manual(store, item, visibility)


def inspect(store, scope, rid):
    item = store.get_review(rid)
    if (not is_group_umo(scope) or not item or item.umo != scope or item.domain != "learning"
            or item.status != "pending"):
        return {"items": [], "total": 0}
    visibility = FeedbackVisibility(store)
    if (not isinstance(item.payload, dict) or ((item.evidence_ids or item.kind != "expression_lesson")
            and not _visible(item, visibility))
            or item.payload.get("umo") not in (None, "", scope)
            or item.payload.get("persona_id", item.persona_id) != item.persona_id
            or item.payload.get("member_id") in visibility.hidden(scope)):
        raise ValueError("证据不可用，请在原队列核查")
    if item.kind == "expression_lesson":
        from ..services.feedback_lineage import FeedbackLineage, source_ids
        ids = source_ids(item.payload.get("source_feedback_ids"))
        lineage = FeedbackLineage(store)
        for fid in ids:
            case = store.feedback.get_feedback(fid)
            if (not case or case.umo != scope or case.rl_excluded or case.persona_id not in ("", item.persona_id)
                    or not lineage.case(case, persona_id=item.persona_id)):
                raise ValueError("策略来源不可用")
        if not ids:
            raise ValueError("策略缺少来源")
    elif item.kind != "learning_trait":
        raise ValueError("证据不可用，请在原队列核查")
    return {"items": [dict(item.to_dict(), manual_only=True)], "total": 1}


def require_batch(store, rid, visibility=None):
    if manual_only(store, store.get_review(rid), visibility):
        raise ValueError("请单条人工审核")


def _similar(left, right):
    if left == right:
        return True
    if min(len(left), len(right)) < 4:
        return False
    a, b = ({s[i:i + 2] for i in range(len(s) - 1)} for s in (left, right))
    return len(a & b) >= .75 * len(a | b)


def _visible(item, visibility):
    ids = set(item.evidence_ids)
    if len(ids) > 64 or not visibility.evidence(item.umo, item.persona_id, ids):
        return set()
    return ids


def board(store, q):
    umo = _scope(q)
    mode = str(q.get("mode") or "pending")
    if mode not in ("pending", "expired", "archived"):
        raise ValueError("Invalid mode")
    status = "archived" if mode == "archived" else "pending"
    now = time.time()
    day = int((now + 28800) // 86400)
    cursor = int(q.get("cursor") or 0)
    if not 0 <= cursor < 2**63:
        raise ValueError("无效的工作台游标")
    persona = str(q["persona_id"]) if "persona_id" in q else None
    summary = {"daily": []}
    singles = set()
    ranked = mode == "pending" and q.get("order", "priority") == "priority"
    if mode == "pending":
        from .review_priority import rank

        ordered, singles, summary = rank(store, umo, persona, now, day)
    if ranked:
        if cursor and cursor not in ordered:
            raise ValueError("审核队列已变化，请刷新首页")
        start = ordered.index(cursor) + 1 if cursor else 0
        ids = ordered[start:start + WINDOW + 1]
        ph = ",".join("?" for _ in ids)
        lookup = {r["id"]: r for r in store.fetchall(
            f"SELECT * FROM review_queue WHERE umo=? AND status='pending' AND id IN ({ph})", (umo, *ids)
        )} if ids else {}
        rows = [lookup[i] for i in ids if i in lookup]
    else:
        condition = "AND created_at<=?" if mode == "expired" else ""
        args = (umo, status, cursor or (2**63 - 1)) + ((now - AGE,) if condition else ())
        if persona is not None:
            condition += " AND persona_id=?"
            args += (persona,)
        rows = store.fetchall(f"""SELECT * FROM review_queue WHERE umo=? AND status=? AND domain='learning'
            AND id<? {condition} ORDER BY id DESC LIMIT ?""", (*args, WINDOW + 1))
    visibility = FeedbackVisibility(store)
    groups = []
    for row in rows[:WINDOW]:
        item = store._row_to_review(row)
        p = item.payload if isinstance(item.payload, dict) else {}
        key = _normalized(_key(item)) if p else ""
        category = p.get("category")
        label = category if category in ("slang", "expression_style", "preference", "typing_habit",
                                          "relationship", "impression") else "other"
        manual = item.id in singles or _manual(store, item, visibility, structural_only=mode == "pending")
        scope = (item.persona_id, item.kind, category, p.get("member_id"), p.get("scope_type"), p.get("value"))
        group = next((g for g in groups if not manual and not g["manual"] and key
                      and g["scope"] == scope and _similar(key, g["key"])), None)
        if group is None:
            group = dict(scope=scope, key=key, category=label, manual=manual, ids=[], eligible=[],
                         sources=set(), ranked=[])
            groups.append(group)
        sources = _visible(item, visibility)
        group["sources"].update(sources)
        group["ranked"].append((len(sources), item.id))
        if ((mode == "archived" and item.actor == "admin:review_board") or
                (mode != "archived" and not manual and 0 < item.created_at <= now - AGE)):
            group["eligible"].append(item.id)
    for g in groups:
        g["ids"] = [rid for _, rid in sorted(g.pop("ranked"), reverse=True)]
        g["evidence"] = len(g.pop("sources"))
        del g["scope"], g["key"]
    if not ranked:
        groups.sort(key=lambda g: (-g["evidence"], -len(g["ids"]), -g["ids"][0]))
    return dict(groups=groups, **summary, cursor=rows[WINDOW - 1]["id"] if len(rows) > WINDOW else 0)


class ReviewOperations:
    """Short-lived previews live only in this plugin instance and hold no message text."""

    def __init__(self, store):
        self.store = store
        self.previews = OrderedDict()

    def change(self, q):
        umo = _scope(q)
        action = q.get("action")
        ids = q.get("ids")
        if (action not in ("archive", "restore") or not isinstance(ids, list) or not 1 <= len(ids) <= 50
                or any(type(i) is not int or not 0 < i < 2**63 for i in ids) or len(ids) != len(set(ids))):
            raise ValueError("无效的审核操作")
        now = time.time()
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            items = [self.store.get_review(i) for i in ids]
            visibility = FeedbackVisibility(self.store)
            for item in items:
                if not item or item.umo != umo or item.domain != "learning":
                    raise ValueError("审核范围已变化")
                if action == "archive":
                    if (item.status != "pending" or not 0 < item.created_at <= now - AGE
                            or _manual(self.store, item, visibility)):
                        raise ValueError("仅可归档过期且无需单独人工处理的候选")
                elif item.status != "archived" or item.actor != "admin:review_board":
                    raise ValueError("只能恢复本工作台归档的候选")
            digest = hashlib.sha256(repr((umo, action, items)).encode()).digest()
            if "token" not in q and "confirm" not in q:
                token = secrets.token_urlsafe(24)
                self.previews[token] = (now + 300, digest)
                if len(self.previews) > 128:
                    self.previews.popitem(last=False)
                return dict(token=token, ids=ids, count=len(ids), action=action)
            expires, expected = self.previews.pop(str(q.get("token")), (0, None))
            if q.get("confirm") is not True or expires <= now or expected != digest:
                raise ValueError("请重新预览并确认")
            for item in items:
                self.store.set_review_status(item.id, "archived" if action == "archive" else "pending",
                                             actor="admin:review_board")
            return dict(changed=len(items))
