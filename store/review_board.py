"""Bounded, metadata-only review projections and reversible administrative actions."""

import hashlib
import json
import re
import secrets
import time
import unicodedata
from collections import OrderedDict

from ..defaults import CHRONICLE_EVENT_KINDS, CHRONICLE_RISK_WORDS, CULTURE_KINDS, PERSONA_REDLINE_POLICY
from ..models import ReviewItem
from ..services.speaker_recall import is_group_umo
from . import chronicle_sources
from .learning_signals import LearningVisibility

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
    conn.create_function("review_normalized", 1, _normalized, deterministic=True)
    # Keep the on-disk index usable by stock SQLite, offline migrations and older plugin versions.
    # Foreign inserts have a NULL key and are checked directly until the next backfill.
    for table, key, column, predicate in (
        ("review_queue", KEY, "payload_json", "kind='learning_trait'"),
        ("learning_traits", "trait_key", "trait_key", "member_id=''"),
    ):
        if "review_key" not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN review_key TEXT")
        conn.execute(f"""UPDATE {table} SET review_key=review_normalized({key})
                         WHERE review_key IS NULL AND {predicate}""")
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS invalidate_{table}_key AFTER UPDATE OF {column} ON {table}
                         BEGIN UPDATE {table} SET review_key=NULL WHERE id=NEW.id; END""")
        conn.execute(f"""CREATE TEMP TRIGGER IF NOT EXISTS index_{table}_key AFTER INSERT ON main.{table}
                         WHEN NEW.{predicate} BEGIN UPDATE {table} SET review_key=review_normalized({key})
                         WHERE id=NEW.id; END""")
    conn.execute(f"""CREATE INDEX IF NOT EXISTS idx_review_local_key ON review_queue(umo,persona_id,{CATEGORY},review_key,{VALUE})
        WHERE kind='learning_trait' AND status='pending'""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_trait_local_key ON learning_traits(umo,persona_id,category,review_key)
        WHERE member_id=''""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_review_board ON review_queue(umo,status,domain,id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_review_status_page ON review_queue(status,created_at DESC,id DESC)")
    conn.execute(f"""CREATE INDEX IF NOT EXISTS idx_review_trait_key
        ON review_queue(umo,persona_id,{KEY},{CATEGORY},{VALUE}) WHERE kind='learning_trait' AND status='pending'""")


def _scope(q):
    umo = str(q.get("umo") or "").strip()
    if not is_group_umo(umo) or not all(part.strip() for part in umo.split(":", 2)):
        raise ValueError("请先选择一个群")
    return umo


def _normalized(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(text or "")).casefold())[:96]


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
            or set(p) - {"category", "member_id", "value", "trait_key", "evidence_ids", "persona_id", "umo", "source_digest"}):
        return True
    if not visibility.available(item.umo, item.persona_id, item.evidence_ids, payload=p):
        return True
    if structural_only:
        return False
    return item.id in _conflicts(store, [item])


def _conflicts(store, items):
    """Look up the exact page keys, checking unindexed edits from other connections too."""
    keys = [(i.id, i.umo, i.persona_id, i.payload.get("category"), _normalized(_key(i)), i.payload.get("value"))
            for i in items if isinstance(i.payload, dict) and i.kind == "learning_trait"]
    if not keys:
        return set()
    clauses = []
    for table, category, key, predicate in (
        ("learning_traits", "category", "trait_key", "member_id=''"),
        ("review_queue", CATEGORY, KEY, f"kind='learning_trait' AND status='pending' AND {VALUE} IS NOT proposed"),
    ):
        for guard in ("review_key=k", f"review_key IS NULL AND review_normalized({key})=k"):
            clauses.append(f"""EXISTS (SELECT 1 FROM {table} WHERE {predicate}
                    AND umo=room AND persona_id=pid AND {category}=cat AND {guard})""")
    rows = store.fetchall(f"""WITH requested(rid,room,pid,cat,k,proposed) AS (
            SELECT json_extract(value,'$[0]'), json_extract(value,'$[1]'), json_extract(value,'$[2]'),
                   json_extract(value,'$[3]'), json_extract(value,'$[4]'), json_extract(value,'$[5]') FROM json_each(?))
        SELECT rid FROM requested WHERE {" OR ".join(clauses)}""", (store.dumps_json(keys),))
    return {row["rid"] for row in rows}


def _risky_text(*parts):
    text = unicodedata.normalize("NFKC", "\n".join(parts))
    return bool(RISK.search(text)) or any(word in text for word in CHRONICLE_RISK_WORDS)


def _event_digest(repo, item, authors):
    p = item.payload
    if (item.reason != "requires_multi_source_or_human_review" or item.before != {"status": "pending"}
            or p.get("kind") not in CHRONICLE_EVENT_KINDS or p["kind"] in ("dispute", "discipline")
            or p.get("positive") is not True or not p.get("title") or not p.get("detail")
            or _risky_text(p["title"], p["detail"]) or not p.get("participants")):
        return None
    # submit_event fills participants from the cited authors by default. A third-party
    # attribution needs its own review, even if the referenced member is visible.
    for participant in p["participants"]:
        if (not isinstance(participant, dict) or set(participant) != {"uid", "role"}
                or participant["uid"] not in authors or participant["role"] not in (1, 2, 3)):
            return None
    row = repo.store.fetchone("SELECT * FROM chronicle_events WHERE id=? AND umo=?", (p["id"], item.umo))
    if not row or repo.is_hidden(item.umo, "event", item.target_id) or repo._row_to_event(row).to_dict() != p:
        return None
    return row["source_digest"]


def _culture_digest(repo, item):
    p, before = item.payload, item.before
    if (item.reason != "needs_independent_corroboration" or p.get("kind") not in CULTURE_KINDS
            or p["kind"] == "nickname" or p.get("origin") is not None or p.get("subjects") != []
            or p.get("timeline") != [] or not p.get("name") or not p.get("meaning")
            or not isinstance(p.get("aliases"), list) or p.get("independent_count") != 1
            or _risky_text(p["name"], p["meaning"], p.get("usage"), *p["aliases"])):
        return None
    # Only a new, unmodified entry qualifies. Revisions, quarantines and legacy
    # snapshots have separate single-item checks in culture_reviews.decide.
    if (not isinstance(before, dict) or type(before.get("culture_version")) is not int
            or before["culture_version"] != 1 or before.get("base") != p
            or repo.is_hidden(item.umo, "culture", item.target_id) or repo.store.fetchone(
                "SELECT 1 FROM chronicle_culture_guard WHERE culture_id=? AND quarantined=1", (p["id"],))):
        return None
    current = repo.get_culture(p["id"])
    return before.get("source_digest") if current and current.to_dict() == p else None


def _chronicle_manual(repo, item):
    p = item.payload
    if (repo is None or item.status != "pending" or item.kind not in ("chronicle_event", "chronicle_culture")
            or not isinstance(p, dict) or p.get("status") != "pending" or p.get("risk") is not False
            or p.get("umo") != item.umo or type(p.get("id")) is not int or not 0 < p["id"] < 2**63
            or str(p["id"]) != item.target_id or not 0 < len(item.evidence_ids) <= 64
            or p.get("evidence_ids") != item.evidence_ids or _risky_text(item.title, item.reason)):
        return True
    if repo.store.fetchone("""SELECT 1 FROM review_queue WHERE kind=? AND status='pending'
            AND umo=? AND target_id=? AND id!=?""", (item.kind, item.umo, item.target_id, item.id)):
        return True
    try:
        ids = chronicle_sources.citations(p["evidence_ids"])
        turns = repo.store.get_evidence_by_ids(item.umo, ids)
        if len(turns) != len(ids) or any(t.role != "user" or not t.sender_id.strip() or not t.text.strip()
                                        or _risky_text(t.text) for t in turns):
            return True
        if item.kind == "chronicle_event":
            expected = _event_digest(repo, item, {t.sender_id for t in turns})
        else:
            if any(t.persona_id and t.persona_id != item.persona_id for t in turns):
                return True
            expected = _culture_digest(repo, item)
        if not expected:
            return True
        # Event reviews historically omit the persona. The stored digest binds
        # each source's original persona, and checked_digest rejects mixed scopes.
        chronicle_sources.checked_digest(repo, item.umo, ids, persona=item.persona_id, expected=expected)
    except (TypeError, ValueError, OverflowError):
        return True
    return False


def manual_only(store, item, visibility=None, *, chronicle_store=None):
    if not item or not is_group_umo(item.umo):
        return True
    if item.domain != "learning":
        return item.domain != "chronicle" or _chronicle_manual(chronicle_store, item)
    return _manual(store, item, visibility or LearningVisibility(store))


def annotate_manual(store, rows, chronicle_store):
    """Reuse the paginated rows and check competing meanings once for the whole page."""
    items = [ReviewItem(**row) for row in rows]
    visibility = LearningVisibility(store)
    visibility.prefetch({i for item in items if item.kind == "learning_trait"
                         and len(item.evidence_ids) <= 64 for i in item.evidence_ids})
    eligible = []
    for row, item in zip(rows, items, strict=True):
        if item.domain == "learning":
            row["manual_only"] = _manual(store, item, visibility, structural_only=True)
            if not row["manual_only"]:
                eligible.append(item)
        else:
            row["manual_only"] = manual_only(store, item, visibility, chronicle_store=chronicle_store)
    conflicts = _conflicts(store, eligible)
    for row in rows:
        if row["id"] in conflicts:
            row["manual_only"] = True


def inspect(store, scope, rid):
    item = store.get_review(rid)
    if (not is_group_umo(scope) or not item or item.umo != scope or item.domain != "learning"
            or item.status != "pending"):
        return {"items": [], "total": 0}
    visibility = LearningVisibility(store)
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


def require_batch(store, rid, visibility=None, *, chronicle_store=None):
    if manual_only(store, store.get_review(rid), visibility, chronicle_store=chronicle_store):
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
    if item.kind == "learning_trait" and isinstance(item.payload, dict) and item.payload.get("category") in ("slang", "expression_style"):
        if not visibility.available(item.umo, item.persona_id, ids, payload=item.payload):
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
    if ranked:
        from .review_priority import rank

        ordered, singles, summary = rank(store, umo, persona, now, day)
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
    visibility = LearningVisibility(store)
    items = [store._row_to_review(row) for row in rows[:WINDOW]]
    visibility.prefetch({i for item in items if len(item.evidence_ids) <= 64 for i in item.evidence_ids})
    if not ranked:
        singles = _conflicts(store, items)
    groups = []
    for item in items:
        p = item.payload if isinstance(item.payload, dict) else {}
        key = _normalized(_key(item)) if p else ""
        category = p.get("category")
        label = category if category in ("slang", "expression_style", "preference", "typing_habit",
                                          "relationship", "impression") else "other"
        manual = item.id in singles or _manual(store, item, visibility, structural_only=True)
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
            visibility = LearningVisibility(self.store)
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
