"""Evidence grades for lean extraction. Confidence and repetition by the model are not evidence."""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone

from chat_dynamics.sdk.followup import matches_topic

from ..models import EvidenceTurn, MemoryRecord, compute_ttl
from ..store.memory_conflicts import memory_revision, source_digest
from ..store.raw_index import current
from ..store.schema import CONFLICT_FILTER, NEW_MEMORY_ID
from ..store.trait_sources import snapshot
from .cue_context import _hour, event_window
from .runtime_helpers import message_body

_LOCAL = timezone(timedelta(hours=8))
_UNCERTAIN = re.compile(
    r"[?？「『“\"]|听说|据说|转述|开玩笑|假如|如果|可能|也许|大概|不确定|没决定|要不要|是不是|会不会|说不定|"
    r"(?:吗|呢|么|吧)[呀啊。！! ]*$|(?:朋友|同事|室友|同学|别人|他|她)说|^\w{1,12}说[,，:： ]"
)
_PREF_VERB = re.compile(r"不喜欢|不爱|讨厌|喜欢|偏爱|偏好|爱吃|爱喝|爱玩|爱看")
_PREF = re.compile(
    r"(?:我|本人|俺)(?P<modifier>(?:一直都?|一向|向来|长期|平时|从来|从小|现在|已经|还是|非常|很|特别|真|太|最|也|都|只|更|超级|真的){0,5})"
    r"(?P<verb>不再喜欢|不喜欢|不爱|讨厌|喜欢|偏好|偏爱|爱)(?P<object>[\w +#-]{1,40}?)"
    r"(?:了|啊|呀|啦|哦|呢)*[!！~～。]*"
)
_STABLE = re.compile(r"一直|一向|向来|长期|平时|从来|从小|不再")
_SELF = re.compile(r"^(?:我|本人|俺)(?:叫|是|来自|住|家|的|有|养|在|学|工作|毕业|搬|做|生日|对.{1,20}过敏|不吃|不喝|从不|每天|习惯)")
_REMEMBER = re.compile(
    r"^(?:(?:机器人|bot)[,、: ]*|(?!(?:转发|引用))\w{1,12}(?<!说)[,、 ]+(?=(?:请|帮我)?记))?"
    r"(?:(?:请|帮我)?记(?:住|一下|好|好了|得)[,、: ]*)?(?=我|本人|俺)"
)
_COMMIT = re.compile(r"(?:我(?:们)?|本人|咱们).{0,20}(?:会|要|去|来|参加|约|答应|承诺|准备|定了)|约好|说定|不见不散|确认参加")
_DATE = re.compile(r"今天|明天|后天|今晚|明晚|明早|(?:星期|周)[一二三四五六日天末]|[一二三四五六七八九十两\d]+(?:点|月|号|日|[:：]\d)")
_ACCEPT = re.compile(r"(?:好|行|好的|可以|没问题|算我一个|我去|就这么定了)(?:[，, ]*(?:那)?就(?:明天|明晚|周[一二三四五六日]))?[!！。~～]*")
_CANCELLED = re.compile(r"取消|作废|延期|推迟|撤回|不(?:再|会|想|能|打算|准备)?(?:去|来|参加|约|出发)|没约成|约不成|来不了|去不了")
_NEGATION = re.compile(r"不是|没有|并未|并非|不再|不会|不能|从不|从未|否认|无|未|没|不|取消|作废|推迟|延期")
_DAY_WORD = re.compile(r"大后天|大前天|今天|明天|后天|昨天|前天|(?:上|下|本|这)?周[一二三四五六日末]|(?:下|本|这|上)个月")
_PART = re.compile(r"凌晨|清晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|深夜")
_NUM = r"(?:\d{1,3}|[零〇一二三四五六七八九十两]{1,3})"
_CLOCK = re.compile(rf"(?<!\d)({_NUM})(?:点(?:钟|(半|{_NUM}(?!起))分?)?|时(?:(\d{{1,2}})分)?|:(\d{{1,2}}))")
_VALUE = re.compile(r"\d+(?:\.\d+)?|[零〇一二三四五六七八九十百千万两]+(?=年|月|日|号|岁|个|次|只|台|天|名|人|本|元|块|斤|公斤|分|小时|公里|米|张|瓶|杯|件|周|场|遍)")
_DAY_ABBR = {"今晚": "今天晚上", "今早": "今天早上", "明早": "明天早上", "明晚": "明天晚上",
             "明日": "明天", "昨日": "昨天", "昨晚": "昨天晚上", "今夜": "今天晚上", "明上午": "明天上午"}
_PREDICATE = re.compile(
    r"的|说|自称|自述|表示|称|确认|已|将|想|要|打算|计划|准备|约|决定|有|爱|一直|从|很|特别|也|最|"
    r"明|今|后天|下|本|周|星期|在|会|去|参加|叫|是|生日|住|来自|养|家|工作|对|喜欢|讨厌|偏好|偏爱|不|没有|从未"
)


def _number(raw):
    if len(raw) <= 32 and raw.isdecimal():
        return int(raw)
    if re.fullmatch(r"[零〇一二三四五六七八九两]?十[零〇一二三四五六七八九两]?|[零〇一二三四五六七八九两]", raw):
        return _hour(raw.replace("〇", "零"))
    return raw


def _details(text):
    """Compare literal anchors, not overlapping words like '考试'. Ambiguous times stay ambiguous."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("星期", "周").replace("周天", "周日")
    for abbr, expanded in _DAY_ABBR.items():
        text = text.replace(abbr, expanded)
    text = re.sub(r"不见不散|没问题|不错|不仅|不但", "", text)
    days = _DAY_WORD.findall(text)
    text = _DAY_WORD.sub(" ", text)
    # Keep day parts even without a clock. A bare “八点” does not specify morning or evening.
    parts = _PART.findall(text.replace("早晨", "早上"))
    clocks = []
    for match in _CLOCK.finditer(text):
        hour, after, minutes, digital = match.groups()
        minute = after or minutes or digital or "0"
        clocks.append((_number(hour), 30 if minute == "半" else _number(minute)))
    numbers = [_number(n) for n in _VALUE.findall(_CLOCK.sub(" ", text))]
    return days, parts, clocks, numbers, _NEGATION.findall(text)


def _agrees(text, summary):
    # A negative followed by a correction must not substantiate the rejected value in isolation.
    if re.search(r"(?:不是|不叫|并非|不对|不在|没有|没说).{1,40}(?:而是|才对|改成|改到|[,，。]\s*(?:是|我|叫|在))", text):
        return False
    return _details(text) == _details(summary)


def _body(turn):
    text = message_body(turn.text, turn.metadata.get("mentioned_ids"))
    normalized = unicodedata.normalize("NFKC", text).strip().casefold()
    if _UNCERTAIN.search(normalized):
        return normalized
    return _REMEMBER.sub("", normalized, count=1)


def _claim(content, turn):
    """Strip an exact attribution only. Digits and negations in the actual claim remain meaningful."""
    text = unicodedata.normalize("NFKC", content).casefold().strip()
    name = unicodedata.normalize("NFKC", turn.sender_name or "").casefold().strip()
    uid = str(turn.sender_id).strip().casefold()
    for label in ("", "群成员", "群友", "成员", "用户"):
        if not text.startswith(label):
            continue
        value = text[len(label):].lstrip()
        if name and value.startswith(name):
            tail = value[len(name):].lstrip()
            if tail.startswith("("):
                stated, end, tail = tail[1:].partition(")")
                if not end or stated.strip() != uid:
                    return ""
            elif name.isdecimal() and re.match(r"[年月日号点时分岁]", tail):
                continue
            elif (value[len(name):] == tail and not tail.startswith((",", ":", "、"))
                  and (not _PREDICATE.match(tail) or name in {"没", "不", "未", "无"})):
                # A known name may be just a prefix of another member's name.
                return ""
            return tail.lstrip(" ,:、")
        if uid and value.startswith(uid) and value[len(uid):].startswith((" ", ":", ",", "、")):
            return value[len(uid):].lstrip(" ,:、")
    if re.match(r"[^,。:]{1,80}\(\s*\d+\s*\)", text):
        return ""
    if text == unicodedata.normalize("NFKC", turn.text).casefold().strip():
        return _body(turn)
    if name and not re.match(r"我|本人|俺|记住|请记|生日|对|明[天晚早]|今[天晚早]|[上下本]?周|星期|后天|喜欢|讨厌", text):
        return ""
    return text


def preference_key(turn: EvidenceTurn) -> tuple[str, str, int] | None:
    """A concrete first-person preference. Never combine different subjects via fuzzy overlap."""
    if turn.role != "user" or not turn.sender_id or turn.sender_id in {"bot", "self", "system"}:
        return None
    text = _body(turn)
    if _UNCERTAIN.search(text) or any(turn.metadata.get(k) for k in ("is_forward", "forwarded", "is_forwarded")):
        return None
    match = _PREF.fullmatch(text)
    if not match:
        return None
    topic = match["object"].strip()
    if (not topic or not any(c.isalnum() for c in topic) or _PREF_VERB.search(topic)
            or re.search(r"这[个种些]|那[个种些]|什么|似乎|但是|或者|而且|不过|还是|[他她它你我]|^这$|^那$", topic)):
        return None
    polarity = -1 if match["verb"].startswith(("不", "讨厌")) else 1
    return turn.sender_id, topic, polarity


def _key(turns):
    keys = {preference_key(t) for t in turns}
    return next(iter(keys)) if len(keys) == 1 else None


def _matches_preference(record, key):
    """Reject swapped objects and polarity even if two other messages do match each other."""
    _, topic, polarity = key
    text = unicodedata.normalize("NFKC", record.content).casefold()
    stated = re.search(r"(不再喜欢|不喜欢|不爱|讨厌|喜欢|偏好|偏爱|爱)\s*" + re.escape(topic)
                       + r"(?:[了呀啊啦哦]*[。！!，,、」”\s]|[了呀啊啦哦]*$)", text)
    if not stated:
        return False
    return (polarity == -1) == stated[1].startswith(("不", "讨厌"))


def _independent(a, b):
    return (a.id != b.id and not (a.message_id and a.message_id == b.message_id)
            and a.timestamp < b.timestamp and _day(a.timestamp) != _day(b.timestamp)
            and not any(t.metadata.get(k) for t in (a, b) for k in (
                "reply_to_id", "reply_to_msg_id", "reply_to_text", "reply_text", "quoted_author_id", "reply_to_sender_id",
            )))


def _day(timestamp):
    return datetime.fromtimestamp(timestamp, _LOCAL).date().isoformat()


def _pending(store, record):
    if not record.id:
        return False
    for column, value in (("target_id", str(record.id)), (NEW_MEMORY_ID, record.id)):
        if store.fetchone(f"SELECT 1 FROM review_queue WHERE {CONFLICT_FILTER} AND {column}=? "
                          "AND umo=? AND persona_id=? LIMIT 1", (value, record.umo, record.persona_id)):
            return True
    return False


def _reviewed(store, record):
    """A rejected or rolled-back replacement may still have status=active in historical schemas."""
    targets = record.metadata.get("evidence_conflicts")
    if not isinstance(targets, list) or not targets:
        return False
    for target in targets:
        if type(target) is not int or not 0 < target < 2**63:
            return False
        row = store.fetchone(f"""SELECT status FROM review_queue WHERE target_id=? AND umo=? AND persona_id=?
            AND domain='memory' AND kind='memory_conflict' AND {NEW_MEMORY_ID}=? ORDER BY id DESC LIMIT 1""",
            (str(target), record.umo, record.persona_id, record.id))
        if not row or row["status"] != "approved":
            return False
    return True


def _versions(record, sources):
    versions = snapshot(sources)
    versions["summary"] = hashlib.sha256((record.atom_type + "\0" + record.content).encode()).hexdigest()
    return versions


def refresh_edit(store, record: MemoryRecord) -> bool:
    """Rebind an edited summary in the caller's transaction, without inheriting a prior endorsement."""
    meta = record.metadata
    if not isinstance(meta, dict) or "evidence_level" not in meta:
        return False
    if meta.get("evidence_conflicts") or meta["evidence_level"] == "disputed" or _pending(store, record):
        # An edit can never stand in for the review of an earlier version.
        return False
    for field in ("evidence_support", "member_confirmed_evidence", "related_events"):
        meta.pop(field, None)
    sources = store.get_evidence_by_ids(record.umo, record.evidence_ids)
    meta["evidence_versions"] = _versions(record, sources)
    if record.atom_type == "preference" or meta["evidence_level"] == "impression":
        meta["evidence_level"] = "impression"
    else:
        meta["evidence_level"] = "probable"
    return True


def _sources(store, record, allowed, now):
    """Re-read actual sources. No raw text or other speakers' statements are copied into metadata."""
    if (not record or record.status != "active" or record.superseded_by is not None
            or not isinstance(record.metadata, dict) or not record.evidence_ids
            or record.created_at + record.ttl_days * 86400 <= now):
        return []
    if record.atom_type == "planned" and (day := record.metadata.get("event_day")):
        if isinstance(day, str) and day < _day(now):
            return []
    sources = store.get_evidence_by_ids(record.umo, record.evidence_ids)
    if (len(sources) != len(set(record.evidence_ids)) or any(t.persona_id != record.persona_id for t in sources)
            or not current(store, sources, allowed=allowed)):
        return []
    if "evidence_level" in record.metadata and record.metadata.get("evidence_versions") != _versions(record, sources):
        return []
    return sources


def _offered(store, record, offered, allowed):
    """Never expand a model's prior-memory references beyond its actual input."""
    now = time.time()
    for mid, candidate in (offered or {}).items():
        old = store.get_memory(mid)
        if (not old or old.umo != record.umo or old.persona_id != record.persona_id
                or candidate.get("content") != old.content or candidate.get("evidence_ids") != old.evidence_ids
                or candidate.get("atom_type") != old.atom_type or _pending(store, old)
                or ("metadata" in candidate and candidate["metadata"] != old.metadata)):
            continue
        sources = _sources(store, old, allowed, now)
        if (not sources or old.metadata.get("hearsay") or old.metadata.get("reply_context")
                or (old.metadata.get("evidence_level") == "disputed" and not _reviewed(store, old))
                or source_digest(store, old.umo, old.persona_id, old.evidence_ids) != candidate.get("evidence_hash")):
            continue
        yield old, sources


def conflict_targets(store, record, cited, offered, raw_ids, *, allowed=None):
    """Prefer evidence over guessed supersedes IDs for direct, unambiguous reversals."""
    key = _key(cited)
    if not key:
        return raw_ids
    if not _claim(record.content, cited[-1]) or not _matches_preference(record, key):
        return []
    candidates = []
    for old, prior in _offered(store, record, offered, allowed):
        previous = _key(prior)
        if (previous and previous[:2] == key[:2] and previous[2] != key[2] and _matches_preference(old, previous)
                and max(t.timestamp for t in prior) < min(t.timestamp for t in cited)):
            candidates.append(old.id)
    return candidates


def _support(store, record, cited, offered, allowed):
    key = _key(cited)
    if not key or not _claim(record.content, cited[-1]) or not _matches_preference(record, key):
        return None
    latest = max(cited, key=lambda t: t.timestamp)
    if any(_independent(t, latest) for t in cited):
        return {"evidence_ids": [t.id for t in cited]}
    for old, prior in _offered(store, record, offered, allowed):
        if key != _key(prior) or not _matches_preference(old, key) or not any(_independent(t, latest) for t in prior):
            continue
        if set(old.evidence_ids).intersection(record.evidence_ids):
            continue
        return {"memory_id": old.id, "revision": memory_revision(store, old.id),
                "evidence_ids": old.evidence_ids, "versions": snapshot(prior)}
    return None


def _self_fact(text, content):
    """Concrete values must agree. Matching only '生日' or '过敏' is not sufficient."""
    if not _SELF.search(text):
        return False
    summary = unicodedata.normalize("NFKC", content).casefold()
    if "过敏" in text:
        allergy = re.search(r"对([\w]{1,22}?)过敏", text)
        return bool(allergy and allergy[1] in summary and "过敏" in summary and "不过敏" not in summary)
    if "生日" in text:
        birthday = re.search(r"(\d{1,2})月(\d{1,2})(?:日|号)?", text)
        if birthday:
            return bool(re.search(rf"(?<!\d){birthday[1]}月{birthday[2]}(?!\d)", summary) and "生日" in summary)
    value = re.match(r"^(?:我|本人|俺)(?:叫|是|住在?|来自|在)([\w]{1,32})", text)
    if value:
        return value[1].rstrip("了啦啊呀") in summary
    return matches_topic(text, summary)


def _base_level(record, cited, sources):
    human = [t for t in cited if t.role == "user" and t.sender_id not in {"bot", "self", "system"}]
    if not human or len({t.sender_id for t in human}) != 1:
        return "impression"
    bodies = [_body(t) for t in human]
    summary = _claim(record.content, human[-1])
    if not summary or any(_UNCERTAIN.search(body) for body in bodies):
        return "impression"
    if record.atom_type == "planned":
        linked = record.metadata.get("reply_context", {})
        parents = {t.id: t for t in sources}
        for t, body in zip(human, bodies, strict=True):
            if _CANCELLED.search(body):
                return "impression"
            parent = parents.get(linked.get(str(t.id)))
            if _ACCEPT.fullmatch(body) and parent:
                # A bare reply borrows the invitation's date and time, never the model's guess.
                invitation = _body(parent)
                if _CANCELLED.search(invitation) or not matches_topic(invitation, summary):
                    return "impression"
                anchor = parent if _DATE.search(invitation) else t
                if not _agrees(_body(anchor), summary):
                    return "impression"
                if _DATE.search(body) and _details(body)[0] != _details(summary)[0]:
                    return "impression"
                if not _DATE.search(_body(anchor)):
                    return "probable"
                _, date = event_window(anchor.text, anchor.timestamp, time.time())
                if date:
                    record.metadata.setdefault("event_day", date)
                return "confirmed"
    bodies = [body for body in bodies if _agrees(body, summary)]
    if not bodies:
        return "impression"
    key = _key(cited)
    if key:
        return "confirmed" if _matches_preference(record, key) and any(_STABLE.search(s) for s in bodies) else "impression"
    if record.atom_type == "preference" or any(_PREF_VERB.search(s) for s in bodies):
        if any(_self_fact(s, summary) and re.search(r"从不|过敏|忌口|禁忌|每天|一直|习惯", s) for s in bodies):
            return "confirmed"
        return "impression"
    if record.atom_type == "planned":
        for body in bodies:
            if ((_COMMIT.search(body) or (_DATE.search(body) and "一起" in body))
                    and matches_topic(body, summary)):
                return "confirmed"
        return "probable"
    if record.atom_type == "factual" and any(_self_fact(s, summary) for s in bodies):
        return "confirmed"
    return "probable"


def assess(store, record: MemoryRecord, cited, offered=None, *, conflicts=(), allowed=None) -> str:
    """Grade a new record inside the caller's commit transaction. Return empty for revoked inputs."""
    sources = _sources(store, record, allowed, time.time())
    if not sources or not cited or any(t not in sources for t in cited):
        return ""
    level = _base_level(record, cited, sources)
    key = _key(cited)
    if conflicts:
        record.metadata["evidence_conflicts"] = [old.id for old, _ in conflicts]
        level = "disputed"
    elif level == "impression" and key:
        support = _support(store, record, cited, offered, allowed)
        if support:
            record.metadata["evidence_support"] = support
            level = "probable"
    if level == "impression":
        record.importance = min(record.importance, 0.35)
        record.confidence = min(record.confidence, 0.5)
    elif level == "probable":
        record.confidence = min(record.confidence, 0.75)
    if key or record.atom_type == "preference":
        record.atom_type = "episodic" if level == "impression" else "preference"
        record.ttl_days, decay = compute_ttl(record.atom_type, record.importance)
        record.decay_type = decay.value
    record.metadata["evidence_level"] = level
    record.metadata["evidence_versions"] = _versions(record, sources)
    return level


def corroborate(store, turns, offered, candidates, allowed):
    """An empty model result for a repeated preference can still support the earlier statement."""
    cited = {i for item in candidates for i in item.get("evidence_ids", [])}
    fresh = {key: t for t in turns if t.id not in cited and (key := preference_key(t))}
    if not fresh or not offered:
        return
    for old, prior in _offered(store, turns[0], offered, allowed):
        if old.metadata.get("evidence_level") != "impression":
            continue
        key = _key(prior)
        turn = fresh.get(key)
        if not turn or (*key[:2], -key[2]) in fresh:
            continue
        if (not _claim(old.content, prior[-1]) or not _matches_preference(old, key)
                or not any(_independent(t, turn) for t in prior)):
            continue
        # Pin the new evidence independently. Its withdrawal must demote, not erase, the old statement.
        old.metadata.update(evidence_level="probable", evidence_support={
            "later_id": turn.id, "versions": snapshot([turn]),
        })
        store.execute("UPDATE memories SET metadata_json=? WHERE id=?", (store.dumps_json(old.metadata), old.id))
        store.bump_vector_version()
        fresh.pop(key)


def effective_level(store, record: MemoryRecord, *, allowed=None, now=None) -> str:
    """Recheck only pinned dependencies. Ordinary reads and reinforcement cannot create support."""
    now = time.time() if now is None else now
    if record is None or not isinstance(record.metadata, dict):
        return ""
    level = record.metadata.get("evidence_level")
    if level not in ("confirmed", "probable", "impression", "disputed"):
        return ""
    sources = _sources(store, record, allowed, now)
    if not sources:
        return ""
    if _pending(store, record):
        return "disputed"
    if level == "disputed":
        return "confirmed" if _reviewed(store, record) else ""
    support = record.metadata.get("evidence_support")
    if not support:
        return level
    if not isinstance(support, dict) or not _key(sources):
        return "impression"
    if "later_id" in support:
        eid = support["later_id"]
        if type(eid) is not int or not 0 < eid < 2**63:
            return "impression"
        later = store.get_evidence(eid)
        if (not later or later.umo != record.umo or later.persona_id != record.persona_id
                or snapshot([later]) != support.get("versions") or not current(store, [later], allowed=allowed)
                or preference_key(later) != _key(sources) or not any(_independent(t, later) for t in sources)):
            return "impression"
        return "probable"
    if "memory_id" not in support:
        return "probable" if _support(store, record, sources, None, allowed) else "impression"
    mid = support["memory_id"]
    if type(mid) is not int or not 0 < mid < 2**63 or memory_revision(store, mid) != support.get("revision"):
        return "impression"
    old = store.get_memory(mid)
    if (not old or old.umo != record.umo or old.persona_id != record.persona_id
            or old.evidence_ids != support.get("evidence_ids") or _pending(store, old)):
        return "impression"
    prior = _sources(store, old, allowed, now)
    latest = max(sources, key=lambda t: t.timestamp)
    if (not prior or snapshot(prior) != support.get("versions") or _key(prior) != _key(sources)
            or not any(_independent(t, latest) for t in prior)):
        return "impression"
    return "probable"
