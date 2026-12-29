"""Read-time validation for current and pre-upgrade cues, without rewriting history."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from chat_dynamics.sdk.followup import followup_problem, matches_topic
from chat_dynamics.sdk.growth import group_scope, plain

from ..store.chronicle_sources import revoked
from ..store.memory_conflicts import source_digest
from ..store.trait_sources import EDIT_KEY
from . import continuation
from .growth_sources import _SENSITIVE

_STOP = re.compile(r"(?:别|不要|不用|不许)(?:再)?(?:提|问|聊|说|催|提醒|记)|不想(?:说|聊|谈)|别这么说|到此为止|别管我|忘了这件事")
_CORRECT = re.compile(r"说错|写错|记错|搞错|更正|纠正|口误|没说过|不是我|不是.{1,18}(?:而是|才对)|改为|改成|改到|换到|时间改了")
_CANCEL = re.compile(r"取消|作废|不约了|不去了|来不[了成]|改期|推迟|不打了|不玩了|鸽了|散了|不考了|下次再说|不参加|不来了|延期")
_DONE = re.compile(r"已经.{0,7}(?:结束|完成|解决|打完|考完|考过)|打完了|玩完了|考完了|办好了|修好了|结束了|通过了|搞定了|解决了|没打成|没约成")
_ONE_OFF = re.compile(r"约局|组队|联机|开黑|排位|打本|打团|集合|约在|约了|约定|开打|碰面|打游戏|[零一二三四五六七八九十两\d]+点|\d{1,2}:\d{2}")
_WHEN = re.compile(r"后天|明天|明晚|明早|明上午|明日|明儿|今晚|今天|今早|今夜|昨晚|昨天|前天|等会|一会|待会|稍后")
_WEEKDAY = re.compile(r"(下|本|这)?(?:星期|周)([一二三四五六日天])")
_CLOCK = re.compile(r"(?<!\d)([零一二三四五六七八九十两\d]{1,3})(?:点(半|\d{1,2}分?)?|[:：](\d{2}))")
OFFER_COOLDOWN = 30 * 60

# A short update needs an identifiable subject on both sides. Keep the
# broader SDK lexical match for ordinary conversation only.
_UPDATES = tuple((re.compile(topic, re.I), re.compile(update, re.I)) for topic, update in (
    (r"考试|期末|期中|笔试|四六级|考研|考公|雅思|托福|测验", r"考完|考过|考砸|交卷|出分|成绩出来|考得|考了\d+分"),
    (r"面试|二面|三面|终面", r"(?<![上下面里外前后])面完(?!全)|面挂了|[一二三终]面过了|面试.{0,5}(?:结束|完了|过了|通过|挂了)|(?:收到|拿到|拿了|发了)\s*offer|offer\s*(?:到了|来了|拿到)"),
    (r"答辩", r"答辩.{0,5}(?:结束|完了|完啦|过了|通过|没过|挂了)|答完辩"),
    (r"比赛|竞赛|马拉松", r"比完了|比赛结束|完赛|拿了冠军|晋级了"),
    (r"抽卡|十连|池子|卡池|保底|捞卡|抽池|出金", r"出金|抽完|抽歪|抽到|吃满保底|保底出了|十连出|出货了"),
    (r"开黑|排位|冲分|上分|打团|组队|联机", r"排位.{0,4}(?:赢|输|结束)|连(?:跪|输|赢|胜)[一二三四五六七八九十两\d]+[局把场]|上大分|掉段了|晋级赛过了"),
    (r"副本|打本|通关|卡关", r"通关|过关了|打过了那个本|副本.{0,4}(?:过了|打完)|过本了"),
    (r"修电脑|电脑.{0,5}(?:送修|修理|维修)|笔记本.{0,5}维修", r"(?:电脑|笔记本).{0,6}(?:修好|修完|修回|拿回)|修好.{0,4}电脑"),
    *((fr"科目?{n}", fr"科目?{n}.{{0,4}}(?:考完|过了|过啦|没过|挂了|通过)") for n in "一二三四"),
))
_OTHER = re.compile(r'(?:朋友|同学|同事|室友|别人|我哥|我姐|我弟|我妹|他|她|有人|听说|据说)|[「『“"]|(?:^|\n)\[[^\]]+\][：:]')
_THIRD_PERSON = re.compile(r"(?:同学|朋友|室友|同事|别人|他|她|我哥|我姐|我弟|我妹).{0,6}(?:要|会|去|打算|准备|明天|马上|考试|面试)")
_GENERIC = re.compile(r"(?:我|刚|已经|终于|也|又|这次|现在|总算|嗯|哈|，|,|\s)*(?:回来|来了|到家|搞定|结束|完成|弄好|好了|过了|忙完|完事|办好|弄完|做完|搞完|回家|成功)[了啦咯啊呀哎哦呢嘛~～！!，。？?\s]*")
_UNCERTAIN = re.compile(r"[?？]|如果|要是|还没|没(?:有)?(?:考完|交卷|面完|收到|拿到|抽完|出金)|等我|等到|打算|希望|准备|明天|之后再|才会|(?:吗|么|没)[啊呀呢啦。 ]*$")
_RESULT_QUESTION = re.compile(
    r"(?:辛苦[了啦啊呀]*|那|后来|最后|这次|感觉|结果|过程|还|，|,|！|!|。|\s)*"
    r"(?:怎么样|咋样|如何|顺利(?:吗|么|不)|顺不顺利|过了(?:吗|么|没)|过没过|结果呢|结果出来了(?:吗|没))"
    r"[了啊呀呢啦嘛~～！!。？?\s]*"
)


def _progress(seed: str, text: str) -> bool:
    return any(topic.search(seed) and update.search(text) for topic, update in _UPDATES)


def progress_report(text: str) -> bool:
    return bool(text and not _OTHER.search(text) and not _UNCERTAIN.search(text) and not _SENSITIVE.search(text)
                and not re.search(r"你(?:们)?(?:刚|也|已经|终于)?(?:考|交卷|面|抽|拿到|收到|打|通关)", text)
                and any(update.search(text) for _, update in _UPDATES))


def reactive_match(seed: str, query: str, *, minimal: bool = False) -> bool:
    if (not plain(seed) or _SENSITIVE.search(seed) or _STOP.search(query) or _CANCEL.search(query) or _CORRECT.search(query)
            or _OTHER.search(query) or _GENERIC.fullmatch(query) or _OTHER.search(seed)):
        return False
    if minimal or not matches_topic(seed, query):
        return progress_report(query) and _progress(seed, query)
    return True


def referenced(seed: str, reply: str, trigger: str, *, passive: bool = False) -> bool:
    """Only a delivered response to this member's completion can omit the topic."""
    if followup_problem(seed, reply) == "unsupported_commitment" or _GENERIC.fullmatch(reply):
        return False
    if passive:
        return continuation.same_subject(seed, reply)
    if _RESULT_QUESTION.fullmatch(reply):
        return bool(trigger and reactive_match(seed, trigger, minimal=True))
    return matches_topic(seed, reply) or _progress(seed, reply)


def invalidated(text: str) -> bool:
    return bool(_STOP.search(text) or _CANCEL.search(text) or _CORRECT.search(text))


def dated_source(turns, summary):
    """Resolve the date and timestamp from one statement, never a later acknowledgement."""
    relevant = [t for t in turns if matches_topic(summary, t.text)] or turns
    dated = [t for t in relevant if _WHEN.search(t.text) or _WEEKDAY.search(t.text)]
    word = _WHEN.search(summary) or _WEEKDAY.search(summary)
    matching = [t for t in dated if word and word[0] in t.text]
    return max(matching or dated or relevant, key=lambda t: (t.timestamp, t.id), default=None)


def render_cue(facts, summary: str, now: float, *, progress: bool, passive: bool) -> str:
    today = datetime.fromtimestamp(now).date()
    source_day = datetime.fromisoformat(facts["source_day"]).date()
    age = (today - source_day).days
    label = {0: "今天", 1: "昨天", 2: "前天"}.get(age, f"{age}天前")
    origin = f"{label}（{source_day}）对方提过「{summary}」。"
    if day := facts["event_day"]:
        origin += f"原话里的时间指{day}。"
    hint = "只按过去的事理解。" if facts["phase"] == "past" else ""
    if passive:
        hint += "顺着本人刚说的具体进展聊，不催进度、不重复询问、不把原计划当成结果。"
    elif progress:
        hint += "先接住对方刚说的进展。结果没说且适合问时才轻问一句，已说过的别再问。"
    return origin + hint + "只在贴合时接话，不假定自己参与、承诺过或计划仍有效。"


def _hour(raw: str) -> int:
    if raw.isascii() and raw.isdigit():
        return int(raw)
    num = "零一二三四五六七八九"
    raw = raw.replace("两", "二")
    if "十" in raw:
        a, b = raw.split("十", 1)
        return (num.find(a) if a else 1) * 10 + (num.find(b) if b else 0)
    return num.find(raw)


def event_window(text: str, at: float, now: float) -> tuple[str, str]:
    """Only resolve dates stated relative to a source. Never move them forward to today."""
    source = datetime.fromtimestamp(at)
    day = _WHEN.search(text)
    clock = _CLOCK.search(text)
    weekday = _WEEKDAY.search(text)
    if not day and not weekday and not _ONE_OFF.search(text):
        return ("past" if now - at >= 48 * 3600 else "unknown"), ""
    token = day[0] if day else ""
    days = {"后": 2, "明": 1, "昨": -1, "前": -2}.get(token[:1], 0)
    date = source.date() + timedelta(days=days)
    if weekday and not day:
        target = "一二三四五六日".index(weekday[2].replace("天", "日"))
        offset = target - source.weekday()
        if weekday[1] == "下" or not weekday[1] and offset < 0:
            offset += 7
        date = source.date() + timedelta(days=offset)
    elif re.search(r"下周|星期|周[一二三四五六日天末]|\d+月\d+[号日]", text):
        return "unknown", ""
    end = datetime.combine(date + timedelta(days=1), datetime.min.time())
    if clock:
        hour = _hour(clock[1])
        # Ambiguous "9点" stays ambiguous until end of day. Never infer an appointment.
        if hour < 12 and re.search(r"晚上|今晚|明晚|昨晚|下午|傍晚", text):
            hour += 12
        if 0 <= hour < 24 and (hour >= 12 or re.search(r"早上|上午|早晨|凌晨|明早", text)):
            minute = 30 if clock[2] == "半" else int((clock[2] or clock[3] or "0").rstrip("分"))
            if minute < 60:
                end = datetime.combine(date, datetime.min.time()).replace(hour=hour, minute=minute)
    return ("past" if now >= end.timestamp() else "unconfirmed"), date.isoformat()


def inspect_cue(store: Any, row: Any, now: float, *, proactive: bool, persona_id: str = "") -> dict | None:
    """Called only after VISIBLE_CUE. Return a small set of facts, never someone else's text."""
    row = dict(row)
    passive = row["category"] == continuation.CATEGORY
    if passive and (proactive or row["is_private"] or row["persona_id"] != persona_id or not persona_id):
        return None
    if row["injected_at"] and now - float(row["injected_at"]) < OFFER_COOLDOWN:
        return None
    seed = str(row["summary"] or "").strip()
    ids = store.loads_json(row["source_evidence_ids_json"], [])
    if not seed or not isinstance(ids, list) or len(ids) > 128:
        return None
    pid = row["persona_id"] or persona_id
    if row.get("source_evidence_digest"):
        try:
            if source_digest(store, row["umo"], pid, ids) != row["source_evidence_digest"]:
                return None
        except ValueError:
            return None
    sources = store.get_evidence_by_ids(row["umo"], ids) if ids else []
    owner = [s for s in sources if s.sender_id == row["member_id"] and s.role == "user"]
    if ids and (not owner or len(ids) != len(sources) or any(s.persona_id not in ("", pid) for s in sources)):
        return None
    if any(revoked(s.metadata) or EDIT_KEY in s.metadata for s in sources):
        return None
    if proactive and (_SENSITIVE.search(seed) or not plain(seed) or _THIRD_PERSON.search(seed.removeprefix(row.get("member_name") or ""))
                      or any(s.role == "user" and s.sender_id != row["member_id"] for s in sources)
                      or any(_OTHER.search(s.text) or _SENSITIVE.search(s.text) for s in owner)
                      or any(not continuation.addressed(s.metadata, required=False, private=bool(row["is_private"])) or
                             (s.group_id and not group_scope(row["umo"], s.group_id)) for s in owner)):
        return None
    if passive and (not row.get("source_evidence_digest") or len(sources) != 1 or not owner
                    or owner[0].persona_id != pid or not continuation.source_ok(owner[0])
                    or not continuation.same_subject(owner[0].text, seed)):
        return None
    # Do not assign statements from another speaker to the first author in a batch.
    if len({s.sender_id for s in sources if s.role == "user"}) > 1 and not any(
        matches_topic(seed, s.text) for s in owner
    ):
        return None
    related = [s for s in owner if matches_topic(seed, s.text)]
    statement = dated_source(owner, seed)
    anchor = statement.timestamp if statement else float(row["created_at"])
    if not (0 < anchor <= now < anchor + 72 * 3600):
        return None
    source = " ".join(s.text[:200] for s in (related or owner)[-4:])
    if (_STOP.search(seed + source) or _CANCEL.search(seed + source) or _CORRECT.search(seed + source)
            or _DONE.search(seed)):
        return None
    if owner and (_CANCEL.search(owner[-1].text) or _DONE.search(owner[-1].text)):
        return None
    phase, day = event_window(statement.text if statement else seed, anchor, now)
    updates = store.fetchall(
        "SELECT timestamp,text,metadata_json FROM evidence WHERE umo=? AND persona_id IN ('',?) AND sender_id=? "
        "AND role='user' AND hidden=0 AND (timestamp,id)>(?,?) AND timestamp<=? ORDER BY timestamp DESC,id DESC LIMIT 513",
        (row["umo"], pid, row["member_id"], anchor, statement.id if statement else 0, now),
    )
    recent = any(now - update["timestamp"] <= 1800 and not revoked(store.loads_json(update["metadata_json"], None))
                 for update in updates)
    if len(updates) > 512 or (proactive and phase == "past" and not recent and not row["is_private"]):
        return None
    for upd in updates:
        text = str(upd["text"] or "")[:600]
        if _STOP.search(text):
            return None
        if passive and (continuation.closed(seed, text) or invalidated(text)):
            return None
        progress = _progress(seed, text) and progress_report(text)
        topical = matches_topic(seed, text) or progress
        if _CORRECT.search(text) and (topical or len(text) <= 12):
            return None
        if (_CANCEL.search(text) or _DONE.search(text) or progress) and (
            topical or (len(text) <= 12 and (day or _ONE_OFF.search(seed)))
        ):
            if proactive or _CANCEL.search(text):
                return None
            phase = "past"
    return {"source_at": anchor, "source_day": datetime.fromtimestamp(anchor).date().isoformat(),
            "event_day": day, "phase": phase,
            "owner_recent": recent, "participation": "unconfirmed",
            "valid_until": min(float(row["expires_at"]), anchor + 72 * 3600)}
