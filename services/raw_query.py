"""Parse explicit requests for a quote before choosing a retrieval strategy."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .member_identity import usable_name
from .recall_utils import self_lookup_topic
from .speaker_recall import resolve_mentioned_members

LOCAL = timezone(timedelta(hours=8))
_WEEK = re.compile(r"(上|这|本)个?(?:周|星期|礼拜)([一二三四五六日天1-7])?")
_DATE = re.compile(
    r"刚才那会儿?|刚才|刚刚|今早|昨晚|昨早|今晚|yesterday|today|"
    r"(?:上|这|本)个?(?:周|星期|礼拜)(?:[一二三四五六日天1-7])?|"
    r"大前天|前天|昨天|今天|今日|昨日|(?:\d{4}[-/年])?\d{1,2}[-/月]\d{1,2}[日号]?", re.I,
)
_PERIOD = re.compile(r"早上|上午|中午|下午|晚上|夜里|凌晨")
_HOURS = {"凌晨": (0, 6), "早上": (6, 12), "上午": (6, 12), "中午": (11, 14),
          "下午": (12, 18), "晚上": (18, 24), "夜里": (18, 24)}
_DAYS_AGO = {"前天": 2, "大前天": 3, "昨天": 1, "昨日": 1, "昨晚": 1, "昨早": 1, "yesterday": 1}
_ENGLISH = re.compile(r"what did (i|you) say(?: (today|yesterday))?", re.I)
_SPEECH = re.compile(r"怎么(?:说|讲)的|原话|[说讲发提聊问](?:到过|过了|过|了|到|(?=什么|啥|哪|的是|的啥|的原话|的话))")
_EMPTY = re.compile(r"(?:了|的|过|都|些|点|什么|啥|哪几句|哪些|内容|原话|是|话|东西|消息|事儿?)*")
_TAIL = re.compile(r"(?:来着的?|(?<!什)么|[？?。！!啊呀呢吗嘛吧哦啦~～，,\s])+$")
_PREFIX = re.compile(r"^(?:你?还?记得|你?还?记不记得|我不记得|帮我查一下|帮我查|帮我看看|查一下|看看|请问|能告诉我|你知道|听说)")
_MODIFIER = re.compile(r"(?:在群里|在本群|之前|以前|上次|当时|最近|曾经|到底|都|还|有没有|是不是|有|又|也|的)+$")
_SELF = re.compile(r"我(?!们)|本人|\b(?:i|me|my|myself)\b", re.I)
_GROUP = re.compile(r"大家|群里|群友|谁|我们|本群|群里谁|群里有谁|群里谁还|群里大家|有人|有没有人")
_QUESTION = re.compile(r"[?？]|[吗嘛呢]$|(?<!什)么$|来着|有没有|是不是|有谁|谁|过没有|没有$")


@dataclass(frozen=True)
class Lookup:
    sender: str
    topic: str
    start: float
    end: float
    explicit: bool = False

    @property
    def role(self):
        return "assistant" if self.sender == "bot" else "user"


def _time_window(label: str, period: str, now: float) -> tuple[float, float]:
    if label.startswith("刚"):
        if period:
            raise ValueError
        return now - 600, now
    today = datetime.fromtimestamp(now, LOCAL).date()
    width = 1
    if week := _WEEK.fullmatch(label):
        monday = today - timedelta(days=today.weekday() + (7 if week[1] == "上" else 0))
        if week[2]:
            weekday = week[2].replace("天", "日")
            offset = int(weekday) - 1 if weekday.isdigit() else "一二三四五六日".index(weekday)
            day = monday + timedelta(days=offset)
        else:
            day, width = monday, 7
    elif label[:1].isdigit():
        parts = [int(n) for n in re.findall(r"\d+", label)]
        if len(parts) == 2:
            # A yearless date in a retrospective query means its most recent occurrence.
            year = today.year - int(tuple(parts) > (today.month, today.day))
            parts.insert(0, year)
        day = datetime(*parts).date()
    else:
        day = today - timedelta(days=_DAYS_AGO.get(label, 0))
    base = datetime.combine(day, datetime.min.time(), tzinfo=LOCAL).timestamp()
    if label in {"昨晚", "今晚"}:
        period = "晚上"
    if label in {"昨早", "今早"}:
        period = "早上"
    if period and width > 1:
        raise ValueError
    begin, end = _HOURS[period] if period else (0, 24 * width)
    start = base + begin * 3600
    if start > now:
        raise ValueError
    return start, min(now, base + end * 3600)


def _author(store, umo, persona, subject, sender):
    if subject in {"我", "本人", "我自己", "俺", "咱"}:
        return sender, ""
    if subject in {"你", "你自己", "你本人"}:
        return "bot", ""
    if _GROUP.fullmatch(subject):
        return "", ""
    if not subject:
        return None, "missing_author"
    if subject in {"他", "她", "它", "他们", "她们", "那个人"} or re.search(r"[和与跟及、，,或]", subject):
        return None, "ambiguous_author"
    if not usable_name(subject):
        return None, "unknown_author"
    rows = store.fetchall(
        "SELECT DISTINCT sender_id FROM evidence WHERE umo=? AND persona_id=? AND sender_name=? AND role='user' LIMIT 2",
        (umo, persona, subject),
    )
    # Resolve ambiguity before filtering hidden participants. Hiding an owner of
    # a shared nickname must never silently transfer attribution to a namesake.
    ids = {row["sender_id"] for row in rows}
    for member in resolve_mentioned_members(store, [umo], subject, persona_id=persona):
        if subject in member["aliases"]:
            ids.add(member["member_id"])
    if len(ids) != 1:
        return None, "ambiguous_author" if ids else "unknown_author"
    return ids.pop(), ""


def possible_request(query):
    return bool(_SPEECH.search(query) or _ENGLISH.fullmatch(_TAIL.sub("", query.strip())))


def clarification(status):
    reason = status.get("reason")
    if reason in {"ambiguous_author", "missing_author", "unknown_author"}:
        return "还无法确定发言人，请对方明确指的是哪位群友，避免猜人。"
    if reason in {"ambiguous_time", "invalid_time"}:
        return "时间范围不明确，请对方确认具体日期或时段。"
    return "在指定发言人和时段内没找到可核对的原话。请如实说明，别推断对方从没说过。"


def parse(store, umo, persona, query, sender_id, *, now, tool=False, status=None):
    """Resolve only explicit requests. Ordinary conversation retains its original query."""
    def result(request, reason):
        if status is not None:
            status.update(reason=reason, explicit=reason != "natural")
        return request

    raw = query.strip()
    text = _TAIL.sub("", raw)
    if english := _ENGLISH.fullmatch(text):
        start, end = _time_window(english[2].casefold(), "", now) if english[2] else (0.0, now)
        owner = sender_id if english[1].casefold() == "i" else "bot"
        return result(Lookup(owner, "", start, end, True), "explicit")

    prefix = _PREFIX.match(text)
    if prefix:
        text = text[prefix.end():].lstrip("，, ")
    speech = _SPEECH.search(text)
    ask = bool(tool or prefix or _QUESTION.search(raw))
    if speech:
        before, after = text[:speech.start()].strip(), text[speech.end():].strip()
        # “三天前小明聊天” and “我之前说过这件事” are statements,
        # while “我说了什么” is a question even without a punctuation mark.
        generic = _EMPTY.fullmatch(after) and ("什么" in after or "啥" in after or "哪" in after)
        asked_about = ("过" in speech[0] or "有没有" in before or after.startswith("的原话")
                       or (speech[0].endswith(("了", "到")) and (_DATE.search(before) or _PERIOD.search(before))))
        verbatim = speech[0] == "原话" and (ask or not after or after.startswith(("是什么", "是啥")))
        direct = generic or verbatim or speech[0] in {"怎么说的", "怎么讲的"} or (ask and asked_about)
        if direct and re.search(r"[。！!，,]", after) and not tool:
            direct = False  # 我说过了，明天能不能晚一点？
    else:
        before, after = text, ""
        direct = bool(tool and _DATE.search(text))
    if not direct:
        owner = "" if _GROUP.search(text) and not _SELF.search(text) else sender_id
        return result(Lookup(owner, self_lookup_topic(text) or raw, 0.0, now) if raw else None, "natural")

    # A date inside the requested phrase belongs to the topic, not the time
    # when it was said, e.g. 我昨天提过上周五的聚会吗？
    subject, _, topic = before.partition("关于")
    dates = list(_DATE.finditer(subject))
    periods = _PERIOD.findall(subject)
    if len(dates) > 1 or len(periods) > 1:
        return result(None, "ambiguous_time")
    start, end = 0.0, now
    if dates or periods:
        label = dates[0][0].casefold() if dates else "今天"
        if periods and label in {"昨晚", "今晚", "昨早", "今早"}:
            return result(None, "ambiguous_time")
        try:
            start, end = _time_window(label, periods[0] if periods else "", now)
        except (OverflowError, ValueError, OSError):
            return result(None, "invalid_time")
        subject = _PERIOD.sub("", _DATE.sub("", subject)).strip(" ，,")
    if not speech and subject not in {"我", "我自己", "本人", "你", "你自己", "你本人"} and not _GROUP.fullmatch(subject):
        # Keyword-only tool calls such as “昨天 牛肉面” have no spoken verb.
        return result(Lookup(sender_id, subject, start, end, True), "explicit")
    if not _GROUP.fullmatch(subject):
        subject = _MODIFIER.sub("", subject).strip()
    owner, reason = _author(store, umo, persona, subject, sender_id)
    if owner is None:
        return result(None, reason)
    after = after.removesuffix("没有").strip()
    if not topic and not _EMPTY.fullmatch(after):
        topic = re.sub(r"^(?:关于|有关|什么关于|哪些关于)", "", after)
    return result(Lookup(owner, topic.strip(" 的，,。？?"), start, end, True), "explicit")
