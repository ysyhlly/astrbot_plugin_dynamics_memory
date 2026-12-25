"""Local catch-up, based exclusively on visible group utterances."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from chat_dynamics.sdk.growth import group_scope, plain

from .feedback_utils import find_redline_violation
from .growth_sources import _SENSITIVE
from .preference_access import contributors, get_preferences
from .runtime_helpers import _clean_mentioned_ids

DAY = 86400
LIMIT = 1200
EMPTY = "没有找到可核对的相关发言。"
DENIED = "当前无法核对本群的可见记录。"
_DURATION = re.compile(r"^(?:最近|近|过去)?(\d{1,5})\s*(分钟|小时|天|日|周|min|h|d|w)", re.I)
_UNITS = {"分钟": 60, "min": 60, "小时": 3600, "h": 3600, "天": DAY, "日": DAY, "d": DAY, "周": DAY*7, "w": DAY*7}
_ASK = re.compile(r"[?？]|是否|要不要|怎么|有没有|能不能|可以吗|了吗|了没|对吗|什么|谁来|何时|哪天|[吗嘛呢]$")
_UNCERTAIN = re.compile(r"如果|假如|要是|听说|或许|可能|应该|好像|据说|大概|似乎|希望|建议|预计|准备|打算|计划|暂定|拟定|考虑|要不|不如|[吧]$")
_NEGATIVE = re.compile(r"(?:没|未|不|别|无|尚待|待|还差|不能).{0,5}(?:定|决|确认|完成|取消|改|延期|恢复|搞定|开始|修复|结束|故障|通过)")
_STATES = (
    ("争议", r"反对|不同意|有异议|有分歧|有争议|不赞成|有争论"),
    ("未解决", r"待定|待确认|待讨论|待解决|悬而未决|没定|卡住|还差|未解决|没解决|待办|未定"),
    ("改期", r"改期|改到|改为|延期|推迟|提前到|延至|延后"),
    ("取消", r"取消|作废|不办了|叫停|撤销"),
    ("解决", r"解决了|已解决|已修复|修好了|恢复正常|已恢复|排除了|修复了"),
    ("已完成", r"已完成|完成了|完工|已结束|结束了|搞定了|已上线|已交付|做完了"),
    ("故障", r"故障|宕机|报错|挂了|崩了|中断|无法连接|打不开|异常"),
    ("进行中", r"进行中|正在|开始了|已开始|开工了|处理中|修复中"),
    ("决定", r"决定|就定|定在|定于|定了|就这么定|敲定|最终确定|一致同意|拍板|达成一致|投票通过|确定为|确定了|定下来"),
)
_DECISIONS = {"决定", "改期", "取消"}


@dataclass(frozen=True)
class Request:
    seconds: int = DAY
    mode: str = "摘要"
    keyword: str = ""
    topic: str = ""
    trigger_id: str = ""
    anchor_id: str = ""
    recent_choices: bool = False


def parse_command(raw: str, *, timeline: bool = False) -> Request:
    text = raw.strip()
    if timeline:
        if not text:
            raise ValueError("请指定事件关键词，例如 /事件线 春游")
        return Request(30*DAY, "事件线", text)
    seconds = DAY
    if match := _DURATION.match(text):
        seconds = int(match[1]) * _UNITS[match[2].lower()]
        text = text[match.end():].strip()
        if not 60 <= seconds <= 30*DAY:
            raise ValueError("补课时长支持 1 分钟至 30 天。")
    for mode in ("提到我", "决定", "争议", "未解决"):
        if text == mode or text.startswith(mode + " "):
            return Request(seconds, mode, text[len(mode):].strip())
    return Request(seconds, keyword=text.removeprefix("话题 ").strip())


def natural_request(text: str, topic: str = "") -> Request | None:
    if len(text) > 80:
        return None
    english = " ".join(text.casefold().split()).rstrip("?!.？！。")
    if english in ("what did i miss", "catch me up", "what happened while i was away"):
        return Request(3*DAY)
    if english in ("who mentioned me", "did anyone mention me", "did anyone ask for me"):
        return Request(3*DAY, "提到我")
    if english in ("what did we decide", "what was decided", "what did you decide"):
        return Request(DAY, "决定", topic=topic)
    text = re.sub(r"\s+", "", text).rstrip("吗呀啊呢？！?。~～")
    if re.fullmatch(r"(?:我(?:不在|离开)(?:的这几天|这几天|期间)?)?(?:群里|群内|本群)?(?:我)?错过了什么|帮我补(?:一下|个)?课", text):
        return Request(DAY)
    if re.fullmatch(r"(?:我离开|我不在)?(?:这几天|最近|这两天)?(?:群里|群内|本群)?(?:有什么|有哪些|有没有)新?决定", text):
        return Request((2 if "两天" in text else 3)*DAY, "决定")
    if re.fullmatch(r"(?:(?:刚才|刚刚)(?:那场|的)?讨论|讨论|刚才|刚刚)(?:最后|最终)?"
                    r"(?:怎么决定的|怎么定的|决定了什么|定了什么|有结论了)", text):
        return Request(3600, "决定", topic=topic)
    if re.fullmatch(r"(?:最近|这几天|刚才)?(?:群里)?(?:有没有人|有人|谁)(?:找我|提到我|叫我|@我|艾特我)(?:了|过)?", text):
        return Request(3600 if "刚才" in text else 3*DAY, "提到我")
    if re.fullmatch(r"(?:我离开|我不在)?这几天群里(?:发生了什么|聊了什么|有什么新消息)", text):
        return Request(3*DAY)
    return None


def classify(text: str) -> str:
    if _ASK.search(text):
        return "提问"
    if re.search(r"没(?:有)?争议|不反对|没有分歧|无异议|没(?:有)?异常|不确定|没(?:有)?决定|还没定|未决定", text):
        return "未解决" if re.search("不确定|没定|没(?:有)?决定|未决定", text) else "原文"
    if re.search(r"\b(?:not|never|haven.t|hasn.t|didn.t|if|maybe|possibly|might)\b", text, re.I):
        return "未解决" if re.search(r"\b(?:decided|resolved|fixed|completed)\b", text, re.I) else "原文"
    for label, pattern in (("改期", r"rescheduled|postponed"), ("取消", r"cancelled|canceled"),
                            ("未解决", r"pending|unresolved|undecided|blocked"), ("解决", r"fixed|resolved"),
                            ("已完成", r"completed|delivered"), ("决定", r"decided|agreed on|approved")):
        if re.search(r"\b(?:" + pattern + r")\b", text, re.I):
            return label
    if _NEGATIVE.search(text):
        return "未解决" if re.search(r"未解决|没解决|待确认|待定|没定|未定|未完成", text) else "原文"
    if re.search(r"计划(?:已)?(?:取消|改期|延期|完成了)", text):
        text = text.replace("计划", "")
    if _UNCERTAIN.search(text):
        return "计划" if re.search("准备|计划|打算|预计|暂定|拟定", text) else "原文"
    return next((label for label, pattern in _STATES if re.search(pattern, text)), "原文")


def preference_allows(umo: str, uid: str, hub) -> bool:
    prefs = get_preferences(umo, uid, hub=hub)
    return isinstance(prefs, dict) and all(prefs.get(key, True) is True for key in ("remember", "chronicle"))


def _rows(store, umo, gid, pid, start, now):
    return store.fetchall("""
        WITH blocked AS (
          SELECT evidence_ids_json ids FROM chronicle_events WHERE umo=? AND (status IN ('hidden','deleted') OR risk>0)
          UNION ALL SELECT evidence_ids_json FROM chronicle_culture WHERE umo=? AND (status IN ('hidden','deleted') OR risk>0)
          UNION ALL SELECT evidence_ids_json FROM memories WHERE umo=? AND status IN ('forgotten','hidden','deleted')
        )
        SELECT id,message_id,timestamp,sender_id,text,metadata_json FROM evidence
        WHERE umo=? AND group_id=? AND persona_id=? AND role='user' AND hidden=0
          AND timestamp BETWEEN ? AND ? AND sender_id NOT IN ('','bot')
          AND id NOT IN (SELECT CAST(j.value AS INTEGER) FROM blocked b,json_each(b.ids) j WHERE j.value IS NOT NULL)
        ORDER BY timestamp DESC,id DESC LIMIT ?
    """, (umo, umo, umo, umo, gid, pid, start, now, LIMIT+1))


def _visible_text(row, meta, allowed):
    if not isinstance(meta, dict) or any(meta.get(k) for k in (
        "is_private", "is_bot", "hidden", "deleted", "recalled", "is_deleted", "is_recalled", "withdrawn", "forwarded",
        "deleted_at", "recalled_at", "is_hidden", "is_withdrawn", "is_forward", "is_forwarded",
    )):
        return ""
    if meta.get("status") in ("hidden", "deleted", "recalled", "withdrawn"):
        return ""
    targets = _clean_mentioned_ids(meta.get("mentioned_ids"))
    targets.extend(contributors("", meta))
    if any(not allowed(uid) for uid in targets if uid != meta.get("bot_id")):
        return ""
    raw = row["text"].strip()
    for uid in targets:
        raw = re.sub(r"@"+re.escape(uid)+r"(?![\w-])", "〔提及〕", raw)
        raw = raw.replace(f"[CQ:at,qq={uid}]", "〔提及〕")
    if re.search(r"\[CQ:|\[SKIP\]|〔.*ev:|\[转发|已撤回|消息已删除", raw, re.I):
        return ""
    if len(raw) > 180 or _SENSITIVE.search(raw) or find_redline_violation(raw) or natural_request(raw):
        return ""
    return " ".join(raw.split()) if plain(raw, 180) else ""


def summarize(runtime: Any, request: Request, *, umo: str, gid: str, pid: str, sender: str,
              nodes: dict, now: float | None = None) -> str:
    """Run on store.arun. Graph values are identifiers only, never a source of text."""
    if not 60 <= request.seconds <= 30*DAY:
        return DENIED
    if not (gid and pid and sender.strip() and sender not in {"bot", "None"} and group_scope(umo, gid)):
        return DENIED
    now = time.time() if now is None else now
    hidden = runtime.chronicle_store.hidden_ids(umo, "member") | runtime.chronicle_store.excluded(umo)
    permissions = {}

    def allowed(uid):
        if uid not in permissions:
            permissions[uid] = (uid not in hidden and runtime._is_umo_allowed(umo, gid, sender_id=uid)
                                and preference_allows(umo, uid, runtime.handle.hub))
        return permissions[uid]

    if not allowed(sender):
        return DENIED
    rows = _rows(runtime.store, umo, gid, pid, now-request.seconds, now)
    entries = []
    for row in reversed(rows[:LIMIT]):
        uid, mid = row["sender_id"], row["message_id"]
        if (request.trigger_id and uid == sender and mid == request.trigger_id) or not uid.strip() or not allowed(uid):
            continue
        try:
            meta = json.loads(row["metadata_json"])
        except ValueError:
            continue
        body = _visible_text(row, meta, allowed)
        if not body:
            continue
        node = nodes.get(mid, {})
        if node.get("user_id") != uid or abs(node.get("timestamp", 0)-row["timestamp"]) > 2:
            node = {}
        topic = node.get("topic_id") or meta.get("topic_id") or meta.get("discussion_id") or meta.get("thread_id")
        parent = str(meta.get("reply_to_id") or meta.get("reply_to_msg_id") or node.get("reply_to_id") or "")
        author = str(meta.get("reply_to_sender_id") or meta.get("reply_sender_id") or meta.get("quoted_author_id") or "")
        mentioned = sender != uid and (sender in _clean_mentioned_ids(meta.get("mentioned_ids"))
                                       or sender == author)
        entries.append(_Entry(row, body, classify(body), mentioned, str(topic or ""), parent, author))
    return _render(_group_visible(entries), request, len(rows) > LIMIT)


@dataclass
class _Entry:
    row: Any
    body: str
    label: str
    mentioned: bool
    topic: str
    parent: str
    author: str
    parent_id: int | None = None


def _group_visible(entries):
    # Only earlier, visible evidence can supply a parent. Message ids are
    # sender-scoped on some platforms, so disambiguate collisions by author.
    by_mid, roots, topics = {}, {}, {}
    for entry in entries:
        row = entry.row
        candidates = by_mid.get(entry.parent, {})
        parent_id = candidates.get(entry.author)
        if not parent_id and len(candidates) == 1:
            parent_id = next(iter(candidates.values()))
        entry.parent_id = parent_id
        root = roots[row["id"]] = roots.get(parent_id, row["id"])
        if row["message_id"]:
            by_mid.setdefault(row["message_id"], {})[row["sender_id"]] = row["id"]
        # A child still in the graph can supply the missing topic for its
        # whole chain, but cannot change an earlier explicit topic.
        if entry.topic:
            topics.setdefault(root, entry.topic)

    groups = {}
    for entry in entries:
        root = roots[entry.row["id"]]
        if root in topics:
            key = ("topic", topics[root])
        else:
            key = ("source", root)
        groups.setdefault(key, []).append(entry)
    return groups


def _focus(groups, request):
    if request.topic:
        # A routed reply to the bot may use a platform receipt id that also
        # occurs as a user's message id. Preserve the resolved discussion.
        key = ("topic", request.topic)
        if key in groups:
            return {key: groups[key]}, False
        # The graph uses the root message id as the topic. Its node may
        # already be gone even though the original evidence is still visible.
        roots = {k: rows for k, rows in groups.items()
                 if k[0] == "source" and rows[0].row["message_id"] == request.topic}
        if roots or not request.recent_choices:
            return (roots if len(roots) == 1 else {}), False
    if request.anchor_id:
        exact = [k for k, rows in groups.items() for e in rows if e.row["message_id"] == request.anchor_id]
        return ({exact[0]: groups[exact[0]]} if len(exact) == 1 else {}), False
    return groups, request.recent_choices


def _render(groups, request, limited):
    minutes = request.seconds // 60
    window = f"{minutes//1440}天" if minutes % 1440 == 0 else f"{minutes//60}小时" if minutes % 60 == 0 else f"{minutes}分钟"
    lines = [f"【本群{request.mode} · 近{window}】按发言摘录，非群体共识。"]
    if limited:
        lines.append(f"仅检索最近{LIMIT}条候选。")
    keyword = request.keyword.casefold()
    groups, choices = _focus(groups, request)
    selected = []
    for key, entries in groups.items():
        anchors = [e for e in entries if keyword in e.body.casefold()]
        if not anchors:
            continue
        matches = []
        for entry in entries:
            body, label, mentioned = entry.body, entry.label, entry.mentioned
            if request.mode == "提到我" and not mentioned:
                continue
            if request.mode == "决定" and label not in _DECISIONS:
                continue
            if request.mode in ("争议", "未解决") and label != request.mode:
                continue
            if label == "原文" and not mentioned and not (keyword and keyword in body.casefold()):
                continue
            matches.append(entry)
        if matches:
            title = (anchors if keyword else matches)[0].body
            if keyword and anchors[0] not in matches:
                title = "匹配话题"
            if key[0] == "source" and len(entries) == 1 and request.mode == "事件线":
                title = "关键词命中，归属未确认"
            selected.append((matches[-1].row["timestamp"], title, matches))
    if not selected:
        return "\n".join([*lines, EMPTY])
    selected.sort(key=lambda x: (x[0], x[2][-1].row["id"]), reverse=True)
    if choices:
        selected = selected[:3]
        lines.append("未定位到原讨论，列出最近的相关讨论。可用 /补课 1h 决定 关键词 选择话题。")
    remaining = 12
    sections = []
    for _, title, matches in selected:
        if not remaining:
            break
        count = min(remaining, 12 if len(selected) == 1 else 5)
        shown = matches[-count:]
        heading = title[:20] + ("…" if len(title) > 20 else "")
        section = [f"▸ {heading}" + ("（节选）" if len(matches) > count else "")]
        for entry in shown:
            row, body, label, mentioned = entry.row, entry.body, entry.label, entry.mentioned
            stamp = datetime.fromtimestamp(row["timestamp"]).strftime("%m-%d %H:%M")
            mid = row["message_id"]
            ref = f"消息{mid} " if re.fullmatch(r"[\w.-]{1,64}", mid) else ""
            tag = "提到我·" if mentioned else ""
            change = f"（后续{label}，引用证据 #{entry.parent_id}）" if entry.parent_id and label in ("改期", "取消") else ""
            section.append(f"{stamp} [{tag}{label}] {body}{change} 〔{ref}ev:{row['id']}〕")
            remaining -= 1
        sections.append(section)
    if request.mode == "事件线":
        sections.reverse()
    for section in sections:
        lines.extend(section)
    if sum(len(x[2]) for x in selected) > 12:
        lines.append("仅展示部分记录，可缩短时长或指定话题。")
    return "\n".join(lines)
