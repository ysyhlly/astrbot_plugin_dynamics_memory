"""Read-time validation for current and pre-upgrade cues, without rewriting history."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from chat_dynamics.sdk.followup import matches_topic

from ..store.memory_conflicts import source_digest

_STOP = re.compile(r"别(?:再)?(?:提|问|聊|说|催|提醒)|不要(?:再)?(?:提|问|聊|说|催)|不想(?:说|聊|谈)|别这么说|到此为止|别管我")
_CANCEL = re.compile(r"取消|作废|不约了|不去了|来不[了成]|改期|推迟|不打了|不玩了|鸽了|散了|不考了|下次再说|不参加|不来了|延期")
_DONE = re.compile(r"已经.{0,7}(?:结束|完成|解决|打完|考完|考过)|打完了|玩完了|考完了|办好了|修好了|结束了|通过了|搞定了|解决了|没打成|没约成")
_ONE_OFF = re.compile(r"约局|组队|联机|开黑|排位|打本|打团|集合|约在|约了|约定|开打|碰面|打游戏|[零一二三四五六七八九十两\d]+点|\d{1,2}:\d{2}")
_WHEN = re.compile(r"后天|明天|明晚|明早|明上午|明天下午|今晚|今天|今早|今夜|昨晚|昨天|前天|等会|一会|待会|稍后")
_CLOCK = re.compile(r"(?<!\d)([零一二三四五六七八九十两\d]{1,3})(?:点(半|\d{1,2}分?)?|[:：](\d{2}))")
OFFER_COOLDOWN = 30 * 60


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
    if not day and not _ONE_OFF.search(text):
        return ("past" if now - at >= 48 * 3600 else "unknown"), ""
    token = day[0] if day else ""
    days = {"后": 2, "明": 1, "昨": -1, "前": -2}.get(token[:1], 0)
    date = source.date() + timedelta(days=days)
    if re.search(r"下周|星期|周[一二三四五六日天末]|\d+月\d+日", text):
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
    # Do not assign statements from another speaker to the first author in a batch.
    if len({s.sender_id for s in sources if s.role == "user"}) > 1 and not any(
        matches_topic(seed, s.text) for s in owner
    ):
        return None
    related = [s for s in owner if matches_topic(seed, s.text)]
    anchor = max((s.timestamp for s in related or owner), default=float(row["created_at"]))
    if not (0 < anchor <= now < anchor + 72 * 3600):
        return None
    source = " ".join(s.text[:200] for s in (related or owner)[-4:])
    if _STOP.search(seed + source) or _CANCEL.search(seed) or _DONE.search(seed):
        return None
    if owner and (_CANCEL.search(owner[-1].text) or _DONE.search(owner[-1].text)):
        return None
    phase, day = event_window(source if source and (_WHEN.search(source) or _ONE_OFF.search(source)) else seed,
                              anchor, now)
    updates = store.fetchall(
        "SELECT timestamp,text FROM evidence WHERE umo=? AND persona_id IN ('',?) AND sender_id=? "
        "AND role='user' AND hidden=0 AND timestamp>? AND timestamp<=? ORDER BY timestamp DESC,id DESC LIMIT 129",
        (row["umo"], pid, row["member_id"], anchor, now),
    )
    recent = bool(updates and now - updates[0]["timestamp"] <= 1800)
    if proactive and ((phase == "past" and not recent and not row["is_private"]) or len(updates) > 128):
        return None
    for upd in updates:
        text = str(upd["text"] or "")[:600]
        if _STOP.search(text):
            return None
        topical = matches_topic(seed, text)
        if (_CANCEL.search(text) or _DONE.search(text)) and (
            topical or (len(text) <= 12 and (day or _ONE_OFF.search(seed)))
        ):
            if proactive or _CANCEL.search(text):
                return None
            phase = "past"
    return {"source_at": anchor, "event_day": day, "phase": phase,
            "owner_recent": recent, "participation": "unconfirmed",
            "valid_until": min(float(row["expires_at"]), anchor + 72 * 3600)}
