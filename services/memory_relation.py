"""Separate coexisting events from evidence-backed replacement proposals."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from chat_dynamics.sdk.followup import matches_topic

from ..store.memory_conflicts import expired_plan, source_digest
from .memory_attribution import source_fields
from .memory_evidence import preference_key

_UNCERTAIN = re.compile(r"要不要|会不会|没决定|不确定|也许|假如|如果|可能|或者|听说|据说|猜测|考虑一下|想不想|[?？]|(?:吗|呢)[呀啊。 ]*$")
_CHANGE = re.compile(
    r"说错|写错|记错|搞错|更正|纠正|口误|我错了|不对[，,。]|不是.{1,22}(?:而?是|才对)|"
    r"改为|改成|改到|改一下|改(?:了)?(?:时间|行程)|改[上下]午|换成|换到|改名|变了|"
    r"现在(?:已经|只|都|改|不再|没有|不|每次)|不再|搬到|搬去|搬家|改喝|换工作|以后(?:不|改|只)"
)
_CANCEL = re.compile(r"取消|作废|撤回|不(?:去|来|参加|打|玩|出发|约)了|不算了|延期|推迟")
_REPEAT = re.compile(r"第[二三四五六七八九十2-9]次|又一次|又.{0,12}(?:忘|落|丢|没带|错过|迟到|发生|去|遇到|弄丢|把|掉)|再一次|这次也|再次|还和上次一样|一如既往")
_PROGRESS = re.compile(
    r"后来|终于|结果|进展|已经.{0,9}(?:好|拿到|处理|办|完成|结束|过)|"
    r"(?:解决|完成|结束|办好|修好|拿回|做完|考完|考过|通过|打完|寄到|搞定|办完|找回|拿到|弄好|通关|收到了)[啦了啊咯]?"
)
_DATE = re.compile(r"今天|昨天|前天|周[一二三四五六日]|星期[一二三四五六日天]|\d{1,2}月\d{1,2}[号日]|这次|上次")
_SAME = re.compile(r"一直|没变|还是叫|还是和以前一样|照旧|依旧")


def _norm(s: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", s).casefold())


def reply_target(turn):
    """Only an exact platform message ID and its recorded author identify a quote."""
    meta = turn.metadata
    ref = str(meta.get("reply_to_id") or meta.get("reply_to_msg_id") or "").strip()
    author = source_fields(turn).get("reply_to_uid")
    return author, ref


def _quoted_sources(old, previous):
    # A quoted invitation is a visibility dependency, not the author of a later commitment.
    # Check the actual reply and the original row again; a stored marker alone is insufficient.
    links = old.metadata.get("reply_context") if isinstance(old.metadata, dict) else None
    if not isinstance(links, dict) or not 0 < len(links) <= 2:
        return set()
    by_id = {turn.id: turn for turn in previous}
    quoted = set()
    for child in previous:
        parent_id = links.get(str(child.id))
        parent = by_id.get(parent_id) if type(parent_id) is int else None
        if (parent and child.role == parent.role == "user" and parent.message_id
                and child.umo == parent.umo == old.umo and child.persona_id == parent.persona_id == old.persona_id
                and (parent.timestamp, parent.id) < (child.timestamp, child.id)
                and reply_target(child) == (parent.sender_id, parent.message_id)):
            quoted.add(parent.id)
    return quoted


def classify(old: Any, new: Any, previous: list, current: list) -> str:
    """Conservative vetoes only. A possible contradiction still needs manual review."""
    quoted = _quoted_sources(old, previous)
    then = [e for e in previous if e.role == "user" and e.id not in quoted]
    latest = [e for e in current if e.role == "user"]
    if not latest or (previous and not then):
        return "unsupported"
    if len({e.sender_id for e in latest}) != 1:
        return "multiple_speakers"
    owner = latest[-1].sender_id
    if then and {e.sender_id for e in then} != {owner}:
        return "other_person"
    if then and max(e.timestamp for e in then) >= max(e.timestamp for e in latest):
        return "not_newer"
    raw = " ".join(e.text[:400] for e in latest)
    if not raw.strip() or _norm(old.content) == _norm(new.content):
        return "same"
    if _UNCERTAIN.search(raw) and not any(
        (_CHANGE.search(t) or _CANCEL.search(t)) and not _UNCERTAIN.search(t)
        for t in re.split(r"(?<=[！!？?。])", raw)
    ):
        return "uncertain"
    if then and old.metadata.get("evidence_level"):
        prior = {preference_key(t) for t in then}
        latest_keys = {preference_key(t) for t in latest}
        if len(prior) == len(latest_keys) == 1 and None not in prior and None not in latest_keys:
            past, present = prior.pop(), latest_keys.pop()
            if past[:2] != present[:2]:
                return "unrelated"
            return "same" if past == present else "possible_conflict"
    if _CHANGE.search(raw):
        return "correction"
    if _CANCEL.search(raw) and old.atom_type == "planned":
        return "cancel"
    if _REPEAT.search(raw):
        return "repeat"
    if old.atom_type in {"planned", "episodic"} and _PROGRESS.search(raw):
        return "progress"
    if _SAME.search(raw):
        return "same"
    if then and old.atom_type == new.atom_type == "episodic":
        gap = latest[-1].timestamp - then[-1].timestamp
        if gap > 6 * 3600 and _DATE.search(raw):
            return "repeat"
    if not matches_topic(old.content, raw + " " + new.content):
        return "unrelated"
    if old.atom_type in {"planned", "episodic"} and new.atom_type == "episodic":
        return "progress"
    if old.atom_type in {"factual", "preference"} and new.atom_type == old.atom_type:
        if re.search(r"不喝|不喜欢|讨厌|不爱|不在|没养|不住|不叫|不吃|不再|从没|从来没", raw):
            return "possible_conflict"
        # A reassertion of the same fact with minor changes in wording is not a revision.
        common = set(re.findall(r"[\u3400-\u9fff]{2,}|[a-z]+", raw.casefold()))
        if raw.startswith(("对，", "嗯，", "没错")) and common:
            return "same"
    return "possible_conflict"


def proposals(store, record, raw_ids, offered, stats):
    """Re-fetch evidence inside commit. Never accept an unseen model-supplied target."""
    if not isinstance(raw_ids, list) or not raw_ids:
        return []
    current = store.get_evidence_by_ids(record.umo, record.evidence_ids)
    if len(current) != len(record.evidence_ids):
        return []
    result = []
    ids = {int(v) for v in raw_ids[:10] if type(v) in (int, str) and re.fullmatch(r"[1-9][0-9]{0,18}", str(v))}
    for mid in sorted(ids):
        if mid >= 2**63 or (offered is not None and mid not in offered):
            continue
        old = store.get_memory(mid)
        if (not old or old.umo != record.umo or old.persona_id != record.persona_id
                or old.status != "active" or expired_plan(old)):
            continue
        if offered is not None and (old.content != offered[mid]["content"] or old.evidence_ids != offered[mid]["evidence_ids"]):
            continue
        prior = store.get_evidence_by_ids(record.umo, old.evidence_ids)
        try:
            digest = source_digest(store, record.umo, record.persona_id, old.evidence_ids)
        except ValueError:
            continue
        if offered is not None and offered[mid]["evidence_hash"] != digest:
            continue
        if any(store.fetchone("SELECT 1 FROM privacy_hides WHERE umo=? AND target_type='member' AND target_id=?",
                              (record.umo, uid)) for uid in {e.sender_id for e in prior + current}):
            continue
        kind = classify(old, record, prior, current)
        stats["relations"][kind] = stats["relations"].get(kind, 0) + 1
        if kind in ("correction", "cancel", "possible_conflict"):
            result.append((old, kind))
        elif kind in ("repeat", "progress", "same") and prior and matches_topic(old.content, record.content):
            record.metadata.setdefault("related_events", []).append({"memory_id": old.id, "relation": kind})
    return result
