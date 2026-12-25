"""Minimal source fields and high-precision rejects for incompatible author claims."""
from __future__ import annotations

import re

_CLAIM = re.compile(
    r"^(?:群友|成员|群成员)?(?P<name>[^，。！？：:、\n]{0,50}?)(?:[（(](?P<uid>[0-9]{5,12})[）)])?"
    r"(?P<verb>自称|自述|表示|说自己|称自己|明确表示|承认自己|告诉大家|认为|希望被称为|自我介绍)"
)
_QUOTED_ACTION = re.compile(r"引用(?:回复)?(?:了)?(?:我|[Bb]ot|机器人|安安)(?:的|发|消息)")


def source_fields(turn):
    meta = turn.metadata if isinstance(turn.metadata, dict) else {}
    result = {}
    target = meta.get("reply_to_sender_id") or meta.get("reply_sender_id") or meta.get("quoted_author_id")
    if target:
        result["reply_to_uid"] = str(target)[:64]
    if isinstance(meta.get("mentioned_ids"), (list, tuple)):
        result["mentions"] = [str(x)[:64] for x in meta["mentioned_ids"][:8] if x]
    return result


def attribution_mismatch(content, cited, batch):
    """Reject explicit contradictions only. Never substitute the closest person."""
    if not cited:
        return True
    if _QUOTED_ACTION.search(content) and any("回应了你的消息" in (t.sender_name or "") for t in cited):
        if not any(source_fields(t).get("reply_to_uid") or (t.metadata or {}).get("reply_to_id") for t in cited):
            return True
    match = _CLAIM.match(content)
    if not match:
        return False
    authors = {str(t.sender_id) for t in cited if t.role == "user"}
    if match["uid"]:
        return match["uid"] not in authors
    name = match["name"].strip()
    named = {str(t.sender_id) for t in batch if name and name in (t.sender_name, str(t.sender_id))}
    return len(named) == 1 and named.isdisjoint(authors)

