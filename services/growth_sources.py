"""Local, revalidatable observations for one public conversation and one persona."""

from __future__ import annotations

import re
import time
from typing import Any

from chat_dynamics.sdk.growth import group_scope, plain, stamp

from .feedback_utils import find_redline_violation

_REF = re.compile(r"msg:(\d{1,18}):[a-f0-9]{16}")
_SENSITIVE = re.compile(
    r"^(?:[/#!]|【转发)|(?:不要|不许|不准|别).{0,6}(?:记|提|传|分享|再说|发|打扰|回复)|"
    r"住址|手机号|姓名|实名|身份证|家庭|病历|密码|验证码|私聊|隐私|转账|群号|真名|联系方式|"
    r"(?i:api[_ -]?key|token|secret)|\[(?:图片|表情|语音|文件|转发|视频|引用)"
)


def _visible(store: Any, pid: str, umo: str, gid: str, allowed: Any,
             *, refs: set[str] | None = None, response: dict | None = None,
             search: str = "", participant: str = "", include_identity: bool = False) -> list[dict[str, Any]]:
    if not pid or not gid or not group_scope(umo, gid) or (allowed and not allowed(umo, gid)):
        return []
    args: list[Any] = [pid, umo, gid]
    sql = ("SELECT id,text,timestamp,sender_id,message_id FROM evidence e WHERE persona_id=? AND umo=? "
           "AND group_id=? AND role='user' AND hidden=0 AND sender_id NOT IN ('','bot') "
           "AND NOT EXISTS (SELECT 1 FROM privacy_hides p WHERE p.umo=e.umo AND p.target_type='member' "
           "AND p.target_id=e.sender_id) ")
    if response:
        if not response.get("message_id") or not response.get("sender_id") or not response.get("timestamp"):
            return []
        sql += "AND message_id=? AND sender_id=? AND abs(timestamp-?)<=120 "
        args.extend([response["message_id"], response["sender_id"], float(response["timestamp"])])
    elif refs is not None:
        if not refs or len(refs) > 256 or any(not _REF.fullmatch(r) for r in refs):
            return []
        ids = [int(r.split(":")[1]) for r in refs]
        sql += "AND id IN (" + ",".join("?" for _ in ids) + ") "
        args.extend(ids)
    else:
        sql += "AND timestamp>=? "
        args.append(time.time() - 14 * 86400)
    if participant:
        sql += "AND sender_id=? "
        args.append(participant)
    sql += "ORDER BY timestamp DESC,id DESC LIMIT " + ("256" if refs or search else "32")
    out = []
    for row in store.fetchall(sql, args):
        if allowed and not allowed(umo, gid, sender_id=row["sender_id"]):
            continue
        text = plain(row["text"], 145)
        if len(text) < 4 or len(row["text"]) > 280 or _SENSITIVE.search(row["text"]) or find_redline_violation(text):
            continue
        if search and search.casefold() not in text.casefold():
            continue
        fingerprint = stamp(pid, umo, row["id"], row["sender_id"], row["message_id"], row["text"])
        ref = f"msg:{row['id']}:{fingerprint}"
        if refs is None or ref in refs:
            out.append({"ref": ref, "text": text, "at": row["timestamp"], "kind": "group"})
            if include_identity:
                out[-1]["message_id"] = row["message_id"]
    return out


def anchored(store: Any, pid: str, umo: str, gid: str, allowed: Any, params: dict) -> dict:
    """Internal, scope-checked lookups. Do not expose message text through reference validation."""
    mode = params["mode"]
    if mode == "response":
        rows = _visible(store, pid, umo, gid, allowed, response=params.get("response") or {"missing": True})
        return {"ok": True, "refs": [rows[0]["ref"]] if len(rows) == 1 else []}
    if mode == "lookup":
        query = plain(params.get("search"), 24)
        if len(query) < 2 or _SENSITIVE.search(query):
            return {"ok": False}
        return {"ok": True, "items": _visible(store, pid, umo, gid, allowed, search=query)[:3]}
    if mode == "shared":
        from .shared_moments import shared_moments
        return shared_moments(store, pid, umo, gid, allowed, params)
    refs = params.get("refs")
    if not isinstance(refs, list) or not 1 <= len(refs) <= 64 or any(not isinstance(x, str) for x in refs):
        return {"ok": False}
    return {"ok": True, "items": _visible(store, pid, umo, gid, allowed, refs=set(refs))}


def observations(store: Any, pid: str, umo: str, gid: str, allowed: Any, *,
                 requested: list[str] | None = None) -> dict[str, Any]:
    refs = set(requested) if requested is not None else None
    seen = _visible(store, pid, umo, gid, allowed, refs=refs)
    if refs is not None:
        return {"ok": True, "valid": [r["ref"] for r in seen]}
    # A recent exchange plus at most one older detail. No handles, names, contacts or private turns.
    selected = seen[:4]
    if len(seen) > 4:
        selected.append(seen[-1])
    return {"ok": True, "items": selected}
