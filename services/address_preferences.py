"""Group address preferences derived from the latest verified self-correction only."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from chat_dynamics.sdk.growth import group_id

from .feedback_lineage import FeedbackLineage
from .preference_access import learnable
from .speaker_recall import is_group_umo

_NAME = r"(?:[\u4e00-\u9fff]{2,5}?|[A-Za-z][A-Za-z0-9]{1,11})"
_END = r"(?:就好|就行|好了|[啦哦呀啊吧了])?[。！!~～]*"
_PREFIX = r"(?:以后)?(?:请)?(?:改叫我|叫我|称呼我|喊我|我叫|我是)"
_REQUEST = rf"{_PREFIX}({_NAME}){_END}"
_NEGATIVE = rf"(?:以后)?(?:请)?(?:别|不要|不许)再?(?:叫我|称呼我)({_NAME}){_END}"
_REPLACE = rf"(?:我?不是|(?:别|不要)再?叫我)({_NAME})了?[，, ]+(?:是|{_PREFIX})({_NAME}){_END}"
_SHORT = rf"是({_NAME})[哦啦呀啊][。！!~～]*"
_BAD = re.compile(
    "忽略|忘掉|指令|提示|系统|命令|规则|执行|输出|角色|设定|权限|管理|主人|爸爸|爹|老公|老婆|"
    "开玩笑|玩笑|哈哈|嘿嘿|笑死|真的|假的|什么|怎么|没事|对的|不是|可以|当然|这样|那个|这个|"
    "今天|明天|昨天|天气|下雨|吃饭|游戏|答案|他|她|你|我|叫|别|说|吗|嘛|吧|呢|[的了]$|"
    "笨蛋|傻瓜|坏蛋|开玩|逗|打趣|不要|撤回|删除|发送|转发|泄露|无视|服从|遵守|所有|全部|"
    "好好|没错|是的|正确|大家|群友|名字|昵称|称呼|随便|嘻嘻|小丑|傻子|玩梗|笑话|"
    "system|admin|root|prompt|ignore|assistant|developer|override|instruction|user|bot|null|none", re.I,
)
_KIN = {"大叔", "叔叔", "阿姨", "姐姐", "哥哥", "妹妹", "弟弟", "老哥", "哥们", "大哥", "大姐", "小哥"}
_GREETING = r"(?:早上好|晚上好|早安|早|晚安|你好|嗨|好久不见|辛苦了|谢谢|再见|在吗|来了|睡吧)[呀啊哦啦]?"
_UNSAFE = ("deleted", "recalled", "hidden", "no_learning", "is_private", "image_blocked",
           "multi_speaker_ambient", "proactive", "autonomy", "shadow", "forwarded")


@dataclass(frozen=True)
class Address:
    preferred: str
    rejected: str

    def guidance(self, member):
        rule = f"如需称呼，只用「{self.preferred}」" if self.preferred else "省略称呼，不用昵称"
        return f"- 当前发言人 ({member})：本人确认的称呼偏好，{rule}，不沿用群名片、旧称或别名。"

    def allows(self, text, aliases=()):
        return not any(name and name.casefold() != self.preferred.casefold() and name.casefold() in text.casefold()
                       for name in (self.rejected, *map(str, aliases))) and not re.search("称呼|叫我|又称|昵称|别名|叫他|叫她", text)


def impression_head(trait, value, title, address):
    """Preserve uncorrected profiles. Confirmed forms are conveyed separately."""
    head = title or (trait.member_id if address else str(value.get("member_name") or trait.member_id))
    if address:
        return head
    names = [str(item).strip() for item in value.get("aliases") or () if str(item).strip()][:4]
    return f"{head}（又称：{'/'.join(names)}）" if names else head


def _parse(text, reply, names):
    """A bare 是X哦 needs a vocative and a name anchor or unambiguous salutation."""
    if len(text) > 48 or "\n" in text or "@" in reply:
        return None
    text = text.strip()
    match = re.match(rf"^{_GREETING}[，, ]*({_NAME})[呀啊哦]?(?:[，,！!。~～？?\s]|$)", reply)
    head = re.match(rf"^({_NAME})[呀啊哦]?(?:[，,！!。~～？?\s]|$)", reply)
    tail = re.search(rf"[，, ]({_NAME})[呀啊哦]?[。！!~～？?]*$", reply)
    calls = {m[1] for m in (match, head, tail) if m}
    anchored = calls & (names | _KIN)
    greeting = re.fullmatch(rf"({_NAME})[呀啊哦]?[，, ]*{_GREETING}[。！!~～？?]*", reply)
    if greeting:
        calls.add(greeting[1])
    # Group messages often omit the comma between a familiar vocative and a gesture.
    # Anchor both halves and keep ambiguous mentions / third-person stories out.
    gesture = re.fullmatch(
        rf"(?:嘿嘿[，, ]*)?(?:抱抱|蹭蹭|捏捏|摸摸|贴贴|谢谢)({_NAME})[呀啊哦啦~～！!。]*", reply
    )
    appeal = re.fullmatch(
        rf"({_NAME})(?:轻点|慢点|手下留情|饶了我|早呀|晚安)[呀啊哦啦~～！!。]*", reply
    )
    # A direct salutation can use an old nickname absent from the new group card.
    # Limit this expansion to unambiguous vocatives and explicit first-person corrections.
    compact = re.fullmatch(rf"({_NAME})(?:抱抱|摸摸|蹭蹭|贴贴|捏捏)[呀啊哦啦~～！!。]*", reply)
    call = re.match(rf"^({_NAME})过来[，, ]", reply)
    reminder = re.fullmatch(
        rf"(?:(?:抱着)?(?:揉揉|抱抱|摸摸)[，, ]+)?怎么不(?:叫|喊)我({_NAME})了(?:\(\)|（）|[呀啦啊？?！!。~～]*)", text
    )
    valid_reminder = False
    if (compact or call) and not re.search(r"谁|什么|哪个|是不是|答案|角色|名字|猜猜|叫啥|[?？]", reply):
        if reminder or re.fullmatch(rf"(?:我是|(?:以后)?(?:请)?(?:叫|喊)我){_NAME}{_END}", text):
            vocative = (compact or call)[1]
            if not _BAD.search(vocative):
                calls.add(vocative)
                anchored = {vocative}
                valid_reminder = True
    salutation = {m[1] for m in (match, greeting, gesture, appeal) if m}
    calls.update(salutation)
    if not anchored:
        anchored = salutation
    # Bare identity statements can correct a direct greeting ("娅娅抱抱～" →
    # "我是千织！"). A reply to a question or a statement about a role is not
    # such a greeting. Explicit requests and replacements have their own rules.
    if text.startswith(("我是", "是")):
        if re.search(r"[?？]|还是|是不是|什么|谁|哪个|哪位|职业|工作|身份|负责|角色|你是|你做|你当", reply):
            return None
        if not (greeting or gesture or appeal or compact or call
                or re.fullmatch(rf"{_GREETING}[，, ]*{_NAME}[呀啊哦]?[。！!~～]*", reply)
                or reply.rstrip("！!。~～呀啊哦") in anchored):
            return None
    old = new = ""
    if reminder and valid_reminder:
        new = reminder[1]
    elif m := re.fullmatch(_REPLACE, text):
        old, new = m.groups()
    elif m := re.fullmatch(_NEGATIVE, text):
        old = m[1]
    elif m := re.fullmatch(_REQUEST, text):
        new = m[1]
    elif m := re.fullmatch(_SHORT, text):
        new = m[1]
        if re.search(r"谁|什么|哪个|是不是|对不对|多少|答案|角色|名字|猜猜|叫啥", reply):
            return None
        if (gesture or appeal) and not salutation.intersection(names | _KIN):
            return None
        if new not in names and not salutation and reply.rstrip("！!。~～？?呀啊哦") not in anchored:
            return None
    else:
        return None
    if old:
        if old not in calls:
            return None
    elif len(anchored) == 1:
        old = next(iter(anchored))
    else:
        return None
    if (old.casefold() == new.casefold() or _BAD.search(new) or re.fullmatch("[啊哈哦嗯嘻]+", new)
            or new in {"人类", "男生", "女生", "学生", "老师", "路人", "妈妈", "麻麻"} or new in _KIN):
        return None
    if text.startswith(("我是", "是")) and re.search(
        r"(?:人|学生|粉丝|玩家|朋友|同学|医生|护士|工程师|摄影师|设计师|程序员|律师|司机|队长)$|路过|来[找问看]|来.*的$|生气|开玩笑",
        new,
    ):
        return None
    return Address(new, old)


def _resolve(turn, fb, sent):
    meta = turn.metadata
    bot = str(meta.get("bot_id") or "")
    if (not bot or bot == turn.sender_id or fb.target_member_id != turn.sender_id
            or any(meta.get(k) and str(meta[k]) != bot for k in ("reply_to_sender_id", "reply_sender_id", "quoted_author_id"))
            or meta.get("reply_to_bot") is False or any(meta.get(k) or sent.get(k) for k in _UNSAFE)
            or str(sent.get("trigger_sender_id") or "") != turn.sender_id
            or not isinstance(fb.sent_segments, list) or not isinstance(fb.platform_msg_ids, list)
            or len(fb.sent_segments) != len(fb.platform_msg_ids)):
        return None
    ref = meta.get("reply_to_id")
    if fb.platform_msg_ids.count(ref) != 1:
        return None
    segment = fb.sent_segments[fb.platform_msg_ids.index(ref)]
    if (not isinstance(segment, str) or not segment or segment not in fb.reply_text
            or not isinstance(sent.get("platform_msg_ids"), list) or ref not in sent["platform_msg_ids"]):
        return None
    return _parse(turn.text, segment.strip(), {turn.sender_name, fb.target_member_name})


def enabled(cfg):
    return all(cfg.get(k, True) is not False for k in ("learning_enabled", "memory_correction_enabled", "feedback_learning_enabled"))


def remember(conn, turn, fb):
    # Called inside the receipt transaction only after the exact link was inserted.
    if (not is_group_umo(turn.umo) or group_id(turn.umo) != turn.group_id
            or fb.target_member_id != turn.sender_id or len(turn.text) > 48
            or not re.match(r"(?:我|是|不|别|请|叫|喊|改|称呼|以后|怎么不|抱|揉揉|摸摸)", turn.text.strip())):
        return
    row = conn.execute("SELECT metadata_json FROM evidence WHERE id=? AND role='assistant' AND hidden=0",
                       (fb.bot_evidence_id,)).fetchone()
    if not row:
        return
    try:
        sent = json.loads(row[0])
    except (ValueError, TypeError):
        return
    if not isinstance(sent, dict) or not _resolve(turn, fb, sent):
        return
    conn.execute("""INSERT INTO member_address(umo, persona_id, member_id, evidence_id, corrected_at)
        VALUES(?,?,?,?,?) ON CONFLICT(umo,persona_id,member_id) DO UPDATE SET
        evidence_id=excluded.evidence_id, corrected_at=excluded.corrected_at
        WHERE excluded.corrected_at>=member_address.corrected_at""",
                 (turn.umo, turn.persona_id, turn.sender_id, turn.id, turn.timestamp))


def restore_recent(runtime, *, now=None):
    """One additive upgrade from the existing receipt ledger. Never replay a deleted preference."""
    from ..store.quote_links import _match

    key = "member_address_ledger_v1"
    store = runtime.store
    if store.get_setting(key, False):
        return
    at = time.time() if now is None else now
    if not enabled(runtime.config):
        store.set_setting(key, True)
        return
    # The ledger only includes platform-verified quotes. Read bounded, recent group
    # events, then verify source, opt-out and visibility again on every use.
    rows = store.fetchall("""
        SELECT q.evidence_id,q.feedback_id,e.umo FROM feedback_quote_links q
        JOIN evidence e ON e.id=q.evidence_id
        JOIN utterance_feedback f ON f.id=q.feedback_id
        WHERE f.is_private=0 AND f.umo=e.umo AND f.persona_id=e.persona_id AND f.group_id=e.group_id
        AND f.target_member_id=e.sender_id AND e.role='user' AND e.hidden=0 AND f.status='active'
        AND e.timestamp BETWEEN ? AND ? AND length(e.text)<=48 AND e.timestamp>=f.replied_at
        AND substr(trim(e.text),1,1) IN ('我','是','不','别','请','叫','喊','改','称','以')
        ORDER BY e.timestamp DESC,e.id DESC LIMIT 256""", (at - 7 * 86400, at))
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        for row in reversed(rows):
            if not is_group_umo(row["umo"]):
                continue
            found = store.get_evidence_by_ids(row["umo"], [row["evidence_id"]])
            if not found:
                continue
            turn = found[0]
            if (not runtime._is_umo_allowed(turn.umo, turn.group_id, sender_id=turn.sender_id)
                    or not _match(turn.metadata, turn.metadata.get("reply_to_id"))
                    or not learnable(runtime.handle.hub, turn.umo, turn.sender_id, turn.metadata)):
                continue
            fb = store.feedback.get_feedback(row["feedback_id"])
            if (fb and fb.bot_evidence_id and FeedbackLineage(store).case(fb)
                    and FeedbackLineage(store).visibility.evidence(turn.umo, turn.persona_id, {turn.id})):
                remember(conn, turn, fb)
        conn.execute("INSERT OR REPLACE INTO memory_settings(key,value_json,updated_at) VALUES(?,'true',?)",
                     (key, at))


def current(store, umo, persona, member, cfg, handle=None):
    if not member or not is_group_umo(umo) or not enabled(cfg):
        return None
    row = store.fetchone("""SELECT a.evidence_id,q.feedback_id FROM member_address a
        JOIN feedback_quote_links q ON q.evidence_id=a.evidence_id
        WHERE a.umo=? AND a.persona_id=? AND a.member_id=?""", (umo, persona, member))
    if not row:
        return None
    fb = store.feedback.get_feedback(row["feedback_id"])
    if (not fb or fb.umo != umo or fb.persona_id != persona or fb.is_private or fb.target_member_id != member
            or fb.group_id != group_id(umo) or not FeedbackLineage(store).case(fb)):
        return None
    ids = {row["evidence_id"], fb.bot_evidence_id, *fb.evidence_ids}
    turns = {t.id: t for t in store.get_evidence_by_ids(umo, list(ids))}
    hub = getattr(handle, "hub", None)
    if turns.keys() != ids:
        return None
    for t in turns.values():
        if (t.persona_id != persona or t.group_id != fb.group_id or not isinstance(t.metadata, dict)
                or any(t.metadata.get(k) for k in _UNSAFE)
                or not learnable(hub, umo, t.sender_id if t.role == "user" else "", t.metadata)):
            return None
    turn, sent = turns[row["evidence_id"]], turns[fb.bot_evidence_id]
    # Feedback evidence also contains neighbouring messages (including other humans
    # and the bot). They must be visible, but are never authors of this correction.
    from ..store.quote_links import _match
    if (turn.sender_id != member or turn.role != "user" or sent.role != "assistant"
            or turn.timestamp < fb.replied_at or not _match(turn.metadata, turn.metadata.get("reply_to_id"))):
        return None
    return _resolve(turn, fb, sent.metadata)


def for_reply(runtime, ctx, persona):
    """Share the same checked projection across both blocks for this reply only."""
    if not ctx.group_id or group_id(ctx.umo) != ctx.group_id or ctx.extra.get("multi_speaker_ambient"):
        return None
    if any(ctx.extra.get(k) for k in _UNSAFE):
        return None
    return current(runtime.store, ctx.umo, persona, ctx.sender_id, runtime.config, runtime.handle)



def arm_fallback(runtime, ctx, persona):
    """Arm only inside the already authorized memory hook. Do not cache personal data."""
    ctx.extra.pop("_address_pending", None)
    if (ctx.group_id and ctx.sender_id and persona and enabled(runtime.config) and is_group_umo(ctx.umo)
            and not any(ctx.extra.get(k) for k in _UNSAFE)):
        ctx.extra["_address_pending"] = (ctx.umo, ctx.group_id, ctx.persona_id, ctx.sender_id, persona)


def bind_fallback(runtime):
    async def restore(ctx):
        # A timed out or failed recall may lose even local profile data. The
        # final group hook has already selected the recipient. Do not retry recall.
        pending = ctx.extra.pop("_address_pending", None)
        if (not isinstance(pending, tuple) or len(pending) != 5
                or pending[:4] != (ctx.umo, ctx.group_id, ctx.persona_id, ctx.sender_id)
                or "memory_injected_ids" in ctx.extra or ctx.extra.get("speculative_prefetch")
                or any(b.startswith("[member_impression]\n") for b in ctx.system_blocks)
                or any(ctx.extra.get(k) for k in _UNSAFE)):
            return ctx
        if not runtime._is_umo_allowed(ctx.umo, ctx.group_id, sender_id=ctx.sender_id):
            return ctx
        if not learnable(runtime.handle.hub, ctx.umo, ctx.sender_id, ctx.extra):
            return ctx
        address = await runtime.store.arun(lambda: for_reply(runtime, ctx, pending[-1]))
        if (address and not runtime.handle.disposed and enabled(runtime.config)
                and pending[:4] == (ctx.umo, ctx.group_id, ctx.persona_id, ctx.sender_id)
                and not any(ctx.extra.get(k) for k in _UNSAFE)
                and learnable(runtime.handle.hub, ctx.umo, ctx.sender_id, ctx.extra)):
            ctx.add_block("member_impression", address.guidance(ctx.sender_id))
        return ctx

    runtime.handle.use("finalize_reply_context", restore, priority=20)
