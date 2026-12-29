"""Evidence-bound, reply-only continuations for unfinished work and explicit plans."""

from __future__ import annotations

import re
import time
from datetime import datetime

from chat_dynamics.sdk.growth import group_scope, plain

from ..store.chronicle_sources import revoked
from ..store.cue_sources import VISIBLE_CUE, cue_origin
from ..store.trait_sources import EDIT_KEY
from .growth_sources import _SENSITIVE
from .runtime_helpers import message_body

CATEGORY = "continuation"

# Require the same concrete subject, never a shared verb like '写' or '继续'.
_SUBJECTS = tuple(re.compile(pattern, re.I) for pattern in (
    r"论文|毕业设计|毕设", r"报告|汇报稿", r"作业|习题册", r"简历|求职信", r"课件|幻灯片|ppt",
    r"画稿|线稿|插画|草图|上色|画完这幅画", r"稿子|书稿|初稿|文稿", r"小说|连载|大纲|章节",
    r"视频|剪辑|素材|成片|短片", r"照片|相册|修图", r"录音|配音", r"代码|程序|修bug|调试|补丁",
    r"模型训练|训练模型|训练任务", r"服务器|部署", r"装机|组装电脑|装电脑", r"拼图", r"积木|乐高",
    r"歌单|曲目单", r"攻略|配装表", r"桌游|跑团", r"食谱|菜谱", r"蛋糕|烘焙", r"快递|包裹",
    r"搬家|搬东西", r"行李|收拾箱子", r"旅行计划|行程表", r"测试结果|测试报告",
    r"主线|剧情任务", r"支线任务|支线剧情", r"开荒|攻坚", r"拼装|手办|模型涂装", r"地图编辑|地图制作",
    r"插件|模组|mod包", r"设定集|角色卡|世界书", r"分镜|脚本分镜", r"海报|封面图", r"翻译|汉化",
    r"面试准备|求职准备", r"练琴|练歌|练字", r"健身计划|跑步计划", r"手账|日记本", r"复习计划|备考",
    r"3D打印|建模", r"调色|后期", r"大扫除|整理房间",
))
_OPEN = re.compile(r"还(?:没|差|剩|缺|卡|要|得)|没(?:写|做|改|修|画|剪|录|拼|看|读|弄|调|拍|装|交|发|整理)完|未完成|做到一半|写到一半|卡在|卡住|差一点|剩最后|只.{0,5}一半")
_AGREED = re.compile(r"答应|约好|约定|说好|回头.{0,8}(?:发|给|传|分享|继续)|(?:明天|明早|明晚|后天|下次|改天).{0,15}(?:给你|发你|传你|一起|接着|继续|再发|分享)")
_RESUME = re.compile(r"接着|继续|接上|有进展|进度|进展|有后续|还差|还剩|还在|还没|卡住|卡在|昨天那|之前那|前天那|说好|约好|约定|答应|上次那|又(?:写|做|改|修|画|剪|录|拼|调|试)|改了|写了|做到|写到|改到|新一版|发给你|发你|给你看|来交|开工|开写|开画|开剪|动笔|重写|重画|重新|开始(?:写|画|改|剪|做|调试|整理)")
_FINISHED = re.compile(r"(?<!没)(?:写|做|改|修|画|剪|录|拼|读|弄|调|装|交|发|搬|整理)完(?:[了啦咯！。!]|$)|已(?:经)?.{0,6}(?:交|发|弄好|搞定|结束|完成|做好)|(?:定稿|收工|交稿|交了|提交了|发完|发了|搞定|弄好|大功告成|做完了|做完啦|结束了|完成了|解决了|修好了|交上去|写好了|画好了|发过去了|寄出了|收到了|到手了)|不(?:用|再|弄|做|写|画|发|改|剪|看|搞)了|算了|放弃|撤回|不必了|不用管|不需要了")
_UNCLEAR = re.compile(r"[?？]|(?:如果|假如|要是|可能|也许|假设|想不想|要不要|算不算|提醒我|请提醒|转发|代发|代写|帮我写|帮我做|别人|据说|转述|听说|他|她|室友|同事|朋友|同学|你说过|说你|我[哥姐弟妹]|你(?:的|说|答应|还没|帮我|写|画|做|改))|[“「『\"<>]|(?:吗|么|没)[呀啊呢。!！ ]*$")
_FLAGS = ("social_learning_disabled", "peek_mode", "multi_speaker_ambient", "forwarded", "at_all",
          "proactive", "autonomy", "shadow", "image_attachments", "reply_image_attachments", "image_blocked", EDIT_KEY)


def _subjects(text: str) -> frozenset:
    titles = re.findall(r"《([^《》\r\n]{2,24})》", text)
    if titles:
        return frozenset({f"title:{titles[0]}"}) if len(titles) == 1 else frozenset()
    found = [pattern for pattern in _SUBJECTS if pattern.search(text)]
    return frozenset(found) if 1 <= len(found) <= 2 else frozenset()


def safe_text(text: str) -> bool:
    return bool(4 <= len(text) <= 140 and plain(text) and not _SENSITIVE.search(text) and not _UNCLEAR.search(text))


def addressed(meta: dict, *, required: bool, private: bool = False) -> bool:
    if revoked(meta) or (not private and meta.get("is_private")) or any(meta.get(key) for key in _FLAGS):
        return False
    route = meta.get("routing") or {}
    target = meta.get("feedback_target")
    if not isinstance(route, dict) or isinstance(target, dict) and target.get("kind") == "other":
        return False
    if (meta.get("reply_to_id") or meta.get("reply_text") or meta.get("reply_sender_id")
            or meta.get("reply_to_sender_id")) and not (meta.get("reply_to_bot") or route.get("explicit_reply_to_bot")):
        return False
    targets = route.get("addressee_ids") or ()
    mentions = meta.get("mentioned_ids") or ()
    if not isinstance(targets, (list, tuple)) or not isinstance(mentions, (list, tuple)):
        return False
    if targets and (not route.get("bot_is_addressee") or len(targets) != 1):
        return False
    if mentions and (len(mentions) != 1 or not (meta.get("mentions_bot") or route.get("explicit_mention"))):
        return False
    return not required or bool(meta.get("mentions_bot") or meta.get("reply_to_bot") or any(
        route.get(k) for k in ("explicit_mention", "vocative_mention", "explicit_reply_to_bot", "ongoing_bot_thread")
    ))


def source_ok(turn) -> bool:
    text = message_body(turn.text, turn.metadata.get("mentioned_ids"))
    if not (turn.role == "user" and not turn.hidden and turn.persona_id and turn.group_id
            and group_scope(turn.umo, turn.group_id) and 4 <= len(text) <= 140):
        return False
    if not (_OPEN.search(text) or _AGREED.search(text)) or not _subjects(text) or _FINISHED.search(text) or not safe_text(text):
        return False
    if not addressed(turn.metadata, required="你" in text):
        return False
    return bool(re.search(r"我|咱们|说好|约好|约定", text) or addressed(turn.metadata, required=True))


def resume(text: str) -> bool:
    return bool(safe_text(text) and not _FINISHED.search(text) and _RESUME.search(text) and _subjects(text))


def same_subject(seed: str, text: str) -> bool:
    left, right = _subjects(seed), _subjects(text)
    return bool(left and right and (left & right))


def closed(seed: str, text: str) -> bool:
    if not _FINISHED.search(text):
        return False
    return same_subject(seed, text) or (len(text) <= 12 and not _subjects(text))


def capture(queue, turn) -> None:
    """Runs inside the existing idempotent ingestion transaction, never on idle."""
    from .cue_context import inspect_cue, invalidated

    if (queue.config.get("learning_enabled") is False or queue.config.get("followup_queue_enabled") is False
            or not source_ok(turn) or invalidated(turn.text)):
        return
    now = time.time()
    if not 0 < turn.timestamp <= now:
        return
    pending = queue.store.fetchall(f"""SELECT * FROM followup_cues AS f WHERE umo=? AND member_id=? AND persona_id=?
        AND category='continuation' AND status='pending' AND expires_at>? AND {VISIBLE_CUE} LIMIT 2""",
        (turn.umo, turn.sender_id, turn.persona_id, now))
    if any(same_subject(r["summary"], turn.text) and (r["injected_at"] or inspect_cue(
        queue.store, r, now, proactive=False, persona_id=turn.persona_id)) for r in pending):
        return
    body = message_body(turn.text, turn.metadata.get("mentioned_ids"))
    queue.enqueue_cue(umo=turn.umo, group_id=turn.group_id, member_id=turn.sender_id, member_name=turn.sender_name,
                      persona_id=turn.persona_id, category=CATEGORY, summary=body, source_evidence_ids=[turn.id], now=now)


def _overlapping(store, umo, member_id, persona_id, evidence_ids):
    """One original turn cannot seed a second cue via a different extraction path."""
    if not evidence_ids:
        return []
    return store.fetchall("""SELECT * FROM followup_cues WHERE umo=? AND member_id=? AND persona_id=?
        AND EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(source_evidence_ids_json)
            THEN source_evidence_ids_json ELSE '[]' END) WHERE value IN (SELECT value FROM json_each(?)))
        ORDER BY id DESC""", (umo, member_id, persona_id, store.dumps_json(list(evidence_ids))))


def existing_cue(store, umo, member_id, persona_id, evidence_ids):
    return next(iter(_overlapping(store, umo, member_id, persona_id, evidence_ids)), None)


def link_extraction(store, memory, turn_map: dict, persona_id: str) -> bool:
    """Keep edits and forget operations effective when extraction follows an earlier capture."""
    authors = {turn_map[eid].sender_id for eid in memory.evidence_ids
               if eid in turn_map and turn_map[eid].role == "user"}
    pid = persona_id or memory.persona_id
    duplicate = False
    for member in authors:
        matches = _overlapping(store, memory.umo, member, pid, memory.evidence_ids)
        if not matches:
            continue
        duplicate = True
        pending = [row for row in matches if row["status"] == "pending"]
        if not pending:
            continue
        row = pending[0]
        ids = store.loads_json(row["source_evidence_ids_json"], [])
        if len(pending) != 1 or set(ids) != set(memory.evidence_ids):
            store.executemany("UPDATE followup_cues SET status='expired' WHERE id=? AND status='pending'",
                              [(item["id"],) for item in pending])
            continue
        if row["source_memory_id"] or not memory.id:
            continue
        summary = memory.content.strip()[:140]
        ambiguous = row["category"] == CATEGORY and not same_subject(row["summary"], summary)
        if ids != memory.evidence_ids or not safe_text(summary) or ambiguous:
            # A merged summary cannot keep a less-restricted second copy alive.
            store.execute("UPDATE followup_cues SET status='expired' WHERE id=? AND status='pending'", (row["id"],))
            continue
        anchor = min(turn_map[eid].timestamp for eid in ids if eid in turn_map)
        origin = cue_origin(store, memory.umo, pid, ids, memory.id, summary, anchor, 72)
        if origin:
            revision, digest, anchor, ttl = origin
            store.execute("""UPDATE followup_cues SET source_memory_id=?, source_memory_revision=?,
                             source_evidence_digest=?, summary=?, expires_at=min(expires_at, ?)
                             WHERE id=? AND status='pending' AND source_memory_id IS NULL""",
                          (memory.id, revision, digest, summary, anchor + ttl * 3600, row["id"]))
    return duplicate or any(source_ok(turn_map[eid]) for eid in memory.evidence_ids if eid in turn_map)


def applies(row, persona_id: str, query: str, now: float, facts: dict) -> bool:
    from .cue_context import invalidated

    if invalidated(query) or not safe_text(row["summary"]):
        return False
    if row["persona_id"] != persona_id or not persona_id or not resume(query) or not same_subject(row["summary"], query):
        return False
    today = datetime.fromtimestamp(now).date()
    if today <= datetime.fromtimestamp(facts["source_at"]).date():
        return False
    return not facts["event_day"] or facts["event_day"] <= today.isoformat()
