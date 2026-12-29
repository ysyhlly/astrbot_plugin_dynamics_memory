"""Resolve names within an authorized room, keeping participants distinct from aliases."""
from __future__ import annotations

import json
import re
from collections import defaultdict

from ..store import trait_sources
from .identity_preview import preview_rows
from .text_utils import jargon_matches

PREVIEW_USER = "peek_admin"
_NON_MEMBER = {"", "bot", "system", "assistant", PREVIEW_USER}
_COMMON = frozenset({
    "群友", "大家", "有人", "各位", "我们", "人家", "妈妈", "麻麻", "妈妈妈妈", "爸爸", "姐姐", "哥哥", "弟弟", "妹妹",
    "老师", "叔叔", "宝宝", "宝贝", "乖乖", "饱饱", "老婆", "老公", "猫猫", "小狗", "抱抱", "贴贴", "摸摸", "捏捏",
    "蹭蹭", "早安", "午安", "晚安", "你好", "笨蛋", "管理员透视", "群友A", "自己", "本人", "朋友", "大佬",
})
_GENERIC = _NON_MEMBER | {name.casefold() for name in _COMMON}


def _strings(raw):
    try:
        values = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return [v.strip() for v in values if isinstance(v, str) and v.strip()] if isinstance(values, list) else []


def usable_name(name):
    return (isinstance(name, str) and 1 < len(name.strip()) <= 48
            and name.strip().casefold() not in _GENERIC
            and not re.search(r"[\r\n]|回应了你的消息|(?:^|[\s(])(?:teased|pensamiento)\b", name, re.I))


def _possible_mention(store, where, params, scope, args, query, owners):
    """Fast negative check only. A hit must still pass full source and ambiguity validation."""
    text = query.casefold()
    if any(name in text for name in owners):
        return True
    if store.fetchone(f"SELECT 1 FROM chronicle_culture WHERE {where} AND kind='nickname' AND status='approved' LIMIT 1",
                      params):
        return True
    return bool(store.fetchone(
        f"""SELECT 1 FROM learning_traits WHERE {where} AND category='impression' AND status='active'{scope}
            AND CASE WHEN json_valid(value_json) THEN (
                (length(memory_fold(json_extract(value_json,'$.member_name'))) > 1 AND
                 instr(?, memory_fold(json_extract(value_json,'$.member_name'))) > 0)
                OR EXISTS (SELECT 1 FROM json_each(value_json,'$.aliases')
                           WHERE type='text' AND instr(?,memory_fold(value))>0)
            ) ELSE 0 END LIMIT 1""", (*args, text, text),
    ))


def directory(store, rooms, persona="", *, include_evidence=False, nickname_sources=None, preview_name="", mention_text=""):
    """Build a scoped name index. Only a reviewed nickname with one known owner can extend it."""
    where, params = store._umo_clause(rooms)
    if not params:
        return {}
    subset = preview_rows(store, rooms[0], persona, preview_name) if preview_name else None
    if preview_name and not subset:
        return {}
    hidden = {str(x["target_id"]) for x in store.fetchall(
        f"SELECT target_id FROM privacy_hides WHERE {where} AND target_type='member'", params)}
    members = {}
    by_room = defaultdict(lambda: defaultdict(set))
    owners = defaultdict(set)
    bot_names = set()
    for room in rooms:
        name = room.split(":", 1)[0].strip().casefold()
        if name:
            bot_names.add(name)
            if len(name) >= 4 and re.search(r"[\u4e00-\u9fff]", name):
                bot_names.add(name[-2:])

    def register(room, uid, name, count=0, card=False):
        if uid.casefold() in _NON_MEMBER:
            return
        by_room[room][uid.casefold()].add(uid)
        if name:
            by_room[room][name.casefold()].add(uid)
            owners[name.casefold()].add(uid)
        if uid in hidden:
            return
        item = members.setdefault(uid, dict(member_id=uid, member_name="", msg_count=0, aliases=[], has_impression=False))
        if name and not item["member_name"]:
            item["member_name"] = name
        item["msg_count"] = max(item["msg_count"], int(count or 0))
        item["has_impression"] |= card
        if name and name not in item["aliases"]:
            item["aliases"].append(name)

    for row in subset[0] if subset else store.fetchall(
        f"SELECT umo,member_id,member_name,message_count FROM social_members WHERE {where} ORDER BY last_seen DESC", params
    ):
        register(row["umo"], str(row["member_id"]), str(row["member_name"] or "").strip(), row["message_count"])
    scope = " AND persona_id IN ('',?)" if persona else ""
    args = (*params, persona) if persona else params
    if subset or (include_evidence and len(members) < 200):
        for row in subset[1] if subset else store.fetchall(
            f"SELECT umo,sender_id,sender_name,MAX(timestamp),COUNT(*) AS cnt FROM evidence WHERE {where} "
            f"AND hidden=0 AND role='user' AND sender_name!=''{scope} GROUP BY umo,sender_id ORDER BY cnt DESC", args
        ):
            register(row["umo"], str(row["sender_id"]), str(row["sender_name"] or "").strip(), row["cnt"])
    if mention_text and not _possible_mention(store, where, params, scope, args, mention_text, owners):
        return {}
    for row in subset[2] if subset else store.fetchall(
        f"SELECT id,revision,umo,member_id,value_json,status FROM learning_traits WHERE {where} AND category='impression' "
        f"AND (status='hidden' OR (status='active' AND {trait_sources.VISIBLE})){scope} ORDER BY updated_at DESC", args
    ):
        try:
            card = json.loads(row["value_json"])
        except (TypeError, ValueError):
            continue
        if not isinstance(card, dict):
            continue
        _separate_legacy_aliases(store, row["id"], row["revision"], card)
        room, uid = row["umo"], str(row["member_id"])
        if row["status"] != "active":
            # A hidden card can only veto ambiguous ownership, never nominate a member.
            names = card.get("aliases") if isinstance(card.get("aliases"), list) else []
            for alias in [card.get("member_name"), *names[:8]]:
                if usable_name(alias):
                    owners[alias.strip().casefold()].add(uid)
            continue
        register(room, uid, str(card.get("member_name") or "").strip(), card=True)
        if isinstance(card.get("aliases"), list):
            for alias in card["aliases"][:8]:
                if usable_name(alias):
                    register(room, uid, alias.strip(), card=True)
    # Free-form descriptions, other participants and proposed names are never identity evidence.
    for row in subset[3] if subset else store.fetchall(
        f"SELECT id,umo,name,aliases_json,subjects_json FROM chronicle_culture WHERE {where} "
        "AND kind='nickname' AND status='approved' ORDER BY updated_at DESC", params
    ):
        subjects = _strings(row["subjects_json"])
        targets = [by_room[row["umo"]].get(x.casefold(), set()) for x in subjects]
        if not targets or any(len(x) != 1 for x in targets):
            continue
        ids = set.union(*targets)
        if len(ids) != 1 or (uid := next(iter(ids))) not in members:
            continue
        for name in (row["name"], *_strings(row["aliases_json"])):
            if usable_name(name):
                owners[name.casefold()].add(uid)
                if nickname_sources is not None and uid not in by_room[row["umo"]].get(name.casefold(), ()):
                    nickname_sources.setdefault((uid, name), []).append(row["id"])
                if name not in members[uid]["aliases"]:
                    members[uid]["aliases"].append(name)
    for uid, item in members.items():
        item["member_name"] = item["member_name"] or uid
        item["aliases"] = [a for a in item["aliases"] if usable_name(a)
                           and a.casefold() not in bot_names and owners[a.casefold()] == {uid}
                           and (not a.isdecimal() or a == uid)]
    return members


def matched_members(members, query, excluded, valid, limit):
    """Resolve before excluding the speaker, so a shared alias cannot switch owners."""
    terms = []
    low = query.casefold()
    for uid, rec in members.items():
        for a in rec["aliases"]:
            if valid(a) and a.casefold() in low and jargon_matches(a, query):
                terms.append((len(a), uid, a))
    # Do not treat a short name embedded in another member's longer name as a second person.
    result = {}
    for _, uid, name in sorted(terms, reverse=True):
        if uid in excluded or uid in result:
            continue
        if any(other != uid and name.casefold() in longer.casefold()
               and name.casefold() not in low.replace(longer.casefold(), "")
               for _, other, longer in terms if len(longer) > len(name)):
            continue
        rec = members[uid]
        aliases = list(dict.fromkeys((name, *rec["aliases"])))[:6]
        result[uid] = {**rec, "aliases": aliases, "matched_alias": name}
    return sorted(result.values(), key=lambda r: (
        -len(r["matched_alias"]), -int(r["has_impression"]), -r["msg_count"], r["member_id"]
    ))[:max(0, int(limit))]


def preview_subject(store, room, persona, name):
    """The dashboard sends only a display name. Resolve exact unique names in this one room."""
    name = str(name or "").strip()
    if not usable_name(name):
        return None
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN")
        rows = directory(store, [room], persona, preview_name=name)
    found = [r for r in rows.values() if name.casefold() in {n.casefold() for n in r["aliases"]}]
    return found[0] if len(found) == 1 else None


_AUTOMATIC_REFRESH = {
    "impression_init", "impression_evolve", "interactive_backfill", "idle_refresh", "manual_refresh",
    "stale_refresh", "delta_refresh", "eligible_new",
}


def _separate_legacy_aliases(store, trait_id, revision, card):
    """Old generated cards mixed reviewed and independent names. Never rewrite their history."""
    if ("nickname_sources" in card or not isinstance(card.get("aliases"), list) or not card["aliases"]
            or not {"last_msg_count_at_refresh", "source_msg_count", "evidence_count"} <= card.keys()):
        return
    current = store.fetchone(
        "SELECT reason FROM learning_trait_revisions WHERE trait_id=? AND revision=?", (trait_id, revision),
    )
    if not current or current["reason"] not in _AUTOMATIC_REFRESH:
        return
    # Find the latest explicit edit even after many automatic refreshes.
    marks = ",".join("?" for _ in _AUTOMATIC_REFRESH)
    prior = store.fetchone(
        f"""SELECT value_json FROM learning_trait_revisions WHERE trait_id=? AND revision<?
            AND reason NOT IN ({marks}) AND reason NOT LIKE 'rollback to r%' ORDER BY revision DESC LIMIT 1""",
        (trait_id, revision, *_AUTOMATIC_REFRESH),
    )
    manual = set()
    if prior:
        old = store.loads_json(prior["value_json"], {})
        if isinstance(old, dict) and isinstance(old.get("aliases"), list):
            manual.update(v.casefold() for v in old["aliases"] if usable_name(v))
    names = [v for v in card["aliases"] if usable_name(v)]
    card["aliases"] = [v for v in names if v.casefold() in manual]
    card["nickname_sources"] = {v: [] for v in names if v.casefold() not in manual}


def project_nicknames(store, trait, cache):
    """Recheck derived aliases against live approvals without changing revision history."""
    card = trait.value
    _separate_legacy_aliases(store, trait.id, trait.revision, card)
    sources = card.pop("nickname_sources", None)
    if not isinstance(sources, dict) or not isinstance(card.get("aliases"), list):
        return
    scope = (trait.umo, trait.persona_id)
    if scope not in cache:
        if not sources:
            # Many rooms have no reviewed nicknames. Do not rebuild a whole roster to
            # project an empty set, and recheck the next time a new projection starts.
            key = (trait.umo, "has_approved_nicknames", None)
            if key not in cache:
                cache[key] = bool(store.fetchone(
                    "SELECT 1 FROM chronicle_culture WHERE umo=? AND kind='nickname' AND status='approved' LIMIT 1",
                    (trait.umo,),
                ))
            if not cache[key]:
                return
        live = {}
        members = directory(store, [trait.umo], trait.persona_id, include_evidence=True, nickname_sources=live)
        cache[scope] = (members, live)
    members, live = cache[scope]
    names = members.get(trait.member_id, {}).get("aliases", ())
    # A new approval can also supply a previously revoked name. Validate the
    # live subject and all its aliases, even if a refresh ran between reviews.
    for name in names:
        if ((trait.member_id, name) in live or name in sources) and name not in card["aliases"]:
            if len(card["aliases"]) < 6 and name != card.get("member_name"):
                card["aliases"].append(name)
    stale = [name for name in sources if usable_name(name) and name not in names]
    if not stale:
        return
    # Generated prose may repeat the supplied nickname. Suppress it on read
    # as well, including in the old-card anchor of the next refresh.
    pattern = re.compile("|".join(re.escape(x) for x in sorted(stale, key=len, reverse=True)), re.I)

    def clean(text):
        return pattern.sub(lambda _: card.get("member_name") or "该成员", text) if isinstance(text, str) else text

    card["summary"] = clean(card.get("summary"))
    for item in card.get("highlights", ()):
        if isinstance(item, dict):
            for field in ("tag", "detail"):
                item[field] = clean(item.get(field))
