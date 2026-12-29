"""Core Member Impression service: anti-noise distillation, steady evolution, mention resolution, and injection."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from chat_dynamics.sdk import ExtensionHandle
from chat_dynamics.sdk.model_profiles import supports as supports_local

from ..defaults import DEFAULT_CONFIG, DEFAULT_STOPWORDS, IMPRESSION_SYSTEM_PROMPT, IMPRESSION_TRAIT_KEY
from ..models import LearningTrait
from ..store import UnifiedMemoryStore
from .address_preferences import current
from .impression_memories import _loads_list, select_memories
from .impression_sources import MAX_SOURCES, RefreshInputs, Sources
from .learning import (
    LearningService,
    PersonaRedlineError,
    _clip,
    format_impression_compact,
    validate_persona_redlines,
)
from .member_exchanges import filter_memories, member_turns
from .member_identity import PREVIEW_USER, directory, matched_members, usable_name
from .runtime_helpers import background_provider
from .speaker_recall import detect_speaker_recall_intent, resolve_recall_umos
from .text_utils import build_fts_query, has_substantive_signal, parse_json_object

logger = logging.getLogger("dynamics_memory.impression")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MENTION_STOP = frozenset({
    "bot", "assistant", "system", "admin", "user", "unknown", "none", "null", "all", "everyone",
    "管理员", "群主", "群友", "大家", "各位", "有人", "没人", "朋友", "大佬", "萌新", "自己", "别人", "人家",
    "老师", "同学", "兄弟", "姐妹", "宝宝", "宝贝", "老婆", "老公", "小姐", "先生", "前辈", "后辈", "孩子",
    "人类", "今天", "昨天", "明天", "现在", "以前", "之后",
})
_IMPRESSION_CHAT_TIMEOUT_S = 40.0


def _cfg_num(cfg: dict[str, Any], key: str, default: float, *, as_int: bool = False) -> Any:
    raw = cfg.get(key)
    try:
        val = float(default) if (raw is None or raw == "") else float(raw)
    except (TypeError, ValueError):
        val = float(default)
    return int(val) if as_int else val


def _is_valid_mention_alias(alias: str, exclude_cf: set[str]) -> bool:
    clean = str(alias or "").strip()
    if not clean or clean.casefold() in exclude_cf or clean.casefold() in _MENTION_STOP or clean.casefold() in DEFAULT_STOPWORDS:
        return False
    if clean.isdigit():
        return len(clean) >= 6
    return len(clean) >= 2 if _CJK_RE.search(clean) else len("".join(c for c in clean if c.isalnum())) >= 3


def _collect_bot_stop_names(store: UnifiedMemoryStore, umos: Sequence[str], persona_id: str) -> set[str]:
    stops: set[str] = {persona_id.strip().casefold()} if persona_id else set()
    for u in umos:
        prefix = str(u).split(":", 1)[0].strip()
        if prefix:
            stops.add(prefix.casefold())
            if _CJK_RE.search(prefix) and len(prefix) >= 4:
                stops.add(prefix[-2:].casefold())
    if umos:
        umo_sql, umo_params = store._umo_clause(umos)
        if umo_params:
            rows = store.fetchall(f"SELECT DISTINCT sender_name FROM evidence WHERE {umo_sql} AND role = 'assistant' LIMIT 20", umo_params)
            stops.update(str(r["sender_name"]).strip().casefold() for r in rows if str(r.get("sender_name") or "").strip())
    return stops


def _direct_kin_terms(rows):
    """Only direct calls to the bot count, not quoted names or questions about a peer."""
    terms = set()
    for row in rows:
        if not row["interaction"] or row.get("to_peer"):
            continue
        body = re.sub(r"\[引用消息.*?\]|@[^\n]{1,48}?\(\d+\)|\[图片\]", "", row["text"]).strip()
        m = re.fullmatch(r"(?:抱抱|摸摸|蹭蹭|亲亲)?(妈妈|麻麻|妈咪|爸爸|爹爹)(?:抱抱|摸摸|蹭蹭|早安|晚安|亲亲)?[啊呀哦啦~～！!。]*", body)
        if m:
            terms.add(m[1])
    return sorted(terms)


def _unsupported_address(parsed, supported, umo):
    """A kinship term used with peers does not establish a way of addressing this bot."""
    platform = umo.split(":", 1)[0].strip()
    names = ["bot", "机器人"]
    if len(platform) >= 2 and re.search(r"[\u4e00-\u9fff]", platform):
        names.extend((re.escape(platform), re.escape(platform[-2:])))
    who = "(?:" + "|".join(names) + ")"
    kin = "(?:妈妈|麻麻|妈咪|爸爸|爹爹)"
    claim = rf"(?:{who}.{{0,18}}?(?:叫|喊|称呼).{{0,8}}?{kin}|(?:喊|叫|称呼){who}.{{0,8}}?{kin})"
    texts = [parsed.get("summary", "")]
    texts += [h.get("detail", "") if isinstance(h, dict) else h for h in (parsed.get("highlights") or [])]
    return any(t not in supported for text in texts for m in re.finditer(claim, str(text), re.I)
               for t in re.findall(kin, m[0]))


def _refresh_result(
    ok: bool, status: str, reason: str, umo: str, member_id: str, member_name: str,
    *, trait: dict[str, Any] | None = None, value: dict[str, Any] | None = None,
    materials_summary: dict[str, Any] | None = None, error: str = "",
) -> dict[str, Any]:
    return {
        "ok": ok, "status": status, "reason": reason, "umo": umo, "member_id": member_id,
        "member_name": member_name, "trait": trait, "value": value,
        "materials_summary": materials_summary or {}, "error": error,
    }


class ImpressionService:
    """Distills, evolves, resolves, and projects per-member core impression cards via learning_traits."""

    def __init__(
        self, store: UnifiedMemoryStore, learning: LearningService, handle: ExtensionHandle | None = None,
        config: dict[str, Any] | None = None, *, llm_chat: Callable[..., Awaitable[str]] | None = None,
        followup_queue: Any = None,
    ) -> None:
        self.store, self.learning, self.handle, self._llm_chat = store, learning, handle, llm_chat
        self.followup_queue = followup_queue
        if config is not None:
            for k, v in DEFAULT_CONFIG.items():
                config.setdefault(k, v)
            self.config = config
        else:
            self.config = dict(DEFAULT_CONFIG)

    # ---- Reading & Scope Resolution ---------------------------------------

    def _is_member_hidden(self, umo: str, member_id: str) -> bool:
        return self.store.fetchone(
            "SELECT 1 FROM privacy_hides WHERE umo = ? AND target_type = 'member' AND target_id = ?", (umo, str(member_id))
        ) is not None

    def _find_impression_in_umo(
        self, umo: str, member_id: str, *, persona_id: str = "", include_inactive: bool = False
    ) -> LearningTrait | None:
        if not member_id or member_id == PREVIEW_USER:
            return None
        traits = self.store.list_traits(umo, persona_id=persona_id, member_id=str(member_id), category="impression", status="all" if include_inactive else "active")
        return next((t for t in traits if t.trait_key == IMPRESSION_TRAIT_KEY), traits[0] if traits else None)

    def get_member_impression(
        self, umo: str, member_id: str, *, persona_id: str = "", include_hidden: bool = False,
        config: dict[str, Any] | None = None,
    ) -> LearningTrait | None:
        """Fetch active impression respecting group isolation, authorized private sharing, and privacy hides."""
        mid = str(member_id or "").strip()
        if not umo or not mid or (not include_hidden and self._is_member_hidden(umo, mid)):
            return None
        cfg = config if config is not None else self.config
        for u in resolve_recall_umos(umo, persona_id=persona_id, config=cfg):
            if not include_hidden and u != umo and self._is_member_hidden(u, mid):
                continue
            if (found := self._find_impression_in_umo(u, mid, persona_id=persona_id)) is not None:
                return found
        return None

    # ---- Eligibility & Incremental Evolution ------------------------------

    def _member_stats(self, umo: str, member_id: str) -> dict[str, Any]:
        sm = self.store.fetchone("SELECT member_name, message_count, last_seen FROM social_members WHERE umo = ? AND member_id = ?", (umo, member_id))
        ev = self.store.fetchone(
            "SELECT COUNT(*) AS cnt, MAX(timestamp) AS last_ts, "
            "(SELECT sender_name FROM evidence WHERE umo = ? AND sender_id = ? AND role = 'user' AND hidden = 0 "
            " AND sender_name != '' ORDER BY timestamp DESC LIMIT 1) AS last_name "
            "FROM evidence WHERE umo = ? AND sender_id = ? AND role = 'user' AND hidden = 0",
            (umo, member_id, umo, member_id),
        )
        sm_msgs, sm_last = (int(sm["message_count"] or 0), float(sm["last_seen"] or 0.0)) if sm else (0, 0.0)
        ev_cnt, ev_last = (int(ev["cnt"] or 0), float(ev["last_ts"] or 0.0)) if ev else (0, 0.0)
        name = (str(sm["member_name"] or "").strip() if sm else "") or (str(ev["last_name"] or "").strip() if ev else "")
        return {"member_name": name or member_id, "message_count": max(sm_msgs, ev_cnt), "social_msg_count": sm_msgs, "evidence_count": ev_cnt, "last_seen": max(sm_last, ev_last)}

    def _fetch_member_candidate_memories(
        self, umo: str, identities: Sequence[str], member_ev_ids: set[int], *, persona_id: str = "", limit: int = 160
    ) -> list[dict[str, Any]]:
        """Targeted member memory fetch via FTS5 + SQL LIKE + evidence linkage (no full-group top-N truncation)."""
        by_id: dict[int, dict[str, Any]] = {}
        tok = str(self.config.get("tokenizer", "builtin"))
        clean_idents = [str(x).strip() for x in dict.fromkeys(identities) if str(x).strip()]
        if fts_q := (build_fts_query(" ".join(clean_idents[:8]), tokenizer=tok, max_terms=16) if clean_idents else ""):
            for rec, _ in self.store.search_memories_fts([umo], fts_q, persona_id=persona_id, limit=limit):
                by_id[rec.id] = {
                    "id": rec.id, "atom_type": rec.atom_type, "content": rec.content,
                    "entities_json": json.dumps(rec.entities, ensure_ascii=False),
                    "evidence_ids_json": json.dumps(rec.evidence_ids), "importance": rec.importance, "created_at": rec.created_at,
                }
        p_sql = " AND (persona_id = '' OR persona_id = ?)" if persona_id else ""
        hidden_ev_ids = {int(r["id"]) for r in self.store.fetchall("SELECT id FROM evidence WHERE umo = ? AND hidden = 1", (umo,))}
        base_where = f"SELECT id, atom_type, content, entities_json, evidence_ids_json, importance, created_at FROM memories WHERE umo = ? AND status = 'active'{p_sql}"
        base_p: list[Any] = [umo, *([persona_id] if persona_id else [])]

        def _add_row(r: dict[str, Any]) -> None:
            mid_int = int(r["id"])
            if mid_int not in by_id and not (hidden_ev_ids and (set(_loads_list(r.get("evidence_ids_json"), as_int=True)) & hidden_ev_ids)):
                by_id[mid_int] = r

        if like_terms := [x for x in clean_idents if len(x) >= 2][:6]:
            or_sql = " OR ".join("(content LIKE ? OR entities_json LIKE ?)" for _ in like_terms)
            lp = [*base_p, *(v for term in like_terms for v in (f"%{term}%", f"%{term}%"))]
            for order_sql, sub_lim in (("created_at DESC", max(40, limit // 2)), ("created_at ASC", max(30, limit // 3))):
                for r in self.store.fetchall(f"{base_where} AND ({or_sql}) ORDER BY {order_sql} LIMIT ?", (*lp, sub_lim)):
                    _add_row(r)
        if member_ev_ids:
            ev_sample = sorted(member_ev_ids, reverse=True)[:60]
            ph = ",".join("?" for _ in ev_sample)
            ev_sql = f"{base_where} AND EXISTS (SELECT 1 FROM json_each(memories.evidence_ids_json) je WHERE CAST(je.value AS INTEGER) IN ({ph})) ORDER BY created_at DESC LIMIT ?"
            for r in self.store.fetchall(ev_sql, (*base_p, *ev_sample, max(30, limit // 2))):
                _add_row(r)
        return filter_memories(self.store, umo, persona_id, list(by_id.values()))

    def _count_member_interactions(self, umo: str, member_id: str, member_name: str, *, persona_id: str = "") -> int:
        rows = member_turns(self.store, umo, member_id, persona_id, _collect_bot_stop_names(self.store, [umo], persona_id))
        # A group recap mentioning a name is not an interaction with its owner.
        return sum(row["interaction"] for row in rows[:40])

    def check_member_eligibility(
        self, umo: str, member_id: str, *, persona_id: str = "", min_messages: int | None = None,
        min_interactions: int | None = None, now: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether a member qualifies for impression creation or incremental steady refresh."""
        mid, ref_now = str(member_id or "").strip(), (time.time() if now is None else float(now))
        req_msgs = _cfg_num(self.config, "impression_min_messages", 20, as_int=True) if min_messages is None else max(0, int(min_messages))
        req_ints = _cfg_num(self.config, "impression_min_interactions", 3, as_int=True) if min_interactions is None else max(0, int(min_interactions))
        stats, existing = self._member_stats(umo, mid), self._find_impression_in_umo(umo, mid, persona_id=persona_id)
        if self._is_member_hidden(umo, mid):
            return {"eligible": False, "needs_create": False, "needs_refresh": False, "reason": "hidden", "hidden": True, "has_impression": existing is not None, "interaction_count": 0, "delta_msgs": 0, "last_refresh": 0.0, **stats}
        inter_cnt = self._count_member_interactions(umo, mid, stats["member_name"], persona_id=persona_id) if stats["message_count"] < req_msgs else 0
        eligible = bool(mid and mid != PREVIEW_USER and stats["message_count"] > 0 and
                        (stats["message_count"] >= req_msgs or inter_cnt >= req_ints))
        if existing is None:
            return {"eligible": eligible, "needs_create": eligible, "needs_refresh": eligible, "reason": "eligible_new" if eligible else "below_threshold", "hidden": False, "has_impression": False, "interaction_count": inter_cnt, "delta_msgs": stats["message_count"], "last_refresh": 0.0, **stats}

        val = existing.value if isinstance(existing.value, dict) else {}
        last_refresh = float(val.get("updated_at") or existing.updated_at or 0.0)
        last_msg = int(val.get("last_msg_count_at_refresh", val.get("source_msg_count", 0)) or 0)
        delta = max(0, stats["message_count"] - last_msg, stats["evidence_count"] - int(val.get("evidence_count", 0) or 0))
        elapsed_s = max(0.0, ref_now - last_refresh)
        min_delta = _cfg_num(self.config, "impression_refresh_min_delta_msgs", 15, as_int=True)
        cooldown_s = _cfg_num(self.config, "impression_refresh_cooldown_hours", 24.0) * 3600.0
        stale_s = _cfg_num(self.config, "impression_refresh_stale_days", 7.0) * 86400.0
        has_new = (delta >= 1) or (stats["last_seen"] > last_refresh + 1.0)
        if not eligible:
            needs_refresh, reason = False, "below_threshold"
        elif delta >= min_delta and elapsed_s >= cooldown_s:
            needs_refresh, reason = True, "delta_refresh"
        elif elapsed_s >= stale_s and has_new:
            needs_refresh, reason = True, "stale_refresh"
        else:
            needs_refresh, reason = False, "up_to_date"
        return {"eligible": eligible, "needs_create": False, "needs_refresh": needs_refresh, "reason": reason, "hidden": False, "has_impression": True, "interaction_count": inter_cnt, "delta_msgs": delta, "last_refresh": last_refresh, **stats}

    def find_members_needing_refresh(
        self, umo: str = "", *, persona_id: str = "", limit: int = 10, min_messages: int | None = None,
        recent_days: float | None = None, only_missing: bool = False, now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Discover eligible members needing initial build or incremental refresh (idle tick & cold-start)."""
        ref_now, lim = (time.time() if now is None else float(now)), max(1, int(limit))
        cutoff = (ref_now - float(recent_days) * 86400.0) if (recent_days is not None and float(recent_days) > 0) else 0.0
        sm_w, ev_w = ("umo = ?" if umo else "1 = 1"), ("umo = ? AND role = 'user' AND hidden = 0" if umo else "role = 'user' AND hidden = 0")
        rows = self.store.fetchall(
            f"""
            WITH combined AS (
                SELECT umo, member_id, member_name, message_count AS msg_cnt, last_seen FROM social_members WHERE {sm_w}
                UNION ALL
                SELECT umo, sender_id AS member_id, MAX(sender_name) AS member_name, COUNT(*) AS msg_cnt, MAX(timestamp) AS last_seen
                FROM evidence WHERE {ev_w} GROUP BY umo, sender_id
            ),
            agg AS (
                SELECT umo, member_id, MAX(CASE WHEN member_name != '' THEN member_name ELSE NULL END) AS member_name,
                       MAX(msg_cnt) AS msg_cnt, MAX(last_seen) AS last_seen
                FROM combined WHERE member_id NOT IN ('', 'bot', 'system', 'peek_admin') GROUP BY umo, member_id
            )
            SELECT a.* FROM agg a
            LEFT JOIN privacy_hides ph ON ph.umo = a.umo AND ph.target_type = 'member' AND ph.target_id = a.member_id
            WHERE ph.target_id IS NULL AND (? <= 0 OR a.last_seen >= ?)
            ORDER BY a.msg_cnt DESC, a.last_seen DESC LIMIT ?
            """,
            (*((umo, umo) if umo else ()), cutoff, cutoff, max(lim * 8, 80)),
        )
        missing_out, refresh_out = [], []
        for r in rows:
            u, mid = str(r["umo"]), str(r["member_id"])
            elig = self.check_member_eligibility(u, mid, persona_id=persona_id, min_messages=min_messages, now=ref_now)
            if not elig["eligible"] or not elig["needs_refresh"]:
                continue
            item = {"umo": u, "member_id": mid, **elig}
            if elig["needs_create"]:
                missing_out.append(item)
            elif not only_missing:
                refresh_out.append(item)
            if len(missing_out) >= lim and (only_missing or len(missing_out) + len(refresh_out) >= lim * 2):
                break
        return (missing_out + refresh_out)[:lim]

    # ---- Material Gathering & Prompt Building -----------------------------

    def collect_member_materials(
        self, umo: str, member_id: str, *, persona_id: str = "", member_name: str = ""
    ) -> dict[str, Any]:
        """Collect compact, anti-crowd-recap materials for a single member inside one UMO."""
        mid = str(member_id or "").strip()
        stats = self._member_stats(umo, mid)
        eff_name = str(member_name or "").strip() or stats["member_name"]
        existing = self._find_impression_in_umo(umo, mid, persona_id=persona_id)
        persona_id = persona_id or (existing.persona_id if existing else "")
        sources = {}
        record = directory(self.store, [umo], persona_id, include_evidence=True, nickname_sources=sources).get(mid, {})
        names = [x for x in record.get("aliases", []) if usable_name(x)]
        address = current(self.store, umo, persona_id, mid, self.config, self.handle)
        if address:
            names = [address.preferred] if address.preferred else []
        # Historical display names help search, but never become preferred forms automatically.
        identities = list(dict.fromkeys([mid, *names]))
        name_idents = [x for x in identities if x != mid and len(x) >= 2] or ([eff_name] if eff_name else [])
        ident_cf_set = {x.casefold() for x in identities if x}

        u_turns = member_turns(self.store, umo, mid, persona_id, _collect_bot_stop_names(self.store, [umo], persona_id))
        member_ev_ids = {int(r["id"]) for r in u_turns}
        interactions, utterances, seen_utt = [], [], set()
        cue_turns = {}
        cited = Sources()
        for ur in u_turns:
            txt = _clip(str(ur["text"] or ""), 110)
            if not txt or len(txt) < 2 or not has_substantive_signal([{"text": txt, "sender_id": mid}]):
                continue
            eid, reply_bot = int(ur["id"]), ur["answer"]
            if ur["interaction"] and len(interactions) < 8:
                interactions.append(f"群友: {txt}" + (f" -> Bot回复: {_clip(reply_bot, 90)}" if reply_bot else ""))
                cited.include([eid, ur["answer_id"]] if reply_bot else [eid])
            elif len(utterances) < 12 and txt.casefold() not in seen_utt:
                seen_utt.add(txt.casefold())
                utterances.append(("对其他群友说（非对 Bot）：" if ur.get("to_peer") else "群内发言：") + txt)
                cited.include([eid])
            else:
                continue
            # Only the member's own samples, before adding prompt labels or an answer.
            if not ur.get("to_peer") and len(ur["text"]) <= 140 and len(cue_turns) < 4:
                cue_turns[eid] = ur["text"]

        mem_rows = self._fetch_member_candidate_memories(umo, identities, member_ev_ids, persona_id=persona_id, limit=180)
        trait_lines = cited.trait_lines(self.store.list_traits(umo, persona_id=persona_id, member_id=mid, status="active"))
        chosen_mems = select_memories(
            self.store, umo, mid, mem_rows, name_idents, ident_cf_set, names, cited,
        )
        rel_lines = [
            f"与 {r['member_b_name'] if r['member_a'] == mid else r['member_a_name']}（{r['intimacy_level']}·{r['tone']}，互动{r['hits']}次）"
            for r in (self.store.relations.paginate_relations(umo, member_id=mid, limit=3, offset=0).get("items") or ())
        ]
        # Keep the primary alias even when it happens to match today's display name.
        aliases = [x for x in names if x != mid and (x.casefold() != eff_name.casefold()
                   or (address and x == address.preferred))][:6]
        return {
            "umo": umo, "member_id": mid, "member_name": eff_name, "aliases": aliases, "stats": stats,
            "nickname_sources": {a: sources[mid, a] for a in aliases if not address and (mid, a) in sources},
            "preferred_name": address.preferred if address else "",
            "bot_terms": _direct_kin_terms(u_turns),
            "rejected_name": address.rejected if address else "",
            "memories": chosen_mems, "interactions": interactions, "utterances": utterances,
            "traits": trait_lines, "relations": rel_lines,
            "evidence_ids": sorted(cited.ids), "cue_turns": cue_turns,
        }

    def build_impression_prompt(
        self, materials: dict[str, Any], *, existing: LearningTrait | None = None
    ) -> tuple[str, str]:
        """Build (system_prompt, user_prompt) with bounded compact context and optional old-card anchor."""
        stats = materials.get("stats") or {}
        parts = [
            f"目标群友：{materials['member_name']}（ID: {materials['member_id']}）",
            f"已知昵称/别名：{'、'.join(materials.get('aliases') or []) or '无'}",
            f"本群活跃度：累计发言约 {stats.get('message_count', 0)} 条，存档样本 {stats.get('evidence_count', 0)} 条",
        ]
        parts.append("发言人和被称呼者要分清。只把本人说过或做过的事写给本人。"
                     "对别人的称呼、Bot 的错称、转述、接梗和角色台词均不能作为本人的姓名、性别、亲属或恋爱关系证据。"
                     "只使用上面已经核实的别名。群名片会变化，有本人更正时优先使用更正后的称呼。")
        if materials.get("preferred_name"):
            parts.append(f"本人明确要求被称为「{materials['preferred_name']}」。不要使用旧称。")
        if existing is not None and isinstance(existing.value, dict) and (old_card := format_impression_compact(existing, title=materials["member_name"])):
            parts.append("【已有核心印象卡（请以此为主干，仅按新增稳定证据微调补充，勿被单次玩笑洗掉长期印象）】\n" + old_card)
        if materials.get("traits"):
            parts.append("【已有成员画像/好感与习惯特征】\n" + "\n".join(materials["traits"][:8]))
        if materials.get("memories"):
            parts.append("【已筛选个人相关记忆（已过滤大杂烩，仍请忽略无关群大事）】\n" + "\n".join(f"- {m}" for m in materials["memories"][:14]))
        if materials.get("interactions"):
            parts.append("【与 Bot 的典型互动片段】\n" + "\n".join(f"- {s}" for s in materials["interactions"][:8]))
        if materials.get("utterances"):
            parts.append("【代表性发言样本（感受语气、习惯与关注点）】\n" + "\n".join(f"- {u}" for u in materials["utterances"][:12]))
        if materials.get("relations"):
            parts.append("【群内常见互动圈】" + "；".join(materials["relations"][:3]))
        parts.append("请严格按系统提示输出单行紧凑 JSON。")
        return IMPRESSION_SYSTEM_PROMPT, "\n\n".join(parts)[:4200]

    def save_impression(
        self, umo: str, member_id: str, value: dict[str, Any], *, persona_id: str = "",
        evidence_ids: list[int] | None = None, reason: str = "impression_refresh", actor: str = "system",
        nickname_sources: dict[str, list[int]] | None = None,
        materials_digest: str = "",
    ) -> LearningTrait:
        """Validate persona redlines and persist impression card (short transaction + revision history)."""
        mid = str(member_id or "").strip()
        if not umo or not mid or mid == PREVIEW_USER:
            raise ValueError("'umo' and 'member_id' are required.")
        if nickname_sources is not None:
            # Separate origins before validation can shorten an alias.
            value = {**value, "aliases": [a for a in value.get("aliases", ()) if a not in nickname_sources]}
        checked = validate_persona_redlines("impression", IMPRESSION_TRAIT_KEY, value, extra_forbidden=self.learning._extra_forbidden())
        checked.setdefault("updated_at", time.time())
        if materials_digest:
            checked["materials_digest"] = materials_digest
        if nickname_sources is not None:
            # Never let a reviewed name become an independent card alias on
            # the next refresh, including when the LLM echoes it in prose.
            checked["nickname_sources"] = nickname_sources
        existing = self._find_impression_in_umo(umo, mid, persona_id=persona_id, include_inactive=True)
        eff_persona = existing.persona_id if existing is not None else persona_id
        trait = LearningTrait(
            umo=umo, persona_id=eff_persona, member_id=mid, category="impression", trait_key=IMPRESSION_TRAIT_KEY,
            value=checked, evidence_ids=[int(i) for i in dict.fromkeys(evidence_ids or []) if int(i) > 0][:MAX_SOURCES],
        )
        saved, _ = self.store.upsert_trait(trait, reason=reason, actor=actor)
        return self.store.get_trait(saved.id) if nickname_sources is not None else saved

    async def _invoke_llm(
        self, umo: str, system_prompt: str, user_prompt: str, *, llm_chat: Callable[..., Awaitable[str]] | None = None
    ) -> str:
        if (fn := llm_chat or self._llm_chat) is not None:
            return str(await fn(user_prompt, system=system_prompt) or "")
        if self.handle is None:
            raise RuntimeError("No ExtensionHandle or llm_chat callback configured for ImpressionService.")
        llm_pid = background_provider(self.config)
        opts = {"group_sampling": "member_impression"} if supports_local(llm_pid, "structured") else {}
        return str(await self.handle.llm.chat(
            user_prompt, system=system_prompt, provider_id=llm_pid, timeout=_IMPRESSION_CHAT_TIMEOUT_S,
            umo=umo, call_type="member_impression", **opts,
        ) or "")

    async def refresh_member_impression(
        self, umo: str, member_id: str, *, persona_id: str = "", member_name: str = "",
        force: bool = False, dry_run: bool = False, reason: str = "", actor: str = "system",
        llm_chat: Callable[..., Awaitable[str]] | None = None,
    ) -> dict[str, Any]:
        """Build or incrementally evolve a member's core impression card."""
        mid = str(member_id or "").strip()
        if self.config.get("learning_enabled") is False:
            return _refresh_result(True, "skipped", "learning_disabled", umo, mid, member_name)
        if not mid or mid == PREVIEW_USER:
            return _refresh_result(False, "skipped", "invalid_member", umo, mid, "")
        if not persona_id:
            old = await self.store.arun(lambda: self._find_impression_in_umo(umo, mid))
            if old:
                persona_id = old.persona_id
            else:
                latest = await self.store.afetchone(
                    "SELECT persona_id FROM evidence WHERE umo=? AND sender_id=? AND hidden=0 AND role='user' "
                    "AND persona_id!='' ORDER BY timestamp DESC,id DESC LIMIT 1", (umo,mid))
                persona_id = latest["persona_id"] if latest else ""
        elig = await self.store.arun(lambda: self.check_member_eligibility(umo, mid, persona_id=persona_id))
        if elig["hidden"]:
            return _refresh_result(False, "skipped", "hidden", umo, mid, elig["member_name"])
        if not force and not elig["needs_refresh"]:
            return _refresh_result(True, "skipped", elig["reason"], umo, mid, elig["member_name"])

        try:
            inputs = await self.store.arun(lambda: RefreshInputs.capture(self, umo, mid, persona_id, member_name))
        except ValueError:
            return _refresh_result(False, "skipped", "invalid_sources", umo, mid, member_name)
        existing, materials = inputs.existing, inputs.materials
        mat_sum = {k: len(materials[k]) for k in ("memories", "interactions", "utterances", "traits")} | {"message_count": materials["stats"]["message_count"]}
        if not materials["evidence_ids"] and not force:
            return _refresh_result(True, "skipped", "no_member_sources", umo, mid, materials["member_name"], materials_summary=mat_sum)
        if not (materials["memories"] or materials["interactions"] or materials["utterances"] or materials["traits"]):
            return _refresh_result(True, "skipped", "no_materials", umo, mid, materials["member_name"], materials_summary=mat_sum)

        if not force and not dry_run and existing and existing.value.get("materials_digest") == inputs.digest:
            return _refresh_result(True, "skipped", "unchanged_materials", umo, mid, materials["member_name"],
                                   materials_summary=mat_sum)
        sys_prompt, user_prompt = self.build_impression_prompt(materials, existing=inputs.anchor)
        if dry_run:
            return _refresh_result(True, "dry_run", "dry_run", umo, mid, materials["member_name"], trait=existing.to_dict() if existing else None, materials_summary=mat_sum)

        try:
            parsed = parse_json_object(await self._invoke_llm(umo, sys_prompt, user_prompt, llm_chat=llm_chat))
            if self.config.get("learning_enabled") is False:
                return _refresh_result(True, "skipped", "learning_disabled", umo, mid, member_name)
            if isinstance(parsed.get("highlights"), list):
                parsed["highlights"] = parsed["highlights"][:5]
            # A generated nickname is a suggestion, never an identity link.
            rejected = materials.get("rejected_name")
            if rejected and rejected in str((parsed.get("summary"), parsed.get("highlights"))):
                return _refresh_result(False, "skipped", "rejected_address", umo, mid, materials["member_name"])
            payload = {
                "highlights": parsed.get("highlights"), "summary": parsed.get("summary"),
                "aliases": materials["aliases"][:6],
                "member_name": materials["member_name"], "evidence_count": materials["stats"]["evidence_count"],
                "source_msg_count": materials["stats"]["message_count"],
                "last_msg_count_at_refresh": materials["stats"]["message_count"], "updated_at": time.time(),
            }
            if _unsupported_address(parsed, materials.get("bot_terms", []), umo):
                return _refresh_result(False, "skipped", "unsupported_bot_address", umo, mid, materials["member_name"])
            eff_reason = reason or ("impression_evolve" if existing else "impression_init")
            saved = await self.store.arun(lambda: inputs.save(self, persona_id, payload, eff_reason, actor))
            if self.followup_queue is not None:
                await self.store.arun(
                    lambda: self.followup_queue.capture_from_impression(umo, mid, materials["member_name"], materials, persona_id=persona_id)
                )
            return _refresh_result(True, "updated" if existing else "created", eff_reason, umo, mid, materials["member_name"], trait=saved.to_dict(), value=saved.value, materials_summary=mat_sum)
        except (PersonaRedlineError, ValueError, RuntimeError, Exception) as exc:
            logger.warning("Impression refresh failed for %s/%s: %s", umo, mid, exc)
            return _refresh_result(False, "error", "llm_or_validation_error", umo, mid, materials["member_name"], materials_summary=mat_sum, error=str(exc)[:240])

    # ---- Mentioned Members Resolution & Prompt Context Block --------------

    def resolve_mentioned_members(
        self, umo: str, query: str, *, exclude_member_ids: Sequence[str] = (),
        persona_id: str = "", max_members: int | None = None, config: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Detect other group members mentioned/asked about in query via nicknames, aliases, and impression cards."""
        clean_q = str(query or "").strip()
        cfg = config if config is not None else self.config
        cap = _cfg_num(cfg, "impression_max_mentioned", 2, as_int=True) if max_members is None else max(0, int(max_members))
        umos = resolve_recall_umos(umo, persona_id=persona_id, config=cfg) if (umo and clean_q and cap > 0) else []
        if not umos:
            return []

        exclude_ids = {str(x).strip() for x in exclude_member_ids if str(x).strip()} | {"", "bot", "system"}
        bot_stops = _collect_bot_stop_names(self.store, umos, persona_id)
        members = directory(self.store, umos, persona_id, include_evidence=True, mention_text=clean_q)
        return matched_members(members, clean_q, exclude_ids, lambda a: _is_valid_mention_alias(a, bot_stops), cap)

    def build_reply_impression_block(
        self, umo: str, *, persona_id: str = "", sender_id: str = "", sender_name: str = "",
        query: str = "", config: dict[str, Any] | None = None, max_chars: int = 1600, address=...,
    ) -> tuple[str, list[str]]:
        """Render concise [member_impression] block for current speaker + mentioned group members."""
        cfg = config if config is not None else self.config
        if address is ...:
            address = current(self.store, umo, persona_id, sender_id, cfg, self.handle)
        if cfg.get("impression_enabled", True) is False or cfg.get("learning_enabled", True) is False:
            return (address.guidance(sender_id) if address else ""), []
        budget, sections, focus_terms, used = max(240, int(max_chars or 1600)), [], [], 0

        def _push(block: str) -> None:
            nonlocal used
            if not block:
                return
            space = budget - used
            if len(block) > space:
                summary, _, tags = block.partition("\n  特点：")
                if len(summary) > space:
                    return
                block = summary
                for idx, tag in enumerate(tags.split("；") if tags else []):
                    extra = ("\n  特点：" if not idx else "；") + tag
                    if len(block) + len(extra) > space:
                        break
                    block += extra
            sections.append(block)
            used += len(block) + 1

        sid = str(sender_id or "").strip()
        if address:
            _push(address.guidance(sid))
        mentioned = self.resolve_mentioned_members(umo, query, exclude_member_ids=(sid,) if sid else (), persona_id=persona_id, config=cfg) if query else []
        if sid and (spk := self.get_member_impression(umo, sid, persona_id=persona_id, config=cfg)) is not None:
            val = spk.value if isinstance(spk.value, dict) else {}
            label = str(sender_name or val.get("member_name") or sid).strip()
            title = f"当前发言人 ({sid})" if address else f"当前发言人 {label}({sid})"
            _push(format_impression_compact(spk, title=title, address=address))
            if query and not mentioned and detect_speaker_recall_intent(query, sender_id=sid, sender_name=label) != "none":
                focus_terms.extend(str(t).strip() for t in (label, *(val.get("aliases") or ())) if str(t or "").strip())

        for m in mentioned:
            focus_terms.extend(str(t).strip() for t in (m.get("matched_alias"), m.get("member_name")) if str(t or "").strip())
            if (mt := self.get_member_impression(umo, m["member_id"], persona_id=persona_id, config=cfg)) is not None:
                other = current(self.store, umo, persona_id, m["member_id"], cfg, self.handle)
                display = other.preferred if other else m["member_name"]
                title = f"被提及群友 {display}({m['member_id']})"
                _push(format_impression_compact(mt, title=title, address=other))

        return "\n".join(sections), list(dict.fromkeys(focus_terms))[:8]
