"""Chat command & LLM tool handlers for Memory, Learning, Social Relations, and Group Chronicle."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import MemoryRecord, compute_ttl
from ..store import ChronicleStore, UnifiedMemoryStore
from ..store.source_checks import LABELS, source_kind
from . import raw_query, raw_recall
from .avatar_cache import fetch_qq_avatars
from .chronicle import ChronicleService
from .command_helpers import (  # noqa: F401 - re-exported for backward compatibility
    build_image_chain,
    cmd_plain,
    event_at_target,
    event_is_admin,
    event_sender,
    event_umo,
    extract_after_cmd,
    normalize_persona_id,
    parse_chronicle_style,
    resolve_event_persona,
    stop_event,
    suppress_llm,
)
from .impression import ImpressionService
from .learning import LearningService
from .memory_mode import raw_enabled
from .recall import HybridRecallService
from .relation_graph import build_social_graph, render_social_graph_png
from .text_utils import index_text

_RECOMPILE_KEYWORDS: frozenset[str] = frozenset({"重编", "重新编纂", "refresh", "new", "recompile"})


class MemoryCommandSuite:
    """Pure async handlers backing AstrBot @filter.command and @filter.llm_tool entrypoints."""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        chronicle_store: ChronicleStore,
        recall: HybridRecallService,
        learning: LearningService,
        chronicle: ChronicleService,
        config: dict[str, Any],
        *,
        impression: ImpressionService | None = None,
    ) -> None:
        self.store = store
        self.cstore = chronicle_store
        self.recall = recall
        self.learning = learning
        self.chronicle = chronicle
        self.config = config
        self.impression = impression or getattr(learning, "impression_service", None) or ImpressionService(
            store, learning, config=config
        )

    # ---- Chat Commands ----------------------------------------------------

    async def cmd_catchup(self, runtime, context, event, query="", *, timeline=False):
        from .catchup_binding import command

        text = await command(runtime, context, event, query, timeline=timeline)
        if text is not None:
            try:
                yield cmd_plain(event, text)
            finally:
                stop_event(event)

    async def cmd_memory_status(self, umo: str) -> str:
        def _query() -> str:
            ev = int((self.store.fetchone("SELECT COUNT(*) AS c FROM evidence WHERE umo = ? AND hidden = 0", (umo,)) or {}).get("c", 0))
            mem = int((self.store.fetchone("SELECT COUNT(*) AS c FROM memories WHERE umo = ? AND status = 'active'", (umo,)) or {}).get("c", 0))
            rev = int((self.store.fetchone("SELECT COUNT(*) AS c FROM review_queue WHERE umo = ? AND status = 'pending'", (umo,)) or {}).get("c", 0))
            tr = int((self.store.fetchone("SELECT COUNT(*) AS c FROM learning_traits WHERE umo = ? AND status = 'active'", (umo,)) or {}).get("c", 0))
            rel = int((self.store.fetchone("SELECT COUNT(*) AS c FROM social_relations WHERE umo = ?", (umo,)) or {}).get("c", 0))
            evs = int((self.store.fetchone("SELECT COUNT(*) AS c FROM chronicle_events WHERE umo = ? AND status = 'admitted'", (umo,)) or {}).get("c", 0))
            cul = int((self.store.fetchone("SELECT COUNT(*) AS c FROM chronicle_culture WHERE umo = ? AND status = 'approved'", (umo,)) or {}).get("c", 0))
            return (
                f"【群间记忆状态】\n"
                f"• 有效记忆：{mem} 条｜原文证据：{ev} 条｜待审队列：{rev} 条\n"
                f"• 学习特征：{tr} 条｜社交关系：{rel} 对\n"
                f"• 群史事件：{evs} 件｜群梗文化：{cul} 条"
            )

        return await self.store.arun(_query)

    async def cmd_search_memory(self, umo: str, query: str, *, persona_id: str = "", top_k: int = 5) -> str:
        clean_q = str(query or "").strip()
        if not clean_q:
            return "请输入检索关键词，例如：/搜索记忆 抹茶"
        hits = await self.recall.recall(umo, clean_q, persona_id=persona_id, top_k=max(1, min(int(top_k), 10)), touch=False)
        if not hits:
            return f"未找到与「{clean_q}」相关的记忆。"
        lines = [f"【记忆检索：{clean_q}】（命中 {len(hits)} 条）"]
        for idx, h in enumerate(hits, 1):
            ev_info = f" [ev:{','.join(str(i) for i in h.evidence_ids[:3])}]" if h.evidence_ids else ""
            provenance = LABELS[source_kind(h.metadata, h.evidence_ids)]
            lines.append(f"{idx}. #{h.memory_id} ({h.atom_type} | {h.score:.2f}) {h.content[:120]}{ev_info} [{provenance}]")
        return "\n".join(lines)

    async def cmd_forget_memory(self, umo: str, memory_id_raw: str, *, is_admin: bool = True) -> str:
        if not is_admin:
            return "仅管理员可执行遗忘记忆操作。"
        try:
            mid = int(str(memory_id_raw or "").strip().lstrip("#"))
        except ValueError:
            return "请提供有效记忆 ID，例如：/遗忘 42"

        if not 0 < mid < 2**63:
            return "请提供有效记忆 ID，例如：/遗忘 42"

        def _forget() -> str:
            rec = self.store.get_memory(mid)
            if rec is None or rec.umo != umo:
                return f"本会话未找到记忆 #{mid}。"
            if rec.status != "forgotten":
                self.store.update_memory_status(mid, "forgotten")
            return f"已遗忘记忆 #{mid}，本会话不再使用该条记忆。"

        return await self.store.arun(_forget)

    async def cmd_learning_status(self, umo: str, member_query: str = "") -> str:
        def _query() -> str:
            rel_page = self.store.relations.paginate_relations(
                umo, query=str(member_query or "").strip(), limit=6, offset=0
            )
            tr_page = self.store.traits.paginate_traits(umo, status="active", limit=5, offset=0)
            rev_cnt = int(
                (self.store.fetchone("SELECT COUNT(*) AS c FROM review_queue WHERE umo = ? AND status = 'pending'", (umo,)) or {}).get("c", 0)
            )
            lines = [f"【社交学习与群关系】生效特征 {tr_page['total']} 条｜待审 {rev_cnt} 条｜关系对 {rel_page['total']} 对"]
            if rel_page["items"]:
                lines.append("• 互动亲密榜：")
                for r in rel_page["items"][:5]:
                    lines.append(
                        f"  - {r['member_a_name']} ↔ {r['member_b_name']}（{r['intimacy_level']}·{r['tone']}｜分值 {r['score']:.1f}｜互动 {r['hits']} 次）"
                    )
            else:
                lines.append("• 暂无群成员关系记录。")
            return "\n".join(lines)

        return await self.store.arun(_query)

    @staticmethod
    def _clip_reply_content(content: str, limit: int = 1500, *, label: str = "内容") -> str:
        if len(content) <= limit:
            return content
        notice = f"\n…（{label}较长，完整内容请在管理面板查看或导出）"
        cut = max(1, limit - len(notice))
        return content[:cut].rstrip() + notice

    def _resolve_member_id(self, umo: str, raw_target: str) -> tuple[str, str]:
        """Resolve an ID or member nickname inside a UMO to (member_id, member_name)."""
        clean = str(raw_target or "").strip().lstrip("@").strip()
        if not clean:
            return "", ""
        if (row := self.store.fetchone("SELECT member_id, member_name FROM social_members WHERE umo = ? AND member_id = ?", (umo, clean))) is not None:
            return str(row["member_id"]), str(row["member_name"] or "")
        if (row := self.store.fetchone("SELECT sender_id, sender_name FROM evidence WHERE umo = ? AND sender_id = ? AND hidden = 0 ORDER BY timestamp DESC LIMIT 1", (umo, clean))) is not None:
            return str(row["sender_id"]), str(row["sender_name"] or "")
        low = clean.casefold()
        for r in self.store.fetchall("SELECT member_id, member_name FROM social_members WHERE umo = ? ORDER BY message_count DESC LIMIT 200", (umo,)):
            nm = str(r["member_name"] or "").strip()
            if nm and nm.casefold() == low:
                return str(r["member_id"]), nm
        for r in self.store.fetchall("SELECT sender_id, MAX(sender_name) AS sname FROM evidence WHERE umo = ? AND role = 'user' AND hidden = 0 GROUP BY sender_id ORDER BY MAX(timestamp) DESC LIMIT 200", (umo,)):
            nm = str(r["sname"] or "").strip()
            if nm and nm.casefold() == low:
                return str(r["sender_id"]), nm
        return clean, ""

    async def cmd_chronicle(
        self, umo: str, *, style: str = "", compile_new: bool = False, is_admin: bool = True
    ) -> str:
        if self.config.get("chronicle_admin_only", False) and not is_admin:
            return "群史记指令当前仅限管理员使用。"
        raw_style = str(style or "").strip()
        force_new = bool(compile_new)
        explicit_style = ""
        if raw_style.lower() in _RECOMPILE_KEYWORDS:
            force_new = True
        elif raw_style:
            explicit_style = parse_chronicle_style(raw_style)
            if not explicit_style:
                return f"未识别的群史文风「{raw_style}」，可选：正史（official）、八卦（gossip）、文言（classical），或输入「重编」重新编纂。"
        eff_style = explicit_style or str(self.config.get("chronicle_style", "official"))

        def _check_state() -> tuple[list[Any], int, int]:
            vols = self.cstore.list_volumes(umo, limit=1)
            rev = self.cstore.privacy_revision(umo)
            evs = self.cstore.list_events(umo, status="admitted", limit=1)
            return vols, rev, (evs[0].id if evs else 0)

        vols, cur_rev, latest_ev_id = await self.store.arun(_check_state)
        if not force_new and vols:
            v = vols[0]
            style_ok = (not explicit_style) or (v.style == eff_style)
            rev_ok = v.privacy_revision == cur_rev
            non_empty = len(v.event_ids) > 0
            up_to_date = (latest_ev_id == 0) or (latest_ev_id in v.event_ids)
            if style_ok and rev_ok and non_empty and up_to_date:
                return f"【群史记 · 第 {v.volume_no} 卷】{v.title}\n{self._clip_reply_content(v.content, 1500, label='卷宗')}"
        if latest_ev_id == 0:
            return "【群史记】本群暂无正式入史事件，积累精彩大事后再来编纂卷宗吧。"
        vol = await self.chronicle.compile_volume(umo, style=eff_style)
        return f"【群史记 · 第 {vol.volume_no} 卷】{vol.title}\n{self._clip_reply_content(vol.content, 1500, label='卷宗')}"

    async def cmd_biography(
        self, umo: str, member_id: str, member_name: str = "", *, style: str = "", is_admin: bool = True, is_self: bool = False
    ) -> str:
        if self.config.get("chronicle_bio_admin_only", True) and not is_admin and not is_self:
            return "查看他人人物传记当前仅限管理员使用（不带参数运行 /小传 可查看自己的小传）。"
        raw_style = str(style or "").strip()
        if raw_style:
            parsed_style = parse_chronicle_style(raw_style)
            if not parsed_style:
                return f"未识别的传记文风「{raw_style}」，可选：正史（official）、八卦（gossip）、文言（classical）。"
            eff_style = parsed_style
        else:
            eff_style = str(self.config.get("chronicle_style", "official"))
        resolved_id, resolved_name = await self.store.arun(lambda: self._resolve_member_id(umo, member_id))
        bio = await self.chronicle.compile_biography(
            umo, resolved_id or member_id, member_name=member_name or resolved_name, style=eff_style
        )
        return self._clip_reply_content(bio.content, 1500, label="传记")

    async def cmd_culture(self, umo: str, query: str = "") -> str:
        def _query() -> str:
            clean_q = str(query or "").strip()
            items = self.cstore.list_culture(umo, query=clean_q, limit=50) if umo.strip() else []
            if not items:
                return f"未找到与「{query}」相关的群梗文化。" if clean_q else "本群暂无已收录的群梗文化词条。"
            lines = [f"【群梗文化词典】（共 {len(items)} 条）"]
            for c in items[:8]:
                lines.append(f"• 「{c.name}」[{c.kind}]：{c.meaning[:100]}")
            return "\n".join(lines)

        return await self.store.arun(_query)

    async def cmd_on_this_day(self, umo: str) -> str:
        def _query() -> str:
            now_dt = datetime.now()
            today = now_dt.strftime("%m-%d")
            events = self.cstore.list_events(umo, status="admitted", limit=200)
            matched = [
                e for e in events
                if (ev_dt := datetime.fromtimestamp(e.event_at)).strftime("%m-%d") == today and ev_dt.year < now_dt.year
            ]
            if not matched:
                return f"【那年今日 {today}】暂未找到往年同日群史事件。"
            lines = [f"【那年今日 · {today}】"]
            for e in matched[:6]:
                y = datetime.fromtimestamp(e.event_at).strftime("%Y")
                lines.append(f"• {y} 年｜{e.title}：{e.detail[:100]}")
            return "\n".join(lines)

        return await self.store.arun(_query)

    async def cmd_relation_graph(
        self,
        umo: str,
        *,
        target: str = "",
        mentioned_id: str = "",
        top_n_raw: str = "",
    ) -> dict[str, Any]:
        """Build social relation graph and render PNG into a rolling cache file for `/关系图`."""
        clean_target = str(mentioned_id or "").strip().lstrip("@").strip()
        raw_t = str(target or "").strip()
        top_n = 28
        if raw_t:
            parts = raw_t.split()
            if len(parts) >= 2 and parts[-1].isdigit() and 1 <= int(parts[-1]) <= 100 and not top_n_raw:
                top_n = max(10, int(parts[-1]))
                raw_t = " ".join(parts[:-1]).strip()
            if raw_t.isdigit() and 1 <= int(raw_t) <= 100 and not top_n_raw:
                top_n = max(10, int(raw_t))
            elif not clean_target:
                clean_target = raw_t.lstrip("@").strip()
        if str(top_n_raw or "").strip().isdigit():
            top_n = max(10, min(100, int(str(top_n_raw).strip())))

        mode = "ego" if clean_target else "group"
        graph = await self.store.arun(
            lambda: build_social_graph(self.store, umo=umo, mode=mode, center_id=clean_target, hops=1, top_n=top_n)
        )
        if not graph["nodes"] or not graph["edges"]:
            msg = (
                f"未找到与「{clean_target}」相关的互动关系记录。"
                if clean_target
                else "本群暂无足够的成员互动关系记录，聊得更热络些再来看看吧。"
            )
            return {"ok": False, "text": msg, "graph": graph}

        avatar_dir = Path(self.store.db_path).parent / "avatar_cache"
        avatars = await fetch_qq_avatars(avatar_dir, [str(n["id"]) for n in graph["nodes"]], umo=umo)

        def _render_and_cache() -> dict[str, Any]:
            center_name = next((n["name"] for n in graph["nodes"] if n.get("is_center")), clean_target)
            title = f"{center_name} · 个人关系星图" if mode == "ego" else "本群核心圈层关系图"
            caption = (
                f"【{title}】节点 {graph['stats']['node_count']} · 关系边 {graph['stats']['edge_count']} · "
                f"自动小圈子 {graph['stats']['cluster_count']}"
            )
            try:
                png_bytes = render_social_graph_png(graph, title=title, avatars=avatars)
            except ImportError:
                return {"ok": False, "text": f"{caption}\n（当前运行环境未安装 Pillow，暂以文字汇总展示）", "graph": graph}

            cache_dir = Path(self.store.db_path).parent / "graph_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha1(f"{umo}:{mode}:{graph['center_id']}:{top_n}".encode()).hexdigest()[:12]
            out_path = cache_dir / f"rel_{digest}.png"
            out_path.write_bytes(png_bytes)
            cached = sorted(cache_dir.glob("rel_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
            for stale in cached[16:]:
                stale.unlink(missing_ok=True)
            return {"ok": True, "png_bytes": png_bytes, "image_path": str(out_path), "text": caption, "graph": graph}

        return await self.store.arun(_render_and_cache)

    async def cmd_privacy(self, umo: str, sender_id: str, *, hide: bool) -> str:
        if hide:
            res = await self.store.arun(
                lambda: self.chronicle.hide_privacy_target(umo, "member", sender_id, actor=sender_id, note="self_command")
            )
            return f"已立即隐藏你在本群的发言证据、关联记忆与人物传记（隐私版本 r{res['privacy_revision']}）。"
        res = await self.store.arun(lambda: self.chronicle.unhide_privacy_target(umo, "member", sender_id))
        return f"已恢复你在本群的记忆与群史档案展示（隐私版本 r{res['privacy_revision']}）。"

    # ---- LLM Tools --------------------------------------------------------

    @staticmethod
    def _format_impression_dict(trait: Any, *, role: str = "") -> dict[str, Any]:
        val = trait.value if isinstance(trait.value, dict) else {}
        out: dict[str, Any] = {
            "member_id": trait.member_id,
            "member_name": str(val.get("member_name") or trait.member_id),
            "summary": str(val.get("summary") or ""),
            "highlights": list(val.get("highlights") or [])[:5],
            "aliases": list(val.get("aliases") or [])[:6],
            "updated_at": float(val.get("updated_at") or trait.updated_at or 0.0),
        }
        if role:
            out["role"] = role
        return out

    async def tool_recall_memory(
        self,
        umo: str,
        query: str,
        *,
        persona_id: str = "",
        sender_id: str = "",
        sender_name: str = "",
        top_k: int = 5,
        trigger_id: str = "",
        raw_persona_id: str | None = None,
    ) -> dict[str, Any]:
        if self.config.get("agent_tools_enable_recall_tool", True) is False:
            return {"ok": False, "error": "主动回忆工具已在配置中关闭。", "hits": [], "impressions": []}
        max_k = max(1, min(int(self.config.get("recall_engine_max_k", 10) or 10), 50))
        with_originals = raw_enabled(self.config, umo)
        raw_options = {}
        lookup_status = {}
        if with_originals:
            if not raw_recall.requester_allowed(self.recall, umo, sender_id):
                return {"ok": False, "error": "当前无法核对可见记录。", "hits": [], "impressions": []}
            revision = await self.store.arun(lambda: self.store.get_privacy_revision(umo))
            raw_options = dict(include_raw=True, raw_persona_id=raw_persona_id, trigger_id=trigger_id,
                               tool=True, lookup_status=lookup_status)
        hits = await self.recall.recall(
            umo, query, persona_id=persona_id, sender_id=sender_id, sender_name=sender_name,
            top_k=max(1, min(int(top_k), max_k)), touch=False, **raw_options,
        )
        from .recall import grounded_hits
        from .speaker_recall import is_group_umo
        if is_group_umo(umo):
            summaries = [h for h in hits if not raw_recall.is_raw(h)]
            originals = [h for h in hits if raw_recall.is_raw(h)] if with_originals else []
            hits = grounded_hits(summaries, query, sender_id) + originals

        def _collect_impressions() -> list[dict[str, Any]]:
            if self.config.get("learning_enabled") is False:
                return []
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            if sender_id and (spk := self.impression.get_member_impression(umo, sender_id, persona_id=persona_id, config=self.config)) is not None:
                out.append(self._format_impression_dict(spk, role="speaker"))
                seen.add(sender_id)
            for m in self.impression.resolve_mentioned_members(
                umo, query, exclude_member_ids=tuple(seen), persona_id=persona_id, config=self.config
            ):
                mid = str(m["member_id"])
                if mid not in seen and (mt := self.impression.get_member_impression(umo, mid, persona_id=persona_id, config=self.config)) is not None:
                    out.append(self._format_impression_dict(mt, role="mentioned"))
                    seen.add(mid)
            return out

        impressions = [] if lookup_status.get("explicit") else await self.store.arun(_collect_impressions)
        if with_originals:
            persona = persona_id if raw_persona_id is None else raw_persona_id
            if not await self.store.arun(lambda: raw_recall.revalidate(self.recall, umo, persona, sender_id, hits, revision)):
                return {"ok": False, "error": "可见记录已变化，请重新查询。", "hits": [], "impressions": []}
        if not hits and lookup_status.get("explicit"):
            return {"ok": True, "count": 0, "hits": [], "impressions": [], "hint": raw_query.clarification(lookup_status)}
        return {"ok": True, "count": len(hits), "hits": [h.to_dict() for h in hits], "impressions": impressions}

    async def tool_store_memory(
        self, umo: str, content: str, *, persona_id: str = "", atom_type: str = "factual", importance: float = 0.7, allowed=None
    ) -> dict[str, Any]:
        if self.config.get("agent_tools_enable_memorize_tool", False) is False:
            return {"ok": False, "error": "主动记忆写入工具未启用（请在配置中开启）。"}
        denied = {"ok": False, "error": "本轮受记忆偏好保护，无法写入长期记忆。"}
        if allowed and not allowed():
            return denied
        clean = str(content or "").strip()[:1000]
        if not clean:
            return {"ok": False, "error": "记忆内容不能为空。"}
        imp = max(0.0, min(1.0, float(importance)))
        ttl_days, decay = compute_ttl(atom_type, imp)
        tok = str(self.config.get("tokenizer", "builtin"))
        rec = MemoryRecord(
            umo=umo, persona_id=persona_id, atom_type=str(atom_type or "factual").strip().lower(),
            content=clean, importance=imp, confidence=0.85, decay_type=decay.value, ttl_days=ttl_days,
        )
        emb: list[float] | None = None
        if self.config.get("enable_vectors", True):
            try:
                vecs = await self.recall.handle.llm.embed(
                    [clean], provider_id=str(self.config.get("embedding_provider_id", "")).strip(), umo=umo
                )
                emb = vecs[0] if vecs else None
            except Exception:
                emb = None
        saved = await self.store.arun(
            lambda: self.store.add_memory(rec, indexed_tokens=index_text(clean, tokenizer=tok), embedding=emb)
            if not allowed or allowed() else None
        )
        if saved is None:
            return denied
        return {"ok": True, "memory_id": saved.id, "content": saved.content}

    async def tool_query_group_social(self, umo: str, member_id: str = "", *, persona_id: str = "") -> dict[str, Any]:
        def _query() -> dict[str, Any]:
            if self.config.get("learning_enabled") is False:
                return {"ok": False, "error": "群间学习已关闭。", "relations_total": 0, "relations": [],
                        "top_members": [], "traits": [], "impression": None, "impressions": []}
            mid = member_id.strip()
            rel = self.store.relations.paginate_relations(umo, member_id=mid, limit=10, offset=0)
            hidden_ids = {
                str(r["target_id"])
                for r in self.store.fetchall("SELECT target_id FROM privacy_hides WHERE umo = ? AND target_type = 'member'", (umo,))
            }
            raw_traits = self.store.traits.paginate_traits(
                umo, persona_id=persona_id, member_id=mid, status="active", limit=10, offset=0
            )["items"]
            traits = [t for t in raw_traits if str(t.get("member_id") or "") not in hidden_ids]
            impression: dict[str, Any] | None = None
            impressions: list[dict[str, Any]] = []
            if mid:
                if (imp := self.impression.get_member_impression(umo, mid, persona_id=persona_id, config=self.config)) is not None:
                    impression = self._format_impression_dict(imp)
                    impressions.append(impression)
            else:
                for tm in rel["top_members"][:6]:
                    tid = str(tm.get("member_id") or "").strip()
                    if tid and (imp := self.impression.get_member_impression(umo, tid, persona_id=persona_id, config=self.config)) is not None:
                        impressions.append(self._format_impression_dict(imp))
            return {
                "ok": True, "relations_total": rel["total"], "relations": rel["items"],
                "top_members": rel["top_members"][:6], "traits": traits,
                "impression": impression, "impressions": impressions,
            }

        return await self.store.arun(_query)

    async def tool_query_group_chronicle(self, umo: str, query: str = "", kind: str = "culture") -> dict[str, Any]:
        clean_kind = str(kind or "culture").strip().lower()
        clean_q = str(query or "").strip()
        if clean_kind == "biography" and clean_q:
            resolved_id, resolved_name = await self.store.arun(lambda: self._resolve_member_id(umo, clean_q))
            bio = await self.chronicle.compile_biography(umo, resolved_id or clean_q, member_name=resolved_name)
            return {"ok": True, "kind": "biography", "biography": bio.to_dict()}

        def _query() -> dict[str, Any]:
            if clean_kind == "events":
                evs = self.cstore.list_events(umo, status="admitted", limit=30)
                if clean_q:
                    evs = [e for e in evs if clean_q.casefold() in (e.title + e.detail).casefold()]
                return {"ok": True, "kind": "events", "items": [e.to_dict() for e in evs[:10]]}
            items = self.cstore.list_culture(umo, query=clean_q, limit=10) if umo.strip() else []
            return {"ok": True, "kind": "culture", "items": [c.to_dict() for c in items]}

        return await self.store.arun(_query)

    @staticmethod
    def command_catalog() -> list[dict[str, str]]:
        """Metadata list of registered commands & LLM tools for admin visibility."""
        return [
            {"kind": "command", "name": "/补课", "aliases": "", "description": "按时长、提到我、决定或话题核对本群发言"},
            {"kind": "command", "name": "/事件线", "aliases": "", "description": "按关键词串联本群事件原文"},
            {"kind": "command", "name": "/记忆", "aliases": "/记忆状态", "description": "查看当前群记忆、证据、学习与群史统计"},
            {"kind": "command", "name": "/搜索记忆", "aliases": "/查记忆", "description": "按关键词执行混合召回检索记忆"},
            {"kind": "command", "name": "/遗忘", "aliases": "/忘掉记忆", "description": "按编号遗忘指定记忆"},
            {"kind": "command", "name": "/学习状态", "aliases": "/群关系", "description": "查看群学习特征与成员互动亲密榜"},
            {"kind": "command", "name": "/关系图", "aliases": "/群关系图", "description": "渲染本群核心圈层或个人关系星图高清 PNG"},
            {"kind": "command", "name": "/群史", "aliases": "/群史记", "description": "查看或编纂本群史记卷宗"},
            {"kind": "command", "name": "/小传", "aliases": "/列传, /人物传", "description": "查看个人或指定成员的小记/小传/列传"},
            {"kind": "command", "name": "/群梗", "aliases": "/群文化", "description": "检索或浏览本群黑话与梗词典"},
            {"kind": "command", "name": "/那年今日", "aliases": "", "description": "查看群史记中的历史同日事件"},
            {"kind": "command", "name": "/隐私隐藏", "aliases": "/隐私恢复", "description": "即时隐藏或恢复个人记忆与群史档案"},
            {"kind": "llm_tool", "name": "memory_recall", "aliases": "", "description": "LLM 主动混合检索长期记忆与原文证据"},
            {"kind": "llm_tool", "name": "memory_store", "aliases": "", "description": "LLM 主动写入结构化长期记忆"},
            {"kind": "llm_tool", "name": "query_group_social", "aliases": "", "description": "LLM 查询群成员社交关系、亲密度与学习特征"},
            {"kind": "llm_tool", "name": "query_group_chronicle", "aliases": "", "description": "LLM 查询群文化词典、群史大事或人物传记"},
        ]
