"""Thin AstrBot Star entrypoint for astrbot_plugin_dynamics_memory (v2 unified Memory + Learning + Chronicle)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

if "chat_dynamics.sdk" not in sys.modules:
    try:
        importlib.import_module("data.plugins.astrbot_plugin_chat_dynamics.sdk")
    except ImportError:
        pass

from chat_dynamics.sdk import DynamicsHub  # noqa: E402

from .defaults import PLUGIN_VERSION  # noqa: E402
from .services import command_helpers as helpers  # noqa: E402
from .services.command_helpers import (  # noqa: E402
    AstrMessageEvent,
    Context,
    Star,
    StarTools,
    cmd_plain,
    filter,
    stop_event,
    suppress_llm,
)
from .services.member_portraits import MemberPortraits  # noqa: E402
from .services.runtime import DynamicsMemoryRuntime  # noqa: E402


def _resolve_db_path(config: dict[str, Any], data_dir: str | Path | None = None) -> Path:
    return helpers.resolve_db_path(config, data_dir=data_dir, star_tools=StarTools)


@helpers.register(helpers.ASTRBOT_PLUGIN_NAME, "ysyhlly", "群间记忆 v2：统一长期记忆、社交表达学习与群史记", PLUGIN_VERSION)
class DynamicsMemoryPlugin(Star):
    """Unified Memory + Learning + Chronicle plugin built strictly on chat_dynamics.sdk."""

    def __init__(
        self, context: Context = None, config: dict[str, Any] | None = None,
        *, hub: DynamicsHub | None = None, data_dir: str | Path | None = None,
    ) -> None:
        super().__init__(context)
        self.db_path = _resolve_db_path(config or {}, data_dir=data_dir)
        self.runtime = DynamicsMemoryRuntime(self.db_path, config, hub=hub)
        self.member_portraits = MemberPortraits(self.runtime, context)
        self.config, self.store, self.chronicle_store = self.runtime.config, self.runtime.store, self.runtime.chronicle_store
        self.relation_store, self.handle = self.runtime.relation_store, self.runtime.handle
        self.recall_service, self.learning_service = self.runtime.recall_service, self.runtime.learning_service
        self.chronicle_service, self.extraction_service = self.runtime.chronicle_service, self.runtime.extraction_service
        self.commands, self._inflight_extractions = self.runtime.commands, self.runtime._inflight_extractions
    @filter.command("补课")
    async def cmd_catchup(self, event: AstrMessageEvent, query: str = "") -> Any:
        """按时长、提到我、决定或话题查本群原文。"""
        async for result in self.commands.cmd_catchup(self.runtime, self.context, event, query):
            yield result
    @filter.command("事件线")
    async def cmd_timeline(self, event: AstrMessageEvent, query: str = "") -> Any:
        """查看指定话题的事件线。"""
        async for result in self.commands.cmd_catchup(self.runtime, self.context, event, query, timeline=True):
            yield result
    @filter.command("记忆", alias={"记忆状态"})
    async def cmd_memory(self, event: AstrMessageEvent) -> Any:
        """查看当前群的记忆、证据、学习与群史统计。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_memory_status(helpers.event_umo(event)))
        finally:
            stop_event(event)
    @filter.command("搜索记忆", alias={"查记忆"})
    async def cmd_search_memory(self, event: AstrMessageEvent, query: str = "") -> Any:
        """按关键词混合召回当前群的长期记忆。"""
        suppress_llm(event)
        try:
            q = helpers.extract_after_cmd(event, query)
            pid = await helpers.resolve_event_persona(self.context, event, self.config)
            yield cmd_plain(event, await self.commands.cmd_search_memory(helpers.event_umo(event), q, persona_id=pid))
        finally:
            stop_event(event)
    @filter.command("遗忘", alias={"忘掉记忆"})
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_forget(self, event: AstrMessageEvent, memory_id: str = "") -> Any:
        """按编号遗忘本会话中的指定记忆（仅管理员）。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_forget_memory(helpers.event_umo(event), memory_id, is_admin=helpers.event_is_admin(event)))
        finally:
            stop_event(event)
    @filter.command("确认记忆")
    async def cmd_confirm(self, event: AstrMessageEvent, query: str = "") -> Any:
        """使用记忆编号和本人证据编号确认本会话来源。"""
        from .services.source_verification import confirm

        suppress_llm(event)
        try:
            yield cmd_plain(event, await confirm(self, event, query))
        finally:
            stop_event(event)
    @filter.command("学习状态", alias={"群关系"})
    async def cmd_learning_status(self, event: AstrMessageEvent, query: str = "") -> Any:
        """查看本群社交学习特征与成员互动亲密度榜单。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_learning_status(helpers.event_umo(event), helpers.extract_after_cmd(event, query)))
        finally:
            stop_event(event)
    @filter.command("关系图", alias={"群关系图"})
    async def cmd_relation_graph(self, event: AstrMessageEvent, target: str = "", top_n: str = "") -> Any:
        """渲染本群核心圈层关系图或 @指定成员 的个人关系星图。"""
        suppress_llm(event)
        try:
            res = await self.commands.cmd_relation_graph(helpers.event_umo(event), target=target, mentioned_id=helpers.event_at_target(event), top_n_raw=top_n)
            yield helpers.build_image_chain(event, str(res["image_path"]), str(res["text"])) if (res.get("ok") and res.get("image_path")) else cmd_plain(event, str(res.get("text") or "暂无法生成关系图。"))
        finally:
            stop_event(event)
    @filter.command("群史", alias={"群史记"})
    async def cmd_chronicle(self, event: AstrMessageEvent, style: str = "") -> Any:
        """查看最新或编纂本群的群史记卷宗。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_chronicle(helpers.event_umo(event), style=style, is_admin=helpers.event_is_admin(event)))
        finally:
            stop_event(event)
    @filter.command("小传", alias={"列传", "人物传"})
    async def cmd_biography(self, event: AstrMessageEvent, target_id: str = "", style: str = "") -> Any:
        """查看自己或指定成员的小记/小传/列传人物传记。"""
        suppress_llm(event)
        try:
            sid, sname = helpers.event_sender(event)
            at_uid, raw_t, eff_style = helpers.event_at_target(event), target_id.strip(), style.strip()
            if raw_t and not eff_style and helpers.parse_chronicle_style(raw_t):
                eff_style, raw_t = raw_t, ""
            uid = at_uid or raw_t or sid
            yield cmd_plain(event, await self.commands.cmd_biography(
                helpers.event_umo(event), uid, member_name=sname if uid == sid else "",
                style=eff_style, is_admin=helpers.event_is_admin(event), is_self=(uid == sid),
            ))
        finally:
            stop_event(event)
    @filter.command("群梗", alias={"群文化"})
    async def cmd_culture(self, event: AstrMessageEvent, query: str = "") -> Any:
        """检索或浏览本群黑话与梗文化词典。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_culture(helpers.event_umo(event), helpers.extract_after_cmd(event, query)))
        finally:
            stop_event(event)
    @filter.command("那年今日")
    async def cmd_on_this_day(self, event: AstrMessageEvent) -> Any:
        """回顾群史记中的历史同日事件。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_on_this_day(helpers.event_umo(event)))
        finally:
            stop_event(event)

    @filter.command("隐私隐藏")
    async def cmd_privacy_hide(self, event: AstrMessageEvent) -> Any:
        """立即隐藏自己在本群的发言证据、关联记忆与传记。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_privacy(helpers.event_umo(event), helpers.event_sender(event)[0], hide=True))
        finally:
            stop_event(event)

    @filter.command("隐私恢复")
    async def cmd_privacy_restore(self, event: AstrMessageEvent) -> Any:
        """恢复自己在本群的记忆与群史档案展示。"""
        suppress_llm(event)
        try:
            yield cmd_plain(event, await self.commands.cmd_privacy(helpers.event_umo(event), helpers.event_sender(event)[0], hide=False))
        finally:
            stop_event(event)

    def _tool_access_denied(self, event: AstrMessageEvent) -> dict[str, Any] | None:
        return helpers.check_tool_access_denied(self.runtime, event)

    @filter.llm_tool(name="memory_recall")
    async def memory_recall(self, event: AstrMessageEvent, query: str, top_k: int = 5) -> dict[str, Any]:
        """按关键词或语义混合检索当前会话的长期记忆与原文证据。

        Args:
            query(string): 要回忆的主题、人物或事件关键词。
            top_k(number): 返回的最大记忆条数（1-10）。
        """
        if (denied := self._tool_access_denied(event)) is not None:
            return {**denied, "hits": [], "impressions": []}
        sid, sname = helpers.event_sender(event)
        recall_args = await helpers.recall_arguments(self.context, event, self.config)
        return await self.commands.tool_recall_memory(
            helpers.event_umo(event), query, sender_id=sid, sender_name=sname, top_k=top_k, **recall_args
        )

    @filter.llm_tool(name="memory_store")
    async def memory_store(self, event: AstrMessageEvent, content: str, atom_type: str = "factual", importance: float = 0.7) -> dict[str, Any]:
        """主动记录一条值得长期保存的事实、偏好或计划记忆。

        Args:
            content(string): 简洁客观的记忆内容。
            atom_type(string): 记忆类型（factual/episodic/preference/relational/planned）。
            importance(number): 重要度（0.0-1.0）。
        """
        if (denied := self._tool_access_denied(event)) is not None:
            return denied
        pid = await helpers.resolve_event_persona(self.context, event, self.config)
        from .services.preference_access import tool_allowed
        umo, sender = helpers.event_umo(event), helpers.event_sender(event)[0]
        return await self.commands.tool_store_memory(umo, content, persona_id=pid, atom_type=atom_type, importance=importance,
            allowed=lambda: tool_allowed(self.runtime.handle.hub, umo, sender, event))

    @filter.llm_tool(name="query_group_social")
    async def query_group_social(self, event: AstrMessageEvent, member_id: str = "") -> dict[str, Any]:
        """查询当前群的成员社交关系、互动亲密度及学习特征。

        Args:
            member_id(string): 可选的成员 ID，留空返回全群主要互动关系。
        """
        if (denied := self._tool_access_denied(event)) is not None:
            return denied
        pid = await helpers.resolve_event_persona(self.context, event, self.config)
        return await self.commands.tool_query_group_social(helpers.event_umo(event), member_id=member_id, persona_id=pid)

    @filter.llm_tool(name="query_group_chronicle")
    async def query_group_chronicle(self, event: AstrMessageEvent, query: str = "", kind: str = "culture") -> dict[str, Any]:
        """查询本群的群文化/梗词典、群史大事或指定成员传记。

        Args:
            query(string): 检索关键词或成员 ID。
            kind(string): 查询类别（culture/events/biography）。
        """
        if (denied := self._tool_access_denied(event)) is not None:
            return denied
        return await self.commands.tool_query_group_chronicle(helpers.event_umo(event), query=query, kind=kind)

    @filter.event_message_type(filter.EventMessageType.ALL, priority=90)
    async def on_notice_emoji_like(self, event: AstrMessageEvent) -> None:
        raw = getattr(getattr(event, "message_obj", None), "raw_message", None)
        if isinstance(raw, dict) and raw.get("notice_type") == "group_msg_emoji_like":
            await self.runtime.on_platform_notice(event, self.context)

    async def terminate(self) -> None:
        self.dispose()

    def dispose(self) -> None:
        self.runtime.dispose()
