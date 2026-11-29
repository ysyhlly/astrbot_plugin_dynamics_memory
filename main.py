# ruff: noqa: E402
from .reload_bootstrap import ensure_current

ensure_current(
    __package__,
    __name__,
    __file__,
    checks=[
        ("storage.evidence_sidecar", "EvidenceSidecar", "_bounded_queue_claim_v1"),
        ("core.recall_runtime", "BoundedRecallTaskPool", "_reply_scope_parallel_v1"),
        ("core.managers.memory_engine", "MemoryEngine", "repair_retained_sources"),
        ("core.evidence_view", "EvidenceViewService", "defer_policy_wakeup"),
        ("core.recall_runtime", "BoundedRecallTaskPool", "_summary_cleanup_release"),
        ("core.plugin_helpers_mixin", "PluginHelpersMixin", "_native_memory_recall_v1"),
    ],
)

"""
main.py - LivingMemory 插件主文件
负责插件注册、初始化和生命周期管理
"""

import asyncio
import copy
import inspect
import json
import re
import time
from collections.abc import AsyncGenerator
from dataclasses import replace
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageEventResult, filter
from astrbot.api.event.filter import PermissionType, permission_type
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, StarTools

from .core.base.config_manager import ConfigManager
from .core.blocking_policy import BlockingPolicyGate
from .core.command_handler import CommandHandler
from .core.event_bus_milestones import EventBusAndMilestoneService
from .core.event_handler import EventHandler
from .core.event_handler_modules.memory_recall import should_skip_group_recall_query
from .core.evidence_projection import MAX_MATERIALS, PURPOSES
from .core.evidence_view import EvidenceViewService
from .core.i18n_backend import init as i18n_init
from .core.i18n_backend import t
from .core.managers.backup_manager import BackupManager
from .core.memory_scope import (
    CROSS_GROUP_MEMORY_PREFIX,
    adapter_access,
    classify_umo,
    get_effective_series_shared_config,
    is_event_excluded_by_series,
    is_event_memory_allowed,
    is_event_privacy_muted,
    is_member_privacy_muted,
    resolve_cross_group_peer_sources,
    resolve_verified_shared_group_sources_for_scope,
)
from .core.narrative_api import is_managed_event, scope_key
from .core.page_api import PluginPageApi
from .core.passive_group_capture import (
    PassiveGroupCaptureFilter,
    get_active_plugin,
    is_plugin_enabled_for_session,
    is_session_enabled,
    set_active_plugin,
)
from .core.plugin_helpers_mixin import _SCOPE_RECALL_TIMINGS, PluginHelpersMixin
from .core.plugin_initializer import PluginInitializer
from .core.recall_runtime import (
    BoundedRecallSearchContext,
    BoundedRecallTaskPool,
    RecallDeadline,
    recall_task_key,
    timed_recall_phase,
    trace_recall_hook,
)
from .core.retrieval.narrative_history import persona_names, source_origin
from .core.self_service import CorrectionQueueStore, MemberMemoryCardService
from .core.series import active_entries, find_role, manifest
from .core.tools import (
    AgenticMemorySearchTool,
    MemoryForgetTool,
    MemoryMemorizeTool,
    MemoryReadTool,
    MemorySearchTool,
)
from .core.utils import _get_native_persona_id, set_persona_aliases
from .series_panels import (
    find_provider_silently,
    get_series_defaults,
    invalidate_presence_cache,
    resolve_series_provider,
)
from .storage.evidence_sidecar import EvidenceSidecar

_HISTORY_LOOKUP = re.compile(
    r"还记得|记不记得|你记得|回忆|回顾|上次|当时|以前|之前|前几天|昨天|原话|原文|"
    r"\b(?:remember|recall|last time|previously|yesterday|verbatim)\b",
    re.IGNORECASE,
)
UNVERIFIED_SUMMARY_FALLBACK_PREFIX = (
    "[记忆摘要参考，非已核验原话，请勿直接当作原话复述]\n"
)
_MIN_ASTRBOT_VERSION = "4.29.4"
_ASTRBOT_DISTRIBUTION_NAMES = ("AstrBot", "astrbot")


def _parse_version(v: str) -> tuple[int, ...]:
    m = re.match(r"v?(\d+(?:\.\d+)*)", v.strip(), re.IGNORECASE)
    if not m:
        return ()
    return tuple(int(x) for x in m.group(1).split("."))


def _version_lt(current: str, minimum: str) -> bool:
    current_parts = _parse_version(current)
    minimum_parts = _parse_version(minimum)
    if not current_parts or not minimum_parts:
        return False
    width = max(len(current_parts), len(minimum_parts))
    return current_parts + (0,) * (width - len(current_parts)) < minimum_parts + (
        0,
    ) * (width - len(minimum_parts))


def _detect_astrbot_version() -> str | None:
    for distribution_name in _ASTRBOT_DISTRIBUTION_NAMES:
        try:
            return importlib_metadata.version(distribution_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception as exc:
            logger.debug(f"读取 AstrBot 分发版本失败 ({distribution_name}): {exc}")

    for module_name in ("astrbot.core.config.default", "astrbot.core.config"):
        try:
            module = __import__(module_name, fromlist=["VERSION"])
            version_value = getattr(module, "VERSION", None)
        except Exception as exc:
            logger.debug(f"读取 AstrBot 模块版本失败 ({module_name}): {exc}")
            continue
        if version_value:
            return str(version_value)

    return None


_CURRENT_ASTRBOT_VERSION = _detect_astrbot_version()

if _CURRENT_ASTRBOT_VERSION is None:
    logger.debug("未能检测到 AstrBot 版本，跳过 LivingMemory 版本兼容提示")
elif _version_lt(_CURRENT_ASTRBOT_VERSION, _MIN_ASTRBOT_VERSION):
    logger.warning(
        f"AstrBot 版本 {_CURRENT_ASTRBOT_VERSION} 低于推荐版本 {_MIN_ASTRBOT_VERSION}。"
        f"插件视图 / WebUI 功能可能不可用。建议升级 AstrBot 以获得完整体验。"
    )


# 插件元数据由 metadata.yaml 提供。AstrBot 3.5.19+ 会自动识别继承 Star 的插件类，
# 已废弃的 @register 装饰器不再使用，避免宿主未来移除它时插件无法加载。
from .core.series import SeriesMixin


class LivingMemoryPlugin(PluginHelpersMixin, SeriesMixin, Star):
    """LivingMemory 插件主类"""

    def __init__(self, context: Context, config: dict[str, Any]):
        super().__init__(context)
        self.context = context
        self._series_enabled = config.get("series_runtime_enabled", False) is True
        self._blocking_policy_gate = BlockingPolicyGate(context)

        # 获取插件数据目录
        data_dir = str(StarTools.get_data_dir("astrbot_plugin_dynamics_memory"))
        self._data_dir = data_dir

        # 版本变更时自动备份数据（延迟到异步初始化阶段执行，避免 __init__ 中同步 I/O 阻塞）
        self._backup_manager = BackupManager(data_dir)

        # 初始化配置管理器
        self.config_manager = ConfigManager(config)
        persona_aliases = set_persona_aliases(
            (config.get("filtering_settings") or {}).get("persona_aliases", "")
        )
        if persona_aliases:
            logger.info(f"[LivingMemory] 记忆人格别名: {persona_aliases}")

        # 初始化后端 i18n：未显式配置 bot_language 时，调用期懒解析主控默认语言，
        # 彻底解除与 astrbot_plugin_chat_dynamics 的插件加载顺序耦合。
        def _resolve_bot_language() -> str:
            explicit = str(self.config_manager.get("bot_language", "") or "").strip()
            if explicit:
                return explicit
            shared_lang = str(
                get_series_defaults(self.context).get("ui_language", "") or ""
            ).strip()
            normalized = shared_lang.replace("_", "-").split("-", 1)[0].lower()
            return normalized if normalized in {"zh", "en", "ja", "ru"} else "zh"

        i18n_init(_resolve_bot_language(), resolver=_resolve_bot_language)

        # 初始化插件初始化器（注入初始化完成回调，确保后台重试成功后第一时间装配运行期组件）
        try:
            self.initializer = PluginInitializer(
                context,
                self.config_manager,
                data_dir,
                on_initialized=self._on_initializer_ready,
            )
        except TypeError:
            self.initializer = PluginInitializer(context, self.config_manager, data_dir)

        # 事件处理器和命令处理器（初始化后创建）
        self.event_handler: EventHandler | None = None
        self.command_handler: CommandHandler | None = None

        # 后台任务跟踪集合
        self._background_tasks: set[asyncio.Task] = set()
        self._recall_runtime = BoundedRecallTaskPool(
            max_inflight=16, max_cache=32, cache_ttl_seconds=2.0
        )
        self._component_init_lock = asyncio.Lock()
        self._llm_tools_registered = False
        self._terminating = False
        self.evidence_service: EvidenceViewService | None = None
        self.correction_store = CorrectionQueueStore(
            Path(data_dir) / "member_corrections.sqlite3"
        )
        self.member_card_service = MemberMemoryCardService(Path(data_dir) / "tmp_cards")
        self.event_bus_service = EventBusAndMilestoneService(
            self, Path(data_dir) / "memory_milestones.sqlite3"
        )

        self.page_api = PluginPageApi(self)
        self.page_api.register_routes()
        self.register_series_routes()
        from importlib import reload

        from . import series_panels

        reload(series_panels).register_series_panels(
            self, "astrbot_plugin_dynamics_memory"
        )
        set_active_plugin(self)

        # 启动非阻塞的初始化任务
        self._create_tracked_task(self._initialize_plugin())

    def _create_tracked_task(self, coro) -> asyncio.Task:
        """创建并跟踪后台任务"""
        task = asyncio.create_task(coro)
        tasks = getattr(self, "_background_tasks", None)
        if tasks is None:
            tasks = set()
            self._background_tasks = tasks
        tasks.add(task)
        task.add_done_callback(self._on_background_task_done)
        return task

    def _on_background_task_done(self, task: asyncio.Task) -> None:
        """取回后台任务异常并记录，避免静默失败。"""
        tasks = getattr(self, "_background_tasks", None)
        if tasks is not None:
            tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(f"Background task failed: {exc}", exc_info=exc)

    async def _on_initializer_ready(self) -> None:
        """PluginInitializer 初始化（含后台重试成功）后的回调：装配运行期组件并刷新互通缓存。"""
        if self._terminating:
            return
        await self._ensure_runtime_components()
        try:
            invalidate_presence_cache(
                "astrbot_plugin_dynamics_memory", context=self.context
            )
        except Exception:
            pass

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self) -> None:
        """[Event Hook] AstrBot 加载完成后立即唤醒等待中的初始化/重试任务。"""
        if self._terminating or not self.series_runtime_allowed():
            return
        bus_svc = getattr(self, "event_bus_service", None)
        if bus_svc is not None:
            bus_svc.ensure_subscribed()
        initializer = getattr(self, "initializer", None)
        if initializer is None:
            return
        if getattr(initializer, "is_initialized", False):
            if not self.event_handler or not getattr(self, "evidence_service", None):
                await self._ensure_runtime_components()
            return
        wake = getattr(initializer, "wake_retry", None)
        if callable(wake):
            wake(reset_attempts=True)

    async def _initialize_plugin(self):
        """初始化插件"""
        if not self.series_runtime_allowed():
            return
        try:
            # 版本变更时自动备份数据（在任何数据库操作之前，通过线程池避免阻塞事件循环）
            await self._backup_manager.backup_if_needed_async()

            # 启动时清理历史备份（版本/适配器/作用域迁移/每日备份）；失败不阻断初始化
            try:
                await self._backup_manager.prune_async(
                    keep_days=self.config_manager.get("backup_settings.keep_days", 7)
                )
            except Exception as e:
                logger.warning(f"[BackupManager] 备份清理失败: {e}")

            # 执行初始化
            success = await self.initializer.initialize()

            if success:
                await self._ensure_runtime_components()

        except Exception as e:
            logger.error(f"插件初始化失败: {e}", exc_info=True)

    async def _ensure_runtime_components(self) -> bool:
        """确保运行期组件（事件/命令处理器、WebUI）已就绪"""
        if not self.series_runtime_allowed():
            return False
        if self._terminating:
            return False
        if not self.initializer.is_initialized:
            return False

        lock = getattr(self, "_component_init_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._component_init_lock = lock

        async with lock:
            if self._terminating:
                return False
            # 检查必要组件是否初始化成功
            if not all(
                [
                    getattr(self.initializer, "memory_engine", None),
                    getattr(self.initializer, "memory_processor", None),
                    getattr(self.initializer, "conversation_manager", None),
                ]
            ):
                logger.error("插件初始化不完整：部分核心组件未能初始化")
                return False

            # 创建事件处理器（幂等）
            if not getattr(self, "event_handler", None):
                self.event_handler = EventHandler(
                    context=self.context,
                    config_manager=self.config_manager,
                    memory_engine=self.initializer.memory_engine,  # type: ignore[arg-type]
                    memory_processor=self.initializer.memory_processor,  # type: ignore[arg-type]
                    conversation_manager=self.initializer.conversation_manager,  # type: ignore[arg-type]
                    consolidation_manager=getattr(
                        self.initializer, "consolidation_manager", None
                    ),
                    evidence_filter=self._native_memory_evidence_filter,
                    recall_runtime=getattr(self, "_recall_runtime", None),
                    evidence_revision_provider=self.peek_evidence_revision,
                    summary_guard=self._install_private_summary_guard,
                )
                if getattr(self, "_background_tasks", None) is not None:
                    self._create_tracked_task(self._recover_managed_reflections())

            # 创建命令处理器（幂等）
            if not getattr(self, "command_handler", None):
                self.command_handler = CommandHandler(
                    context=self.context,
                    config_manager=self.config_manager,
                    memory_engine=self.initializer.memory_engine,
                    conversation_manager=self.initializer.conversation_manager,
                    index_validator=getattr(self.initializer, "index_validator", None),
                    memory_processor=self.initializer.memory_processor,
                    initialization_status_callback=self._get_initialization_status_message,
                )

            self._register_agent_tools_if_needed()

            bus_svc = getattr(self, "event_bus_service", None)
            if bus_svc is not None:
                bus_svc.ensure_subscribed()
                engine = getattr(self.initializer, "memory_engine", None)
                if engine is not None:
                    setattr(
                        engine, "_on_memory_added_hook", bus_svc.schedule_if_milestone
                    )

            data_dir = getattr(self, "_data_dir", None)
            if getattr(self, "evidence_service", None) is None and data_dir:
                try:
                    sidecar = EvidenceSidecar(
                        Path(data_dir) / "evidence_sidecar.sqlite3"
                    )
                    per_scope_hourly_limit = max(
                        1,
                        int(
                            self.config_manager.get(
                                "evidence_sidecar.per_scope_hourly_limit", 60
                            )
                            or 60
                        ),
                    )
                    max_pending_per_scope = max(
                        10,
                        int(
                            self.config_manager.get(
                                "evidence_sidecar.max_pending_per_scope", 500
                            )
                            or 500
                        ),
                    )
                    stale_queue_days = max(
                        1,
                        int(
                            self.config_manager.get(
                                "evidence_sidecar.stale_queue_days", 7
                            )
                            or 7
                        ),
                    )
                    service_kwargs: dict[str, Any] = {
                        "sidecar": sidecar,
                        "scope_key_fn": scope_key,
                        "derive_callback": self._derive_evidence_materials,
                        "queue_size": 128,
                        "per_scope_hourly_limit": per_scope_hourly_limit,
                        "material_loader": self._load_evidence_material,
                        "conversation_row_loader": self._load_conversation_row_evidence,
                        "event_loader": self._load_archived_evidence_event,
                        "material_policy": self._evidence_material_policy,
                        "owner_readiness": self._blocking_policy_gate.owner_ready,
                    }
                    try:
                        svc_params = inspect.signature(
                            EvidenceViewService.__init__
                        ).parameters
                    except (TypeError, ValueError):
                        svc_params = {}
                    if "max_pending_per_scope" in svc_params:
                        service_kwargs["max_pending_per_scope"] = max_pending_per_scope
                    if "stale_queue_days" in svc_params:
                        service_kwargs["stale_queue_days"] = stale_queue_days
                    service = EvidenceViewService(**service_kwargs)
                    await service.initialize()
                    self.evidence_service = service
                    self._blocking_policy_gate.wakeup = service.defer_policy_wakeup
                    scheduler = getattr(self.initializer, "decay_scheduler", None)
                    if scheduler is not None:
                        scheduler.evidence_sidecar = sidecar
                except Exception as exc:
                    # Evidence sidecar failure must not disable the existing memory path.
                    logger.warning(
                        "Evidence sidecar unavailable; cached projections are disabled (%s)",
                        type(exc).__name__,
                    )

        return True

    async def _recover_managed_reflections(self) -> None:
        """Resume due interrupted or failed windows with current scope access."""
        after_id = 0
        store = self.initializer.conversation_manager.store
        while not self._terminating:
            await asyncio.sleep(60)
            try:
                after_id = await self._recover_managed_reflection_page(store, after_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Managed summary recovery pass failed (%s)", type(exc).__name__
                )

    async def _recover_managed_reflection_page(self, store, after_id: int) -> int:
        page_size = 4
        rows = await store.managed_summary_recovery_candidates(
            after_id, time.time(), page_size
        )
        for row in rows:
            try:
                envelope = json.loads(row["envelope"] or "{}")
                scope, actor_id = envelope.get("scope"), envelope.get("actor_id")
                if (
                    not isinstance(actor_id, str)
                    or not actor_id.strip()
                    or scope_key(scope) != row["session_id"]
                ):
                    continue
                if not await self._narrative_scope_allowed(scope, actor_id):
                    continue
                await self.event_handler.reflect_recorded_scope(scope)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Managed summary recovery scope unavailable (%s)",
                    type(exc).__name__,
                )
        return rows[-1]["id"] if len(rows) == page_size else 0

    def _register_agent_tools_if_needed(self) -> None:
        """在核心组件就绪后注册 Agent 工具（回忆/写入）。

        Beta 自主多轮回忆开启时，用增强版搜索工具替代基线工具（同名
        recall_long_term_memory，注册时二选一），并额外注册深读工具；
        Beta 关闭时保持 f054c82 基线的工具集合与行为不变。开关经宿主
        重载插件后生效。
        """
        if not self.series_runtime_allowed():
            return
        if getattr(self, "_llm_tools_registered", False):
            return
        if not self.initializer.memory_engine or not self.initializer.memory_processor:
            return

        recall_enabled = bool(
            self.config_manager.get("agent_tools.enable_recall_tool", True)
        )
        beta_enabled = recall_enabled and bool(
            self.config_manager.get("agent_tools.enable_agentic_recall_beta", False)
        )

        tools = []
        if recall_enabled:
            search_tool_cls = (
                AgenticMemorySearchTool if beta_enabled else MemorySearchTool
            )
            tools.append(
                search_tool_cls(
                    context=self.context,
                    config_manager=self.config_manager,
                    memory_engine=self.initializer.memory_engine,
                    **(
                        {
                            "conversation_manager": self.initializer.conversation_manager,
                            "recall_runtime": getattr(self, "_recall_runtime", None),
                        }
                        if not beta_enabled
                        else {}
                    ),
                )
            )
        if beta_enabled:
            tools.append(
                MemoryReadTool(
                    context=self.context,
                    config_manager=self.config_manager,
                    memory_engine=self.initializer.memory_engine,
                )
            )
        if self.config_manager.get("agent_tools.enable_memorize_tool", False):
            tools.append(
                MemoryMemorizeTool(
                    context=self.context,
                    config_manager=self.config_manager,
                    memory_engine=self.initializer.memory_engine,
                    memory_processor=self.initializer.memory_processor,
                )
            )
        if self.config_manager.get("agent_tools.enable_forget_tool", False):
            tools.append(
                MemoryForgetTool(
                    context=self.context,
                    config_manager=self.config_manager,
                    memory_engine=self.initializer.memory_engine,
                )
            )

        if tools:
            for tool in tools:
                tool._series_owner_guard = self.series_runtime_allowed
            add_tools = getattr(self.context, "add_llm_tools", None)
            if callable(add_tools):
                add_tools(*tools)
        # 标记注册流程完成，后续不再重复检查。
        # 若用户中途修改 agent_tools 开关，需要重载插件才能生效。
        self._llm_tools_registered = True

    def _schedule_passive_group_capture(self, event: AstrMessageEvent) -> None:
        """Schedule full group capture from a filter without waking the message."""
        if not self.series_runtime_allowed():
            return
        if self._terminating or not self.initializer.is_initialized:
            return
        self._create_tracked_task(self._remember_blocking_owner(event))
        self._create_tracked_task(self._run_passive_group_capture(event))

    async def _run_passive_group_capture(self, event: AstrMessageEvent) -> None:
        if not self.series_runtime_allowed():
            return
        try:
            if not await is_session_enabled(event.unified_msg_origin):
                logger.debug(
                    f"[{event.unified_msg_origin}] 当前会话已关闭，跳过被动群聊消息捕获"
                )
                return
            if not await is_plugin_enabled_for_session(event.unified_msg_origin):
                logger.debug(
                    f"[{event.unified_msg_origin}] LivingMemory 已在当前会话禁用，"
                    "跳过被动群聊消息捕获"
                )
                return
            if not await self._ensure_runtime_components():
                logger.debug("插件组件未就绪，跳过被动群聊消息捕获")
                return
            if not self.event_handler:
                return
            await self.event_handler.handle_all_group_messages(event)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"被动群聊消息捕获失败: {e}", exc_info=True)

    async def _ensure_plugin_ready(self, *, wait: bool = True) -> tuple[bool, str]:
        """确保插件已完成初始化并且运行期组件可用。

        Args:
            wait: True 时等待后台初始化完成（命令/WebUI 请求）；False 时只检查
                当前状态，用于 LLM 请求钩子，避免初始化期间每个请求轮询等待。
        """
        if not self.series_runtime_allowed():
            return (
                False,
                "群间记忆插件未启用，或存在其他活动记忆提供者；调整配置后重载。",
            )
        if wait:
            if not await self.initializer.ensure_initialized():
                return False, self._get_initialization_status_message()
        elif not self.initializer.is_initialized:
            return False, self._get_initialization_status_message()

        if not await self._ensure_runtime_components():
            return (
                False,
                t("command.core_not_ready"),
            )

        return True, ""

    def _get_initialization_status_message(self) -> str:
        """获取初始化状态的用户友好消息"""
        if self.initializer.is_initialized:
            return t("init.ready")
        elif self.initializer.is_failed:
            return t(
                "init.failed",
                error=self.initializer.error_message or t("common.unknown_error"),
            )
        else:
            return t(
                "init.in_progress",
                attempts=self.initializer._provider_check_attempts,
            )

    @staticmethod
    def _command_handler_not_ready_message() -> str:
        """命令处理器未就绪时的提示"""
        return t("command.not_ready")

    async def _run_command(
        self,
        event: AstrMessageEvent,
        handler_name: str,
        *args,
        write: bool = False,
        **kwargs,
    ) -> AsyncGenerator[MessageEventResult, None]:
        """统一命令入口：就绪检查 + 委托 command_handler。

        命令函数自身的参数签名保持不变（AstrBot 依赖签名解析命令参数），
        这里只收敛重复的门禁与迭代样板。

        Args:
            event: 命令事件。
            handler_name: CommandHandler 上的处理方法名。
            *args: 传给处理方法的额外位置参数。
            write: 命令是否会写入记忆，决定适配器访问作用域的写权限。
            **kwargs: 传给处理方法的额外关键字参数。

        Yields:
            处理方法产生的消息结果；未就绪时产生提示消息。
        """
        ready, message = await self._ensure_plugin_ready()
        if not ready:
            yield event.plain_result(message)
            return
        if not self.command_handler:
            yield event.plain_result(self._command_handler_not_ready_message())
            return
        handler = getattr(self.command_handler, handler_name)
        messages = handler(event, *args, **kwargs)
        try:
            while True:
                with adapter_access(self.config_manager, event, write=write):
                    try:
                        item = await anext(messages)
                    except StopAsyncIteration:
                        return
                yield item
        finally:
            with adapter_access(self.config_manager, event, write=write):
                await messages.aclose()

    # ==================== 事件钩子 ====================

    @filter.custom_filter(PassiveGroupCaptureFilter, False)
    async def handle_all_group_messages(self, event: AstrMessageEvent):
        """[Passive Filter Hook] Capture group messages without waking AstrBot."""
        # PassiveGroupCaptureFilter schedules the capture task and always returns
        # False, so AstrBot will not invoke this handler or mark the event as wake.
        return

    @filter.on_llm_request(priority=3)  # 顺序确定化：原 0 与其余 6 个注入方并列
    @trace_recall_hook
    async def handle_memory_recall(self, event: AstrMessageEvent, req: ProviderRequest):
        """[Event Hook] Query and inject long-term memory before LLM request"""
        if not self.series_runtime_allowed():
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "disabled")
            except Exception:
                pass
            return
        if is_managed_event(event):
            if not getattr(self, "_terminating", False):
                create_task = getattr(self, "_create_tracked_task", None)
                if callable(create_task):
                    create_task(self._remember_blocking_owner(event))
                else:
                    await self._remember_blocking_owner(event)
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "skipped_managed")
            except Exception:
                pass
            return
        if getattr(event, "_cd_retry_without_memory_v1", False) is True:
            # Chat Dynamics retries a reply after its native memory evidence was
            # invalidated mid-request; the retry must not re-inject that memory.
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "retry_without_memory")
            except Exception:
                pass
            return
        # Keep the same total limit; reserve fresh policy and source checks
        # instead of letting an optional remote search consume that time.
        budget = RecallDeadline.start(total_seconds=6.0, final_reserve_seconds=1.5)
        self._install_private_injection_getter(event, req)
        if getattr(self.initializer, "is_initialized", False) and not getattr(
            self, "event_handler", None
        ):
            await self._ensure_runtime_components()
        if not getattr(self.initializer, "is_initialized", False) or not getattr(
            self, "event_handler", None
        ):
            setattr(req, "_lm_private_hook_outcome_v1", "disabled")
            return
        # Run cheap access policy and input checks (~1ms) BEFORE expensive
        # _prepare_native_memory_projection (~490ms) so excluded/empty/noise
        # group messages exit immediately without wasting sidecar/IO work.
        if is_event_excluded_by_series(
            getattr(self, "context", None), event
        ) or not is_event_memory_allowed(self.config_manager, event):
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "policy_denied")
            except Exception:
                pass
            return
        if is_event_privacy_muted(getattr(self, "context", None), event, "memory"):
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "privacy_muted")
            except Exception:
                pass
            return
        get_extra = getattr(event, "get_extra", None)
        blocking_context = (
            get_extra("_autonomous_blocking_context_v1", None)
            if callable(get_extra)
            else None
        )
        is_projection_restricted = (
            isinstance(blocking_context, dict)
            and blocking_context.get("schema_version") == 1
            and blocking_context.get("projection_restricted") is True
        )
        msg_utils = getattr(self.event_handler, "message_utils", None) or getattr(
            self.event_handler, "_message_utils", None
        )
        resolve_input = getattr(msg_utils, "resolve_original_input", None)
        if callable(resolve_input):
            try:
                maybe_coro = resolve_input(event)
                original = (
                    await asyncio.wait_for(
                        maybe_coro,
                        timeout=budget.search_remaining(),
                    )
                    if inspect.isawaitable(maybe_coro)
                    else None
                )
            except asyncio.TimeoutError:
                setattr(req, "_lm_private_hook_outcome_v1", "deadline_exceeded")
                return
            if original is not None and isinstance(
                getattr(original, "status", None), str
            ):
                try:
                    setattr(req, "_lm_resolved_original_input_v1", original)
                except Exception:
                    pass
                if original.status == "unavailable":
                    setattr(
                        req, "_lm_private_hook_outcome_v1", "original_input_unavailable"
                    )
                    return
                if not is_projection_restricted:
                    actual_query = str(
                        getattr(original, "query_text", "") or ""
                    ).strip()
                    if not actual_query:
                        setattr(req, "_lm_private_hook_outcome_v1", "empty")
                        return
                    skip_reason = should_skip_group_recall_query(event, actual_query)
                    if skip_reason is not None:
                        setattr(
                            req, "_lm_private_hook_outcome_v1", f"skipped_{skip_reason}"
                        )
                        return
        try:
            receipt = await timed_recall_phase(
                req,
                "projection",
                asyncio.wait_for(
                    self._prepare_native_memory_projection(event, req),
                    timeout=budget.search_remaining(),
                ),
            )
            owner_budget = min(0.5, budget.search_remaining())
            if owner_budget > 0:
                await asyncio.wait_for(
                    self._remember_blocking_owner(event, receipt), timeout=owner_budget
                )
        except asyncio.CancelledError:
            setattr(req, "_lm_private_hook_outcome_v1", "cancelled")
            raise
        except asyncio.TimeoutError:
            setattr(req, "_lm_private_hook_outcome_v1", "deadline_exceeded")
            return
        if budget.remaining() <= 0:
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "deadline_exceeded")
            except Exception:
                pass
            return
        if is_projection_restricted:
            # Stage canonical READY sources before the optional summary search.
            # This is read-only and does not append the request surface yet.
            try:
                await timed_recall_phase(
                    req,
                    "native_ready",
                    asyncio.wait_for(
                        self._native_memory_recall_v1(
                            event, req, collect_only=True, budget=budget
                        ),
                        timeout=budget.search_remaining(),
                    ),
                )
            except asyncio.CancelledError:
                setattr(req, "_lm_private_hook_outcome_v1", "cancelled")
                raise
            except asyncio.TimeoutError:
                self._native_clear_request(req)
                setattr(req, "_lm_private_hook_outcome_v1", "deadline_exceeded")
                return
            if budget.search_remaining() <= 0:
                self._native_clear_request(req)
                setattr(req, "_lm_private_hook_outcome_v1", "deadline_exceeded")
                return
            # Keep MemoryRecall's real event parsing, access policy and search.
            # Its evidence callback stages exact source views on this request;
            # the native surface is appended only after the fresh Blocking check.
            search_outcome = "returned"
            try:
                await timed_recall_phase(
                    req,
                    "summary_recall",
                    self.event_handler.handle_memory_recall(event, req, budget=budget),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                search_outcome = f"error:{type(exc).__name__}"
            if (
                search_outcome == "returned"
                and getattr(req, "_lm_native_memory_search_hit_v1", False) is not True
            ):
                search_outcome = "returned_no_hit_or_handler_error"
            elif search_outcome == "returned":
                search_outcome = "returned_with_hit"
            setattr(req, "_lm_native_search_outcome_v1", search_outcome)
            try:
                await timed_recall_phase(
                    req,
                    "native_surface",
                    asyncio.wait_for(
                        self._native_memory_recall_v1(event, req, budget=budget),
                        timeout=budget.remaining(),
                    ),
                )
            except asyncio.CancelledError:
                setattr(req, "_lm_private_hook_outcome_v1", "cancelled")
                raise
            except asyncio.TimeoutError:
                self._native_clear_request(req)
                setattr(req, "_lm_private_hook_outcome_v1", "deadline_exceeded")
            return
        ready, _ = await self._ensure_plugin_ready(wait=False)
        if not ready:
            logger.debug("插件未完成初始化，跳过记忆召回")
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "skipped_not_ready")
            except Exception:
                pass
            return

        if not self.event_handler:
            try:
                setattr(req, "_lm_private_hook_outcome_v1", "skipped_not_ready")
            except Exception:
                pass
            return

        await timed_recall_phase(
            req,
            "summary_recall",
            self.event_handler.handle_memory_recall(event, req, budget=budget),
        )

    @filter.on_llm_response()
    async def handle_memory_reflection(
        self, event: AstrMessageEvent, resp: LLMResponse
    ):
        """[Event Hook] Check if reflection and memory storage is needed after LLM response"""
        if not self.series_runtime_allowed():
            return
        await self._remember_blocking_owner(event)
        if is_managed_event(event):
            return
        ready, _ = await self._ensure_plugin_ready(wait=False)
        if not ready:
            logger.debug("插件未完成初始化，跳过记忆反思")
            return

        if not self.event_handler:
            return

        await self.event_handler.handle_memory_reflection(event, resp)

    @filter.after_message_sent()
    async def handle_session_reset(self, event: AstrMessageEvent, *_args):
        """[Event Hook] After message sent, check if plugin session context needs clearing (/reset or /new)"""
        if not self.series_runtime_allowed():
            return
        if not (
            event.get_extra("_clean_group_context_session", False)
            or event.get_extra("_clean_ltm_session", False)
        ):
            return

        ready, _ = await self._ensure_plugin_ready(wait=False)
        if not ready:
            return

        if not self.event_handler:
            return

        await self.event_handler.handle_session_reset(event)

    # ==================== 命令处理 ====================

    @filter.command_group("lmem")
    def lmem(self):
        """Long-term memory management command group /lmem"""
        pass

    @permission_type(PermissionType.ADMIN)
    @lmem.command("status", priority=10)
    async def status(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Show memory system status"""
        async for message in self._run_command(event, "handle_status"):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("diag")
    async def diag(
        self, event: AstrMessageEvent, mode: str = ""
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Show data diagnostics; `compact` runs VACUUM"""
        async for message in self._run_command(event, "handle_diag", mode):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("search", priority=10)
    async def search(
        self, event: AstrMessageEvent, query: str, k: int = 5
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Search memories"""
        async for message in self._run_command(event, "handle_search", query, k):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("forget")
    async def forget(
        self, event: AstrMessageEvent, doc_id: int, option: str = ""
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Soft-archive specified memory (pass --purge for physical delete)"""
        normalized = str(option or "").strip().casefold()
        if normalized in {"--purge", "purge", "--hard"}:
            async for message in self._run_command(
                event, "handle_forget", doc_id, purge=True
            ):
                yield message
        else:
            async for message in self._run_command(event, "handle_forget", doc_id):
                yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("rebuild-index")
    async def rebuild_index(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Manually rebuild index"""
        async for message in self._run_command(event, "handle_rebuild_index"):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("rebuild-graph")
    async def rebuild_graph(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Manually rebuild graph memory index"""
        async for message in self._run_command(event, "handle_rebuild_graph"):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("migrate-scope")
    async def migrate_scope(
        self,
        event: AstrMessageEvent,
        target: str = "",
        action: str = "",
        source: str = "",
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Migrate existing memories to the given memory scope"""
        async for message in self._run_command(
            event, "handle_migrate_scope", target, action, source
        ):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("webui")
    async def webui(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Show WebUI access information"""
        async for message in self._run_command(event, "handle_webui"):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("summarize")
    async def summarize(
        self, event: AstrMessageEvent, message_count: int | None = None
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Immediately trigger memory summarization for current session"""
        async for message in self._run_command(
            event,
            "handle_summarize",
            message_count,
            write=True,
        ):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("summarize_retry")
    async def summarize_retry(
        self,
        event: AstrMessageEvent,
    ) -> AsyncGenerator[MessageEventResult, None]:
        """Retry the oldest refused summary for the current managed conversation."""
        if not event.is_admin() or not self.event_handler:
            return
        persona = await _get_native_persona_id(self.context, event)
        scope = self._native_scope_from_request(
            {"persona_id": persona, "instance_id": persona},
            event.unified_msg_origin,
        )
        world = find_role(self.context, "character")
        world_claimed = world is not None or any(
            bool(data.get("enabled"))
            and (data.get("capabilities") or {}).get("character") == 1
            for _, owner in active_entries(self.context)
            if (data := manifest(owner))
        )
        if world_claimed:
            effective_scope = None
            try:
                context = (
                    await asyncio.wait_for(
                        world.get_character_context(scope, event), 1.0
                    )
                    if scope and world
                    else None
                )
                if (
                    isinstance(context, dict)
                    and context.get("schema_version") == 1
                    and context.get("available", True)
                    and not context.get("disabled")
                    and find_role(self.context, "character") is world
                ):
                    effective = context.get("scope")
                    if not isinstance(effective, dict):
                        effective = {
                            **scope,
                            "persona_id": context.get("persona_id"),
                            "instance_id": context.get(
                                "instance_id", context.get("persona_id")
                            ),
                        }
                    if all(
                        effective.get(key) == scope[key] for key in ("platform", "umo")
                    ):
                        effective_scope = self._native_scope_from_request(
                            effective, event.unified_msg_origin
                        )
            except (TimeoutError, ValueError, RuntimeError):
                pass
            if effective_scope is None:
                yield event.plain_result("当前无法确认世界角色，暂未安排重试。")
                return
            scope = effective_scope
        if scope is None or not await self._narrative_scope_allowed(
            scope, event.get_sender_id()
        ):
            yield event.plain_result(t("summarize.access_denied"))
            return
        scheduled = await self.event_handler.retry_refused_scope(scope)
        yield event.plain_result(
            "已安排重试原始拒绝窗口。"
            if scheduled
            else "当前角色没有可重试的拒绝窗口，或已有反思任务在运行。"
        )

    @permission_type(PermissionType.ADMIN)
    @lmem.command("reset")
    async def reset(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Reset long-term memory context for current session"""
        async for message in self._run_command(event, "handle_reset"):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("cleanup")
    async def cleanup(
        self, event: AstrMessageEvent, mode: str = "preview"
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Clean up memory injection fragments from historical messages

        Args:
            mode: Execution mode, "preview" (default) for rehearsal, "exec" for actual cleanup
        """
        # 判断是否为执行模式
        dry_run = mode.lower() != "exec"

        async for message in self._run_command(
            event, "handle_cleanup", dry_run=dry_run
        ):
            yield message

    @permission_type(PermissionType.ADMIN)
    @lmem.command("help")
    async def help(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """[Admin] Show help information"""
        async for message in self._run_command(event, "handle_help"):
            yield message

    # ==================== 生命周期管理 ====================

    async def terminate(self):
        panel = getattr(self, "_series_panels", None)
        if panel:
            panel.close()
        """Cleanup logic when plugin stops"""
        logger.info("LivingMemory 插件正在停止...")
        self._terminating = True
        bus_svc = getattr(self, "event_bus_service", None)
        if bus_svc is not None:
            bus_svc.unsubscribe()
        recall_runtime = getattr(self, "_recall_runtime", None)
        if recall_runtime:
            # Drain recall work before closing the stores and engine it may use.
            await recall_runtime.close()
        if get_active_plugin() is self:
            set_active_plugin(None)

        evidence_service = getattr(self, "evidence_service", None)
        if evidence_service:
            await evidence_service.close()
            self.evidence_service = None

        # 取消所有后台任务
        if self._background_tasks:
            logger.info(f"正在取消 {len(self._background_tasks)} 个后台任务...")
            for task in self._background_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()

        # 停止初始化后台任务（如Provider重试）
        await self.initializer.stop_background_tasks()

        # 通知EventHandler停止（如果有正在运行的存储任务）
        if self.event_handler:
            await self.event_handler.shutdown()

        # 停止衰减调度器
        await self.initializer.stop_scheduler()

        # 关闭 ConversationManager
        if (
            self.initializer.conversation_manager
            and self.initializer.conversation_manager.store
        ):
            await self.initializer.conversation_manager.store.close()
            logger.info("ConversationManager 已关闭")

        # 关闭 FaissVecDB 之前，先把索引的未落盘变更写掉
        await self.initializer.shutdown_index_persisters()

        # 关闭 MemoryEngine
        if self.initializer.memory_engine:
            await self.initializer.memory_engine.close()
            logger.info("MemoryEngine 已关闭")

        # 关闭 FaissVecDB
        if self.initializer.db:
            await self.initializer.db.close()
            logger.info("FaissVecDB 已关闭")

        logger.info("LivingMemory 插件已成功停止。")

    async def get_evidence_view(
        self,
        scope: dict,
        source_refs: list[dict] | None = None,
        purpose: str = "reply",
        card_version: str = "",
        conversation_id: str | None = None,
        snapshot_fingerprint: str | None = None,
        materials: list[dict] | None = None,
        typed_items: list[dict] | None = None,
        allow_derivation: bool = True,
        priority: int | None = None,
    ) -> dict:
        request_started = time.perf_counter()
        if self._terminating:
            return EvidenceViewService._empty_view("terminating", purpose, card_version)
        if purpose not in PURPOSES:
            return EvidenceViewService._empty_view(
                "invalid_purpose", purpose, card_version
            )
        if not await self._narrative_scope_allowed(scope):
            return EvidenceViewService._empty_view(
                "scope_not_allowed", purpose, card_version
            )
        auth_done = time.perf_counter()
        if getattr(self.initializer, "is_initialized", False) and not getattr(
            self, "evidence_service", None
        ):
            await self._ensure_runtime_components()
        if not self.initializer.is_initialized or not self.evidence_service:
            return EvidenceViewService._empty_view(
                "service_unavailable", purpose, card_version
            )
        combined_materials = []
        combined_typed_items = [
            row for row in (typed_items or []) if isinstance(row, dict)
        ]
        for row in [*(source_refs or []), *(materials or [])]:
            if not isinstance(row, dict):
                continue
            if row.get("item_kind") == "evidence_atom":
                combined_typed_items.append(row)
            else:
                combined_materials.append(row)
        combined_materials = combined_materials[:MAX_MATERIALS]
        combined_typed_items = combined_typed_items[:MAX_MATERIALS]
        resolved_refs, rejected = await self._resolve_evidence_source_refs(
            scope, combined_materials
        )
        refs_done = time.perf_counter()
        view_kwargs: dict[str, Any] = {
            "source_refs": resolved_refs,
            "purpose": purpose,
            "card_version": card_version,
            "conversation_id": conversation_id,
            "snapshot_fingerprint": snapshot_fingerprint,
            "typed_items": combined_typed_items,
            "allow_derivation": allow_derivation,
        }
        if priority is not None:
            try:
                if (
                    "priority"
                    in inspect.signature(
                        self.evidence_service.get_evidence_view
                    ).parameters
                ):
                    view_kwargs["priority"] = priority
            except (TypeError, ValueError):
                pass
        view = await self.evidence_service.get_evidence_view(scope, **view_kwargs)
        if rejected:
            diagnostics = dict(view.get("diagnostics", {}))
            diagnostics["source_refs_rejected"] = (
                int(diagnostics.get("source_refs_rejected", 0)) + rejected
            )
            view = {**view, "diagnostics": diagnostics}
            view["evidence_status"] = EvidenceViewService._evidence_status(view)
        diagnostics = dict(view.get("diagnostics", {}))
        diagnostics["request_stage_ms"] = {
            "scope_auth": round((auth_done - request_started) * 1000, 2),
            "source_resolve": round((refs_done - auth_done) * 1000, 2),
            "cached_view": round((time.perf_counter() - refs_done) * 1000, 2),
        }
        view = {**view, "diagnostics": diagnostics}
        return view

    async def queue_material_derivation(
        self,
        materials: list[dict],
        scope: dict | None = None,
        purpose: str = "reply",
        card_version: str = "",
        priority: int = 0,
    ) -> dict:
        if (
            self._terminating
            or not self.evidence_service
            or not isinstance(scope, dict)
            or purpose not in PURPOSES
            or not await self._narrative_scope_allowed(scope)
        ):
            return {
                "schema_version": 1,
                "accepted": False,
                "queued": 0,
                "duplicates": 0,
                "skipped": len(materials) if isinstance(materials, list) else 0,
                "material_ids": [],
            }
        resolved, rejected = await self._resolve_evidence_source_refs(scope, materials)
        queue_kwargs: dict[str, Any] = {
            "scope": scope,
            "purpose": purpose,
            "card_version": card_version,
        }
        try:
            if (
                "priority"
                in inspect.signature(
                    self.evidence_service.queue_material_derivation
                ).parameters
            ):
                queue_kwargs["priority"] = priority
        except (TypeError, ValueError):
            pass
        result = await self.evidence_service.queue_material_derivation(
            resolved, **queue_kwargs
        )
        if rejected:
            result["skipped"] = int(result.get("skipped", 0)) + rejected
        return result

    def peek_evidence_revision(self, scope: dict) -> dict:
        try:
            key = scope_key(scope)
        except Exception:
            return {
                "schema_version": 1,
                "available": False,
                "scope_key": "",
                "correction_revision": None,
                "revocations": [],
            }
        if not self.evidence_service or self._terminating:
            return {
                "schema_version": 1,
                "available": False,
                "scope_key": key,
                "correction_revision": None,
                "revocations": [],
            }
        return self.evidence_service.peek_evidence_revision(scope)

    async def correct_insight(
        self,
        target_id: str,
        expected_revision: int,
        action: str,
        replacement: str = "",
        reason: str = "",
        action_id: str = "",
    ) -> dict:
        if not self.evidence_service or self._terminating:
            raise RuntimeError("evidence store unavailable")
        return await self.evidence_service.correct_insight(
            target_id, expected_revision, action, replacement, reason, action_id
        )

    async def list_evidence_insights(self, limit: int = 50) -> dict:
        if not self.evidence_service or self._terminating:
            return {"schema_version": 1, "available": False, "items": []}
        return await self.evidence_service.list_admin_insights_global(limit)

    async def plan_graph_vector_prune(self):
        """Build a read-only, exact-ID graph vector prune plan; never apply on startup."""
        if self._terminating or not self.initializer.is_initialized:
            raise RuntimeError("LivingMemory is not ready")
        engine = getattr(self.initializer, "memory_engine", None)
        planner = getattr(engine, "plan_graph_vector_prune", None) if engine else None
        if not callable(planner):
            raise RuntimeError("graph_vector_prune_unavailable")
        return await planner()

    async def apply_graph_vector_prune(self, plan):
        """Apply only an explicit plan returned by plan_graph_vector_prune."""
        if self._terminating or not self.initializer.is_initialized:
            raise RuntimeError("LivingMemory is not ready")
        if plan is None:
            raise ValueError("an explicit graph vector prune plan is required")
        engine = getattr(self.initializer, "memory_engine", None)
        apply_plan = (
            getattr(engine, "apply_graph_vector_prune", None) if engine else None
        )
        if not callable(apply_plan):
            raise RuntimeError("graph_vector_prune_unavailable")
        return await apply_plan(plan)

    async def recall_context(
        self, scope: dict, query: str, purpose: str = "reply", card_version: str = ""
    ) -> dict:
        """Deliver a local history baseline even when optional remote recall stalls."""
        loop = asyncio.get_running_loop()
        call_started = loop.time()
        budget_raw = self.config_manager.get(
            "recall_engine.narrative_total_timeout_seconds", 4.5
        )
        try:
            request_budget = max(0.1, min(float(budget_raw), 7.0))
        except (TypeError, ValueError):
            request_budget = 4.5
        deadline = call_started + request_budget
        finalize_reserve = min(1.0, max(0.02, request_budget * 0.15))
        finalize_deadline = deadline - finalize_reserve
        candidate_reserve = min(finalize_reserve * 0.5, max(0.01, request_budget * 0.1))
        retrieval_deadline = finalize_deadline - candidate_reserve
        route_failures: dict[str, str] = {}
        route_elapsed_ms: dict[str, int] = {}
        narrative_phases: dict[str, float] = {}
        rewrite_state = "skipped"
        narrative_logged = False
        runtime = getattr(self, "_recall_runtime", None)
        if runtime is None:
            runtime = BoundedRecallTaskPool(
                max_inflight=16, max_cache=32, cache_ttl_seconds=2.0
            )
            self._recall_runtime = runtime

        def emit_narrative_log(
            outcome: str, item_count: int = 0, fast_path: bool = False
        ) -> None:
            nonlocal narrative_logged
            if narrative_logged:
                return
            narrative_logged = True
            elapsed_ms = round((loop.time() - call_started) * 1000, 1)
            logger.info(
                "[LMRecall] narrative outcome=%s elapsed_ms=%.1f items=%d fast_path=%s rewrite=%s phases=%s",
                outcome,
                elapsed_ms,
                item_count,
                fast_path,
                rewrite_state,
                narrative_phases,
            )

        def empty_reply(reason: str, status: str, available: bool = False) -> dict:
            view = EvidenceViewService._empty_view(reason, purpose, card_version)
            view["available"] = available
            view["evidence_status"] = status
            emit_narrative_log(status, item_count=0, fast_path=False)
            return {
                "schema_version": 1,
                "items": [],
                "available": available,
                "evidence_view": view,
                "evidence_status": status,
                "diagnostics": {
                    "timeout_count": sum(
                        value == "timeout" for value in route_failures.values()
                    ),
                    "route_error_count": sum(
                        value in {"error", "busy", "closed"}
                        for value in route_failures.values()
                    ),
                    "route_failures": dict(route_failures),
                    "route_elapsed_ms": dict(route_elapsed_ms),
                    "elapsed_ms": int((loop.time() - call_started) * 1000),
                    "inflight_count": runtime.stats().get("inflight_count", 0),
                    "source_text_logged": False,
                },
            }

        if self._terminating:
            return empty_reply("scope_not_allowed", "unavailable")
        if not self.initializer.is_initialized:
            return empty_reply("service_unavailable", "unavailable")
        if getattr(self, "evidence_service", None) is None:
            await self._ensure_runtime_components()
        auth_started = loop.time()
        auth_personas = persona_names(scope)
        revision_started = loop.time()
        auth_revision = self.peek_evidence_revision(scope)
        route_elapsed_ms["revision_peek"] = int((loop.time() - revision_started) * 1000)
        auth_key = recall_task_key(
            route="scope_auth",
            scope=scope,
            query=query,
            purpose=purpose,
            card_version=card_version,
            correction_revision=(
                auth_revision.get("correction_revision")
                if auth_revision.get("available")
                else None
            ),
            persona_ids=auth_personas,
            origin=str(scope.get("umo", "")),
        )
        auth_details = {}

        async def authorize():
            token = _SCOPE_RECALL_TIMINGS.set(auth_details)
            try:
                return await self._narrative_scope_allowed(scope)
            finally:
                _SCOPE_RECALL_TIMINGS.reset(token)

        auth_handle = runtime.submit(auth_key, authorize, cache_result=False)
        auth_outcome = await runtime.wait(auth_handle, deadline=deadline)
        route_elapsed_ms.update(auth_details)
        route_elapsed_ms["scope_auth"] = int((loop.time() - auth_started) * 1000)
        if auth_outcome.get("state") != "completed":
            route_failures["scope_auth"] = auth_outcome.get("state", "error")
            return empty_reply(
                "recall_deadline"
                if route_failures["scope_auth"] == "timeout"
                else "scope_not_allowed",
                "timeout"
                if route_failures["scope_auth"] == "timeout"
                else "unavailable",
            )
        if auth_outcome.get("value") is not True:
            return empty_reply("scope_not_allowed", "unavailable")
        top_k = max(0, min(int(self.config_manager.get("recall_engine.top_k", 5)), 20))
        if not top_k:
            return empty_reply("recall_disabled", "empty", available=True)
        if loop.time() >= deadline:
            route_failures["request"] = "timeout"
            return empty_reply("recall_deadline", "timeout")

        manager = self.initializer.conversation_manager
        engine = self.initializer.memory_engine
        personas = persona_names(scope)
        managed_origin = scope_key(scope)
        local_budget = max(
            0.1,
            min(
                float(
                    self.config_manager.get(
                        "recall_engine.narrative_local_timeout_seconds", 1.0
                    )
                ),
                5.0,
            ),
        )
        semantic_budget = max(
            0.0,
            min(
                float(
                    self.config_manager.get(
                        "recall_engine.narrative_hybrid_timeout_seconds", 3.2
                    )
                ),
                10.0,
            ),
        )
        revision_info = self.peek_evidence_revision(scope)
        correction_revision = (
            revision_info.get("correction_revision")
            if revision_info.get("available")
            else None
        )

        def task_key(route: str, origin: str, discriminator=None):
            return recall_task_key(
                route=route,
                scope=scope,
                query=query,
                purpose=purpose,
                card_version=card_version,
                correction_revision=correction_revision,
                persona_ids=personas,
                origin=origin,
                discriminator={"top_k": top_k, "route": discriminator},
            )

        async def run_route(
            method,
            *args,
            budget=None,
            route="unknown",
            origin="",
            discriminator=None,
            cache_result=False,
            use_total_deadline=False,
        ):
            if not callable(method):
                route_failures[route] = "unavailable"
                return {"state": "error", "value": None}
            started = loop.time()
            route_deadline = deadline if use_total_deadline else finalize_deadline
            if budget is not None:
                route_deadline = min(deadline, started + max(0.0, float(budget)))
            if route_deadline <= loop.time():
                route_failures[route] = "timeout"
                route_elapsed_ms.setdefault(route, 0)
                return {"state": "timeout", "value": None}
            key = task_key(route, origin, discriminator)
            handle = runtime.submit(
                key, lambda: method(*args), cache_result=cache_result
            )
            outcome = await runtime.wait(handle, deadline=route_deadline)
            route_elapsed_ms[route] = route_elapsed_ms.get(route, 0) + int(
                (loop.time() - started) * 1000
            )
            state = outcome.get("state", "error")
            if state != "completed":
                route_failures[route] = state
                if state in {"timeout", "busy", "closed", "error"}:
                    logger.debug(
                        "Narrative recall partial route=%s state=%s elapsed_ms=%d",
                        route,
                        state,
                        route_elapsed_ms[route],
                    )
            return outcome

        async def safe(
            method,
            *args,
            budget=None,
            route="unknown",
            origin=None,
            discriminator=None,
            cache_result=False,
        ):
            outcome = await run_route(
                method,
                *args,
                budget=budget,
                route=route,
                origin=(
                    str(origin)
                    if origin is not None
                    else "|".join(str(value) for value in args[2:3])
                ),
                discriminator=discriminator,
                cache_result=cache_result,
            )
            result = (
                outcome.get("value") if outcome.get("state") == "completed" else None
            )
            return result if isinstance(result, list) else []

        local = getattr(engine, "search_narrative_history", None)
        semantic = getattr(engine, "search_narrative_semantic", None)
        is_group_scope = classify_umo(scope.get("umo")) == "group"

        def _is_private_record(metadata: Any) -> bool:
            if not isinstance(metadata, dict):
                return False
            if metadata.get("memory_visibility") == "private":
                return True
            if metadata.get("interaction_type") == "private_chat":
                return True
            origin_val = source_origin(metadata)
            return classify_umo(origin_val) == "private"

        def _cross_group_persona_allowed(metadata: Any) -> bool:
            if not isinstance(metadata, dict):
                return False
            if _is_private_record(metadata):
                return False
            persona_val = str(metadata.get("persona_id") or "").strip()
            if not persona_val or persona_val in {"default", "[%None]", "None"}:
                return False
            allowed_persona_set = {
                str(p).strip()
                for p in (
                    *personas,
                    scope.get("persona_id", ""),
                    scope.get("instance_id", ""),
                )
                if str(p or "").strip()
            }
            return persona_val in allowed_persona_set

        peer_targets: list[tuple[str, str]] = []
        peer_managed_to_umo: dict[str, str] = {}
        if is_group_scope and loop.time() < retrieval_deadline:
            verify_outcome = await run_route(
                lambda: resolve_verified_shared_group_sources_for_scope(
                    self.config_manager,
                    scope,
                    manager,
                    context=getattr(self, "context", None),
                ),
                budget=min(0.25, max(0.0, retrieval_deadline - loop.time())),
                route="cross_group_verify",
                origin=scope["umo"],
                cache_result=False,
            )
            verified_groups = (
                verify_outcome.get("value")
                if verify_outcome.get("state") == "completed"
                and isinstance(verify_outcome.get("value"), tuple)
                else ()
            )
            candidate_peers = resolve_cross_group_peer_sources(
                self.config_manager,
                current_umo=scope["umo"],
                platform=scope.get("platform"),
                persona_id=scope.get("persona_id"),
                verified_group_sessions=verified_groups,
                context=getattr(self, "context", None),
                extra_persona_ids=(scope.get("instance_id", ""), *personas),
            )
            for peer_umo in candidate_peers[:8]:
                peer_scope = {
                    "platform": scope["platform"],
                    "umo": peer_umo,
                    "persona_id": scope["persona_id"],
                    "instance_id": scope["instance_id"],
                }
                try:
                    peer_allowed = await self._narrative_scope_allowed(peer_scope)
                except Exception:
                    peer_allowed = False
                if not peer_allowed:
                    continue
                peer_managed = scope_key(peer_scope)
                peer_targets.append((peer_umo, peer_managed))
                peer_managed_to_umo[peer_managed] = peer_umo

        max_cross_group_results = max(1, top_k // 2) if peer_targets else None
        semantic_deadline = min(retrieval_deadline, loop.time() + semantic_budget)
        local_waiters = [
            asyncio.create_task(
                safe(
                    local,
                    query,
                    top_k,
                    (scope["umo"],),
                    personas,
                    budget=min(
                        local_budget, max(0.0, retrieval_deadline - loop.time())
                    ),
                    route="history_legacy",
                )
            ),
            asyncio.create_task(
                safe(
                    local,
                    query,
                    top_k,
                    (managed_origin,),
                    personas,
                    budget=min(
                        local_budget, max(0.0, retrieval_deadline - loop.time())
                    ),
                    route="history_managed",
                )
            ),
            asyncio.create_task(
                safe(
                    manager.store.recall_narrative_events,
                    scope,
                    query,
                    2,
                    budget=min(
                        local_budget, max(0.0, retrieval_deadline - loop.time())
                    ),
                    route="narrative_events",
                )
            ),
        ]
        peer_origin_to_umo: dict[str, str] = {}
        for peer_umo, peer_managed in peer_targets:
            peer_origin_to_umo[peer_umo] = peer_umo
            peer_origin_to_umo[peer_managed] = peer_umo
        all_cross_origins: tuple[str, ...] = tuple(peer_origin_to_umo.keys())

        cross_group_local_waiters: list[asyncio.Task] = []
        if all_cross_origins:
            cross_group_local_waiters.append(
                asyncio.create_task(
                    safe(
                        local,
                        query,
                        top_k,
                        all_cross_origins,
                        personas,
                        budget=min(
                            local_budget, max(0.0, retrieval_deadline - loop.time())
                        ),
                        route="cross_group_history",
                        origin=peer_targets[0][0],
                    )
                )
            )
        ready_waiter = asyncio.create_task(
            run_route(
                lambda: self._ready_narrative_baseline(
                    scope, query, purpose, card_version, correction_revision
                ),
                budget=max(0.0, retrieval_deadline - loop.time()),
                route="ready_baseline",
                origin=managed_origin,
                discriminator=correction_revision,
                cache_result=False,
            )
        )
        semantic_waiters = []
        semantic_contexts = []
        semantic_route_specs: list[tuple[str, str, bool, str]] = []
        semantic_scope_timings: list[dict[str, float]] = []
        rewrite_task: asyncio.Task | None = None
        local_started = loop.time()
        consolidate_semantic_rerank = False
        effective_semantic_query = str(query or "").strip()
        effective_temporal_intent: str | None = None
        effective_time_hint_days: int | None = None
        embedding_cache = None
        semantic_slots = None
        semantic_params: set[str] = set()
        if semantic_budget and effective_semantic_query:
            semantic_deadline = min(retrieval_deadline, loop.time() + semantic_budget)
            from .core.retrieval.query_rewriter import (
                QueryRewriter,
                detect_temporal_intent,
                should_rewrite_query,
            )
            from .core.retrieval.vector_search import QueryEmbeddingCache

            embedding_cache = QueryEmbeddingCache(semantic_deadline)
            semantic_slots = asyncio.Semaphore(4)
            try:
                if callable(semantic):
                    semantic_params = set(inspect.signature(semantic).parameters)
            except (TypeError, ValueError):
                semantic_params = set()
            accepts_context = "execution_context" in semantic_params
            accepts_skip_rerank = "skip_rerank" in semantic_params
            dual_ret = getattr(engine, "dual_route_retriever", None)
            hybrid_ret = getattr(engine, "hybrid_retriever", None)
            if (
                accepts_skip_rerank
                and dual_ret is not None
                and callable(getattr(dual_ret, "rerank_merged_candidates", None))
            ):
                can_post = getattr(dual_ret, "_can_post_fusion_rerank", None)
                consolidate_semantic_rerank = (
                    bool(can_post(False))
                    if callable(can_post)
                    else bool(
                        getattr(
                            getattr(dual_ret, "document_retriever", None),
                            "rerank_enabled",
                            False,
                        )
                    )
                )
            elif (
                accepts_skip_rerank
                and hybrid_ret is not None
                and callable(getattr(hybrid_ret, "score_rerank_candidates", None))
            ):
                consolidate_semantic_rerank = bool(
                    getattr(hybrid_ret, "rerank_enabled", False)
                    and getattr(hybrid_ret, "rerank_provider_resolver", None)
                    is not None
                )

            # Conditional fast-LLM query rewrite for raw conversational narrative queries
            # (skip structured JSON wake/poke payloads and explicit history_quote).
            rewriter = getattr(
                getattr(self, "event_handler", None),
                "memory_recall",
                None,
            )
            rewriter = getattr(rewriter, "query_rewriter", None)
            if rewriter is None:
                rewriter = getattr(
                    getattr(self.initializer, "memory_recall", None),
                    "query_rewriter",
                    None,
                )
            if rewriter is None:
                rewriter = getattr(self, "_narrative_query_rewriter", None)
                if rewriter is None:
                    rewriter = QueryRewriter(
                        context=getattr(self, "context", None),
                        config_manager=self.config_manager,
                    )
                    self._narrative_query_rewriter = rewriter

            recent_msgs: list[Any] = []
            is_json_payload = effective_semantic_query.lstrip().startswith("{")
            if purpose != "history_quote" and not is_json_payload:
                heuristic_temporal, heuristic_days = detect_temporal_intent(
                    effective_semantic_query
                )
                effective_temporal_intent = heuristic_temporal
                effective_time_hint_days = heuristic_days
            if (
                purpose != "history_quote"
                and not is_json_payload
                and getattr(rewriter, "enabled", False)
            ):
                get_messages = getattr(manager, "get_messages", None)
                if callable(get_messages):
                    read_budget = min(0.10, max(0.0, semantic_deadline - loop.time()))
                    if read_budget > 0.01:
                        try:
                            fetched = await asyncio.wait_for(
                                get_messages(
                                    session_id=scope["umo"],
                                    limit=7,
                                    use_cache=True,
                                ),
                                timeout=read_budget,
                            )
                            if isinstance(fetched, list):
                                cleaned_msgs = list(fetched)
                                if cleaned_msgs:
                                    tail = cleaned_msgs[-1]
                                    tail_text = (
                                        tail.get("content")
                                        if isinstance(tail, dict)
                                        else getattr(tail, "content", "")
                                    )
                                    if (
                                        str(tail_text or "").strip()
                                        == effective_semantic_query
                                    ):
                                        cleaned_msgs = cleaned_msgs[:-1]
                                recent_msgs = cleaned_msgs[-6:]
                        except Exception:
                            recent_msgs = []
                should_trigger, _rw_reason, heuristic_temporal, heuristic_days = (
                    should_rewrite_query(
                        effective_semantic_query, recent_messages=recent_msgs
                    )
                )
                effective_temporal_intent = heuristic_temporal
                effective_time_hint_days = heuristic_days
                if should_trigger:
                    rw_budget = min(
                        float(getattr(rewriter, "timeout_seconds", 1.3)),
                        max(0.05, semantic_deadline - loop.time()),
                    )
                    rewrite_task = asyncio.create_task(
                        rewriter.rewrite(
                            effective_semantic_query,
                            recent_messages=recent_msgs,
                            timeout_seconds=rw_budget,
                        )
                    )
                else:
                    narrative_phases["rewrite"] = 0.0
            else:
                narrative_phases["rewrite"] = 0.0

            async def _prewarm_narrative_embeddings(queries: list[str]) -> None:
                if embedding_cache is None or not queries:
                    return
                deduped = list(
                    dict.fromkeys(
                        str(q).strip() for q in queries if str(q or "").strip()
                    )
                )
                if not deduped:
                    return
                faiss_db = getattr(engine, "faiss_db", None)
                emb_provider = getattr(faiss_db, "embedding_provider", None)
                if emb_provider is None:
                    return
                remaining_emb = max(0.0, semantic_deadline - loop.time())
                if remaining_emb <= 0.02:
                    return
                emb_started = loop.time()
                try:
                    await asyncio.wait_for(
                        embedding_cache.get_embeddings_batch(emb_provider, deduped),
                        timeout=remaining_emb,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
                narrative_phases["embed"] = round(
                    narrative_phases.get("embed", 0.0)
                    + (loop.time() - emb_started) * 1000,
                    1,
                )

            dual_ret_search = getattr(dual_ret, "search", None)
            dual_supports_multi_scope = False
            if callable(dual_ret_search):
                try:
                    _dual_search_params = set(
                        inspect.signature(dual_ret_search).parameters
                    )
                    dual_supports_multi_scope = (
                        "session_ids" in _dual_search_params
                        and "source_session_ids" in _dual_search_params
                    )
                except (TypeError, ValueError):
                    dual_supports_multi_scope = False

            def _launch_semantic_scopes(
                search_q: str,
                *,
                sub_queries: tuple[str, ...] = (),
                temporal_intent: str | None = None,
                time_hint_days: int | None = None,
                route_tag: str = "raw",
            ) -> tuple[
                list[asyncio.Task],
                list[BoundedRecallSearchContext],
                list[tuple[str, str, bool, str]],
                list[dict[str, float]],
            ]:
                # Keep same-group legacy + managed scopes, and collapse all peer
                # cross-group origins (UMOs + managed keys) into ONE batched search
                # whenever DualRouteRetriever supports multi-scope session_ids.
                specs: list[tuple[str, str, bool, str]] = [
                    (scope["umo"], "semantic_legacy", False, scope["umo"]),
                    (managed_origin, "semantic_managed", False, scope["umo"]),
                ]
                use_batched_cross = bool(
                    all_cross_origins and dual_supports_multi_scope
                )
                if use_batched_cross:
                    specs.append(
                        (
                            peer_targets[0][0],
                            "cross_group_semantic_batched",
                            True,
                            "",
                        )
                    )
                else:
                    for idx, (peer_umo, peer_managed) in enumerate(peer_targets):
                        specs.append(
                            (
                                peer_umo,
                                f"cross_group_semantic_legacy_{idx}",
                                True,
                                peer_umo,
                            )
                        )
                        specs.append(
                            (
                                peer_managed,
                                f"cross_group_semantic_managed_{idx}",
                                True,
                                peer_umo,
                            )
                        )
                waiters_out: list[asyncio.Task] = []
                contexts_out: list[BoundedRecallSearchContext] = []
                timings_out: list[dict[str, float]] = []
                for origin, route_name, is_cross, peer_umo_tag in specs:
                    scope_timings: dict[str, float] = {}
                    timings_out.append(scope_timings)
                    search_context = BoundedRecallSearchContext(
                        runtime,
                        RecallDeadline(loop.time(), semantic_deadline, 0.0),
                        scope=scope,
                        query=search_q,
                        purpose=purpose,
                        card_version=card_version,
                        correction_revision=correction_revision,
                        persona_ids=personas,
                        origin=origin,
                        _parallel=semantic_slots,
                        hard_deadline=True,
                        embedding_cache=embedding_cache,
                    )
                    contexts_out.append(search_context)

                    if is_cross and peer_umo_tag == "" and use_batched_cross:

                        async def search_batched_cross(
                            q,
                            count,
                            origins_tuple,
                            role_ids,
                            context=search_context,
                            sub_q=sub_queries,
                            t_intent=temporal_intent,
                            t_days=time_hint_days,
                            p_timings=scope_timings,
                        ):
                            outer_k = max(count * 4, 20)
                            retrieval_ctx = context
                            if context is not None and hasattr(
                                context, "with_deadline"
                            ):
                                reserve = min(0.35, context.budget.remaining() * 0.2)
                                retrieval_ctx = context.with_deadline(
                                    context.budget.deadline - reserve
                                )
                            call_kw: dict[str, Any] = {
                                "session_ids": origins_tuple,
                                "source_session_ids": origins_tuple,
                                "execution_context": retrieval_ctx,
                                "skip_rerank": bool(consolidate_semantic_rerank),
                                "phase_timings": p_timings,
                            }
                            if sub_q:
                                call_kw["sub_queries"] = sub_q
                            if t_intent is not None:
                                call_kw["temporal_intent"] = t_intent
                            if t_days is not None:
                                call_kw["time_hint_days"] = t_days
                            raw_rows = await dual_ret.search(
                                q, outer_k, None, None, **call_kw
                            )
                            filtered = []
                            for row in raw_rows or []:
                                meta = getattr(row, "metadata", None)
                                if not isinstance(meta, dict):
                                    continue
                                if not _cross_group_persona_allowed(meta):
                                    continue
                                row_orig = str(source_origin(meta) or "")
                                if row_orig not in peer_origin_to_umo:
                                    continue
                                filtered.append(row)
                            policy_filter = getattr(
                                engine, "_filter_by_retrieval_policy", None
                            )
                            if callable(policy_filter):
                                filtered = policy_filter(filtered)
                            return_limit = (
                                min(outer_k, max(count * 2, 10))
                                if consolidate_semantic_rerank
                                else count
                            )
                            apply_atom = getattr(engine, "_apply_atom_policy", None)
                            if callable(apply_atom) and filtered:
                                ap_started = loop.time()
                                if context is not None and hasattr(context, "run"):
                                    outcome = await context.run(
                                        "semantic_atom_policy",
                                        apply_atom,
                                        filtered,
                                        discriminator={
                                            "document_ids": [
                                                getattr(row, "doc_id", 0)
                                                for row in filtered
                                            ]
                                        },
                                    )
                                    filtered = (
                                        (outcome.get("value") or [])[:return_limit]
                                        if outcome.get("state") == "completed"
                                        else []
                                    )
                                else:
                                    filtered = (await apply_atom(filtered))[
                                        :return_limit
                                    ]
                                p_timings["atom_policy"] = round(
                                    p_timings.get("atom_policy", 0.0)
                                    + (loop.time() - ap_started) * 1000,
                                    1,
                                )
                            else:
                                filtered = filtered[:return_limit]
                            return filtered

                        waiters_out.append(
                            asyncio.create_task(
                                safe(
                                    search_batched_cross,
                                    search_q,
                                    top_k,
                                    all_cross_origins,
                                    personas,
                                    budget=max(0.0, semantic_deadline - loop.time()),
                                    route=route_name,
                                    origin="|".join(all_cross_origins),
                                    discriminator=(
                                        "unified"
                                        if consolidate_semantic_rerank
                                        else "direct",
                                        route_tag,
                                    ),
                                    cache_result=True,
                                )
                            )
                        )
                        continue

                    async def search(
                        q,
                        count,
                        source_origin_arg,
                        role_ids,
                        context=search_context,
                        sub_q=sub_queries,
                        t_intent=temporal_intent,
                        t_days=time_hint_days,
                        p_timings=scope_timings,
                    ):
                        kw: dict[str, Any] = {}
                        if accepts_context:
                            kw["execution_context"] = context
                        if consolidate_semantic_rerank:
                            kw["skip_rerank"] = True
                        if sub_q and "sub_queries" in semantic_params:
                            kw["sub_queries"] = sub_q
                        if (
                            t_intent is not None
                            and "temporal_intent" in semantic_params
                        ):
                            kw["temporal_intent"] = t_intent
                        if t_days is not None and "time_hint_days" in semantic_params:
                            kw["time_hint_days"] = t_days
                        if p_timings is not None and "phase_timings" in semantic_params:
                            kw["phase_timings"] = p_timings
                        return await semantic(
                            q, count, source_origin_arg, role_ids, **kw
                        )

                    waiters_out.append(
                        asyncio.create_task(
                            safe(
                                search,
                                search_q,
                                top_k,
                                origin,
                                personas,
                                budget=max(0.0, semantic_deadline - loop.time()),
                                route=route_name,
                                origin=origin,
                                discriminator=(
                                    "unified"
                                    if consolidate_semantic_rerank
                                    else "direct",
                                    route_tag,
                                ),
                                cache_result=True,
                            )
                        )
                    )
                return waiters_out, contexts_out, specs, timings_out

            # Prewarm QueryEmbeddingCache ONCE before fanning out legacy, managed,
            # and allowlisted cross-group scopes to avoid duplicate embedding HTTP calls.
            await _prewarm_narrative_embeddings([effective_semantic_query])
            (
                semantic_waiters,
                semantic_contexts,
                semantic_route_specs,
                semantic_scope_timings,
            ) = _launch_semantic_scopes(
                effective_semantic_query,
                temporal_intent=effective_temporal_intent,
                time_hint_days=effective_time_hint_days,
                route_tag="raw",
            )
        cross_group_candidates: list[Any] = []
        try:
            gathered_local = await asyncio.gather(
                *local_waiters, *cross_group_local_waiters, ready_waiter
            )
            historical = gathered_local[0]
            managed = gathered_local[1]
            evidence = gathered_local[2]
            cross_local_batches = gathered_local[3:-1]
            ready_outcome = gathered_local[-1]
            for rows in cross_local_batches:
                for row in rows:
                    meta = getattr(row, "metadata", None)
                    meta = dict(meta) if isinstance(meta, dict) else {}
                    if not _cross_group_persona_allowed(meta):
                        continue
                    row_origin = source_origin(meta)
                    peer_umo = peer_origin_to_umo.get(str(row_origin or ""))
                    if not peer_umo:
                        continue
                    meta["is_cross_group"] = True
                    meta["source_umo"] = peer_umo
                    try:
                        tagged = replace(row, metadata=meta)
                    except TypeError:
                        row.metadata = meta
                        tagged = row
                    cross_group_candidates.append(tagged)
            narrative_phases["local"] = round((loop.time() - local_started) * 1000, 1)
            ready_baseline = (
                ready_outcome.get("value")
                if ready_outcome.get("state") == "completed"
                and isinstance(ready_outcome.get("value"), dict)
                else {"source_refs": [], "typed_items": [], "diagnostic": "partial"}
            )
            local_reply_fast_path = (
                purpose == "reply"
                and not _HISTORY_LOOKUP.search(str(query))
                and ready_baseline.get("query_matched") is True
                and bool(ready_baseline.get("evidence_view"))
                and any(not waiter.done() for waiter in semantic_waiters)
            )
            if local_reply_fast_path:
                # The common ready-view path rechecks scope, permissions and revision
                # after the waiters have drained and before publishing the local result.
                historical, managed, evidence, cross_group_candidates = [], [], [], []
            elif semantic_waiters or rewrite_task is not None:
                if rewrite_task is not None:
                    try:
                        rewrite_res = await rewrite_task
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        rewrite_res = None
                    if rewrite_res is not None:
                        narrative_phases["rewrite"] = round(
                            float(rewrite_res.elapsed_ms), 1
                        )
                        rewritten_changed = rewrite_res.rewritten and (
                            rewrite_res.standalone_query.strip()
                            != effective_semantic_query
                            or bool(rewrite_res.sub_queries)
                        )
                        if rewritten_changed and loop.time() < semantic_deadline:
                            rewrite_state = "rewritten"
                            for waiter in semantic_waiters:
                                if not waiter.done():
                                    waiter.cancel()
                            if semantic_waiters:
                                await asyncio.gather(
                                    *semantic_waiters, return_exceptions=True
                                )
                            effective_semantic_query = (
                                rewrite_res.standalone_query.strip()
                            )
                            effective_temporal_intent = rewrite_res.temporal_intent
                            effective_time_hint_days = rewrite_res.time_hint_days
                            all_rewritten_q = [
                                effective_semantic_query,
                                *rewrite_res.sub_queries,
                            ]
                            await _prewarm_narrative_embeddings(all_rewritten_q)
                            (
                                semantic_waiters,
                                semantic_contexts,
                                semantic_route_specs,
                                semantic_scope_timings,
                            ) = _launch_semantic_scopes(
                                effective_semantic_query,
                                sub_queries=tuple(rewrite_res.sub_queries),
                                temporal_intent=effective_temporal_intent,
                                time_hint_days=effective_time_hint_days,
                                route_tag="rewritten",
                            )
                        else:
                            rewrite_state = rewrite_res.fallback_reason or "unchanged"
                semantic_values = (
                    await asyncio.gather(*semantic_waiters) if semantic_waiters else []
                )
                for p_key in (
                    "doc_route",
                    "atom_route",
                    "graph_route",
                    "atom_policy",
                    "rerank",
                ):
                    key_vals = [
                        float(st[p_key])
                        for st in semantic_scope_timings
                        if isinstance(st, dict) and p_key in st
                    ]
                    if key_vals:
                        narrative_phases[p_key] = round(
                            narrative_phases.get(p_key, 0.0) + max(key_vals),
                            1,
                        )
                for spec, context in zip(semantic_route_specs, semantic_contexts):
                    prefix = spec[1] + "_"
                    route_elapsed_ms.update(
                        {
                            prefix + key: value
                            for key, value in context.route_elapsed_ms.items()
                        }
                    )
                    route_failures.update(
                        {
                            prefix + key: value
                            for key, value in context.route_failures.items()
                        }
                    )

                legacy_rows = semantic_values[0] if len(semantic_values) > 0 else []
                managed_rows = semantic_values[1] if len(semantic_values) > 1 else []
                cross_semantic_rows: list[Any] = []
                for spec, rows in zip(semantic_route_specs[2:], semantic_values[2:]):
                    fixed_peer_umo = spec[3]
                    for row in rows:
                        meta = getattr(row, "metadata", None)
                        meta = dict(meta) if isinstance(meta, dict) else {}
                        if not _cross_group_persona_allowed(meta):
                            continue
                        if fixed_peer_umo:
                            resolved_peer_umo = fixed_peer_umo
                        else:
                            row_orig = str(source_origin(meta) or "")
                            resolved_peer_umo = peer_origin_to_umo.get(row_orig, "")
                            if not resolved_peer_umo:
                                continue
                        meta["is_cross_group"] = True
                        meta["source_umo"] = resolved_peer_umo
                        try:
                            tagged = replace(row, metadata=meta)
                        except TypeError:
                            row.metadata = meta
                            tagged = row
                        cross_semantic_rows.append(tagged)

                if is_group_scope:
                    legacy_rows = [
                        r
                        for r in legacy_rows
                        if not _is_private_record(getattr(r, "metadata", None))
                    ]
                    managed_rows = [
                        r
                        for r in managed_rows
                        if not _is_private_record(getattr(r, "metadata", None))
                    ]

                def _tag_same_group_rows(rows: list[Any]) -> list[Any]:
                    tagged_rows: list[Any] = []
                    for row in rows:
                        meta = getattr(row, "metadata", None)
                        meta = dict(meta) if isinstance(meta, dict) else {}
                        meta["is_cross_group"] = False
                        try:
                            tagged_rows.append(replace(row, metadata=meta))
                        except TypeError:
                            row.metadata = meta
                            tagged_rows.append(row)
                    return tagged_rows

                legacy_rows = _tag_same_group_rows(legacy_rows)
                managed_rows = _tag_same_group_rows(managed_rows)

                if consolidate_semantic_rerank and (
                    legacy_rows or managed_rows or cross_semantic_rows
                ):
                    legacy_ids = {r.doc_id for r in legacy_rows}
                    managed_ids = {r.doc_id for r in managed_rows}
                    same_group_ids = legacy_ids | managed_ids
                    cross_ids = {
                        r.doc_id
                        for r in cross_semantic_rows
                        if r.doc_id not in same_group_ids
                    }
                    merged_by_id: dict[int, Any] = {}
                    for row in (*legacy_rows, *managed_rows):
                        existing = merged_by_id.get(row.doc_id)
                        if existing is None or (row.rrf_score, row.final_score) > (
                            existing.rrf_score,
                            existing.final_score,
                        ):
                            merged_by_id[row.doc_id] = row
                    for row in cross_semantic_rows:
                        if row.doc_id in same_group_ids:
                            continue
                        existing = merged_by_id.get(row.doc_id)
                        if existing is None or (row.rrf_score, row.final_score) > (
                            existing.rrf_score,
                            existing.final_score,
                        ):
                            merged_by_id[row.doc_id] = row
                    merged_pool = list(merged_by_id.values())
                    if merged_pool:
                        remaining_rerank = max(0.0, retrieval_deadline - loop.time())
                        dual_ret = getattr(engine, "dual_route_retriever", None)
                        hybrid_ret = getattr(engine, "hybrid_retriever", None)
                        if (
                            remaining_rerank > 0.05
                            and dual_ret is not None
                            and callable(
                                getattr(dual_ret, "rerank_merged_candidates", None)
                            )
                        ):
                            unified_diag: dict[str, Any] = {}
                            rr_kw: dict[str, Any] = {
                                "diagnostics": unified_diag,
                                "current_session_id": scope["umo"],
                                "temporal_intent": effective_temporal_intent,
                                "time_hint_days": effective_time_hint_days,
                                "phase_timings": narrative_phases,
                                "timeout_seconds": min(
                                    float(
                                        getattr(
                                            getattr(
                                                dual_ret, "document_retriever", None
                                            ),
                                            "rerank_timeout_seconds",
                                            2.5,
                                        )
                                    ),
                                    remaining_rerank,
                                ),
                            }
                            if max_cross_group_results is not None:
                                try:
                                    if (
                                        "max_cross_group_results"
                                        in inspect.signature(
                                            dual_ret.rerank_merged_candidates
                                        ).parameters
                                    ):
                                        rr_kw["max_cross_group_results"] = (
                                            max_cross_group_results
                                        )
                                except (TypeError, ValueError):
                                    pass
                            reranked_all = await dual_ret.rerank_merged_candidates(
                                effective_semantic_query,
                                merged_pool,
                                top_k,
                                **rr_kw,
                            )
                            legacy_rows = [
                                r for r in reranked_all if r.doc_id in legacy_ids
                            ][:top_k]
                            managed_rows = [
                                r for r in reranked_all if r.doc_id in managed_ids
                            ][:top_k]
                            cross_semantic_rows = [
                                r for r in reranked_all if r.doc_id in cross_ids
                            ][: (max_cross_group_results or top_k)]
                        elif (
                            remaining_rerank > 0.05
                            and hybrid_ret is not None
                            and callable(
                                getattr(hybrid_ret, "score_rerank_candidates", None)
                            )
                        ):
                            rr_started = loop.time()
                            merged_pool.sort(
                                key=lambda r: (r.rrf_score, r.final_score, -r.doc_id),
                                reverse=True,
                            )
                            pool_sz = max(
                                top_k,
                                min(
                                    hybrid_ret.effective_rerank_candidates(),
                                    len(merged_pool),
                                ),
                            )
                            (
                                reranked_all,
                                rr_meta,
                            ) = await hybrid_ret.score_rerank_candidates(
                                effective_semantic_query,
                                merged_pool[:pool_sz],
                                pool_sz,
                                compact=True,
                                apply_threshold=True,
                                confidence_target_k=top_k,
                                timeout_seconds=min(
                                    float(
                                        getattr(
                                            hybrid_ret,
                                            "rerank_timeout_seconds",
                                            2.5,
                                        )
                                    ),
                                    remaining_rerank,
                                ),
                            )
                            narrative_phases["rerank"] = round(
                                narrative_phases.get("rerank", 0.0)
                                + (loop.time() - rr_started) * 1000,
                                1,
                            )
                            if rr_meta.get("reranked"):
                                eff_k = min(
                                    top_k, int(rr_meta.get("effective_k", top_k))
                                )
                                if eff_k > 0:
                                    if max_cross_group_results is not None:
                                        winners = []
                                        cross_used = 0
                                        for row in reranked_all:
                                            if len(winners) >= eff_k:
                                                break
                                            if row.doc_id in cross_ids:
                                                if (
                                                    cross_used
                                                    >= max_cross_group_results
                                                ):
                                                    continue
                                                cross_used += 1
                                            winners.append(row)
                                    else:
                                        winners = reranked_all[:eff_k]
                                else:
                                    winners = []
                                legacy_rows = [
                                    r for r in winners if r.doc_id in legacy_ids
                                ][:top_k]
                                managed_rows = [
                                    r for r in winners if r.doc_id in managed_ids
                                ][:top_k]
                                cross_semantic_rows = [
                                    r for r in winners if r.doc_id in cross_ids
                                ][: (max_cross_group_results or top_k)]

                reval_tasks = [
                    self._revalidate_narrative_candidates(
                        [*legacy_rows, *historical],
                        (scope["umo"],),
                        personas,
                        run_route,
                    ),
                    self._revalidate_narrative_candidates(
                        [*managed_rows, *managed],
                        (managed_origin,),
                        personas,
                        run_route,
                    ),
                ]
                if peer_targets:
                    reval_tasks.append(
                        self._revalidate_narrative_candidates(
                            [*cross_semantic_rows, *cross_group_candidates],
                            all_cross_origins,
                            personas,
                            run_route,
                        )
                    )
                reval_results = await asyncio.gather(*reval_tasks)
                hist_reval = reval_results[0]
                mgmt_reval = reval_results[1]
                if is_group_scope:
                    hist_reval = [
                        r
                        for r in hist_reval
                        if not _is_private_record(getattr(r, "metadata", None))
                    ]
                    mgmt_reval = [
                        r
                        for r in mgmt_reval
                        if not _is_private_record(getattr(r, "metadata", None))
                    ]
                historical[:] = hist_reval[:top_k]
                managed[:] = mgmt_reval[:top_k]
                if len(reval_results) > 2:
                    cross_group_candidates = [
                        r
                        for r in reval_results[2]
                        if _cross_group_persona_allowed(getattr(r, "metadata", None))
                    ][: (max_cross_group_results or top_k)]
            else:
                reval_tasks = [
                    self._revalidate_narrative_candidates(
                        historical, (scope["umo"],), personas, run_route
                    ),
                    self._revalidate_narrative_candidates(
                        managed, (managed_origin,), personas, run_route
                    ),
                ]
                if peer_targets and cross_group_candidates:
                    peer_allowed_origins = tuple(
                        origin for pair in peer_targets for origin in pair
                    )
                    reval_tasks.append(
                        self._revalidate_narrative_candidates(
                            cross_group_candidates,
                            peer_allowed_origins,
                            personas,
                            run_route,
                        )
                    )
                reval_results = await asyncio.gather(*reval_tasks)
                historical = reval_results[0]
                managed = reval_results[1]
                if is_group_scope:
                    historical = [
                        r
                        for r in historical
                        if not _is_private_record(getattr(r, "metadata", None))
                    ]
                    managed = [
                        r
                        for r in managed
                        if not _is_private_record(getattr(r, "metadata", None))
                    ]
                if len(reval_results) > 2:
                    cross_group_candidates = [
                        r
                        for r in reval_results[2]
                        if _cross_group_persona_allowed(getattr(r, "metadata", None))
                    ][: (max_cross_group_results or top_k)]
        finally:
            # These are only bounded waiters. The owned pool keeps any late
            # provider/search task and never lets it mutate this request view.
            all_waiters = [
                *local_waiters,
                *cross_group_local_waiters,
                ready_waiter,
                *semantic_waiters,
            ]
            if rewrite_task is not None:
                all_waiters.append(rewrite_task)
            for waiter in all_waiters:
                if not waiter.done():
                    waiter.cancel()
            pending_waiters = [waiter for waiter in all_waiters if not waiter.done()]
            if pending_waiters:
                await asyncio.gather(*pending_waiters, return_exceptions=True)
        items = []
        seen_item_ids: set[str] = set()
        for rows, legacy in ((historical, True), (managed, False)):
            for memory in rows:
                metadata = getattr(memory, "metadata", {}) or {}
                if is_group_scope and _is_private_record(metadata):
                    continue
                doc_id_str = str(memory.doc_id)
                if doc_id_str in seen_item_ids:
                    continue
                seen_item_ids.add(doc_id_str)
                unknown_role = metadata.get("persona_id") in (
                    None,
                    "",
                    "default",
                    "[%None]",
                )
                prefix = (
                    "当时角色不明的历史群聊材料（不代表当前角色承诺或人生事实）：\n"
                    if legacy and unknown_role
                    else ""
                )
                items.append(
                    {
                        "text": prefix + memory.content,
                        "source_id": doc_id_str,
                        "occurred_at": metadata.get("create_time"),
                        "scope": dict(scope),
                        "fact_kind": "subjective",
                        "unknown": True,
                        "provenance_kind": "historical_unknown_character"
                        if legacy and unknown_role
                        else "historical"
                        if legacy
                        else "managed_summary",
                        "source_persona_id": metadata.get("persona_id"),
                        "source_umo": source_origin(metadata),
                        "is_cross_group": False,
                        "evidence": metadata.get("narrative_provenance", []),
                        "_source_metadata": metadata,
                    }
                )
        cross_group_added = 0
        cross_cap = (
            max_cross_group_results if max_cross_group_results is not None else 0
        )
        for memory in cross_group_candidates:
            if cross_group_added >= cross_cap:
                break
            metadata = getattr(memory, "metadata", {}) or {}
            if not _cross_group_persona_allowed(metadata):
                continue
            doc_id_str = str(memory.doc_id)
            if doc_id_str in seen_item_ids:
                continue
            seen_item_ids.add(doc_id_str)
            raw_origin = str(source_origin(metadata) or "").strip()
            resolved_peer_umo = peer_managed_to_umo.get(
                raw_origin,
                str(metadata.get("source_umo") or raw_origin),
            )
            if not resolved_peer_umo or classify_umo(resolved_peer_umo) != "group":
                continue
            content_text = str(memory.content or "")
            if not content_text.startswith(CROSS_GROUP_MEMORY_PREFIX):
                content_text = CROSS_GROUP_MEMORY_PREFIX + content_text
            items.append(
                {
                    "text": content_text,
                    "source_id": doc_id_str,
                    "occurred_at": metadata.get("create_time"),
                    "scope": dict(scope),
                    "fact_kind": "subjective",
                    "unknown": True,
                    "provenance_kind": "cross_group_historical",
                    "source_persona_id": metadata.get("persona_id"),
                    "source_umo": resolved_peer_umo,
                    "source_group_label": resolved_peer_umo.rsplit(":", 1)[-1],
                    "is_cross_group": True,
                    "evidence": metadata.get("narrative_provenance", []),
                    "_source_metadata": metadata,
                }
            )
            cross_group_added += 1
        routes = {
            "historical": len(historical),
            "managed": len(managed),
            "evidence": len(evidence),
            "cross_group": cross_group_added,
        }
        if purpose == "history_quote":
            # Explicit history query is the only route that returns legacy summary text.
            view = EvidenceViewService._empty_view(
                "history_quote_uses_source_route", purpose, card_version
            )
            view["available"] = True
            view["evidence_status"] = "empty"
            out_items = [*items, *evidence][: top_k * 2]
            emit_narrative_log(
                "history_quote",
                item_count=len(out_items),
                fast_path=local_reply_fast_path,
            )
            return {
                "schema_version": 1,
                "items": out_items,
                "available": True,
                "routes": routes,
                "evidence_view": view,
                "evidence_status": "empty",
                "diagnostics": {
                    **self._narrative_runtime_diagnostics(
                        call_started, route_failures, route_elapsed_ms, runtime
                    ),
                    "ready_baseline_status": str(
                        ready_baseline.get("diagnostic", "partial")
                    )[:64],
                    "timeout_count": sum(
                        value == "timeout" for value in route_failures.values()
                    ),
                    "route_error_count": sum(
                        value in {"error", "unavailable", "busy", "closed"}
                        for value in route_failures.values()
                    ),
                },
            }
        if purpose not in PURPOSES:
            unavailable = empty_reply("invalid_purpose", "invalid")
            unavailable["routes"] = routes
            unavailable["diagnostics"] = {
                "reason": "invalid_purpose",
                "raw_legacy_summaries_returned": False,
                **self._narrative_runtime_diagnostics(
                    call_started, route_failures, route_elapsed_ms, runtime
                ),
            }
            return unavailable
        if not self.evidence_service:
            unavailable = empty_reply("service_unavailable", "unavailable")
            unavailable["routes"] = routes
            unavailable["diagnostics"] = {
                "reason": "evidence_view_unavailable",
                "raw_legacy_summaries_returned": False,
                **self._narrative_runtime_diagnostics(
                    call_started, route_failures, route_elapsed_ms, runtime
                ),
            }
            return unavailable

        materials = []
        source_plans = []
        for item in items:
            provenance = item.get("evidence") or []
            if isinstance(provenance, list) and provenance:
                metadata = item.pop("_source_metadata", {})
                source_plans.append((item, metadata))
            else:
                item.pop("_source_metadata", None)
                materials.append(
                    {
                        "source_kind": "legacy_summary",
                        "document_id": item.get("source_id"),
                        "source_umo": item.get("source_umo"),
                        "text": item.get("text", ""),
                    }
                )

        source_semaphore = asyncio.Semaphore(4)

        async def load_source_plan(item, metadata):
            async with source_semaphore:
                origin = str(
                    metadata.get("source_session_id")
                    or metadata.get("session_id")
                    or ""
                )
                doc_id = item.get("source_id", "")
                return await run_route(
                    manager.store.load_narrative_sources,
                    metadata,
                    budget=max(0.0, finalize_deadline - loop.time()),
                    route="narrative_sources",
                    origin=origin,
                    discriminator=doc_id,
                    cache_result=False,
                )

        source_outcomes = []
        batch_sources = getattr(manager.store, "load_narrative_sources_many", None)
        if source_plans and loop.time() < deadline and callable(batch_sources):
            batch_outcome = await run_route(
                batch_sources,
                [metadata for _, metadata in source_plans],
                budget=max(0.0, finalize_deadline - loop.time()),
                route="narrative_sources",
                origin=managed_origin,
                discriminator=[item.get("source_id") for item, _ in source_plans],
            )
            values = batch_outcome.get("value")
            if (
                batch_outcome.get("state") == "completed"
                and isinstance(values, list)
                and len(values) == len(source_plans)
            ):
                source_outcomes = [
                    {"state": "completed", "value": value} for value in values
                ]
            else:
                if batch_outcome.get("state") == "completed":
                    batch_outcome = {"state": "error", "value": None}
                    route_failures["narrative_sources"] = "error"
                source_outcomes = [
                    {**batch_outcome, "value": None} for _ in source_plans
                ]
        elif source_plans and loop.time() < deadline:
            source_outcomes = await asyncio.gather(
                *(load_source_plan(item, metadata) for item, metadata in source_plans)
            )
        for (item, _metadata), outcome in zip(source_plans, source_outcomes):
            if outcome.get("state") != "completed":
                # A summary without completed source proof cannot substitute for
                # a timed-out source read.
                continue
            source_rows = outcome.get("value")
            source_rows = source_rows if isinstance(source_rows, list) else []
            for source in source_rows[:32]:
                metadata = source.get("metadata", {})
                fact_kind = metadata.get("fact_kind")
                source_scope = metadata.get("scope")
                event_id = metadata.get("source_event_id")
                if not isinstance(source_scope, dict) or not event_id:
                    continue
                materials.append(
                    {
                        "source_kind": "event",
                        "event_id": event_id,
                        "event_type": "delivery.success"
                        if fact_kind == "receipt"
                        else "message.received",
                        "scope": source_scope,
                        "text": source.get("content", ""),
                        "actor_id": source.get("sender_id"),
                        "occurred_at": source.get("timestamp"),
                    }
                )
            if source_rows:
                continue
            item.pop("_source_metadata", None)
            materials.append(
                {
                    "source_kind": "legacy_summary",
                    "document_id": item.get("source_id"),
                    "source_umo": item.get("source_umo"),
                    "text": item.get("text", ""),
                }
            )
        for source in evidence:
            if not isinstance(source, dict):
                continue
            fact_kind = source.get("fact_kind")
            text = str(source.get("text", ""))
            if text.startswith("用户发言："):
                text = text[len("用户发言：") :]
            elif text.startswith("已发送："):
                text = text[len("已发送：") :]
            materials.append(
                {
                    "source_kind": "event",
                    "event_id": source.get("source_id"),
                    "event_type": "delivery.success"
                    if fact_kind == "receipt"
                    else "message.received",
                    "scope": source.get("scope"),
                    "text": text,
                    "occurred_at": source.get("occurred_at"),
                }
            )
        ready_refs = (
            ready_baseline.get("source_refs", [])
            if isinstance(ready_baseline, dict)
            else []
        )
        ready_typed = (
            ready_baseline.get("typed_items", [])
            if isinstance(ready_baseline, dict)
            else []
        )
        # Keep proof for already verified atoms before optional summary expansion.
        # Deduplicate complete identities, not text (same text can have different authors).
        view_refs, seen_refs = [], set()
        for ref in [*ready_refs, *materials]:
            eid = ref.get("source_event_id", ref.get("event_id"))
            identity = (
                ("event", str(eid))
                if eid
                else ("material", json.dumps(ref, sort_keys=True, ensure_ascii=False))
            )
            if identity not in seen_refs:
                seen_refs.add(identity)
                view_refs.append(ref)
        evidence_started = loop.time()
        if not materials and ready_baseline.get("evidence_view"):
            # All useful material is already rendered. Recheck identity/policy
            # instead of sending the same ready atoms through SQLite again.
            view_outcome = await run_route(
                self._current_ready_narrative_view,
                scope,
                ready_baseline,
                purpose,
                card_version,
                route="baseline_recheck",
                origin=managed_origin,
                use_total_deadline=True,
            )
        else:
            derivation_priority = 10 if purpose == "reply" else 0
            view_outcome = await run_route(
                lambda: self.get_evidence_view(
                    scope,
                    source_refs=view_refs[:MAX_MATERIALS],
                    typed_items=ready_typed[:MAX_MATERIALS],
                    purpose=purpose,
                    card_version=card_version,
                    allow_derivation=bool(materials),
                    priority=derivation_priority,
                ),
                route="evidence_view",
                origin=scope.get("umo", ""),
                discriminator=revision_info.get("correction_revision"),
                cache_result=False,
                # Keep the final reserve for checking/publishing a valid local
                # baseline. Optional enrichment cannot consume that reserve.
                use_total_deadline=False,
            )
        narrative_phases["evidence"] = round((loop.time() - evidence_started) * 1000, 1)

        def _build_fallback_summary_items() -> list[dict[str, Any]]:
            if purpose != "reply" or not items:
                return []
            if not bool(
                self.config_manager.get(
                    "recall_engine.enable_unverified_summary_fallback", True
                )
            ):
                return []
            fallback_limit = max(
                1,
                min(
                    int(
                        self.config_manager.get(
                            "recall_engine.unverified_summary_fallback_limit", 3
                        )
                        or 3
                    ),
                    20,
                ),
            )
            cap = min(top_k, fallback_limit)
            if cap <= 0:
                return []
            revoked_ids: set[str] = set()
            latest_rev = self.peek_evidence_revision(scope)
            for rev in (
                latest_rev.get("revocations", [])
                if isinstance(latest_rev, dict)
                else ()
            ):
                if not isinstance(rev, dict):
                    continue
                target = str(rev.get("target_id") or "").strip()
                if target:
                    revoked_ids.add(target)
                for affected in rev.get("affected_ids", ()) or ():
                    val = str(affected or "").strip()
                    if val:
                        revoked_ids.add(val)

            same_group_pool = [
                row for row in items if not bool(row.get("is_cross_group", False))
            ]
            cross_group_pool = [
                row for row in items if bool(row.get("is_cross_group", False))
            ]
            max_cross = max(1, cap // 2) if same_group_pool else cap
            ordered_candidates = [*same_group_pool, *cross_group_pool[:max_cross]]
            built: list[dict[str, Any]] = []
            for row in ordered_candidates:
                if len(built) >= cap:
                    break
                sid = str(row.get("source_id") or "").strip()
                if (
                    not sid
                    or sid in revoked_ids
                    or f"legacy_summary:{sid}" in revoked_ids
                ):
                    continue
                raw_text = str(row.get("text") or "").strip()
                if not raw_text:
                    continue
                is_cross = bool(row.get("is_cross_group", False))
                if is_cross and not raw_text.startswith(CROSS_GROUP_MEMORY_PREFIX):
                    raw_text = CROSS_GROUP_MEMORY_PREFIX + raw_text
                if not raw_text.startswith(UNVERIFIED_SUMMARY_FALLBACK_PREFIX):
                    raw_text = UNVERIFIED_SUMMARY_FALLBACK_PREFIX + raw_text
                entry: dict[str, Any] = {
                    "item_kind": "secondary_summary",
                    "text": raw_text,
                    "source_id": sid,
                    "occurred_at": row.get("occurred_at"),
                    "scope": dict(scope),
                    "fact_kind": "secondary_summary",
                    "unknown": True,
                    "provenance_kind": "unverified_summary_fallback",
                    "source_persona_id": row.get("source_persona_id"),
                    "source_umo": row.get("source_umo"),
                    "is_cross_group": is_cross,
                }
                if is_cross and row.get("source_group_label"):
                    entry["source_group_label"] = row["source_group_label"]
                built.append(entry)
            return built

        baseline_preserved = False
        if (
            view_outcome.get("state") != "completed"
            or not isinstance(view_outcome.get("value"), dict)
            or view_outcome["value"].get("available") is not True
            or not view_outcome["value"].get("atoms")
        ):
            baseline_outcome = (
                await run_route(
                    self._current_ready_narrative_view,
                    scope,
                    ready_baseline,
                    purpose,
                    card_version,
                    route="baseline_recheck",
                    origin=managed_origin,
                    use_total_deadline=True,
                )
                if ready_baseline.get("evidence_view")
                else {}
            )
            if baseline_outcome.get("state") == "completed" and isinstance(
                baseline_outcome.get("value"), dict
            ):
                view_outcome = baseline_outcome
                baseline_preserved = True
        if (
            view_outcome.get("state") != "completed"
            or not isinstance(view_outcome.get("value"), dict)
            or view_outcome["value"].get("available") is not True
        ):
            value = view_outcome.get("value")
            reported_status = (
                value.get("evidence_status") if isinstance(value, dict) else None
            )
            status = (
                "timeout"
                if view_outcome.get("state") == "timeout"
                else reported_status
                if reported_status
                in {"invalid", "unavailable", "pending", "deferred", "timeout"}
                else "unavailable"
            )
            if status != "invalid":
                fallback_items = _build_fallback_summary_items()
                if fallback_items:
                    fallback_view = (
                        copy.deepcopy(value)
                        if isinstance(value, dict)
                        else EvidenceViewService._empty_view(
                            "fallback_summary", purpose, card_version
                        )
                    )
                    fallback_view["evidence_status"] = "fallback_summary"
                    emit_narrative_log(
                        "fallback_summary",
                        item_count=len(fallback_items),
                        fast_path=local_reply_fast_path,
                    )
                    return {
                        "schema_version": 1,
                        "items": fallback_items,
                        "available": True,
                        "routes": routes,
                        "evidence_view": fallback_view,
                        "evidence_status": "fallback_summary",
                        "diagnostics": {
                            "fallback_summary_count": len(fallback_items),
                            "evidence_view_original_status": status,
                            "rerank": self._effective_rerank_status(),
                            "raw_legacy_summaries_returned": False,
                            "source_text_logged": False,
                            "ready_baseline_status": str(
                                ready_baseline.get("diagnostic", "partial")
                            )[:64],
                            "baseline_preserved": baseline_preserved,
                            "local_reply_fast_path": local_reply_fast_path,
                            **self._narrative_runtime_diagnostics(
                                call_started, route_failures, route_elapsed_ms, runtime
                            ),
                        },
                    }
            unavailable = empty_reply(
                "recall_deadline"
                if status == "timeout"
                else "evidence_view_unavailable",
                status,
            )
            unavailable["routes"] = routes
            return unavailable
        view = copy.deepcopy(view_outcome["value"])
        if route_failures:
            diagnostics = dict(view.get("diagnostics", {}))
            diagnostics["timeout_count"] = sum(
                value == "timeout" for value in route_failures.values()
            )
            diagnostics["route_error_count"] = sum(
                value in {"error", "unavailable", "busy", "closed"}
                for value in route_failures.values()
            )
            diagnostics["timed_out_routes"] = sorted(
                key for key, value in route_failures.items() if value == "timeout"
            )
            view = {**view, "diagnostics": diagnostics}
            view["evidence_status"] = EvidenceViewService._evidence_status(view)
        if baseline_preserved or (route_failures and view.get("atoms")):
            view["evidence_status"] = "partial"
        safe_items = []
        for slot_name in (
            "current_evidence",
            "commitments_and_boundaries",
            "recent",
            "historical_claims",
        ):
            for atom in view.get("slots", {}).get(slot_name, []):
                safe_items.append(
                    {
                        "item_kind": "evidence_atom",
                        "evidence_schema_version": 1,
                        "text": atom.get("claim", ""),
                        "source_id": atom.get("atom_id"),
                        "scope": dict(scope),
                        "fact_kind": atom.get("kind"),
                        "provenance_kind": atom.get("source_status"),
                        "status": atom.get("status"),
                        "scope_key": view.get("scope_key"),
                        "correction_revision": view.get("correction_revision"),
                        "source_refs": atom.get("source_refs", []),
                        "root_evidence_ids": atom.get("root_evidence_ids", []),
                        "root_material_ids": atom.get("root_material_ids", []),
                    }
                )
        final_items = safe_items[: top_k * 4]
        fallback_summary_count = 0
        if not final_items:
            fallback_items = _build_fallback_summary_items()
            if fallback_items:
                final_items = fallback_items
                fallback_summary_count = len(fallback_items)
                view["evidence_status"] = "fallback_summary"
        emit_narrative_log(
            str(view.get("evidence_status", "unavailable")),
            item_count=len(final_items),
            fast_path=local_reply_fast_path,
        )
        return {
            "schema_version": 1,
            "items": final_items,
            "available": bool(view.get("available")) or fallback_summary_count > 0,
            "routes": routes,
            "evidence_view": view,
            "evidence_status": view.get("evidence_status", "unavailable"),
            "diagnostics": {
                "accepted": int(
                    view.get("diagnostics", {}).get("typed_items_accepted", 0)
                ),
                "resolved": int(view.get("diagnostics", {}).get("materials_cached", 0)),
                "deferred": int(
                    view.get("diagnostics", {}).get("materials_deferred", 0)
                ),
                "rejected": int(
                    view.get("diagnostics", {}).get("source_refs_rejected", 0)
                )
                + int(view.get("diagnostics", {}).get("typed_items_rejected", 0)),
                "timeout": int(view.get("diagnostics", {}).get("timeout_count", 0)),
                "fallback_summary_count": fallback_summary_count,
                "rerank": self._effective_rerank_status(),
                "raw_legacy_summaries_returned": False,
                "source_text_logged": False,
                "ready_baseline_status": str(
                    ready_baseline.get("diagnostic", "partial")
                )[:64],
                "baseline_preserved": baseline_preserved,
                "local_reply_fast_path": local_reply_fast_path,
                **self._narrative_runtime_diagnostics(
                    call_started, route_failures, route_elapsed_ms, runtime
                ),
            },
        }

    async def ingest_events(self, events: list[dict]) -> dict:
        """Persist received messages and confirmed segments; never model drafts."""
        if not self.series_runtime_allowed():
            raise RuntimeError("memory_owner_unavailable")
        if self._terminating or not self.initializer.is_initialized:
            raise RuntimeError("LivingMemory is not ready")
        manager = self.initializer.conversation_manager
        accepted = 0
        for event in events:
            if event.get("type") not in {"message.received", "delivery.success"}:
                continue
            scope = event.get("scope", {})
            if event.get("type") == "message.received" and is_member_privacy_muted(
                getattr(self, "context", None),
                str(scope.get("umo", "")),
                str(event.get("actor_id", "")),
                "memory",
            ):
                continue
            if not await self._narrative_scope_allowed(
                scope, str(event.get("actor_id", ""))
            ):
                continue
            if await manager.store.ingest_narrative_event(event):
                accepted += 1
                await manager.invalidate_cache(scope_key(scope))
                if event["type"] == "delivery.success" and self.event_handler:
                    await self.event_handler.reflect_recorded_scope(scope)
        return {"schema_version": 1, "accepted": accepted}

    @permission_type(PermissionType.ADMIN)
    @lmem.command("evidence")
    async def evidence_admin(self, event: AstrMessageEvent, args: str = ""):
        """Append an admin correction without rewriting source messages or affinity."""
        is_admin = getattr(event, "is_admin", None)
        if not callable(is_admin) or not is_admin():
            yield event.plain_result("此操作仅管理员可用。")
            return
        if args.strip().lower() == "list":
            result = await self.list_evidence_insights(40)
            rows = result.get("items", [])
            if not rows:
                yield event.plain_result("当前没有可纠正的派生见解。")
                return
            lines = ["派生见解（仅显示ID与来源元数据，不显示群友原文）："]
            lines.extend(
                f"{row['atom_id']} | {row['kind']} | {row['status']} | correction rev {row['correction_revision']}"
                for row in rows
            )
            yield event.plain_result("\n".join(lines))
            return
        parts = [part.strip() for part in args.split("|", 4)]
        if len(parts) not in {4, 5}:
            yield event.plain_result(
                "用法：/lmem evidence list；或 /lmem evidence <ID>|<revision>|withdraw|<原因>；"
                "supersede格式：<ID>|<revision>|supersede|<替代见解>|<原因>"
            )
            return
        target_id = parts[0]
        try:
            expected_revision = int(parts[1])
        except (TypeError, ValueError):
            yield event.plain_result("revision必须是整数。")
            return
        action = parts[2].lower()
        replacement = parts[3] if action == "supersede" and len(parts) == 5 else ""
        reason = parts[4] if action == "supersede" and len(parts) == 5 else parts[3]
        try:
            result = await self.correct_insight(
                target_id,
                expected_revision,
                action,
                replacement=replacement,
                reason=reason,
            )
        except (ValueError, RuntimeError):
            yield event.plain_result(
                "纠正未写入：目标不存在、revision已变化或参数无效。请重新查看ID和revision。"
            )
            return
        yield event.plain_result(
            f"纠正已追加：{result['action']} {result['target_id']}；"
            f"revision={result['correction_revision']}；依赖项已失效。"
        )

    @filter.command("我的记忆", alias={"记忆卡片"})
    async def member_my_memory_card(self, event: AstrMessageEvent):
        """群友自助查询本人在本群的脱敏记忆卡片（支持图文卡片渲染与纯文本降级）。"""
        ready, message = await self._ensure_plugin_ready()
        if not ready:
            yield event.plain_result(message or "记忆引擎尚未就绪，请稍后再试。")
            return
        engine = getattr(self.initializer, "memory_engine", None)
        if engine is None:
            yield event.plain_result("记忆引擎暂不可用。")
            return
        card_data = await self.member_card_service.collect_member_card_data(
            engine, event, self.config_manager, self.context
        )
        if not card_data.get("allowed"):
            reason = card_data.get("reason")
            if reason == "privacy_muted":
                yield event.plain_result(
                    "你已开启记忆隐私静音，当前不会展示个人记忆卡片。"
                )
            else:
                yield event.plain_result("当前会话未开启记忆功能或暂无可用记忆。")
            return

        card_path = await asyncio.to_thread(
            self.member_card_service.render_card_image, card_data
        )
        if card_path is not None and card_path.is_file():
            image_result = getattr(event, "image_result", None)
            if callable(image_result):
                try:
                    yield image_result(str(card_path))
                    return
                except Exception as exc:
                    logger.debug(
                        "[MemberCard] image_result 发送失败，降级为纯文本: %s", exc
                    )
        yield event.plain_result(self.member_card_service.render_card_text(card_data))

    @filter.command("纠错", alias={"记忆纠错"})
    async def member_memory_correction(
        self, event: AstrMessageEvent, memory_id: str = "", description: str = ""
    ):
        """群友对本人的记忆提交纠错申请，进入管理员待审队列。"""
        raw_id = str(memory_id or "").strip().lstrip("#")
        desc = str(description or "").strip()
        if not desc and " " in raw_id:
            raw_id, _, desc = raw_id.partition(" ")
            raw_id = raw_id.strip().lstrip("#")
            desc = desc.strip()
        if not raw_id.isdigit() or not desc:
            yield event.plain_result(
                "用法：/纠错 <记忆编号> <正确说明>\n示例：/纠错 42 我其实不喝咖啡，更喜欢喝乌龙茶"
            )
            return

        ready, message = await self._ensure_plugin_ready()
        if not ready:
            yield event.plain_result(message or "记忆引擎尚未就绪，请稍后再试。")
            return
        engine = getattr(self.initializer, "memory_engine", None)
        if engine is None:
            yield event.plain_result("记忆引擎暂不可用。")
            return

        res = await self.member_card_service.submit_member_correction(
            memory_engine=engine,
            correction_store=self.correction_store,
            event=event,
            config_manager=self.config_manager,
            context=self.context,
            memory_id=int(raw_id),
            description=desc,
        )
        if not res.get("ok"):
            yield event.plain_result(str(res.get("error") or "提交纠错失败。"))
            return
        proposal = res["proposal"]
        yield event.plain_result(
            f"已提交记忆 #{proposal['memory_id']} 的纠错申请（申请单 #{proposal['id']}），"
            f"等待管理员在控制台审核通过后生效。"
        )

    def get_series_health(self) -> dict[str, Any]:
        """同步只读健康诊断：返回就绪状态、Embedding/LLM Provider 绑定状态与降级原因。"""

        def _provider_id(provider) -> str:
            if provider is None:
                return ""
            meta = getattr(provider, "meta", None)
            if callable(meta):
                try:
                    meta = meta()
                except Exception:
                    meta = None
            if meta is not None:
                for attr in ("id", "provider_id"):
                    val = getattr(meta, attr, None)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            cfg = getattr(provider, "provider_config", None)
            if isinstance(cfg, dict):
                val = cfg.get("id")
                if isinstance(val, str) and val.strip():
                    return val.strip()
            for attr in ("id", "provider_id"):
                val = getattr(provider, attr, None)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            return ""

        def _silent_lookup(pid: str):
            if not pid:
                return None
            try:
                return find_provider_silently(self.context, pid)
            except Exception:
                return None

        init = getattr(self, "initializer", None)
        cfg = getattr(self, "config_manager", None)
        is_initialized = bool(getattr(init, "is_initialized", False))
        is_failed = bool(getattr(init, "is_failed", False))
        error_message = getattr(init, "error_message", None)
        attempts = int(getattr(init, "_provider_check_attempts", 0) or 0)
        slow_probe = bool(getattr(init, "in_slow_probe_mode", False))
        terminating = bool(getattr(self, "_terminating", False))
        series_enabled = getattr(self, "_series_enabled", False) is True
        conflicts = self.series_conflicts()
        runtime_allowed = self.series_runtime_allowed()
        has_event_handler = getattr(self, "event_handler", None) is not None
        has_evidence_service = getattr(self, "evidence_service", None) is not None
        llm_tools_registered = bool(getattr(self, "_llm_tools_registered", False))

        providers: list[dict[str, Any]] = []
        issues: list[str] = []

        shared_cfg = get_effective_series_shared_config(getattr(self, "context", None))

        # Embedding Provider
        configured_emb_id = (
            str(cfg.get("provider_settings.embedding_provider_id") or "").strip()
            if cfg is not None
            else ""
        )
        shared_emb_id = str(shared_cfg.get("embedding_provider") or "").strip()
        bound_emb = getattr(init, "embedding_provider", None)
        emb_id = _provider_id(bound_emb) or configured_emb_id or shared_emb_id
        if bound_emb is not None:
            emb_detail = (
                "configured"
                if configured_emb_id
                else ("shared_series" if shared_emb_id else "fallback_first_embedding")
            )
            providers.append(
                {
                    "role": "embedding",
                    "provider_id": emb_id,
                    "status": "ready",
                    "detail": emb_detail,
                }
            )
        else:
            providers.append(
                {
                    "role": "embedding",
                    "provider_id": configured_emb_id,
                    "status": "missing",
                    "detail": "embedding_provider_not_ready",
                }
            )
            issues.append("embedding_provider_missing")

        # LLM Provider
        configured_llm_id = (
            str(cfg.get("provider_settings.llm_provider_id") or "").strip()
            if cfg is not None
            else ""
        )
        resolved_llm_id = resolve_series_provider(
            getattr(self, "context", None),
            configured_llm_id,
            role="reply",
        )
        bound_llm = getattr(init, "llm_provider", None)
        llm_id = _provider_id(bound_llm) or resolved_llm_id
        if bound_llm is not None:
            llm_detail = (
                "configured"
                if configured_llm_id
                else ("shared_series" if resolved_llm_id else "default_provider")
            )
            providers.append(
                {
                    "role": "llm",
                    "provider_id": llm_id,
                    "status": "ready",
                    "detail": llm_detail,
                }
            )
        else:
            providers.append(
                {
                    "role": "llm",
                    "provider_id": resolved_llm_id,
                    "status": "missing",
                    "detail": "llm_provider_not_ready",
                }
            )
            issues.append("llm_provider_missing")

        # Optional background LLM Provider
        bg_llm_id = (
            str(cfg.get("provider_settings.background_llm_provider_id") or "").strip()
            if cfg is not None
            else ""
        )
        if bg_llm_id:
            bg_provider = _silent_lookup(bg_llm_id)
            providers.append(
                {
                    "role": "background_llm",
                    "provider_id": bg_llm_id,
                    "status": "ready" if bg_provider is not None else "missing",
                    "detail": "bound" if bg_provider is not None else "not_found",
                }
            )
            if bg_provider is None:
                issues.append("background_llm_provider_missing")

        # Optional Rerank Provider
        rerank_enabled = bool(
            cfg.get("recall_engine.rerank_enabled", False) if cfg is not None else False
        )
        if rerank_enabled:
            explicit_rerank_id = (
                str(cfg.get("recall_engine.rerank_provider_id") or "").strip()
                if cfg is not None
                else ""
            )
            rerank_id = (
                explicit_rerank_id
                or str(shared_cfg.get("rerank_provider") or "").strip()
            )
            rerank_provider = _silent_lookup(rerank_id) if rerank_id else None
            providers.append(
                {
                    "role": "rerank",
                    "provider_id": rerank_id,
                    "status": "ready" if rerank_provider is not None else "degraded",
                    "detail": (
                        "bound"
                        if explicit_rerank_id and rerank_provider is not None
                        else "shared_series"
                        if rerank_provider is not None
                        else "not_found"
                    ),
                }
            )
            if rerank_provider is None:
                issues.append("rerank_provider_missing")

        if terminating:
            issues.append("plugin_terminating")
        if not series_enabled:
            issues.append("series_runtime_disabled")
        if conflicts:
            issues.append(f"plugin_conflicts:{','.join(conflicts[:3])}")
        if not is_initialized:
            if is_failed:
                issues.append("initialization_failed")
            elif slow_probe:
                issues.append("initializing_slow_probe")
            else:
                issues.append("initializing")
            if isinstance(error_message, str) and error_message.strip():
                issues.append(error_message.strip()[:200])
        else:
            if not has_event_handler:
                issues.append("event_handler_missing")
            if not has_evidence_service:
                issues.append("evidence_service_unavailable")

        maintenance_status = (
            getattr(init, "index_maintenance_status", None)
            if init is not None
            else None
        )
        maintenance_state = (
            str(maintenance_status.get("state") or "idle")
            if isinstance(maintenance_status, dict)
            else "idle"
        )
        if maintenance_state in {"rebuilding", "failed", "partial"}:
            issues.append(f"index_maintenance:{maintenance_state}")

        ready = bool(runtime_allowed and is_initialized and has_event_handler)
        degraded = bool(issues) or not ready

        return {
            "plugin_id": "astrbot_plugin_dynamics_memory",
            "ready": ready,
            "degraded": degraded,
            "providers": providers,
            "issues": issues,
            "metrics": {
                "provider_check_attempts": attempts,
                "slow_probe_mode": slow_probe,
                "event_handler_ready": has_event_handler,
                "evidence_service_ready": has_evidence_service,
                "llm_tools_registered": llm_tools_registered,
                "index_maintenance_state": maintenance_state,
            },
        }
