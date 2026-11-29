"""
记忆处理器 - 使用LLM将对话历史处理为结构化记忆
"""

import asyncio
import hashlib
import inspect
import json
import math
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from astrbot.api import logger

from ...series_panels import (
    find_provider_silently,
    is_provider_budget_busy_error,
    resolve_series_provider,
    resolve_series_timezone,
    series_llm_call,
)
from ..astrbot_compat import get_using_provider
from ..base.exceptions import LowQualityMemoryError
from ..base.usage_metrics import record_llm_usage
from ..models.conversation_models import Message
from ..models.memory_atom import MemoryAtom
from .atom_classifier import classify_atoms
from .memory_processor_parse import (
    apply_source_time_tags,
    build_storage_format,
    check_summary_quality,
    ensure_list,
    extract_participant_identities,
    filter_superseded_memory_ids,
    format_conversation,
    normalize_parsed_data,
    parse_llm_response,
    try_fix_json,
    validate_importance,
    validate_summary_quality,
)

# 进程内低质量总结拒绝计数（不落盘；用于观察 LLM 输出质量）
_low_quality_rejections = 0


def get_low_quality_rejection_count() -> int:
    """返回当前进程拒绝写入的低质量总结累计次数。"""
    return _low_quality_rejections


# 瞬时错误类型名标记（httpx/openai/aiohttp 等连接与协议异常）
_TRANSIENT_ERROR_TYPE_MARKERS = (
    "timeout",
    "connect",
    "network",
    "transport",
    "protocol",
)
# 瞬时错误消息标记：没有状态码/异常类型可用时兜底匹配
_TRANSIENT_ERROR_MESSAGE_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "internal server error",
    "bad gateway",
    "gateway timeout",
    "service unavailable",
    "temporarily unavailable",
    "overloaded",
    "timeout",
    "timed out",
    "connection",
    "connect error",
    "connection reset",
    "connection refused",
    "connection aborted",
    "network error",
)


_CURRENT_DATE_LINE_RE = re.compile(
    r"(?m)^[^\S\n]*当前日期时间[:：]\s*\{current_date\}[^\S\n]*\r?\n?"
)

_CONVERSATION_HISTORY_MARKER_RE = re.compile(
    r"(?m)^[^\S\n]*#\s*对话历史[^\S\n]*(?:\r?\n|$)"
)

_CURRENT_REQUEST_HEADER_TAIL_RE = re.compile(
    r"(?m)(?:\r?\n)*^[^\S\n]*#\s*本次请求[^\S\n]*\s*$"
)

_SOURCE_CONSTRAINT_SUFFIX = (
    "\n来源约束：这些文字是已收到的用户发言或已确认发送的角色消息。"
    "用户声称发生的事仍是用户陈述；角色猜测仍是主观判断；"
    "答应、计划或愿望不代表完成或已安排定时任务。"
    "保留说话者、时间与不确定性，不把重复陈述升级为已核实事实。"
)

_QUALITY_RETRY_GENERIC_REFERENCE_SUFFIX = (
    "\n本次是同一段来源消息的质量重试：上次摘要使用了无法归属到具体发言者的泛称。"
    "请重新依据原始消息总结，不沿用上次摘要。summary 与 key_facts 用消息前缀中的"
    "昵称或账号指明是谁说的；不要出现‘有人’‘某人’‘某用户’‘用户说’‘对方说’"
    "‘群成员’等泛称。无法确认归属的细节省略，不要猜测或编造说话者。"
    "只输出符合原格式的 JSON，并在输出前逐项自检。"
)


def _format_candidate_memories_section(
    candidate_memories: list[dict[str, Any]] | None,
) -> str:
    """Format similar active memories as a dynamic USER-prompt tail section.

    Keeping candidates strictly in the user prompt preserves the static
    ``system_prompt`` prefix cache across calls.
    """
    if not candidate_memories:
        return ""
    lines: list[str] = []
    seen_ids: set[int] = set()
    for item in candidate_memories:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            continue
        if raw_id in seen_ids:
            continue
        raw_text = str(
            item.get("summary") or item.get("content") or item.get("text") or ""
        ).strip()
        if not raw_text:
            continue
        seen_ids.add(raw_id)
        compact = " ".join(raw_text.split())
        if len(compact) > 200:
            compact = compact[:200] + "…"
        date_str = str(item.get("date") or "").strip()
        header = f"[ID: {raw_id} | {date_str}]" if date_str else f"[ID: {raw_id}]"
        lines.append(f"- {header} {compact}")
        if len(lines) >= 5:
            break
    if not lines:
        return ""
    return (
        "\n\n# 已有相关旧记忆（仅供冲突取代对照；仅当本次对话明确推翻/更新/取消/完成其中某条时，"
        "才在 superseded_memory_ids 中填写对应整数 ID，否则留空 []）\n"
        + "\n".join(lines)
    )


def _render_reflection_prompts(
    template: str,
    conversation_text: str,
    current_date: str,
    *,
    has_source_event_id: bool = False,
    quality_feedback: str | None = None,
    candidate_memories: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Split static reflection instructions from dynamic per-call conversation payload.

    Returns ``(static_template_prefix, user_prompt)``:
    - When the template contains a ``# 对话历史`` marker ahead of ``{conversation}``
      and the leading prefix contains no dynamic placeholders, everything before
      ``# 对话历史`` (with any trailing ``# 本次请求`` heading trimmed) is returned
      as ``static_template_prefix`` so callers can append it to ``system_prompt``
      for cross-group and cross-retry prefix caching.
    - Custom templates without ``# 对话历史`` (or with dynamic placeholders in the
      leading prefix) fall back cleanly to ``("", rendered_user_prompt)``.
    - Dynamic time (``{current_date}``), optional ``candidate_memories``, and
      retry ``quality_feedback`` always sit at the tail of ``user_prompt``.
    """
    working = template
    append_current_date = False

    if "{current_date}" in working:
        conv_pos = working.find("{conversation}")
        date_pos = working.find("{current_date}")
        if conv_pos != -1 and date_pos < conv_pos:
            # Relocate legacy leading "当前日期时间: {current_date}" line to the tail.
            stripped, count = _CURRENT_DATE_LINE_RE.subn("", working, count=1)
            if count:
                working = stripped
                append_current_date = True
        elif _CURRENT_DATE_LINE_RE.search(working):
            # Pull trailing "当前日期时间: {current_date}" line out temporarily so
            # static source constraints stay ahead of the volatile timestamp.
            matches = list(_CURRENT_DATE_LINE_RE.finditer(working))
            last_match = matches[-1]
            if not working[last_match.end() :].strip():
                working = working[: last_match.start()].rstrip("\r\n")
                append_current_date = True

    static_prefix = ""
    dynamic_template = working
    marker_match = _CONVERSATION_HISTORY_MARKER_RE.search(working)
    if marker_match is not None:
        raw_prefix = working[: marker_match.start()]
        candidate_dynamic = working[marker_match.start() :]
        candidate_prefix = _CURRENT_REQUEST_HEADER_TAIL_RE.sub("", raw_prefix).strip()
        if (
            candidate_prefix
            and "{conversation}" not in candidate_prefix
            and "{current_date}" not in candidate_prefix
            and "{conversation}" in candidate_dynamic
        ):
            static_prefix = candidate_prefix
            dynamic_template = candidate_dynamic

    prompt = dynamic_template.replace("{conversation}", conversation_text).replace(
        "{current_date}", current_date
    )
    if has_source_event_id:
        prompt += _SOURCE_CONSTRAINT_SUFFIX
    if append_current_date:
        prompt += f"\n当前日期时间: {current_date}"
    candidate_section = _format_candidate_memories_section(candidate_memories)
    if candidate_section:
        prompt += candidate_section
    if quality_feedback == "summary_generic_reference":
        prompt += _QUALITY_RETRY_GENERIC_REFERENCE_SUFFIX
    return static_prefix, prompt


def _render_reflection_user_prompt(
    template: str,
    conversation_text: str,
    current_date: str,
    *,
    has_source_event_id: bool = False,
    quality_feedback: str | None = None,
    candidate_memories: list[dict[str, Any]] | None = None,
) -> str:
    """Backward-compatible wrapper returning only the dynamic reflection user prompt."""
    _, prompt = _render_reflection_prompts(
        template,
        conversation_text,
        current_date,
        has_source_event_id=has_source_event_id,
        quality_feedback=quality_feedback,
        candidate_memories=candidate_memories,
    )
    return prompt


def build_cache_anchor_contexts(
    system_prompt: str | None,
    *,
    task: str = "dynamics_memory",
) -> list[dict[str, str]]:
    """Build a tiny deterministic 2-message static anchor keyed only on system_prompt hash.

    Enables implicit prefix caching on Gemini 3.8 Flash (which misses when contexts=[]
    and contents[0] changes every call) while remaining compatible with DeepSeek, OpenAI,
    and stock AstrBot providers.
    """
    text = str(system_prompt or "")
    if not text.strip():
        return []
    sha12 = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return [
        {"role": "user", "content": f"[cache_anchor task={task} prefix={sha12}]"},
        {"role": "assistant", "content": "OK"},
    ]


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False
    return name in parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def _extract_http_status(exc: BaseException) -> int | None:
    """从异常对象上提取 HTTP 状态码（兼容 httpx/openai/aiohttp 风格）。"""
    candidates = (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "status", None),
        getattr(getattr(exc, "response", None), "status", None),
    )
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _is_transient_llm_error(exc: BaseException) -> bool:
    """判断 LLM 调用异常是否为可重试的瞬时错误。

    仅超时、HTTP 429/5xx 与连接类错误可重试；解析失败、校验失败、
    参数/鉴权错误等立即失败，避免同一错误反复消耗 LLM 调用额度。
    """
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    status = _extract_http_status(exc)
    if status is not None:
        return status == 429 or 500 <= status < 600
    type_names = {cls.__name__.lower() for cls in type(exc).__mro__}
    if any(
        marker in type_name
        for type_name in type_names
        for marker in _TRANSIENT_ERROR_TYPE_MARKERS
    ):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_ERROR_MESSAGE_MARKERS)


class MemoryProcessor:
    """
    记忆处理器

    使用LLM将对话历史转换为结构化记忆。
    支持私聊和群聊两种场景的不同处理策略。
    """

    def __init__(
        self,
        context=None,
        llm_provider: Any = None,
        config: dict[str, Any] | None = None,
    ):
        """
        初始化记忆处理器

        Args:
            context: AstrBot上下文,用于获取人格管理器
            llm_provider: LLM Provider 实例或 Provider ID 字符串。
                          传入实例时直接使用（测试用）；传入字符串时动态解析。
                          留空则使用AstrBot默认Provider。
            config: 记忆处理器配置。
        """
        self.context = context
        self._llm_provider = llm_provider
        self.config = config or {}
        # 记录已确认只接受流式请求的 Provider ID，auto 模式后续直接走流式
        self._stream_only_providers: set[str] = set()

        # 加载提示词模板
        self._load_prompts()

    async def _get_current_llm_provider(self):
        """Resolve a current text-generation provider without retaining stale clients.

        Returns:
            The configured provider, a normal default, or an available text provider.
            None if no text-generation provider is available.
        """
        if not self.context:
            # 无 context 时直接返回传入的 provider 实例（测试路径）
            if self._llm_provider is not None and not isinstance(
                self._llm_provider, str
            ):
                if getattr(self._llm_provider, "is_systemone_provider", False) is True:
                    return None
                return self._llm_provider
            return None

        def _lookup_provider(pid: str):
            try:
                return find_provider_silently(self.context, pid)
            except TypeError:
                getter = getattr(self.context, "get_provider_by_id", None)
                return getter(pid) if callable(getter) else None

        background_provider_id = str(
            self.config.get("background_llm_provider_id", "") or ""
        ).strip()
        if background_provider_id:
            try:
                provider = _lookup_provider(background_provider_id)
            except Exception:
                provider = None
            if (
                provider
                and getattr(provider, "is_systemone_provider", False) is not True
                and callable(getattr(provider, "text_chat", None))
            ):
                return provider
            # An explicit background selection is authoritative. Never fall
            # back to the foreground/default provider when that ID is stale.
            return None

        # 如果传入的是 provider 实例（非字符串），直接使用（测试路径）
        if self._llm_provider is not None and not isinstance(self._llm_provider, str):
            if getattr(self._llm_provider, "is_systemone_provider", False) is True:
                return None
            return self._llm_provider

        # 优先使用配置中指定的Provider ID（字符串）
        if isinstance(self._llm_provider, str) and self._llm_provider:
            try:
                provider = _lookup_provider(self._llm_provider)
                if (
                    provider
                    and getattr(provider, "is_systemone_provider", False) is not True
                ):
                    return provider
            except Exception:
                pass

        # 回退到主控共享 light_analysis_provider / reply_provider
        from ..memory_scope import get_effective_series_shared_config

        shared_cfg = get_effective_series_shared_config(self.context)
        shared_candidates = (
            str(shared_cfg.get("light_analysis_provider") or "").strip(),
            resolve_series_provider(self.context, "", role="reply"),
        )
        for shared_provider_id in shared_candidates:
            if not shared_provider_id:
                continue
            try:
                provider = _lookup_provider(shared_provider_id)
                if (
                    provider
                    and getattr(provider, "is_systemone_provider", False) is not True
                    and callable(getattr(provider, "text_chat", None))
                ):
                    return provider
            except Exception:
                pass

        # 回退到AstrBot当前默认Provider
        try:
            provider = await get_using_provider(self.context)
            if (
                provider
                and getattr(provider, "is_systemone_provider", False) is not True
            ):
                return provider
        except Exception:
            pass

        # Decision providers share AstrBot's chat type but cannot generate summaries.
        try:
            for provider in self.context.get_all_providers():
                if getattr(provider, "is_systemone_provider", False) is not True:
                    logger.warning(
                        "[MemoryProcessor] Configured/default LLM cannot generate memory "
                        "text; using an available text-generation provider."
                    )
                    return provider
        except Exception:
            pass

        return None

    def _load_prompts(self) -> None:
        """从 PromptManager 加载提示词模板（支持用户自定义覆盖）"""
        try:
            from ..prompts.prompt_manager import get_prompt_manager

            mgr = get_prompt_manager()
            if mgr is not None:
                self.private_chat_prompt = mgr.get_prompt("private_chat_prompt")
                self.group_chat_prompt = mgr.get_prompt("group_chat_prompt")
                logger.info("[MemoryProcessor] 通过 PromptManager 加载提示词模板成功")
            else:
                self._load_prompts_fallback()
        except Exception as e:
            logger.error(f"[MemoryProcessor] 通过 PromptManager 加载提示词失败: {e}")
            self._load_prompts_fallback()

    def _get_chat_prompt(self, is_group_chat: bool) -> str:
        """每次处理时从 PromptManager 实时读取，确保 WebUI 保存后立即生效。"""
        try:
            from ..prompts.prompt_manager import get_prompt_manager

            mgr = get_prompt_manager()
            if mgr is not None:
                prompt_id = (
                    "group_chat_prompt" if is_group_chat else "private_chat_prompt"
                )
                return mgr.get_prompt(prompt_id)
        except Exception:
            pass
        return self.group_chat_prompt if is_group_chat else self.private_chat_prompt

    def _load_prompts_fallback(self) -> None:
        """后备加载：直接从文件读取提示词"""
        prompt_dir = Path(__file__).parent.parent / "prompts"

        try:
            private_prompt_file = prompt_dir / "private_chat_prompt.txt"
            with open(private_prompt_file, encoding="utf-8") as f:
                self.private_chat_prompt = f.read()

            group_prompt_file = prompt_dir / "group_chat_prompt.txt"
            with open(group_prompt_file, encoding="utf-8") as f:
                self.group_chat_prompt = f.read()

            logger.info("[MemoryProcessor] 提示词模板加载成功（后备模式）")

        except Exception as e:
            logger.error(f"[MemoryProcessor] 加载提示词模板失败: {e}")
            self.private_chat_prompt = """分析以下对话并生成JSON格式的记忆:
{conversation}

输出格式:
{"summary": "摘要", "topics": ["主题"], "key_facts": ["事实"], "sentiment": "neutral", "importance": 0.5}
"""
            self.group_chat_prompt = """分析以下群聊对话并生成JSON格式的记忆:
{conversation}

输出格式:
{"summary": "摘要", "topics": ["主题"], "key_facts": ["事实"], "participants": ["参与者"], "sentiment": "neutral", "importance": 0.5}
"""

    def _current_date_str(self) -> str:
        tz = resolve_series_timezone(getattr(self, "context", None))
        try:
            return datetime.now(tz).strftime("%Y-%m-%d %H:%M")
        except TypeError:
            return datetime.now().strftime("%Y-%m-%d %H:%M")

    async def _build_system_prompt_with_persona(self, persona_id: str | None) -> str:
        """
        构建包含人格提示的 system_prompt

        Args:
            persona_id: 人格ID

        Returns:
            str: 包含人格提示的 system_prompt
        """
        current_date = self._current_date_str()

        # 尝试从 PromptManager 获取基础 system prompt
        try:
            from ..prompts.prompt_manager import get_prompt_manager

            mgr = get_prompt_manager()
            if mgr is not None:
                base_prompt = mgr.get_prompt("memory_system_prompt_base").replace(
                    "{current_date}", current_date
                )
            else:
                base_prompt = self._build_base_prompt_fallback(current_date)
        except Exception:
            base_prompt = self._build_base_prompt_fallback(current_date)

        if not persona_id:
            logger.debug("[MemoryProcessor] 未指定人格ID，使用基础提示词")
            return base_prompt

        if not self.context:
            logger.debug("[MemoryProcessor] Context 未设置，使用基础提示词")
            return base_prompt

        try:
            persona_manager = getattr(self.context, "persona_manager", None)
            if not persona_manager:
                logger.warning(
                    "[MemoryProcessor] persona_manager 不可用，使用基础提示词"
                )
                return base_prompt

            persona = await persona_manager.get_persona(persona_id)
            if not persona:
                logger.warning(
                    f"[MemoryProcessor] 人格 '{persona_id}' 不存在，使用基础提示词"
                )
                return base_prompt

            if not persona.system_prompt:
                logger.debug(
                    f"[MemoryProcessor] 人格 '{persona_id}' 无 system_prompt，使用基础提示词"
                )
                return base_prompt

            persona_prompt = persona.system_prompt.strip()
            if not persona_prompt:
                logger.debug(
                    f"[MemoryProcessor] 人格 '{persona_id}' 的 system_prompt 为空，使用基础提示词"
                )
                return base_prompt

            logger.info(
                f"[MemoryProcessor] 成功加载人格 '{persona_id}' 的提示词 "
                f"(长度={len(persona_prompt)}字符)"
            )
            logger.debug(f"[MemoryProcessor] 人格提示词预览: {persona_prompt[:100]}...")

            # 使用 PromptManager 模板构建增强提示词
            try:
                if mgr is not None:
                    enhanced_template = mgr.get_prompt(
                        "memory_system_prompt_with_persona"
                    )
                    enhanced_prompt = (
                        enhanced_template.replace("{base_prompt}", base_prompt)
                        .replace("{persona_prompt}", persona_prompt)
                        .replace("{current_date}", current_date)
                    )
                else:
                    enhanced_prompt = self._build_enhanced_prompt_fallback(
                        base_prompt, persona_prompt, current_date
                    )
            except Exception:
                enhanced_prompt = self._build_enhanced_prompt_fallback(
                    base_prompt, persona_prompt, current_date
                )

            return enhanced_prompt

        except ValueError as e:
            logger.warning(f"[MemoryProcessor] 人格 '{persona_id}' 不存在: {e}")
            return base_prompt
        except Exception as e:
            logger.error(
                f"[MemoryProcessor] 获取人格提示词时发生错误: {e}", exc_info=True
            )
            return base_prompt

    @staticmethod
    def _build_base_prompt_fallback(current_date: str) -> str:
        """后备基础 system prompt（当 PromptManager 不可用时）"""
        return (
            "你正在总结对话记忆。请严格按照JSON格式输出。\n"
            "重要: 请将对话中出现的相对时间表达（如\u201c今天\u201d、"
            "\u201c明天\u201d、\u201c昨天\u201d、"
            "\u201c下周\u201d、\u201c上个月\u201d等）"
            "按该条消息的发送时间转换为具体日期后再写入记忆。"
            "只有消息缺少时间时才参考本次请求的当前日期时间。"
            "跨日期消息须分别确定时间，以便未来查阅时仍能准确理解时间信息。"
        )

    @staticmethod
    def _build_enhanced_prompt_fallback(
        base_prompt: str, persona_prompt: str, current_date: str
    ) -> str:
        """后备增强 system prompt（当 PromptManager 不可用时）"""
        return (
            f"{base_prompt}\n\n"
            f"## 你的人格设定\n"
            f"{persona_prompt}\n\n"
            f"## 记忆总结要求\n"
            f"在总结对话记忆时,你需要:\n"
            f"1. **保持你的人格特色**: 使用符合上述人格设定的语气、用词习惯和表达方式\n"
            f'2. **第一人称视角**: 以"我"的视角回顾对话,不要说"bot"、"助手"等第三人称\n'
            f"3. **体现你的关注点**: 根据你的人格特点,侧重记录你会关注的信息\n"
            f"4. **自然真实**: 让记忆读起来像是你本人在回忆这段对话,而不是机械的客观描述\n"
            "5. **时间转换**: 按每条消息的发送时间将相对时间（今天、明天、下周等）转换为具体日期；只有消息缺少时间时才参考本次请求的当前日期时间\n\n"
            f"例如:\n"
            f'- 如果你是活泼可爱的性格,记忆中可以使用"呀"、"呢"、"~"等语气词\n'
            f"- 如果你是专业严谨的性格,记忆应该用词准确、逻辑清晰、格式规范\n"
            f"- 如果你是幽默风趣的性格,记忆中可以包含轻松的表达和有趣的观察"
        )

    async def _call_llm_with_retry(
        self,
        prompt: str,
        system_prompt: str,
        max_retries: int = 1,
        purpose: str = "memory_summary",
    ) -> str:
        """
        单次、有界的后台 LLM 调用。失败交由上层队列按结果码退避。

        Args:
            prompt: 提示词
            system_prompt: 系统提示词
            max_retries: 兼容旧调用签名；后台调用固定单次。

        Returns:
            LLM 响应文本
        """
        attempt_timeout = self._effective_llm_budget("llm_attempt_timeout_seconds")
        total_timeout = self._effective_llm_budget("llm_total_timeout_seconds")
        total_deadline = asyncio.timeout(total_timeout)
        async with total_deadline:
            # Provider SDK retries and plugin retries multiply one another.
            # Background extraction gets one bounded SDK request per attempt.
            attempt_limit = 1
            for attempt in range(attempt_limit):
                call_id = uuid.uuid4().hex[:12]
                started = time.monotonic()
                provider_id = "unknown"
                try:
                    provider = self._get_current_llm_provider()
                    if inspect.isawaitable(provider):
                        provider = await provider
                    if not provider:
                        raise RuntimeError("LLM Provider 不可用")
                    provider_config = getattr(provider, "provider_config", None)
                    try:
                        raw_id = (
                            provider_config.get("id")
                            if isinstance(provider_config, dict)
                            else getattr(provider_config, "id", None)
                        )
                        provider_id = str(raw_id)[:128] if raw_id else "unknown"
                    except Exception:
                        provider_id = "unknown"
                    request_kwargs: dict[str, Any] = {
                        "prompt": prompt,
                        "system_prompt": system_prompt,
                    }
                    anchor_contexts = build_cache_anchor_contexts(
                        system_prompt, task="dynamics_memory"
                    )
                    if _accepts_kwarg(provider.text_chat, "request_max_retries"):
                        request_kwargs["request_max_retries"] = 1
                    if anchor_contexts and _accepts_kwarg(
                        provider.text_chat, "contexts"
                    ):
                        request_kwargs["contexts"] = anchor_contexts
                    async with asyncio.timeout(attempt_timeout):
                        stream_mode = getattr(self, "config", {}).get(
                            "llm_stream_mode", "auto"
                        )
                        if not hasattr(self, "_stream_only_providers"):
                            self._stream_only_providers = set()
                        if stream_mode not in {"always", "never", "auto"}:
                            stream_mode = "auto"
                        provider_key = (
                            provider_id
                            if provider_id != "unknown"
                            else str(id(provider))
                        )
                        use_stream = stream_mode == "always" or (
                            stream_mode == "auto"
                            and provider_key in self._stream_only_providers
                        )
                        response = None
                        if not use_stream:
                            try:
                                response = await series_llm_call(
                                    getattr(self, "context", None),
                                    provider_id,
                                    "astrbot_plugin_dynamics_memory",
                                    purpose,
                                    lambda: provider.text_chat(**request_kwargs),
                                )
                            except Exception as exc:
                                from ..utils.api_failure import (
                                    terminal_provider_failure,
                                )

                                message = str(exc).lower()
                                if (
                                    is_provider_budget_busy_error(exc)
                                    or terminal_provider_failure(exc)
                                    or stream_mode != "auto"
                                    or (
                                        "non-stream" not in message
                                        and "non_stream" not in message
                                    )
                                ):
                                    raise
                                self._stream_only_providers.add(provider_key)
                                use_stream = True
                        if use_stream:
                            stream_kwargs: dict[str, Any] = {
                                "prompt": prompt,
                                "system_prompt": system_prompt,
                            }
                            if anchor_contexts and _accepts_kwarg(
                                provider.text_chat_stream, "contexts"
                            ):
                                stream_kwargs["contexts"] = anchor_contexts

                            async def _invoke_stream():
                                final_chunk = None
                                async for chunk in provider.text_chat_stream(
                                    **stream_kwargs
                                ):
                                    if (
                                        not getattr(chunk, "is_chunk", True)
                                        and chunk.completion_text
                                    ):
                                        final_chunk = chunk
                                if final_chunk is None:
                                    raise RuntimeError(
                                        "流式调用未返回完整响应，已按失败处理"
                                    )
                                return final_chunk

                            response = await series_llm_call(
                                getattr(self, "context", None),
                                provider_id,
                                "astrbot_plugin_dynamics_memory",
                                purpose,
                                _invoke_stream,
                            )
                    logger.info(
                        "[MemoryProcessor] background_call call_id=%s purpose=%s "
                        "provider_id=%s effort=provider_configured deadline_s=%.1f attempt=1 "
                        "elapsed_s=%.2f outcome=success",
                        call_id,
                        purpose,
                        provider_id,
                        attempt_timeout,
                        time.monotonic() - started,
                    )
                    record_llm_usage(
                        getattr(response, "usage", None),
                        prompt_text=prompt,
                        completion_text=response.completion_text or "",
                    )
                    return response.completion_text
                except asyncio.CancelledError:
                    outcome = (
                        "total_timeout" if total_deadline.expired() else "cancelled"
                    )
                    logger.info(
                        "[MemoryProcessor] background_call call_id=%s purpose=%s "
                        "provider_id=%s effort=provider_configured deadline_s=%.1f attempt=1 "
                        "elapsed_s=%.2f outcome=%s",
                        call_id,
                        purpose,
                        provider_id,
                        attempt_timeout,
                        time.monotonic() - started,
                        outcome,
                    )
                    raise
                except Exception as e:
                    from ..utils.api_failure import terminal_provider_failure

                    if is_provider_budget_busy_error(e):
                        outcome = "budget_busy"
                    elif terminal_provider_failure(e):
                        outcome = "policy_refusal"
                    elif isinstance(e, (TimeoutError, asyncio.TimeoutError)):
                        outcome = (
                            "total_timeout" if total_deadline.expired() else "timeout"
                        )
                    elif (
                        isinstance(e, RuntimeError) and str(e) == "LLM Provider 不可用"
                    ):
                        outcome = "provider_unavailable"
                    else:
                        outcome = "transport_failure"
                    logger.warning(
                        "[MemoryProcessor] background_call call_id=%s purpose=%s "
                        "provider_id=%s effort=provider_configured deadline_s=%.1f attempt=1 "
                        "elapsed_s=%.2f outcome=%s",
                        call_id,
                        purpose,
                        provider_id,
                        attempt_timeout,
                        time.monotonic() - started,
                        outcome,
                    )
                    raise

    _try_fix_json = staticmethod(try_fix_json)

    async def process_conversation(
        self,
        messages: list[Message],
        is_group_chat: bool = False,
        persona_id: str | None = None,
        quality_feedback: str | None = None,
        allow_degraded_quality: bool = False,
        candidate_memories: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any], float]:
        """
        处理对话历史,生成结构化记忆

        Args:
            messages: 消息列表(Message对象)
            is_group_chat: 是否为群聊
            persona_id: 人格ID,用于获取人格提示词
            quality_feedback: Previous quality rejection code for this source window.
            candidate_memories: Optional list of similar active memories in the same
                scope & persona for conservative conflict supersede detection.

        Returns:
            tuple: (content, metadata, importance)
                - content: 格式化的记忆内容字符串
                - metadata: 包含结构化信息的字典
                - importance: 重要性评分(0-1)

        Raises:
            ValueError: 消息列表为空。
            MemoryParseError: LLM 响应无法解析为结构化记忆（调用方应重试，不落库）。
            LowQualityMemoryError: 总结质量不达标（调用方应重试，不落库）。
            Exception: 其他 LLM 调用或处理失败。
        """
        if not messages:
            raise ValueError("消息列表不能为空")

        # 1. 格式化对话历史
        conversation_text = self._format_conversation(messages)

        # 2. 选择合适的提示词模板（每次从 PromptManager 读取，确保 WebUI 保存后立即生效）
        # 使用 replace 而非 format，避免对话内容中的大括号导致解析错误；
        # 静态规则/输出格式/示例拆分进入 system_prompt，动态对话、候选旧记忆、时间与重试反馈留在 user prompt。
        current_date = self._current_date_str()
        static_template_prefix, prompt = _render_reflection_prompts(
            self._get_chat_prompt(is_group_chat),
            conversation_text,
            current_date,
            has_source_event_id=any(
                message.metadata.get("source_event_id") for message in messages
            ),
            quality_feedback=quality_feedback,
            candidate_memories=candidate_memories,
        )

        # 3. 调用LLM生成结构化记忆
        conversation_type = "群聊" if is_group_chat else "私聊"
        try:
            logger.info(
                f"[MemoryProcessor] 准备调用 LLM，对话类型={conversation_type}, 消息数={len(messages)}"
            )
            logger.debug(f"[MemoryProcessor] Prompt 模板长度={len(prompt)}")

            # 构建严格静态的 system_prompt（人格提示 + 静态反思规则；候选旧记忆与重试反馈不写入 system_prompt）
            base_system_prompt = await self._build_system_prompt_with_persona(
                persona_id
            )
            system_prompt = (
                f"{base_system_prompt.rstrip()}\n\n{static_template_prefix}"
                if static_template_prefix
                else base_system_prompt
            )
            logger.debug(f"[MemoryProcessor] System Prompt: {system_prompt[:200]}...")

            llm_response_text = await self._call_llm_with_retry(
                prompt=prompt,
                system_prompt=system_prompt,
                purpose="conversation_reflection",
            )

            logger.info(
                f"[MemoryProcessor]  LLM 响应成功，响应长度={len(llm_response_text)}"
            )

            # 4. 解析LLM响应
            structured_data = parse_llm_response(llm_response_text, is_group_chat)

            # 4.1 严格校验 superseded_memory_ids：只接受真实出现在本次候选集内的整数 ID
            allowed_candidate_ids = (
                {
                    int(item["id"])
                    for item in candidate_memories
                    if isinstance(item, dict)
                    and isinstance(item.get("id"), int)
                    and not isinstance(item.get("id"), bool)
                    and item["id"] > 0
                }
                if candidate_memories
                else set()
            )
            raw_superseded = structured_data.get("superseded_memory_ids")
            validated_superseded = filter_superseded_memory_ids(
                raw_superseded, allowed_candidate_ids
            )
            if validated_superseded:
                structured_data["superseded_memory_ids"] = validated_superseded
            else:
                structured_data.pop("superseded_memory_ids", None)
            if raw_superseded and len(validated_superseded) < len(raw_superseded):
                logger.info(
                    "[MemoryProcessor] 已过滤不在候选集内的 superseded_memory_ids: "
                    f"raw={raw_superseded}, accepted={validated_superseded}"
                )

            # 4.5 质量校验：低质量总结默认不写入主库，由调用方按可重试失败处理
            quality_check = check_summary_quality(structured_data)
            degraded_warning = quality_check.degraded_warning
            if quality_check.reason_code:
                if (
                    allow_degraded_quality
                    and quality_check.reason_code == "summary_generic_reference"
                    and quality_check.summary_chars >= 10
                    and quality_check.fact_count >= 1
                    and quality_check.importance_valid
                ):
                    degraded_warning = "summary_generic_reference_degraded_after_retry"
                    logger.warning(
                        "[MemoryProcessor] 重试耗尽前放行降级摘要以防游标死锁: "
                        f"reason={quality_check.reason_code}, "
                        f"summary_chars={quality_check.summary_chars}, "
                        f"fact_count={quality_check.fact_count}, "
                        f"matched_generic_terms={quality_check.matched_generic_terms}"
                    )
                else:
                    global _low_quality_rejections
                    _low_quality_rejections += 1
                    logger.warning(
                        "[MemoryProcessor] 总结质量不达标（low），拒绝写入主库: "
                        f"reason={quality_check.reason_code}, "
                        f"summary_chars={quality_check.summary_chars}, "
                        f"fact_count={quality_check.fact_count}, "
                        f"importance_valid={quality_check.importance_valid}, "
                        f"matched_generic_terms={quality_check.matched_generic_terms}, "
                        f"rejected_total={_low_quality_rejections}"
                    )
                    raise LowQualityMemoryError(
                        "总结质量不达标", error_code=quality_check.reason_code
                    )
            if degraded_warning:
                if not quality_check.reason_code:
                    logger.warning(
                        "[MemoryProcessor] 长摘要单次命中泛化词，降级告警写入: "
                        f"warning={degraded_warning}, "
                        f"summary_chars={quality_check.summary_chars}, "
                        f"fact_count={quality_check.fact_count}, "
                        f"matched_generic_terms={quality_check.matched_generic_terms}"
                    )
                structured_data["_quality"] = "degraded"
                structured_data["_quality_warning"] = degraded_warning
            else:
                structured_data["_quality"] = "normal"

            # 5. 构建存储格式
            fallback_excerpt = (
                conversation_text[:200] + "..."
                if len(conversation_text) > 200
                else conversation_text
            )
            content, metadata = self._build_storage_format(
                fallback_excerpt, structured_data, is_group_chat
            )
            metadata["participant_identities"] = self._extract_participant_identities(
                messages
            )
            content = apply_source_time_tags(
                content,
                metadata,
                messages,
                self.config.get("include_source_time_tags", True),
            )
            # 将质量标记写入 metadata
            metadata["summary_quality"] = structured_data.get("_quality", "normal")
            if structured_data.get("_quality_warning"):
                metadata["summary_quality_warning"] = structured_data[
                    "_quality_warning"
                ]

            importance = float(structured_data.get("importance", 0.5))

            logger.info(
                f"[MemoryProcessor]  成功生成结构化记忆: 摘要={structured_data.get('summary', '')[:50]}..., "
                f"主题={structured_data.get('topics', [])}, "
                f"重要性={importance}, 类型={conversation_type}"
            )
            logger.debug(
                f"[MemoryProcessor] 生成的记忆内容（前200字符）:\n{content[:200]}"
            )

            return content, metadata, importance

        except LowQualityMemoryError:
            raise
        except Exception as e:
            logger.error(f"[MemoryProcessor] 处理对话历史失败: {e}", exc_info=True)
            # 不再降级处理，直接向上抛出异常，由调用方处理重试逻辑
            raise

    def _format_conversation(self, messages: list[Message]) -> str:
        """
        格式化对话历史为文本

        Args:
            messages: 消息列表(Message对象)

        Returns:
            格式化后的对话文本
        """
        return format_conversation(messages)

    @staticmethod
    def _extract_participant_identities(
        messages: list[Message],
    ) -> list[dict[str, Any]]:
        """Build stable graph identities from message sender IDs, not LLM names."""
        return extract_participant_identities(messages)

    def _build_storage_format(
        self,
        fallback_excerpt: str,
        structured_data: dict[str, Any],
        is_group_chat: bool,
    ) -> tuple[str, dict[str, Any]]:
        """
        构建存储格式

        Args:
            fallback_excerpt: 当摘要为空时使用的对话摘录
            structured_data: 结构化数据
            is_group_chat: 是否为群聊

        Returns:
            (content, metadata) 元组
        """
        return build_storage_format(fallback_excerpt, structured_data, is_group_chat)

    @staticmethod
    def _validate_summary_quality(structured_data: dict[str, Any]) -> str:
        """校验总结质量，返回 "normal" 或 "low"。"""
        return validate_summary_quality(structured_data)

    def build_memory_from_structured_data(
        self,
        structured_data: dict[str, Any],
        is_group_chat: bool = False,
        fallback_excerpt: str = "",
    ) -> tuple[str, dict[str, Any], float]:
        """复用自动总结流程，将结构化数据转换为标准记忆存储格式。"""
        # 与自动总结路径保持一致：先校验质量，再规范化。
        # 这样原始 importance 越界等异常仍会被判为 low quality。
        quality = self._validate_summary_quality(structured_data)
        normalized = normalize_parsed_data(structured_data, is_group_chat)
        normalized["_quality"] = quality

        content, metadata = self._build_storage_format(
            fallback_excerpt or normalized.get("summary", ""),
            normalized,
            is_group_chat,
        )
        metadata["summary_quality"] = quality
        return (
            content,
            metadata,
            validate_importance(normalized.get("importance")),
        )

    def classify_atoms_from_metadata(
        self,
        metadata: dict[str, Any],
        parent_importance: float = 0.5,
        session_id: str | None = None,
        persona_id: str | None = None,
    ) -> list[MemoryAtom]:
        """Generate time-aware memory atoms from key_facts in metadata.

        This is a post-processing step after process_conversation().
        It does NOT make additional LLM calls — classification is rule-based.
        """
        if not self.config.get("atom_enabled", True):
            return []
        key_facts: list[str] = metadata.get("key_facts", [])
        if not key_facts:
            return []
        topics = metadata.get("topics", [])
        participants = metadata.get("participants", [])
        atoms = classify_atoms(
            key_facts=key_facts,
            topics=topics,
            participants=participants,
            parent_importance=parent_importance,
            session_id=session_id,
            persona_id=persona_id,
        )
        metadata["atom_types"] = sorted({atom.atom_type.value for atom in atoms})
        return atoms

    _MAX_MERGE_PROMPT_CHARS = 12000
    _MAX_MERGE_ITEM_SUMMARY_CHARS = 1000

    async def merge_memories(self, memories: list[dict]) -> dict[str, Any]:
        """把一组零散记忆合并为一条精炼记忆（供记忆库整合使用）。

        Args:
            memories: 待合并的记忆列表，每条为 {"content": str, "metadata": dict}。

        Returns:
            包含 summary/key_facts/topics/importance 的字典。

        Raises:
            RuntimeError: LLM 不可用或解析失败时抛出。
        """
        items: list[dict[str, Any]] = []
        used_chars = 0
        for i, mem in enumerate(memories, 1):
            metadata = mem.get("metadata") or {}
            summary = str(
                metadata.get("persona_summary") or str(mem.get("content", "")).strip()
            ).strip()
            if len(summary) > self._MAX_MERGE_ITEM_SUMMARY_CHARS:
                summary = summary[: self._MAX_MERGE_ITEM_SUMMARY_CHARS] + "…"
            item = {
                "id": i,
                "summary": summary,
                "key_facts": [
                    str(f)[:300] for f in (metadata.get("key_facts") or [])[:8]
                ],
                "topics": [str(t)[:100] for t in (metadata.get("topics") or [])[:8]],
            }
            item_chars = len(json.dumps(item, ensure_ascii=False))
            if items and used_chars + item_chars > self._MAX_MERGE_PROMPT_CHARS:
                break
            items.append(item)
            used_chars += item_chars

        system_prompt = (
            "你是记忆整理助手。把多条关于同一主题或会话的零散记忆合并为一条精炼、"
            "信息无损的记忆摘要。保留所有关键事实与具体细节，去重并消除相互矛盾，"
            "避免泛化和丢失专有名词。只输出 JSON，不要输出任何其他内容。\n\n"
            "请将输入的记忆合并为一条记忆，按如下 JSON 格式输出：\n"
            '{"summary": "合并后的精炼摘要", "key_facts": ["事实1", "事实2"], '
            '"topics": ["主题1"], "importance": 0.5}'
        )
        prompt = (
            f"以下是一组需要合并的记忆（共 {len(items)} 条）：\n"
            f"{json.dumps(items, ensure_ascii=False, indent=2)}"
        )

        text = await self._call_llm_with_retry(
            prompt, system_prompt, purpose="memory_merge"
        )
        data = self._parse_merge_response(text)

        summary = str(data.get("summary", "")).strip()
        if not summary:
            raise RuntimeError("合并结果缺少 summary")

        return {
            "summary": summary,
            "key_facts": ensure_list(data.get("key_facts", []))[:5],
            "topics": ensure_list(data.get("topics", []))[:5],
            "importance": validate_importance(data.get("importance", 0.5)),
        }

    def _parse_merge_response(self, text: str) -> dict[str, Any]:
        """解析合并 LLM 响应中的 JSON，失败时抛出异常。"""
        candidates = [text]

        from ..utils import extract_json_from_response

        extracted = extract_json_from_response(text)
        if extracted != text.strip():
            candidates.append(extracted)

        last_error: Exception | None = None
        for candidate in candidates:
            for attempt in range(2):
                try:
                    data = json.loads(candidate)
                except (json.JSONDecodeError, TypeError) as e:
                    last_error = e
                    if attempt == 0:
                        candidate = self._try_fix_json(candidate)
                    continue
                if isinstance(data, dict):
                    return data
                last_error = TypeError("合并结果必须是 JSON 对象")
                break

        raise RuntimeError(f"合并结果 JSON 解析失败: {last_error}")

    async def log_background_provider_binding(self) -> None:
        """Log safe IDs for the configured and currently resolved background provider."""
        configured_id = str(
            self.config.get("background_llm_provider_id", "") or ""
        ).strip()
        provider = await self._get_current_llm_provider()
        provider_config = (
            getattr(provider, "provider_config", None) if provider else None
        )
        try:
            raw_id = (
                provider_config.get("id")
                if isinstance(provider_config, dict)
                else getattr(provider_config, "id", None)
            )
            selected_id = str(raw_id)[:128] if raw_id else "unknown"
        except Exception:
            selected_id = "unknown"
        effort = "unknown"
        nested_thinking = (
            provider_config.get("gm_thinking_config")
            if isinstance(provider_config, dict)
            else getattr(provider_config, "gm_thinking_config", None)
        )
        raw_efforts = [
            (
                provider_config.get(key)
                if isinstance(provider_config, dict)
                else getattr(provider_config, key, None)
            )
            for key in ("reasoning_effort", "thinking_level", "effort")
        ]
        raw_efforts.append(
            nested_thinking.get("level")
            if isinstance(nested_thinking, dict)
            else getattr(nested_thinking, "level", None)
        )
        for raw_effort in raw_efforts:
            normalized_effort = (
                raw_effort.lower() if isinstance(raw_effort, str) else ""
            )
            if normalized_effort in {
                "none",
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
            }:
                effort = normalized_effort
                break
        configured_id = (
            configured_id
            if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", configured_id)
            else "unknown"
        )
        selected_id = (
            selected_id
            if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", selected_id)
            else "unknown"
        )
        logger.info(
            "[MemoryProcessor] background_provider_binding configured_id=%s "
            "selected_id=%s effort=%s attempt_timeout_s=%.1f total_timeout_s=%.1f",
            configured_id[:128] or "legacy_fallback",
            selected_id,
            effort,
            self._effective_llm_budget("llm_attempt_timeout_seconds"),
            self._effective_llm_budget("llm_total_timeout_seconds"),
        )

    def _effective_llm_budget(self, name: str) -> float:
        try:
            value = float((getattr(self, "config", {}) or {}).get(name, 90))
        except (TypeError, ValueError):
            return 90.0
        return min(value, 600.0) if math.isfinite(value) and value > 0 else 90.0
