"""
MemoryProcessor 的解析、校验与格式化辅助函数

这些函数不持有实例状态，由 MemoryProcessor 调用以保持 LLM 编排逻辑清晰。
"""

import json
import math
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from astrbot.api import logger

from ..base.exceptions import MemoryParseError
from ..models.conversation_models import Message

VALID_TEMPORAL_KINDS: tuple[str, ...] = ("evergreen", "ephemeral_state", "plan_todo")
EPHEMERAL_DEFAULT_TTL_DAYS = 14
PLAN_TODO_GRACE_DAYS = 3
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:$|[T\s])")


def try_fix_json(text: str) -> str:
    """
    尝试修复损坏的 JSON 字符串

    Args:
        text: 可能损坏的 JSON 字符串

    Returns:
        修复后的 JSON 字符串
    """
    fixed = text.strip()

    # 移除 markdown 代码块标记
    if fixed.startswith("```json"):
        fixed = fixed[7:]
    elif fixed.startswith("```"):
        fixed = fixed[3:]
    if fixed.endswith("```"):
        fixed = fixed[:-3]
    fixed = fixed.strip()

    # 按 JSON 字符串边界修复，保留字段之间合法的换行/缩进以及字符串中的括号。
    result: list[str] = []
    closing: list[str] = []
    in_string = False
    escaped = False
    for index, char in enumerate(fixed):
        if in_string:
            if ord(char) < 0x20:
                # 非法的裸控制字符仅在字符串内转义。
                if escaped:
                    result.append("\\")
                result.append(json.dumps(char)[1:-1])
                escaped = False
                continue
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in "[{":
            closing.append("]" if char == "[" else "}")
        elif char in "]}" and closing and closing[-1] == char:
            closing.pop()
        elif char == "," and fixed[index + 1 :].lstrip().startswith(("]", "}")):
            continue
        result.append(char)

    if in_string:
        if escaped:
            result.append("\\")
        result.append('"')
    result.extend(reversed(closing))
    return "".join(result)


def parse_llm_response(response_text: str, is_group_chat: bool) -> dict[str, Any]:
    """
    解析 LLM 响应,提取JSON数据

    Args:
        response_text: LLM响应文本
        is_group_chat: 是否为群聊

    Returns:
        解析后的字典数据

    Raises:
        MemoryParseError: 响应无法解析为包含 summary 的结构化数据时抛出；
            调用方（反思存储任务）按可重试失败处理，不再回退占位内容入库。
    """
    logger.debug(f"[MemoryProcessor] 开始解析 LLM 响应，长度={len(response_text)}")

    try:
        # 先清理可能的markdown代码块标记
        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```json"):
            cleaned_text = cleaned_text[7:]
        if cleaned_text.startswith("```"):
            cleaned_text = cleaned_text[3:]
        if cleaned_text.endswith("```"):
            cleaned_text = cleaned_text[:-3]
        cleaned_text = cleaned_text.strip()

        data = json.loads(cleaned_text)

        # 类型检查：确保解析结果是 dict
        if not isinstance(data, dict):
            raise ValueError(f"期望 dict 类型，实际为 {type(data).__name__}")

        logger.info("[MemoryProcessor] JSON 解析成功")
        return normalize_parsed_data(data, is_group_chat)

    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"[MemoryProcessor]  JSON 解析失败: {e}")

        # 尝试修复 JSON 后再解析
        logger.info("[MemoryProcessor] 尝试修复 JSON 后重新解析")
        try:
            fixed_data = json.loads(try_fix_json(response_text))
            if isinstance(fixed_data, dict):
                logger.info("[MemoryProcessor] JSON 修复后解析成功")
                return normalize_parsed_data(fixed_data, is_group_chat)
        except (json.JSONDecodeError, ValueError) as fix_err:
            logger.debug(f"[MemoryProcessor] JSON 修复后仍无法解析: {fix_err}")

        logger.info("[MemoryProcessor] 尝试使用正则表达式提取 JSON")
        fallback_data = extract_by_regex(response_text, is_group_chat)
        if fallback_data is None:
            raise MemoryParseError(
                f"LLM 响应无法解析为记忆 JSON（{type(e).__name__}: {e}）"
            ) from e
        return fallback_data
    except Exception as e:
        logger.error(f"[MemoryProcessor]  解析 LLM 响应时发生异常: {e}", exc_info=True)
        raise MemoryParseError(f"解析 LLM 响应失败: {e}") from e


def extract_by_regex(text: str, is_group_chat: bool) -> dict[str, Any] | None:
    """
    使用正则表达式从文本中提取结构化数据(备用方案)

    Args:
        text: 响应文本
        is_group_chat: 是否为群聊

    Returns:
        提取的结构化数据；完全无法提取到 summary 时返回 None，由调用方按
        解析失败处理（不再返回占位内容）。
    """
    logger.debug("[MemoryProcessor] 开始使用正则表达式提取结构化数据")
    data = get_default_structured_data(is_group_chat)
    extracted = False

    try:
        # 先尝试找到完整的 JSON 块
        json_matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)

        for i, match in enumerate(json_matches):
            try:
                # 尝试解析每个匹配的块
                parsed = json.loads(match)
                if "summary" in parsed:
                    logger.info(
                        f"[MemoryProcessor]  成功从第 {i + 1} 个 JSON 块中解析数据"
                    )
                    data = parsed
                    extracted = True
                    break
            except json.JSONDecodeError:
                continue

        # 如果没有找到完整的 JSON，尝试单独提取字段
        if not extracted:
            # 提取summary
            summary_match = re.search(r'"summary"\s*:\s*"([^"]+)"', text)
            if summary_match:
                data["summary"] = summary_match.group(1)
                extracted = True

            # 提取importance
            importance_match = re.search(r'"importance"\s*:\s*([0-9.]+)', text)
            if importance_match:
                data["importance"] = float(importance_match.group(1))

            # 提取sentiment
            sentiment_match = re.search(r'"sentiment"\s*:\s*"(\w+)"', text)
            if sentiment_match:
                data["sentiment"] = sentiment_match.group(1)

            # 提取 topics 数组
            topics_match = re.search(r'"topics"\s*:\s*\[(.*?)\]', text, re.DOTALL)
            if topics_match:
                topics_str = topics_match.group(1)
                topics = re.findall(r'"([^"]+)"', topics_str)
                data["topics"] = topics[:5]

            # 提取 key_facts 数组
            facts_match = re.search(r'"key_facts"\s*:\s*\[(.*?)\]', text, re.DOTALL)
            if facts_match:
                facts_str = facts_match.group(1)
                facts = re.findall(r'"([^"]+)"', facts_str)
                data["key_facts"] = facts[:5]

            # 提取可选 temporal_kind / valid_until / superseded_memory_ids
            tk_match = re.search(r'"temporal_kind"\s*:\s*"([^"]+)"', text)
            if tk_match:
                data["temporal_kind"] = tk_match.group(1)

            vu_match = re.search(r'"valid_until"\s*:\s*"([^"]+)"', text)
            if vu_match:
                data["valid_until"] = vu_match.group(1)

            sup_match = re.search(
                r'"superseded_memory_ids"\s*:\s*\[(.*?)\]', text, re.DOTALL
            )
            if sup_match:
                raw_nums = re.findall(r"-?\d+", sup_match.group(1))
                data["superseded_memory_ids"] = [int(x) for x in raw_nums]

        if extracted:
            raw_importance = data.get("importance")
            data = normalize_parsed_data(data, is_group_chat)
            if (
                isinstance(raw_importance, (int, float))
                and not isinstance(raw_importance, bool)
                and not (0.0 <= float(raw_importance) <= 1.0)
            ):
                data["importance"] = float(raw_importance)
            logger.info(
                f"[MemoryProcessor] 正则提取完成，提取到的字段: {list(data.keys())}"
            )
        else:
            logger.warning("[MemoryProcessor] 正则提取未能获得任何可用字段")

    except Exception as e:
        logger.error(f"[MemoryProcessor]  正则提取失败: {e}", exc_info=True)
        return None

    return data if extracted else None


def normalize_parsed_data(
    data: dict,
    is_group_chat: bool,
    *,
    reference_ts: float | None = None,
) -> dict[str, Any]:
    """
    规范化解析后的数据（补充缺失字段、类型转换）

    Args:
        data: 解析后的原始字典
        is_group_chat: 是否为群聊
        reference_ts: 可选参考时间戳（用于计算默认 TTL 过期时间）

    Returns:
        规范化后的字典
    """
    required_fields = ["summary", "topics", "key_facts", "sentiment", "importance"]
    if is_group_chat:
        required_fields.append("participants")

    for field in required_fields:
        if field not in data:
            logger.warning(f"[MemoryProcessor] LLM 响应缺少字段: {field}, 使用默认值")
            data[field] = get_default_value(field)

    data["summary"] = str(data.get("summary", ""))
    data["canonical_summary"] = str(data.get("canonical_summary") or "").strip()
    data["topics"] = ensure_list(data.get("topics", []))[:5]
    data["key_facts"] = ensure_list(data.get("key_facts", []))[:5]
    data["sentiment"] = validate_sentiment(data.get("sentiment", "neutral"))
    data["importance"] = validate_importance(data.get("importance", 0.5))
    # 可选字段：LLM 可声明本条总结取代了哪些旧记忆（不产出时保持缺失）
    if "superseded_memory_ids" in data:
        data["superseded_memory_ids"] = normalize_memory_ids(
            data["superseded_memory_ids"]
        )

    # 可选时效字段：temporal_kind / valid_until / expires_at
    temporal_kind, valid_until, expires_at = resolve_temporal_ttl(
        data.get("temporal_kind"),
        data.get("valid_until"),
        reference_ts=reference_ts,
    )
    data["temporal_kind"] = temporal_kind
    data["valid_until"] = valid_until
    data["expires_at"] = expires_at

    if is_group_chat:
        data["participants"] = ensure_list(data.get("participants", []))

    return data


def normalize_memory_ids(value: Any) -> list[int]:
    """把 LLM 输出的记忆 id 列表归一化为去重后的正整数列表。"""
    if not isinstance(value, (list, tuple)):
        return []
    ids: list[int] = []
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, float) and not item.is_integer():
            continue
        if isinstance(item, str):
            stripped = item.strip()
            if not re.fullmatch(r"\d+", stripped):
                continue
            parsed = int(stripped)
        elif isinstance(item, int):
            parsed = item
        else:
            try:
                parsed = int(item)
            except (TypeError, ValueError):
                continue
        if parsed > 0 and parsed not in ids:
            ids.append(parsed)
    return ids


def filter_superseded_memory_ids(
    value: Any,
    allowed_ids: Iterable[int] | None,
) -> list[int]:
    """仅保留真实出现在本次同作用域候选集中的正整数记忆 ID，防止模型幻觉或跨作用域误取代。"""
    if allowed_ids is None:
        return []
    allowed_set = {
        int(item)
        for item in allowed_ids
        if isinstance(item, int) and not isinstance(item, bool) and item > 0
    }
    if not allowed_set:
        return []
    return [mid for mid in normalize_memory_ids(value) if mid in allowed_set]


def normalize_temporal_kind(value: Any) -> str:
    """规范化 temporal_kind，未知或缺失时回退为 evergreen。"""
    if not isinstance(value, str):
        return "evergreen"
    normalized = value.strip().lower()
    if normalized in VALID_TEMPORAL_KINDS:
        return normalized
    return "evergreen"


def normalize_valid_until(value: Any) -> str | None:
    """规范化可选的 valid_until 日期字符串为 YYYY-MM-DD；非法值返回 None。"""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    match = _ISO_DATE_PREFIX_RE.match(stripped)
    if not match:
        return None
    candidate = match.group(1)
    try:
        parsed = date.fromisoformat(candidate)
    except ValueError:
        return None
    return parsed.isoformat()


def resolve_temporal_ttl(
    temporal_kind: Any,
    valid_until: Any = None,
    *,
    reference_ts: float | None = None,
) -> tuple[str, str | None, float | None]:
    """解析 temporal_kind 与 valid_until，并计算对应的 expires_at（epoch 秒）。

    规则：
    - ``evergreen``: 永久保留，不设置 valid_until / expires_at。
    - ``ephemeral_state``: 若未提供合法 valid_until，默认创建时间起 +14 天；
      若提供了合法日期，则在当日 23:59:59 到期。
    - ``plan_todo``: 若提供了合法 valid_until，保留归一化 ISO 日期，并额外给予
      +3 天宽限期作为 expires_at；若未提供日期，则不强行过期。
    """
    kind = normalize_temporal_kind(temporal_kind)
    normalized_date = normalize_valid_until(valid_until)
    ref_ts = (
        float(reference_ts)
        if reference_ts is not None
        and isinstance(reference_ts, (int, float))
        and not isinstance(reference_ts, bool)
        and math.isfinite(float(reference_ts))
        else time.time()
    )

    if kind == "evergreen":
        return "evergreen", None, None

    if kind == "ephemeral_state":
        if normalized_date is None:
            expires_at = ref_ts + EPHEMERAL_DEFAULT_TTL_DAYS * 86400.0
            default_date = datetime.fromtimestamp(expires_at).strftime("%Y-%m-%d")
            return "ephemeral_state", default_date, expires_at
        parsed_date = date.fromisoformat(normalized_date)
        expires_at = datetime(
            parsed_date.year, parsed_date.month, parsed_date.day, 23, 59, 59
        ).timestamp()
        return "ephemeral_state", normalized_date, expires_at

    # plan_todo
    if normalized_date is None:
        return "plan_todo", None, None
    parsed_date = date.fromisoformat(normalized_date)
    grace_dt = datetime(
        parsed_date.year, parsed_date.month, parsed_date.day, 23, 59, 59
    ) + timedelta(days=PLAN_TODO_GRACE_DAYS)
    return "plan_todo", normalized_date, grace_dt.timestamp()


def ensure_list(value: Any) -> list[str]:
    """确保值是字符串列表"""
    if isinstance(value, list):
        return [str(item) for item in value if item]
    elif isinstance(value, str):
        return [value] if value else []
    else:
        return []


def validate_sentiment(sentiment: str) -> str:
    """验证情感值"""
    valid_sentiments = ["positive", "neutral", "negative"]
    sentiment = sentiment.lower()
    return sentiment if sentiment in valid_sentiments else "neutral"


def validate_importance(importance: Any) -> float:
    """验证重要性评分"""
    try:
        score = float(importance)
        return max(0.0, min(1.0, score))  # 限制在0-1之间
    except (ValueError, TypeError):
        return 0.5


def get_default_value(field: str) -> Any:
    """获取字段的默认值"""
    defaults = {
        "summary": "",
        "canonical_summary": "",
        "topics": [],
        "key_facts": [],
        "participants": [],
        "sentiment": "neutral",
        "importance": 0.5,
    }
    return defaults.get(field, "")


def get_default_structured_data(is_group_chat: bool) -> dict[str, Any]:
    """获取默认的结构化数据"""
    data = {
        "summary": "对话记录",
        "canonical_summary": "",
        "topics": [],
        "key_facts": [],
        "sentiment": "neutral",
        "importance": 0.5,
    }
    if is_group_chat:
        data["participants"] = []
    return data


_SUMMARY_GENERIC_TERMS = ("某用户", "某人", "用户说", "对方说", "群成员", "某群成员")
# 豁免常见固定搭配/成语/泛指复合词（有没有人、还有人、总有人、是否有人、如果有人等），
# 以及“所有人”“没有人”（包括“告诉所有人”“几乎没有人”等动词后用法）；
# 仅排除“派出所/研究所/诊所”+“有人”及“沉没”+“有人”等跨词边界误拼。
_SUMMARY_PERSON_REFERENCE = re.compile(
    r"(?<![出究诊])所有人"
    r"|(?<!沉)没有人"
    r"|(?:有没有人|还有人|总有人|是否有人|如果有人|要是有人|若有人|万一有人|"
    r"常有人|老有人|真有人|哪有人|怎么有人|好像有人|似乎有人|听说有人|据说有人|"
    r"不乏有人|一直有人|只要有人|就算有人|哪怕有人|除非有人|"
    r"有人吗|有人在吗|有人知道吗)"
    r"|(?P<anonymous>有人)"
)


@dataclass(frozen=True)
class SummaryQualityCheck:
    reason_code: str | None
    summary_chars: int
    fact_count: int
    importance_valid: bool
    matched_generic_terms: tuple[str, ...]
    degraded_warning: str | None = None


def check_summary_quality(structured_data: dict[str, Any]) -> SummaryQualityCheck:
    """校验传入的结构化字段，返回不含对话正文的诊断信息。"""
    summary = (structured_data.get("summary") or "").strip()
    summary_chars = len(summary)
    key_facts = structured_data.get("key_facts", [])
    fact_count = len(ensure_list(key_facts))
    participants = [
        str(p).strip()
        for p in ensure_list(structured_data.get("participants", []))
        if str(p or "").strip()
    ]
    importance = structured_data.get("importance", 0.5)
    importance_valid = isinstance(importance, (int, float)) and 0.0 <= importance <= 1.0
    matched_generic_terms = tuple(
        term for term in _SUMMARY_GENERIC_TERMS if term in summary
    )
    generic_hit_count = sum(summary.count(term) for term in matched_generic_terms)
    anonymous_hits = sum(
        1
        for match in _SUMMARY_PERSON_REFERENCE.finditer(summary)
        if match.group("anonymous") is not None
    )
    if anonymous_hits > 0:
        matched_generic_terms += ("有人",)
        generic_hit_count += anonymous_hits

    reason_code = None
    degraded_warning = None
    if summary_chars < 10:
        reason_code = "summary_too_short"
    elif not key_facts:
        reason_code = "missing_key_facts"
    elif not importance_valid:
        reason_code = "invalid_importance"
    elif matched_generic_terms:
        # 对内容充实且有明确参与者的长摘要，单次命中降级为告警而非硬拒收
        if (
            summary_chars >= 100
            and fact_count >= 3
            and bool(participants)
            and generic_hit_count == 1
        ):
            degraded_warning = "summary_generic_reference_degraded"
        else:
            reason_code = "summary_generic_reference"

    return SummaryQualityCheck(
        reason_code,
        summary_chars,
        fact_count,
        importance_valid,
        matched_generic_terms,
        degraded_warning=degraded_warning,
    )


def validate_summary_quality(structured_data: dict[str, Any]) -> str:
    """校验总结质量，返回 "normal" 或 "low"。"""
    return "low" if check_summary_quality(structured_data).reason_code else "normal"


def build_storage_format(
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
    summary = str(structured_data.get("summary", "")).strip()
    key_facts = structured_data.get("key_facts", [])

    # 检索内容恒为 summary + key_facts 的富文本：content 是 BM25/FAISS 的
    # 索引语料，也是 Agent 主动召回工具直接返回给 LLM 的内容，必须保证信息
    # 密度。不依赖模型输出的压缩摘要，也不退化为纯事实的机械拼接。
    # （自动注入链路优先使用 metadata 中的 persona_summary，不受此影响。）
    rich_parts = [summary] if summary else []
    if key_facts:
        rich_parts.append("；".join(str(f) for f in key_facts[:5] if f))
    rich_content = " | ".join(rich_parts)

    content = rich_content if rich_content else fallback_excerpt

    # canonical_summary：自定义提示词若输出了该字段则保留（供图抽取等使用），
    # 否则回退为与 content 一致的富文本，保持 v2 metadata 结构兼容。
    canonical_summary = str(structured_data.get("canonical_summary") or "").strip()
    if not canonical_summary:
        canonical_summary = rich_content

    # metadata字段:存储结构化信息
    # 注意：不要在这里设置 create_time 和 last_access_time
    # 这些字段会由 MemoryEngine.add_memory() 自动添加
    metadata = {
        "topics": structured_data.get("topics", []),
        "key_facts": key_facts,
        "sentiment": structured_data.get("sentiment", "neutral"),
        "interaction_type": "group_chat" if is_group_chat else "private_chat",
        # 双通道：canonical_summary 供图抽取等中性文本消费方使用，
        # persona_summary 保留人格风格摘要供面板展示
        "canonical_summary": canonical_summary,
        "persona_summary": summary,
        "summary_schema_version": "v2",
        # summary_quality 由 process_conversation 中的 SummaryValidator 覆盖写入
    }
    superseded_ids = structured_data.get("superseded_memory_ids")
    if superseded_ids:
        metadata["superseded_memory_ids"] = list(superseded_ids)

    # 时效标签持久化：temporal_kind 始终写入，valid_until / expires_at 在非空时写入
    if (
        "expires_at" in structured_data
        and structured_data.get("temporal_kind") in VALID_TEMPORAL_KINDS
    ):
        temporal_kind = str(structured_data["temporal_kind"])
        valid_until = normalize_valid_until(structured_data.get("valid_until"))
        raw_expires_at = structured_data.get("expires_at")
        expires_at = (
            float(raw_expires_at)
            if raw_expires_at is not None
            and not isinstance(raw_expires_at, bool)
            and math.isfinite(float(raw_expires_at))
            else None
        )
    else:
        temporal_kind, valid_until, expires_at = resolve_temporal_ttl(
            structured_data.get("temporal_kind"),
            structured_data.get("valid_until"),
        )
    metadata["temporal_kind"] = temporal_kind
    if valid_until is not None:
        metadata["valid_until"] = valid_until
    if expires_at is not None:
        metadata["expires_at"] = expires_at

    if is_group_chat and "participants" in structured_data:
        metadata["participants"] = structured_data["participants"]

    return content, metadata


def format_conversation(messages: list[Message]) -> str:
    """
    格式化对话历史为文本

    Args:
        messages: 消息列表(Message对象)

    Returns:
        格式化后的对话文本
    """

    formatted_lines = []
    for msg in messages:
        content_text = message_content_to_text(msg.content)
        sender_info = format_sender_info(msg)
        formatted_line = f"{sender_info} {content_text}".rstrip()
        formatted_lines.append(formatted_line)
    return "\n".join(formatted_lines)


def extract_participant_identities(
    messages: list[Message],
) -> list[dict[str, Any]]:
    """Build stable graph identities from message sender IDs, not LLM names."""
    identities: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.role == "system":
            continue
        sender_id = str(message.sender_id or "").strip()
        if not sender_id:
            continue
        platform = str(message.platform or "unknown").strip().lower() or "unknown"
        identity_key = f"{platform}:{sender_id}"
        display_name = str(message.sender_name or sender_id).strip() or sender_id
        is_bot = bool(
            message.metadata.get("is_bot_message", False) or message.role == "assistant"
        )

        identity = identities.setdefault(
            identity_key,
            {
                "identity_key": identity_key,
                "sender_id": sender_id,
                "platform": platform,
                "display_name": display_name,
                "aliases": [],
                "is_bot": is_bot,
            },
        )
        identity["display_name"] = display_name
        identity["is_bot"] = bool(identity["is_bot"] or is_bot)
        if display_name not in identity["aliases"]:
            identity["aliases"].append(display_name)

    return list(identities.values())


def format_sender_info(msg: Message) -> str:
    time_str = datetime.fromtimestamp(msg.timestamp).strftime("%Y-%m-%d %H:%M:%S")
    display_name = msg.sender_name if msg.sender_name else msg.sender_id or "未知"
    is_bot = msg.metadata.get("is_bot_message", False) or msg.role == "assistant"
    if is_bot:
        return f"[Bot: {display_name} | ID: {msg.sender_id} | {time_str}]"
    return f"[{display_name} | ID: {msg.sender_id} | {time_str}]"


def message_content_to_text(content: Any) -> str:
    return Message.content_to_text(content)


def apply_source_time_tags(
    content: str,
    metadata: dict[str, Any],
    messages: list[Message],
    include_source_time_tags: bool,
) -> str:
    """Attach source dates without asking the LLM to infer them."""
    if not include_source_time_tags or not messages:
        return content

    timestamps = sorted(float(message.timestamp) for message in messages)
    start = datetime.fromtimestamp(timestamps[0]).astimezone()
    end = datetime.fromtimestamp(timestamps[-1]).astimezone()
    dates = sorted(
        {datetime.fromtimestamp(value).strftime("%Y-%m-%d") for value in timestamps}
    )
    label = dates[0] if len(dates) == 1 else f"{dates[0]} - {dates[-1]}"

    metadata["time_tags"] = dates
    metadata["source_time_start"] = start.isoformat()
    metadata["source_time_end"] = end.isoformat()
    metadata["source_time_label"] = label
    return content
