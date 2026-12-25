"""Panel write preconditions. Only requests omitting all guards use the legacy contract."""

from __future__ import annotations

from typing import Any

from .services.speaker_recall import is_group_umo


def integer(value: Any, field: str, *, minimum: int = 1) -> int:
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) <= 19:
        value = int(value)
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数。")
    return value


def scope(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("会话冲突：请指定完整会话 UMO。")
    return value.strip()


def expectations(q: dict[str, Any], *, minimum: int = 1) -> dict[str, Any]:
    current = scope(q["umo"]) if "umo" in q else None
    if "current_umo" in q:
        selected = scope(q["current_umo"])
        if current and current != selected:
            raise ValueError("会话冲突：目标与当前会话不一致。")
        current = selected
    if not {"expected_umo", "expected_revision", "expected_status"}.intersection(q):
        return {"expected_umo": current} if current else {}
    expected = scope(q.get("expected_umo"))
    if current and current != expected:
        raise ValueError("会话冲突：期望会话与当前会话不一致。")
    revision = integer(q.get("expected_revision"), "expected_revision", minimum=minimum)
    result = {"expected_umo": expected, "expected_revision": revision}
    if "expected_status" in q:
        if not isinstance(q["expected_status"], str) or not q["expected_status"].strip():
            raise ValueError("expected_status 不能为空。")
        result["expected_status"] = q["expected_status"]
    return result


def check_privacy(conn, repo, umo, target_type, target_id, hidden, expected_revision):
    if not is_group_umo(umo) or not all(part.strip() for part in umo.split(":", 2)):
        raise ValueError("隐私盾需要选定具体实例和群。")
    if repo.privacy_revision(umo) != expected_revision:
        raise ValueError("隐私版本冲突：名单已变化，请刷新后重试。")
    if target_type not in {"event", "culture", "member"}:
        raise ValueError("隐私盾目标类型无效。")
    if not hidden:
        if not repo.is_hidden(umo, target_type, target_id):
            raise ValueError("隐私盾冲突：目标已不在本群隐藏名单中。")
    elif target_type != "member":
        table = "chronicle_events" if target_type == "event" else "chronicle_culture"
        tid = integer(target_id, "target_id")
        if str(tid) != target_id or not conn.execute(
            f"SELECT 1 FROM {table} WHERE umo=? AND id=?", (umo, tid)
        ).fetchone():
            raise ValueError("隐私盾冲突：本群不存在此目标。")
