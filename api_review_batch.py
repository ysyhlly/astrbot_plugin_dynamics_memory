"""Scoped batch decisions and compact, replayable admin audit entries."""

from __future__ import annotations

from .api_write_guards import integer, scope
from .store import review_board


def review_subset(store, umo, raw_ids, limit, offset):
    # Re-open current pending proposals, never use audit data as review content.
    values = raw_ids if isinstance(raw_ids, list) else str(raw_ids).split(",")
    if len(values) > 100:
        raise ValueError("一次最多复核 100 条记录。")
    ids = [integer(value, "review_id") for value in values]
    marks = ",".join("?" for _ in ids)
    page = store.paginate(
        "review_queue", where=f"status='pending' AND id IN ({marks})" + (" AND umo=?" if umo else ""),
        params=[*ids, umo] if umo else ids, order_by="created_at DESC, id DESC", limit=limit, offset=offset,
    )
    page["items"] = [store._row_to_review(row).to_dict() for row in page["items"]]
    return page


def batch_scopes(q, ids):
    selected = scope(q["umo"]) if q.get("umo") != "" and "umo" in q else ""
    if "expected_umos" not in q:
        return dict.fromkeys(ids, selected)
    expected = q["expected_umos"]
    if not isinstance(expected, dict):
        raise ValueError("审核会话冲突：请逐条指定期望会话。")
    normalized = {str(key): value for key, value in expected.items()}
    if set(normalized) != {str(rid) for rid in ids}:
        raise ValueError("审核会话冲突：请逐条指定期望会话。")
    rooms = {rid: scope(normalized[str(rid)]) for rid in ids}
    if selected and any(room != selected for room in rooms.values()):
        raise ValueError("审核会话冲突：确认范围与当前会话不一致。")
    return rooms


def decide_batch(store, extraction, action, actor, rooms, invalid):
    processed, failed, succeeded_ids = [], [], []
    decide = extraction.approve_review if action == "approve" else extraction.reject_review
    visibility = None
    prior = None
    for rid, expected in rooms.items():
        room = expected
        try:
            # Keep per-item partial success while locking the current scope,
            # eligibility and decision together, including for rejection.
            with store.transaction() as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                item = store.get_review(rid)
                if not item or (expected and item.umo != expected):
                    raise ValueError("审核会话冲突：条目不存在或已不属于确认的会话。")
                room = item.umo
                # Detect both external commits and interleaved edits on our own connection.
                version = (conn.execute("PRAGMA data_version").fetchone()[0], conn.total_changes)
                if prior != version:
                    visibility = review_board.LearningVisibility(store)
                review_board.require_batch(store, rid, visibility, chronicle_store=extraction.chronicle.cstore)
                if rid in invalid:
                    raise ValueError(invalid[rid])
                result = decide(rid, actor=actor)
                prior = (version[0], conn.total_changes) if item.domain == "learning" else None
            processed.append(result)
            succeeded_ids.append(rid)
        except Exception as exc:
            prior = None
            failed.append({"review_id": rid, "umo": room, "error": str(exc) or "审核失败"})
    return {
        "action": action, "processed": processed, "failed": failed, "succeeded_ids": succeeded_ids,
        "succeeded_count": len(processed), "failed_count": len(failed),
    }


async def record_batch(handle, actor, result):
    # No proposal text, evidence or processed payloads in the audit log.
    detail = {key: result[key] for key in ("succeeded_ids", "succeeded_count", "failed_count", "failed")}
    detail["count"] = result["succeeded_count"] + result["failed_count"]
    try:
        reply = await handle.panel.dispatch("POST", "/api/dynamics/core/audit", body={
            "actor": actor, "domain": "memory", "action": f"review_batch_{result['action']}", "detail": detail,
        })
        return reply.get("ok") is True
    except Exception:
        # The core may be absent during standalone operation. Never turn
        # committed successes into a retriable error because logging failed.
        return False
