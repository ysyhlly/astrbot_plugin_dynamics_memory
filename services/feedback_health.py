"""Text-free diagnostics and explicit, revision-checked lesson controls."""

from __future__ import annotations

import time

from ..models import UtteranceFeedback
from .feedback_lineage import FeedbackLineage, is_group_umo, source_ids
from .feedback_utils import find_redline_violation
from .feedback_verdict import effective_signal, needs_review


def _group(room):
    return is_group_umo(room) and all(p.strip() for p in room.split(":", 2))


def describe(store, row, lineage, config, forbidden):
    key = row["id"]
    room = row["umo"]
    guard = store.fetchone("SELECT * FROM feedback_lesson_guard WHERE lesson_id=?", (key,)) or {}
    isolated = bool(guard.get("quarantined"))
    safe = lineage.lesson(row, room, persona_id=row["persona_id"], inspect=True)
    reason = lineage.reason
    details = dict(id=key, revision=row["revision"], umo=room, persona_id=row["persona_id"],
                   scope_type=row["scope_type"], status=row["status"], quarantined=isolated,
                   generation=guard.get("generation", 0), depth=lineage.depth, restricted=False,
                   outcome_negative=row["outcome_neg"], outcome_positive=row["outcome_pos"])
    if room and not _group(room):
        safe, reason = False, "private_source"
    if safe:
        scope, stats = lineage.audience(key)
        details.update(**stats.summary(), audience=scope or "general", restricted=scope in ("member", "sole_source"))
        if scope in ("recipient_mismatch", "insufficient_support"):
            reason = scope
        elif find_redline_violation(row["situation"] + " " + row["guidance"], forbidden):
            reason = "redline"
        elif row["hit_count"] >= 3 and row["effectiveness_score"] < .30:
            reason = "low_effectiveness"
        elif not room and not config.get("feedback_cross_group_lessons_enabled", True):
            reason = "sharing_off"
        elif not config.get("feedback_learning_enabled", True) or not config.get("feedback_inject_enabled", True):
            reason = "injection_off"
    details.update(source_safe=safe, source_reason=reason, reason="quarantined" if isolated else reason or (
        "" if row["status"] == "active" else "inactive"))
    details["injectable"] = not details["reason"]
    return details


def _scope(q):
    room = str(q.get("umo") or "").strip()
    if not _group(room):
        raise ValueError("请选择完整群会话")
    return room


def health(store, q, config, forbidden):
    room = _scope(q)
    params = [room]
    clause = "(umo=? OR (scope_type='persona_global' AND umo=''))"
    if "persona_id" in q:
        clause += " AND persona_id=?"
        params.append(str(q["persona_id"]))
    if q.get("isolated") in (True, "1", "true"):
        clause += " AND id IN (SELECT lesson_id FROM feedback_lesson_guard WHERE quarantined=1)"
    cursor = int(q.get("cursor") or 0)
    if not 0 <= cursor < 2**63:
        raise ValueError("无效游标")
    rows = store.fetchall(f"""SELECT * FROM expression_lessons WHERE {clause} AND id>?
                              ORDER BY id LIMIT 51""", (*params, cursor))
    lineage = FeedbackLineage(store)
    items = [describe(store, r, lineage, config, forbidden) for r in rows[:50]]
    return dict(umo=room, items=items, cursor=items[-1]["id"] if len(rows) > 50 else 0)


def change(store, q, distill, config, forbidden):
    room = _scope(q)
    action = q.get("action")
    if (q.get("confirm") is not True or action not in ("quarantine", "release", "promote", "revoke")
            or any(type(q.get(k)) is not int or not 0 <= q[k] < 2**63 for k in ("lesson_id", "revision", "generation"))):
        raise ValueError("请确认单条策略操作")
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        row = store.fetchone("SELECT * FROM expression_lessons WHERE id=?", (q["lesson_id"],))
        if (not row or row["umo"] not in (room, "") or row["umo"] != q.get("lesson_umo")
                or row["persona_id"] != q.get("persona_id") or row["revision"] != q["revision"]):
            raise ValueError("策略范围或版本已改变")
        info = describe(store, row, FeedbackLineage(store), config, forbidden)
        if info["generation"] != q["generation"]:
            raise ValueError("请刷新策略状态")
        isolated = info["quarantined"]
        guard = store.fetchone("SELECT universal_revision FROM feedback_lesson_guard WHERE lesson_id=?", (row["id"],))
        universal = bool(guard and guard["universal_revision"] == row["revision"])
        if action == "promote":
            if (not row["umo"] or not distill or not info["source_safe"] or isolated or universal
                    or info["audience"] not in ("member", "sole_source", "insufficient_support")
                    or row["status"] != "active" or not row["guidance"].strip()):
                raise ValueError("仅可人工提升本群来源可用的策略")
            refs = source_ids(store.loads_json(row["source_feedback_ids_json"]))
            cases = [store.feedback.get_feedback(i) for i in refs]
            names, slang = distill._collect_desensitize_terms(room, cases)
            text = " ".join(row[k] for k in ("lesson_key", "situation", "guidance"))
            if (not refs or any(c.umo != room or c.rl_excluded or c.window_status != "evaluated" for c in cases)
                    or find_redline_violation(text, forbidden) or not distill._validate_desensitized_lesson(
                        text, umo=room, member_names=names, group_slang=slang)):
                raise ValueError("请检查来源、脱敏与人设约束")
            universal = True
        elif action == "revoke" and universal:
            universal = False
        elif action == "quarantine" and not isolated:
            isolated = True
        elif action == "release" and isolated:
            isolated = False
        else:
            raise ValueError("操作与当前状态不符")
        conn.execute("""INSERT INTO feedback_lesson_guard
            (lesson_id,quarantined,universal_revision,generation,updated_at) VALUES (?,?,?,?,?)
            ON CONFLICT(lesson_id) DO UPDATE SET quarantined=excluded.quarantined,
            universal_revision=excluded.universal_revision,generation=excluded.generation,updated_at=excluded.updated_at""",
            (row["id"], int(isolated), row["revision"] if universal else 0, info["generation"] + 1, time.time()))
        conn.execute("""INSERT INTO feedback_guard_events
            (lesson_id,revision,generation,umo,persona_id,action,reason,created_at) VALUES (?,?,?,?,?,?,?,?)""",
            (row["id"], row["revision"], info["generation"] + 1, room, row["persona_id"], action,
             info["source_reason"] or info.get("audience", "") or info["reason"], time.time()))
        return describe(store, row, FeedbackLineage(store), config, forbidden)


def lesson_page(store, page, config, forbidden):
    lineage = FeedbackLineage(store)
    for i, row in enumerate(page["items"]):
        info = describe(store, row, lineage, config, forbidden)
        if not info["source_safe"]:
            page["items"][i] = dict(info, guidance="", situation="", lesson_key="", kind="", redacted=True)
        else:
            row.update(info)
    return page


def case_data(store, case, lineage=None):
    lineage = lineage or FeedbackLineage(store)
    if case.status == "disabled":
        # A disabled record can still be restored by its operator. Evaluate
        # visibility on a private copy of the root, never on disabled parents.
        row = store.fetchone("SELECT * FROM utterance_feedback WHERE id=?", (case.id,))
        allowed = row and FeedbackLineage(store).case_row(dict(row, status="active"), allow_conflict=True)
    else:
        allowed = lineage.case(case, allow_conflict=True)
    if not _group(case.umo) or case.is_private or not allowed:
        return dict(id=case.id, umo=case.umo, persona_id=case.persona_id, status=case.status, redacted=True,
                    reply_text="", reason=lineage.reason or "private_source")
    return dict(case.to_dict(), rating_conflict=needs_review(case), effective_signal=effective_signal(case))


def case_page(store, page):
    lineage = FeedbackLineage(store)
    page["items"] = [case_data(store, UtteranceFeedback(**row), lineage) for row in page["items"]]
    return page


def require_readable(store, lesson):
    if lesson and ((lesson.umo and not _group(lesson.umo))
                   or not FeedbackLineage(store).lesson(lesson.to_dict(), lesson.umo, inspect=True)):
        raise ValueError("策略来源不可用，请在来源检查中核查")


def review_data(store, item):
    if item["kind"] != "expression_lesson":
        return
    try:
        payload = item["payload"]
        refs = source_ids(payload.get("source_feedback_ids"))
        lineage = FeedbackLineage(store)
        if (_group(item["umo"]) and refs and payload.get("umo") in (None, "", item["umo"])
                and payload.get("persona_id", item["persona_id"]) == item["persona_id"]
                and lineage.visibility.evidence(item["umo"], item["persona_id"], source_ids(item["evidence_ids"]))
                and all((case := store.feedback.get_feedback(i)) and case.umo == item["umo"]
                        and not case.rl_excluded and case.persona_id in ("", item["persona_id"])
                        and lineage.case(case) for i in refs)
                and (not item["target_id"] or lineage.lesson({"id": int(item["target_id"])}, item["umo"]))):
            return
    except (ValueError, TypeError, AttributeError, OverflowError):
        pass
    item.update(payload={}, before={}, evidence_ids=[], title="来源受限", reason="来源不可用", redacted=True)
