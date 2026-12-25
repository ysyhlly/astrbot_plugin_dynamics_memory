"""Scoped stance creation and revisions. Automatic opinions are proposals until reviewed."""

from __future__ import annotations

import time
from typing import Any

from chat_dynamics.sdk.growth import group_id, group_scope, plain, stamp

from ..models import ReviewItem
from . import persona_growth as pg
from .command_helpers import normalize_persona_id
from .feedback_utils import find_redline_violation
from .growth_sources import observations


def validate(store: Any, pid: str, umo: str, refs: list, allowed: Any = None) -> None:
    if not pid or (umo and not group_scope(umo)) or not isinstance(refs, list) or not 1 <= len(refs) <= 48:
        raise ValueError("missing_evidence")
    if any(not isinstance(r, str) or not r.startswith(("msg:", "note:")) for r in refs):
        raise ValueError("invalid_sources")
    messages = [r for r in refs if r.startswith("msg:")]
    if messages:
        result = observations(store, pid, umo, group_id(umo), allowed, requested=messages)
        if not umo or set(result["valid"]) != set(messages):
            raise ValueError("evidence_changed")


def check_limit(store: Any, pid: str, now: float) -> None:
    row = store.fetchone(
        "SELECT COUNT(*) n FROM review_queue WHERE persona_id=? AND kind='persona_growth' "
        "AND status IN ('approved','rolled_back') AND updated_at>=?", (pid, now - 7 * 86400),
    )
    if row and row["n"] >= 2:
        raise ValueError("stance_rate_limit")


def propose(store: Any, pid: str, umo: str, data: dict, *, allowed: Any = None, host_persona: str = "") -> dict:
    refs = data.get("refs", [])
    validate(store, pid, umo, refs, allowed)
    topic, position, reason = (plain(data.get(k), n) for k, n in (("topic", 60), ("position", 240), ("reason", 180)))
    if not topic or not position or not reason or find_redline_violation(" ".join([topic, position, reason])):
        raise ValueError("invalid_opinion")
    now = time.time()
    with store.transaction() as conn:
        conn.execute("UPDATE review_queue SET updated_at=updated_at WHERE id=-1")
        check_limit(store, pid, now)
        current = store.fetchone(
            "SELECT * FROM persona_stances WHERE persona_id=? AND scope_umo=? AND topic=? AND status='active'",
            (pid, umo, topic),
        )
        if current and (current["position"] == position or current["revision"] != data.get("stance_revision")):
            raise ValueError("unchanged_or_stale_stance")
        target = current["stance_id"] if current else "new_" + stamp(pid, umo, topic)
        pending = store.fetchone(
            "SELECT count(*) n FROM review_queue WHERE kind=? AND persona_id=? AND status='pending' "
            "AND target_id=?", (pg.REVIEW_KIND, pid, target),
        )
        if pending["n"]:
            raise ValueError("already_pending")
        if store.fetchone("SELECT count(*) n FROM review_queue WHERE kind=? AND persona_id=? AND status='pending'",
                          (pg.REVIEW_KIND, pid))["n"] >= 6:
            raise ValueError("too_many_pending")
        old_refs = store.loads_json(current["evidence_refs_json"], []) if current else []
        before = {"revision": current["revision"], "position": current["position"],
                  "confidence": current["confidence"], "evidence_refs": old_refs} if current else {"revision": 0}
        review = store.enqueue_review(ReviewItem(
            umo=umo or f"persona:{pid}", persona_id=pid, domain=pg.REVIEW_DOMAIN, kind=pg.REVIEW_KIND, target_id=target,
            title="个人观点：" + topic,
            payload={"action": "scoped_opinion", "scope_umo": umo, "topic": topic, "new_position": position,
                     "evidence_refs": refs, "thread_id": data.get("thread_id", ""),
                     **({"host_persona_id": host_persona} if host_persona and host_persona != pid else {})},
            before=before, reason=reason, created_at=now,
        ))
        return {"ok": True, "review_id": review.id, "status": "pending"}


def approve(store: Any, item: ReviewItem, actor: str) -> dict:
    data = item.payload
    pid, umo, refs = item.persona_id, data["scope_umo"], data["evidence_refs"]
    pos = plain(data["new_position"], 240)
    if not pos or find_redline_violation(pos):
        raise ValueError("redline")
    with store.transaction() as conn:
        conn.execute("UPDATE review_queue SET updated_at=updated_at WHERE id=-1")
        if store.get_review(item.id).status != "pending":
            raise ValueError("review_changed")
        validate(store, pid, umo, refs)
        ts = time.time()
        check_limit(store, pid, ts)
        expected = item.before["revision"]
        if not expected:
            if store.fetchone("SELECT 1 FROM persona_stances WHERE persona_id=? AND scope_umo=? AND topic=? "
                              "AND status='active'", (pid, umo, data["topic"])):
                raise ValueError("stance_already_exists")
            stance = pg.create_stance(store, pid, topic=data["topic"], position=pos, scope_umo=umo,
                                      evidence_refs=refs, autonomous=True, now=ts)
        else:
            old = pg.get_stance(store, item.target_id)
            if (not old or old["revision"] != expected or old["scope_umo"] != umo or old["status"] != "active"
                    or old["persona_id"] != pid or old["topic"] != data["topic"]):
                raise ValueError("stale_stance")
            item.before["autonomous"] = old["autonomous"]
            store.execute("UPDATE persona_stances SET position=?,evidence_refs_json=?,revision=revision+1,"
                          "autonomous=1,updated_at=? WHERE stance_id=?", (pos, store.dumps_json(refs), ts, item.target_id))
            stance = pg.get_stance(store, item.target_id)
            pg._insert_revision(store, stance, reason=item.reason, now=ts)
        store.set_review_status(item.id, "approved", actor=actor, before=item.before, target_id=stance["stance_id"])
    return {"review_id": item.id, "status": "approved", "domain": "persona", "stance": stance}


def rollback(store: Any, item: ReviewItem, actor: str) -> dict:
    with store.transaction() as conn:
        conn.execute("UPDATE review_queue SET updated_at=updated_at WHERE id=-1")
        stance = pg.get_stance(store, item.target_id)
        old = item.before
        if (not stance or store.get_review(item.id).status != "approved" or stance["persona_id"] != item.persona_id
                or stance["scope_umo"] != item.payload["scope_umo"] or stance["status"] != "active"
                or stance["position"] != item.payload["new_position"] or stance["revision"] != old["revision"] + 1):
            raise ValueError("newer_stance_exists")
        now = time.time()
        store.execute(
            "UPDATE persona_stances SET status=?,position=?,confidence=?,evidence_refs_json=?,revision=revision+1,"
            "autonomous=?,updated_at=? WHERE stance_id=?",
            ("active" if old["revision"] else "rolled_back", old.get("position", stance["position"]),
             old.get("confidence", stance["confidence"]), store.dumps_json(old.get("evidence_refs", [])),
             old.get("autonomous", 1), now, item.target_id),
        )
        restored = pg.get_stance(store, item.target_id)
        pg._insert_revision(store, restored, reason="rollback", now=now)
        store.set_review_status(item.id, "rolled_back", actor=actor)
        return {"review_id": item.id, "status": "rolled_back", "domain": "persona", "stance": restored}


def record_reflection(store: Any, pid: str, umo: str, data: dict, allowed: Any) -> dict:
    refs = data.get("refs", [])
    validate(store, pid, umo, refs, allowed)
    summary = plain(data.get("text"), 300)
    if not summary or find_redline_violation(summary):
        raise ValueError("invalid_reflection")
    ts = time.time()
    with store.transaction():
        if store.fetchone("SELECT 1 FROM persona_reflections WHERE persona_id=? AND created_at>? LIMIT 1",
                          (pid, ts - 72 * 3600)):
            raise ValueError("reflection_too_soon")
        r = pg.add_reflection(store, pid, summary=summary, evidence_refs=refs, now=ts)
        store.execute("UPDATE persona_reflections SET scope_umo=?,autonomous=1 WHERE reflection_id=?",
                      (umo, r["reflection_id"]))
    return {"ok": True, "reflection_id": r["reflection_id"]}

async def check_sources_before_approval(handle: Any, store: Any, review_id: int, allowed: Any, *, config=None) -> None:
    """World notes can be revoked while a review waits, even after its original proposal."""
    item = await store.arun(lambda: store.get_review(review_id))
    if not item or item.kind != pg.REVIEW_KIND or item.payload.get("action") != "scoped_opinion":
        return
    refs, scope = item.payload["evidence_refs"], item.payload["scope_umo"]
    await store.arun(lambda: validate(store, item.persona_id, scope, refs, allowed))
    notes = [r for r in refs if r.startswith("note:")]
    if notes:
        host = item.payload.get("host_persona_id") or item.persona_id
        if normalize_persona_id(host, config) != item.persona_id:
            raise ValueError("persona_mapping_changed")
        result = await handle.panel.dispatch("GET", "/api/dynamics/world/autonomy/goals",
            params={"persona_id": host, "umo": scope, "view": "validate", "refs": notes})
        if not result.get("ok") or set(result["valid"]) != set(notes):
            raise ValueError("note_unavailable")
