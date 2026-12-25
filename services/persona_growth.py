"""M5 long-term persona growth: stances, reflections, reviewed revisions and rollback."""

from __future__ import annotations

import time
import uuid
from typing import Any

from ..models import ReviewItem
from .feedback_utils import find_redline_violation

MAX_STANCES_PER_PERSONA = 30
REVIEW_KIND = "persona_growth"
REVIEW_DOMAIN = "persona"


def _loads(store: Any, raw: Any, default: Any) -> Any:
    return store.loads_json(raw, default)


def _hydrate(store: Any, row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    data["evidence_refs"] = _loads(store, data.pop("evidence_refs_json", "[]"), [])
    return data


def list_stances(store: Any, persona_id: str, *, status: str = "active", limit: int = 50) -> list[dict[str, Any]]:
    sql = "SELECT * FROM persona_stances WHERE persona_id = ?"
    args: list[Any] = [str(persona_id)]
    if str(status or "").strip() and str(status).lower() != "all":
        sql += " AND status = ?"
        args.append(str(status))
    sql += " ORDER BY updated_at DESC LIMIT ?"
    args.append(max(1, min(200, int(limit))))
    return [d for r in store.fetchall(sql, args) if (d := _hydrate(store, r)) is not None]


def get_stance(store: Any, stance_id: str) -> dict[str, Any] | None:
    return _hydrate(store, store.fetchone("SELECT * FROM persona_stances WHERE stance_id = ?", (str(stance_id),)))


def list_stance_revisions(store: Any, stance_id: str, *, limit: int = 30) -> list[dict[str, Any]]:
    rows = store.fetchall(
        "SELECT * FROM persona_stance_revisions WHERE stance_id = ? ORDER BY created_at DESC LIMIT ?",
        (str(stance_id), max(1, min(200, int(limit)))),
    )
    return [d for r in rows if (d := _hydrate(store, r)) is not None]


def _insert_revision(store: Any, stance: dict[str, Any], *, reason: str, now: float) -> None:
    store.execute(
        "INSERT INTO persona_stance_revisions(revision_id, stance_id, persona_id, topic, position, confidence, "
        "evidence_refs_json, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (f"psr_{uuid.uuid4().hex[:12]}", stance["stance_id"], stance["persona_id"], stance["topic"],
         stance["position"], float(stance.get("confidence") or 0.6),
         store.dumps_json(list(stance.get("evidence_refs") or [])), str(reason or "")[:500], float(now)),
    )


def create_stance(store: Any, persona_id: str, *, topic: str, position: str, confidence: float = 0.6,
                  evidence_refs: list[str] | None = None, now: float | None = None,
                  scope_umo: str = "", autonomous: bool = False) -> dict[str, Any]:
    ts = time.time() if now is None else float(now)
    clean_topic = str(topic or "").strip()[:80]
    clean_pos = str(position or "").strip()[:500]
    if not clean_topic or not clean_pos:
        raise ValueError("topic and position are required")
    existing = store.fetchone(
        "SELECT * FROM persona_stances WHERE persona_id = ? AND topic = ? AND scope_umo=? AND status = 'active' LIMIT 1",
        (str(persona_id), clean_topic, scope_umo),
    )
    if existing is not None:
        return _hydrate(store, existing) or {}
    total = int((store.fetchone("SELECT COUNT(*) AS c FROM persona_stances WHERE persona_id = ? AND status = 'active'",
                                (str(persona_id),)) or {}).get("c") or 0)
    if total >= MAX_STANCES_PER_PERSONA:
        raise ValueError("too many active stances")
    stance_id = f"stn_{uuid.uuid4().hex[:12]}"
    refs = [str(x)[:120] for x in (evidence_refs or []) if str(x).strip()][:20]
    store.execute(
        "INSERT INTO persona_stances(stance_id, persona_id, topic, position, confidence, status, evidence_refs_json, "
        "revision, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'active', ?, 1, ?, ?)",
        (stance_id, str(persona_id), clean_topic, clean_pos, max(0.0, min(1.0, float(confidence))),
         store.dumps_json(refs), ts, ts),
    )
    if autonomous or scope_umo:
        store.execute("UPDATE persona_stances SET scope_umo=?,autonomous=? WHERE stance_id=?",
                      (scope_umo, int(autonomous), stance_id))
    stance = get_stance(store, stance_id) or {}
    _insert_revision(store, stance, reason="initial", now=ts)
    return stance


def add_reflection(store: Any, persona_id: str, *, summary: str, evidence_refs: list[str] | None = None,
                   now: float | None = None) -> dict[str, Any]:
    ts = time.time() if now is None else float(now)
    clean = str(summary or "").strip()[:800]
    if not clean:
        raise ValueError("reflection summary is required")
    rid = f"pref_{uuid.uuid4().hex[:12]}"
    store.execute(
        "INSERT INTO persona_reflections(reflection_id, persona_id, summary, evidence_refs_json, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (rid, str(persona_id), clean, store.dumps_json(list(evidence_refs or [])[:20]), ts),
    )
    return {"reflection_id": rid, "persona_id": str(persona_id), "summary": clean,
            "evidence_refs": list(evidence_refs or [])[:20], "created_at": ts}


def list_reflections(store: Any, persona_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
    rows = store.fetchall(
        "SELECT * FROM persona_reflections WHERE persona_id = ? ORDER BY created_at DESC LIMIT ?",
        (str(persona_id), max(1, min(100, int(limit)))),
    )
    return [d for r in rows if (d := _hydrate(store, r)) is not None]


def propose_stance_update(store: Any, *, stance_id: str, new_position: str, confidence: float | None = None,
                          reason: str = "", evidence_refs: list[str] | None = None, umo: str = "",
                          now: float | None = None) -> dict[str, Any]:
    ts = time.time() if now is None else float(now)
    stance = get_stance(store, stance_id)
    if stance is None or str(stance.get("status") or "") != "active":
        raise KeyError(f"Active stance not found: {stance_id}")
    new_pos = str(new_position or "").strip()[:500]
    if not new_pos:
        raise ValueError("new_position is required")
    if new_pos == str(stance.get("position") or ""):
        raise ValueError("new_position equals the current stance")
    violation = find_redline_violation(new_pos)
    if violation:
        raise ValueError(f"stance change violates persona redline: {violation}")
    if not [str(x).strip() for x in (evidence_refs or []) if str(x).strip()]:
        raise ValueError("evidence_refs are required for a stance change")
    recent_changes = int((store.fetchone(
        "SELECT COUNT(*) AS c FROM review_queue WHERE kind = ? AND persona_id = ? "
        "AND status IN ('approved', 'rolled_back') AND updated_at >= ?",
        (REVIEW_KIND, str(stance.get("persona_id") or ""), float(ts) - 7 * 86400.0),
    ) or {}).get("c") or 0)
    if recent_changes >= 2:
        raise ValueError("stance_rate_limit: too many approved changes in the last 7 days")
    pending = store.fetchone(
        "SELECT * FROM review_queue WHERE kind = ? AND status = 'pending' AND target_id = ? LIMIT 1",
        (REVIEW_KIND, str(stance_id)),
    )
    if pending is not None:
        from ..models import ReviewItem as _RI
        item = store.get_review(int(pending["id"]))
        return item.to_dict() if isinstance(item, _RI) else dict(pending)
    item = ReviewItem(
        umo=str(umo or f"persona:{stance.get('persona_id')}"), persona_id=str(stance.get("persona_id") or ""),
        domain=REVIEW_DOMAIN, kind=REVIEW_KIND, target_id=str(stance_id),
        title=f"立场修订：{stance.get('topic')}"[:120],
        payload={"action": "stance_update", "stance_id": str(stance_id), "new_position": new_pos,
                 "confidence": float(confidence if confidence is not None else stance.get("confidence") or 0.6),
                 "evidence_refs": list(evidence_refs or [])[:20]},
        before={"position": stance.get("position", ""), "confidence": stance.get("confidence", 0.6),
                "revision": int(stance.get("revision") or 1)},
        reason=str(reason or "")[:500], created_at=ts,
    )
    saved = store.enqueue_review(item)
    return saved.to_dict()


def apply_review(store: Any, item: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
    payload = dict(item.payload or {})
    if payload.get("action") == "scoped_opinion":
        from .scoped_opinions import approve
        return approve(store, item, actor)
    stance = get_stance(store, str(payload.get("stance_id") or item.target_id or ""))
    if stance is None or str(stance.get("status") or "") != "active":
        raise ValueError("Stance for this persona-growth review no longer exists.")
    ts = time.time()
    old_position = str(stance.get("position") or "")
    if item.before.get("revision") and item.before["revision"] != stance["revision"]:
        raise ValueError("stale_stance")
    before = {"position": old_position, "confidence": stance.get("confidence", 0.6),
              "evidence_refs": list(stance.get("evidence_refs") or []),
              "revision": int(stance.get("revision") or 1)}
    new_position = str(payload.get("new_position") or "").strip()[:500]
    if not new_position:
        raise ValueError("review payload has no new_position")
    new_conf = max(0.0, min(1.0, float(payload.get("confidence", stance.get("confidence", 0.6)) or 0.6)))
    refs = list(payload.get("evidence_refs") or [])
    store.execute(
        "UPDATE persona_stances SET position = ?, confidence = ?, evidence_refs_json = ?, "
        "revision = revision + 1, updated_at = ? WHERE stance_id = ?",
        (new_position, new_conf, store.dumps_json(refs), ts, stance["stance_id"]),
    )
    _insert_revision(store, {**stance, "position": new_position, "confidence": new_conf,
                            "evidence_refs": refs}, reason=str(item.reason or "reviewed update"), now=ts)
    store.set_review_status(item.id, "approved", actor=actor, before=before)
    return {"review_id": item.id, "domain": "persona", "status": "approved",
            "stance": get_stance(store, str(stance["stance_id"]))}


def rollback_review(store: Any, item: ReviewItem, *, actor: str = "admin") -> dict[str, Any]:
    payload = dict(item.payload or {})
    if payload.get("action") == "scoped_opinion":
        from .scoped_opinions import rollback
        return rollback(store, item, actor)
    stance = get_stance(store, str(payload.get("stance_id") or item.target_id or ""))
    if stance is None:
        raise ValueError("Stance for this persona-growth review no longer exists.")
    before = dict(item.before or {})
    old_position = str(before.get("position") or "")
    old_conf = float(before.get("confidence", stance.get("confidence", 0.6)) or 0.6)
    if not old_position:
        raise ValueError("review before snapshot has no position")
    if stance.get("revision") != int(before.get("revision", 0)) + 1:
        raise ValueError("newer_stance_exists")
    old_refs = before.get("evidence_refs", [])
    ts = time.time()
    store.execute(
        "UPDATE persona_stances SET position = ?, confidence = ?, evidence_refs_json=?, revision = revision + 1, updated_at = ? "
        "WHERE stance_id = ?", (old_position, old_conf, store.dumps_json(old_refs), ts, stance["stance_id"]),
    )
    _insert_revision(store, {**stance, "position": old_position, "confidence": old_conf, "evidence_refs": old_refs},
                     reason="rollback", now=ts)
    store.set_review_status(item.id, "rolled_back", actor=actor)
    return {"review_id": item.id, "domain": "persona", "status": "rolled_back",
            "stance": get_stance(store, str(stance["stance_id"]))}


_REFLECTION_SYSTEM = (
    "你是角色的自我反思层。只依据下面提供的近期记忆、既有立场、旧反思与证据进行回顾；"
    "不编造新经历，不改变人设红线。只输出 1~2 句简短、具体、第一人称的反思，不要标题、不要列表。"
)


def reflection_materials(store: Any, persona_id: str, *, limit: int = 20) -> dict[str, Any]:
    # This action belongs to the character, not to a room. Never aggregate conversations.
    mems = store.fetchall(
        "SELECT id, content, importance, created_at FROM memories WHERE persona_id=? AND umo=? AND status='active' "
        "AND evidence_ids_json='[]' AND json_valid(metadata_json) AND json_extract(metadata_json,'$.persona_public')=1 "
        "ORDER BY last_accessed_at DESC LIMIT ?", (str(persona_id), f"persona:{persona_id}", max(1, min(20, int(limit)))),
    )
    return {
        "persona_id": str(persona_id),
        "memories": [{"id": int(m.get("id") or 0), "text": str(m.get("content") or "")[:200],
                      "importance": float(m.get("importance") or 0.0)} for m in mems],
        "stances": [{"topic": str(st.get("topic") or ""), "position": str(st.get("position") or "")[:200]}
                    for st in list_stances(store, persona_id, limit=20) if not st.get("scope_umo") and not st.get("autonomous")],
        "reflections": [str(r.get("summary") or "")[:200] for r in list_reflections(store, persona_id, limit=5) if r.get("autonomous") and not r.get("scope_umo")],
    }


def render_reflection_prompt(materials: dict[str, Any]) -> str:
    lines = ["## 最近记住的事"]
    for m in materials.get("memories") or []:
        lines.append(f"- [{m.get('id')}] {m.get('text')}")
    lines.append("")
    lines.append("## 我已有的立场")
    for st in materials.get("stances") or []:
        lines.append(f"- {st.get('topic')}：{st.get('position')}")
    if materials.get("reflections"):
        lines.append("")
        lines.append("## 之前的反思")
        for text in materials["reflections"]:
            lines.append(f"- {text}")
    lines.append("")
    lines.append("请用 1~2 句第一人称写下此刻的自我反思。")
    return "\n".join(lines)


async def generate_reflection(store: Any, persona_id: str, *, chat: Any, now: float | None = None,
                             force: bool = False, min_interval_seconds: float = 72 * 3600.0) -> dict[str, Any]:
    """Low-frequency: at most one automatic reflection per min_interval unless forced."""
    ts = time.time() if now is None else float(now)
    last = store.fetchone("SELECT MAX(created_at) AS t FROM persona_reflections WHERE persona_id = ?", (str(persona_id),)) or {}
    last_t = float(last.get("t") or 0.0)
    if not force and last_t and ts - last_t < float(min_interval_seconds):
        return {"ok": False, "reason": "reflection_too_soon", "last_at": last_t}
    materials = reflection_materials(store, persona_id)
    if not materials["memories"] and not materials["stances"]:
        return {"ok": False, "reason": "not_enough_material"}
    raw = await chat(render_reflection_prompt(materials), _REFLECTION_SYSTEM)
    text = str(raw or "").strip().strip('"').strip("“”")[:800]
    if not text or text.startswith("[SKIP]") or find_redline_violation(text):
        return {"ok": False, "reason": "empty_reflection"}
    refs = [f"memory:{m['id']}" for m in materials["memories"][:6] if m.get("id")] + [
        f"stance:{s.get('topic')}" for s in materials["stances"][:4]]
    if materials != reflection_materials(store, persona_id):
        return {"ok": False, "reason": "reflection_context_changed"}
    with store.transaction():
        ref = add_reflection(store, persona_id, summary=text, evidence_refs=refs, now=ts)
        store.execute("UPDATE persona_reflections SET autonomous=1 WHERE reflection_id=?", (ref["reflection_id"],))
    return {"ok": True, "reflection": ref}
