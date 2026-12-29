"""Repository for utterance feedback, expression lessons, and RL prompt snapshots."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ..models import ExpressionLesson, UtteranceFeedback
from . import feedback_codec as codec
from . import feedback_revisions
from .feedback_candidates import AUTO_RATABLE, PENDING, VISIBLE_TARGET, decode_visible, visible_cases
from .feedback_codec import _build_where, _clean_ids, _decode, _effectiveness, _fts_text

if TYPE_CHECKING:
    from .memory_store import UnifiedMemoryStore

_WINDOW_FILTER = """umo=? AND hidden=0 AND (persona_id='' OR persona_id=?)
    AND NOT EXISTS (SELECT 1 FROM privacy_hides h WHERE h.umo=evidence.umo
                    AND h.target_type='member' AND h.target_id=evidence.sender_id)"""

def install_feedback_indexes(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_review_target ON review_queue(kind, target_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_pending ON utterance_feedback(replied_at, id) "
                 "WHERE window_status='pending' AND status='active' AND human_verdict=''")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_next_reply ON utterance_feedback(umo, replied_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_trigger ON evidence(umo, message_id, id)")

class FeedbackStore:
    """Manages utterance_feedback, expression_lessons, revisions, and rl_prompt_snapshots."""

    def __init__(self, store: UnifiedMemoryStore) -> None:
        self.store = store
        self.allowed = None

    def put_prompt_snapshot(self, kind: str, content: str) -> str:
        text = str(content or "")
        if not text:
            return ""
        k = str(kind or "prompt").strip()[:32]
        digest = hashlib.sha256(f"{k}:{text}".encode()).hexdigest()[:24]
        self.store.execute("INSERT OR IGNORE INTO rl_prompt_snapshots(prompt_hash,kind,content,created_at) VALUES (?,?,?,?)", (digest, k, text, time.time()))
        return digest

    def get_prompt_snapshots(self, hashes: Sequence[str]) -> dict[str, str]:
        clean = [str(h).strip() for h in dict.fromkeys(hashes) if str(h or "").strip()]
        out: dict[str, str] = {}
        for i in range(0, len(clean), 400):
            chunk = clean[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            for r in self.store.fetchall(f"SELECT prompt_hash,content FROM rl_prompt_snapshots WHERE prompt_hash IN ({ph})", chunk):
                out[str(r["prompt_hash"])] = str(r["content"])
        return out

    def _refresh_fts(self, conn: sqlite3.Connection, feedback_id: int, text: str) -> None:
        conn.execute("DELETE FROM utterance_feedback_fts WHERE feedback_id = ?", (int(feedback_id),))
        if text.strip():
            conn.execute("INSERT INTO utterance_feedback_fts(feedback_id,content) VALUES (?,?)", (int(feedback_id), text))

    def _row_to_feedback(self, r: dict[str, Any]) -> UtteranceFeedback:
        return _decode(UtteranceFeedback, r, self.store.loads_json)

    def _row_to_lesson(self, r: dict[str, Any]) -> ExpressionLesson:
        return _decode(ExpressionLesson, r, self.store.loads_json)

    def _encode_uf(self, item: UtteranceFeedback) -> list[Any]:
        dm = self.store.dumps_json
        return [
            dm(_clean_ids(getattr(item, n)) if n in codec._INT_LISTS else getattr(item, n)) if n in codec._JSON_DEFAULTS
            else int(bool(getattr(item, n))) if n in codec._BOOLS else int(getattr(item, n)) if n in codec._INTS
            else float(getattr(item, n)) if n in codec._FLOATS else str(getattr(item, n) or "")
            for n in codec._UF_FIELDS
        ]

    def create_pending_utterance(self, item: UtteranceFeedback, *, indexed_tokens: str = "") -> UtteranceFeedback:
        now = time.time()
        item.replied_at, item.created_at, item.updated_at = float(item.replied_at or now), float(item.created_at or now), now
        item.window_status, item.status = item.window_status or "pending", item.status or "active"
        item.platform_msg_ids = [str(m).strip() for m in dict.fromkeys(item.platform_msg_ids) if str(m or "").strip()]
        with self.store.transaction() as conn:
            cur = conn.execute(f"INSERT INTO utterance_feedback({codec._UF_COLS_SQL}) VALUES ({codec._UF_PH_SQL})", self._encode_uf(item))
            item.id = int(cur.lastrowid or 0)
            for pmid in item.platform_msg_ids:
                conn.execute("INSERT OR REPLACE INTO feedback_platform_msgs(umo,platform_msg_id,feedback_id,created_at) VALUES (?,?,?,?)", (item.umo, pmid, item.id, now))
            fts = indexed_tokens or _fts_text(item.trigger_text, item.reply_text, item.context_summary, item.diagnosis, item.tags, item.effective_rewrite, item.target_member_name)
            self._refresh_fts(conn, item.id, fts)
        return item

    def get_feedback(self, feedback_id: int) -> UtteranceFeedback | None:
        row = self.store.fetchone("SELECT * FROM utterance_feedback WHERE id = ?", (int(feedback_id),))
        return self._row_to_feedback(row) if row else None

    def find_by_platform_msg_id(self, umo: str, platform_msg_id: str) -> UtteranceFeedback | None:
        mid = str(platform_msg_id or "").strip()
        if not umo or not mid:
            return None
        row = self.store.fetchone("SELECT uf.* FROM feedback_platform_msgs m JOIN utterance_feedback uf ON uf.id=m.feedback_id WHERE m.umo=? AND m.platform_msg_id=? LIMIT 1", (umo, mid))
        if row is None:
            row = self.store.fetchone("SELECT * FROM utterance_feedback WHERE umo=? AND bot_msg_id=? ORDER BY id DESC LIMIT 1", (umo, mid))
        return self._row_to_feedback(row) if row else None

    def find_recent_by_text(self, umo: str, text: str, *, max_age_s: float = 86400.0, now: float | None = None) -> UtteranceFeedback | None:
        needle = str(text or "").strip()
        if not umo or not needle:
            return None
        cutoff = (time.time() if now is None else float(now)) - max(0.0, float(max_age_s))
        cands = [self._row_to_feedback(r) for r in self.store.fetchall("SELECT * FROM utterance_feedback WHERE umo=? AND replied_at>=? ORDER BY replied_at DESC, id DESC LIMIT 60", (umo, cutoff))]
        for fb in cands:
            if needle == fb.reply_text.strip() or any(needle == str(s).strip() for s in fb.sent_segments):
                return fb
        if len(needle) < 2:
            return None
        for fb in cands:
            rt, segs = fb.reply_text.strip(), [str(s).strip() for s in fb.sent_segments if str(s).strip()]
            if (rt and (needle in rt or (len(rt) >= 4 and rt in needle))) or any(needle in s or (len(s) >= 4 and s in needle) for s in segs):
                return fb
        return None

    def update_emoji_reactions(
        self, feedback_id: int, *, emoji_reactions: list[dict[str, Any]], emoji_reaction_bonus: float,
        reward: float | None = None, reward_breakdown: dict[str, Any] | None = None,
        verdict: str | None = None, signal_type: str | None = None, is_cold_room: bool | None = None,
        confidence: float | None = None,
    ) -> UtteranceFeedback | None:
        now, dm, fid = time.time(), self.store.dumps_json, int(feedback_id)
        with self.store.transaction() as conn:
            if conn.execute("SELECT 1 FROM utterance_feedback WHERE id=?", (fid,)).fetchone() is None:
                return None
            sets, params = ["emoji_reactions_json=?", "emoji_reaction_bonus=?", "updated_at=?"], [dm(list(emoji_reactions or [])), round(float(emoji_reaction_bonus), 4), now]
            if confidence is not None:
                sets.append("confidence=?")
                params.append(max(0.0, min(1.0, float(confidence))))
            for val, col, conv in ((reward, "reward=?", lambda x: max(-1.0, min(1.0, float(x)))), (reward_breakdown, "reward_breakdown_json=?", dm), (verdict, "verdict=?", lambda x: str(x).strip().lower()), (signal_type, "signal_type=?", lambda x: str(x).strip()), (is_cold_room, "is_cold_room=?", lambda x: int(bool(x)))):
                if val is not None:
                    sets.append(col)
                    params.append(conv(val))
            conn.execute(f"UPDATE utterance_feedback SET {','.join(sets)} WHERE id=?", (*params, fid))
            return self._row_to_feedback(dict(conn.execute("SELECT * FROM utterance_feedback WHERE id=?", (fid,)).fetchone()))

    def find_matured_pending(
        self, umo: str = "", *, now: float | None = None, min_wait_s: float = 60.0, max_wait_s: float = 300.0,
        followup_trigger_count: int = 6, limit: int = 5, force_all: bool = False,
        persona_id: str = "", accept_umo: Callable[[str], bool] | None = None,
    ) -> list[dict[str, Any]]:
        ref_now = time.time() if now is None else float(now)
        lim, min_w, trig_n = max(1, min(int(limit), 50)), max(0.0, float(min_wait_s)), max(1, int(followup_trigger_count))
        max_w, fcap = max(min_w, float(max_wait_s)), max(8, trig_n)
        where, params = _build_where([PENDING], (
            (bool(umo), "umo=?", umo), (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id),
            (not force_all, "replied_at<=?", ref_now - min_w),
        ))
        matured: list[dict[str, Any]] = []
        allowed = self.allowed
        for fb in visible_cases(self.store, where, params, accept_umo=accept_umo):
            if allowed and not allowed(fb.umo, sender_id=fb.target_member_id):
                continue
            end = min(ref_now, fb.replied_at + max_w)
            next_bot = self.store.fetchone(
                "SELECT min(replied_at) AS ts FROM utterance_feedback WHERE umo=? AND replied_at>? AND replied_at<=?",
                (fb.umo, fb.replied_at, end),
            )
            f_rows = self.store.fetchall(
                f"SELECT * FROM evidence WHERE {_WINDOW_FILTER} AND role='user' AND timestamp<=? AND (timestamp>? OR (?>0 AND timestamp=? AND id>?)) ORDER BY timestamp ASC, id ASC LIMIT ?",
                (fb.umo, fb.persona_id, end, fb.replied_at, fb.bot_evidence_id, fb.replied_at, fb.bot_evidence_id, max(fcap,128)),
            )
            if allowed:
                f_rows = [r for r in f_rows if allowed(fb.umo, sender_id=r["sender_id"])]
            elapsed = ref_now - fb.replied_at
            if not force_all and elapsed < max_w and not (elapsed >= min_w and len(f_rows) >= trig_n):
                continue
            p_rows = self.store.fetchall(
                f"SELECT * FROM evidence WHERE {_WINDOW_FILTER} AND (timestamp<? OR (?>0 AND timestamp=? AND id<?) OR (?=0 AND timestamp=?)) ORDER BY timestamp DESC, id DESC LIMIT 5",
                (fb.umo, fb.persona_id, fb.replied_at, fb.bot_evidence_id, fb.replied_at, fb.bot_evidence_id, fb.bot_evidence_id, fb.replied_at),
            )
            pre = [{"evidence_id": int(r["id"]), "role": str(r["role"]), "sender_id": str(r["sender_id"]), "sender_name": str(r["sender_name"]), "text": str(r["text"]), "timestamp": float(r["timestamp"])} for r in reversed(p_rows) if not allowed or allowed(fb.umo, sender_id=r["sender_id"])]
            followups = []
            targets = {str(x) for x in [fb.bot_msg_id,*fb.platform_msg_ids] if x}
            for r in f_rows:
                m = self.store.loads_json(r["metadata_json"], {})
                meta = m if isinstance(m, dict) else {}
                ref = str(meta.get("reply_to_id") or meta.get("reply_to_msg_id") or "").strip()
                shared = meta.get("feedback_target")
                if "feedback_target" in meta and (not isinstance(shared, dict) or r["persona_id"] != fb.persona_id):
                    continue
                if isinstance(shared, dict):
                    attribution = shared.get("kind")
                    anchor = str(shared.get("message_id") or "")
                    if attribution not in ("exact", "direct", "target", "background"):
                        continue
                    if attribution != "background" and anchor not in targets:
                        continue
                    if (attribution == "exact" and ref != anchor) or (ref and attribution != "exact"):
                        continue
                    if attribution == "target" and str(r["sender_id"]) != fb.target_member_id:
                        continue
                else:
                    # Evidence retained from pre-integration versions.
                    if ref and ref not in targets:
                        continue
                    direct = bool(meta.get("mentions_bot") or meta.get("is_at_bot") or meta.get("is_direct") or meta.get("reply_to_bot"))
                    owner = str(r["sender_id"]) == fb.target_member_id and bool(fb.target_member_id)
                    attribution = "exact" if ref else "direct" if direct else "target" if owner else "background"
                exact = attribution == "exact"
                if not exact and next_bot and next_bot["ts"] and r["timestamp"] >= next_bot["ts"]:
                    continue
                followups.append({
                    "attribution": attribution,
                    "dt_seconds": round(max(0.0, float(r["timestamp"]) - fb.replied_at), 1),
                    "sender_id": str(r["sender_id"]), "sender_name": str(r["sender_name"]), "text": str(r["text"]), "evidence_id": int(r["id"]),
                    "reply_to_bot": exact or bool(meta.get("reply_to_bot")),
                    "mentions_bot": bool(meta.get("mentions_bot") or meta.get("is_at_bot") or meta.get("is_direct")),
                    "is_target_speaker": bool(fb.target_member_id and str(r["sender_id"]) == fb.target_member_id),
                })
            if not force_all and elapsed < max_w and not any(f["attribution"] != "background" for f in followups):
                continue
            ranked = sorted(followups, key=lambda f: ("exact","direct","target","background").index(f["attribution"]))
            followups = sorted(ranked[:8], key=lambda f: f["dt_seconds"])
            matured.append({"feedback": fb, "pre_context": pre, "followups": followups})
            if len(matured) >= lim:
                break
        return matured

    def save_evaluation(
        self, feedback_id: int, *, verdict: str, signal_type: str, is_cold_room: bool, confidence: float,
        reward: float, reward_breakdown: dict[str, Any], tags: list[str], diagnosis: str, suggested_rewrite: str,
        eval_model: str, followup_count: int, reaction_summary: str, reaction_window: list[dict[str, Any]],
        evidence_ids: list[int], window_closed_at: float, indexed_tokens: str = "", emoji_reaction_bonus: float | None = None,
    ) -> UtteranceFeedback | None:
        now, dm, fid = time.time(), self.store.dumps_json, int(feedback_id)
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(f"SELECT * FROM utterance_feedback WHERE id=? AND {PENDING}", (fid,)).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE utterance_feedback SET window_status='evaluated',window_closed_at=?,followup_count=?,reaction_summary=?,"
                "reaction_window_json=?,evidence_ids_json=?,verdict=?,signal_type=?,is_cold_room=?,confidence=?,reward=?,"
                "reward_breakdown_json=?,tags_json=?,diagnosis=?,suggested_rewrite=?,eval_model=?,eval_error='',"
                "emoji_reaction_bonus=COALESCE(?,emoji_reaction_bonus),updated_at=? WHERE id=?",
                (float(window_closed_at), int(followup_count), str(reaction_summary or "")[:1000], dm(reaction_window),
                 dm(_clean_ids([*self.store.loads_json(row["evidence_ids_json"], []), *evidence_ids])), str(verdict or "").strip(), str(signal_type or "").strip(), int(bool(is_cold_room)),
                 max(0.0, min(1.0, float(confidence))), max(-1.0, min(1.0, float(reward))), dm(reward_breakdown or {}),
                 dm(list(tags or [])[:12]), str(diagnosis or "")[:1000], str(suggested_rewrite or "")[:2000], str(eval_model or "")[:120], emoji_reaction_bonus, now, fid),
            )
            self._refresh_fts(conn, fid, indexed_tokens or _fts_text(row["trigger_text"], row["reply_text"], row["context_summary"], diagnosis, tags, row["human_rewrite"] or suggested_rewrite, row["target_member_name"]))
            return self._row_to_feedback(dict(conn.execute("SELECT * FROM utterance_feedback WHERE id=?", (fid,)).fetchone()))

    def mark_eval_failed(self, feedback_id: int, error: str) -> None:
        self.store.execute(f"UPDATE utterance_feedback SET window_status='failed',eval_error=?,updated_at=? WHERE id=? AND {PENDING}", (str(error or "")[:500], time.time(), int(feedback_id)))

    def reset_failed_for_retry(self, umo: str = "", *, persona_id: str = "") -> int:
        where, params = _build_where(["window_status='failed'", AUTO_RATABLE], ((bool(umo), "umo=?", umo), (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id)))
        cur = self.store.execute(f"UPDATE utterance_feedback SET window_status='pending',eval_error='',updated_at=? WHERE {where}", (time.time(), *params))
        return int(cur.rowcount or 0)

    def _apply_outcome_deltas(self, c_ids: list[int], l_ids: list[int], dp: int, dnu: int, dng: int, dc: int) -> None:
        if (not c_ids and not l_ids) or (dp == 0 and dnu == 0 and dng == 0 and dc == 0):
            return
        now = time.time()
        with self.store.transaction() as conn:
            for table, ids in (("utterance_feedback", c_ids), ("expression_lessons", l_ids)):
                if not ids:
                    continue
                ph = ",".join("?" for _ in ids)
                lesson = table == "expression_lessons"
                flag = ",outcome_archived" if lesson else ""
                rows = conn.execute(
                    f"SELECT id,hit_count,status,outcome_pos,outcome_neu,outcome_neg,outcome_cold{flag} "
                    f"FROM {table} WHERE id IN ({ph})", ids,
                )
                for r in rows.fetchall():
                    p, nu = max(0, r["outcome_pos"] + dp), max(0, r["outcome_neu"] + dnu)
                    ng, cd = max(0, r["outcome_neg"] + dng), max(0, r["outcome_cold"] + dc)
                    eff = _effectiveness(p, nu, ng, cd)
                    status = r["status"]
                    extra = []
                    if lesson:
                        owned = status == "archived" and r["outcome_archived"]
                        poor = r["hit_count"] >= 3 and ng >= 3 and ng > p and eff < .30
                        if status == "active" and poor:
                            status, owned = "archived", True
                        elif owned and not poor and (dng < 0 or dc < 0):
                            status, owned = "active", False
                        extra.append(int(owned))
                    marker = ",outcome_archived=?" if lesson else ""
                    conn.execute(
                        f"UPDATE {table} SET outcome_pos=?,outcome_neu=?,outcome_neg=?,outcome_cold=?,"
                        f"effectiveness_score=?,status=?{marker},updated_at=? WHERE id=?",
                        (p, nu, ng, cd, eff, status, *extra, now, r["id"]),
                    )

    def apply_closed_loop_outcome(self, injected_case_ids: list[int], injected_lesson_ids: list[int], *, verdict: str, is_cold_room: bool) -> None:
        v = str(verdict or "").strip().lower()
        self._apply_outcome_deltas(_clean_ids(injected_case_ids), _clean_ids(injected_lesson_ids), int(v == "positive"), int(v == "neutral"), int(v == "negative"), int(bool(is_cold_room)))

    def apply_closed_loop_delta(self, injected_case_ids: list[int], injected_lesson_ids: list[int], *, old_verdict: str, old_cold: bool, new_verdict: str, new_cold: bool) -> None:
        ov, nv = str(old_verdict or "").strip().lower(), str(new_verdict or "").strip().lower()
        self._apply_outcome_deltas(_clean_ids(injected_case_ids), _clean_ids(injected_lesson_ids), int(nv == "positive") - int(ov == "positive"), int(nv == "neutral") - int(ov == "neutral"), int(nv == "negative") - int(ov == "negative"), int(bool(new_cold)) - int(bool(old_cold)))

    def record_injection(self, case_ids: list[int], lesson_ids: list[int], *, now: float | None = None) -> None:
        c_ids, l_ids = _clean_ids(case_ids), _clean_ids(lesson_ids)
        if not c_ids and not l_ids:
            return
        ts = time.time() if now is None else float(now)
        with self.store.transaction() as conn:
            for table, ids in (("utterance_feedback", c_ids), ("expression_lessons", l_ids)):
                if ids:
                    ph = ",".join("?" for _ in ids)
                    conn.execute(f"UPDATE {table} SET hit_count=hit_count+1,last_injected_at=max(last_injected_at,?) WHERE id IN ({ph})", (ts, *ids))

    def search_relevant_cases(
        self, umo: str, *, persona_id: str = "", sender_id: str = "", fts_query: str = "",
        min_confidence: float = 0.55, cooldown_s: float = 900.0, now: float | None = None, limit: int = 20,
    ) -> list[UtteranceFeedback]:
        if not umo:
            return []
        ref_now, lim = (time.time() if now is None else float(now)), max(1, min(int(limit), 100))
        where, params = _build_where(
            ["uf.status='active'", "uf.window_status='evaluated'", "(uf.human_verdict!='' OR uf.verdict!='')",
             "(uf.target_member_id='' OR NOT EXISTS (SELECT 1 FROM privacy_hides ph WHERE ph.umo=uf.umo AND ph.target_type='member' AND ph.target_id=uf.target_member_id))"],
            ((True, "uf.umo=?", umo), (True, "(uf.target_member_id='' OR uf.target_member_id=?)", sender_id), (True, "(uf.human_verified=1 OR uf.pinned=1 OR uf.confidence>=?)", float(min_confidence)),
             (bool(persona_id), "(uf.persona_id='' OR uf.persona_id=?)", persona_id),
             (cooldown_s > 0, "(uf.last_injected_at<=0 OR (?-uf.last_injected_at)>=?)", (ref_now, float(cooldown_s)))),
        )
        found: dict[int, tuple[UtteranceFeedback, bool]] = {}
        if fts_query.strip():
            try:
                for r in self.store.fetchall(
                    f"SELECT uf.* FROM utterance_feedback_fts JOIN utterance_feedback uf ON uf.id=utterance_feedback_fts.feedback_id WHERE utterance_feedback_fts MATCH ? AND {where} ORDER BY bm25(utterance_feedback_fts) ASC LIMIT ?",
                    (fts_query.strip(), *params, lim * 2),
                ):
                    fb = self._row_to_feedback(r)
                    found[fb.id] = (fb, True)
            except sqlite3.OperationalError:
                pass
        if len(found) < lim:
            for r in self.store.fetchall(f"SELECT uf.* FROM utterance_feedback uf WHERE {where} ORDER BY uf.pinned DESC, uf.effectiveness_score DESC, uf.replied_at DESC LIMIT ?", (*params, lim * 2)):
                fb = self._row_to_feedback(r)
                found.setdefault(fb.id, (fb, False))
        ordered = sorted(found.values(), key=lambda e: (int(e[0].pinned), int(bool(sender_id and e[0].target_member_id == sender_id)), int(e[1]), e[0].effectiveness_score, e[0].confidence, e[0].replied_at), reverse=True)
        return [fb for fb, _ in ordered[:lim]]

    def paginate_cases(
        self, umo: str = "", *, persona_id: str = "", verdict: str = "", is_cold_room: bool | None = None,
        window_status: str = "", pinned: bool | None = None, human_verified: bool | None = None,
        has_emoji: bool | None = None, query: str = "", limit: int = 30, offset: int = 0,
    ) -> dict[str, Any]:
        like = f"%{query}%"
        where, params = _build_where([], (
            (bool(umo), "umo=?", umo), (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id),
            (bool(verdict and verdict.strip().lower() != "all"), "CASE WHEN human_verdict!='' THEN human_verdict ELSE verdict END=?", verdict.strip().lower()),
            (is_cold_room is not None, "is_cold_room=?", int(bool(is_cold_room))),
            (bool(window_status and window_status.strip().lower() != "all"), "window_status=?", window_status.strip().lower()),
            (pinned is not None, "pinned=?", int(bool(pinned))), (human_verified is not None, "human_verified=?", int(bool(human_verified))),
            (has_emoji is True, "emoji_reactions_json!='[]'", None), (has_emoji is False, "emoji_reactions_json='[]'", None),
            (bool(query), "(trigger_text LIKE ? OR reply_text LIKE ? OR diagnosis LIKE ? OR suggested_rewrite LIKE ? OR human_rewrite LIKE ? OR target_member_name LIKE ? OR tags_json LIKE ?)", (like,) * 7),
        ))
        page = self.store.paginate("utterance_feedback", where=where, params=params, order_by="pinned DESC, replied_at DESC, id DESC", limit=max(1, min(int(limit), 200)), offset=max(0, int(offset)))
        page["items"] = [self._row_to_feedback(r).to_dict() for r in page["items"]]
        return page

    def manual_override(
        self, feedback_id: int, *, human_verdict: str | None = None, human_rewrite: str | None = None,
        human_note: str | None = None, pinned: bool | None = None, status: str | None = None, rl_excluded: bool | None = None,
        manual_layer: str | None = None, review: dict[str, Any] | None = None, config: dict[str, Any] | None = None,
    ) -> UtteranceFeedback | None:
        from ..services.feedback_lineage import FeedbackLineage
        from ..services.feedback_override import review_case
        from ..services.feedback_scoring import reconcile

        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            cur = self.get_feedback(feedback_id)
            if cur is None:
                return None
            sets, params = ["updated_at=?"], [time.time()]
            if human_rewrite is not None or human_verdict is not None or manual_layer is not None:
                updated = review_case(cur, human_verdict=human_verdict, human_rewrite=human_rewrite,
                                      manual_layer=manual_layer, review=review, config=config)
                if (cur.window_status == updated.window_status == "evaluated" and status != "disabled"
                        and FeedbackLineage(self.store).case(cur, allow_conflict=True)):
                    origin = updated.reward_breakdown.get("rating_origin")
                    if updated.human_verdict and origin and origin.get("window_status") == "evaluated":
                        updated.reward_breakdown["rating_origin"] = dict(origin, settled=True)
                    reconcile(self, cur, updated)
                sets.extend(["human_verdict=?", "human_rewrite=?", "human_verified=?", "window_status=?",
                             "reward=?", "confidence=?", "is_cold_room=?", "reward_breakdown_json=?",
                             "verdict=?", "signal_type=?", "emoji_reaction_bonus=?"])
                params.extend([updated.human_verdict, updated.human_rewrite, int(updated.human_verified),
                               updated.window_status, updated.reward, updated.confidence, int(updated.is_cold_room),
                               self.store.dumps_json(updated.reward_breakdown), updated.verdict, updated.signal_type,
                               updated.emoji_reaction_bonus])
                if human_rewrite is not None:
                    self._refresh_fts(conn, cur.id, _fts_text(cur.trigger_text, cur.reply_text, cur.context_summary,
                                      cur.diagnosis, cur.tags, updated.effective_rewrite, cur.target_member_name))
            for val, col, conv in (
                (human_note, "human_note=?", lambda x: str(x).strip()[:1000]),
                (pinned, "pinned=?", lambda x: int(bool(x))),
                (status, "status=?", lambda x: "disabled" if str(x).strip().lower() == "disabled" else "active"),
                (rl_excluded, "rl_excluded=?", lambda x: int(bool(x))),
            ):
                if val is not None:
                    sets.append(col)
                    params.append(conv(val))
            conn.execute(f"UPDATE utterance_feedback SET {','.join(sets)} WHERE id=?", (*params, cur.id))
            return self.get_feedback(cur.id)

    def delete_case(self, feedback_id: int) -> bool:
        with self.store.transaction() as conn:
            conn.execute("DELETE FROM utterance_feedback_fts WHERE feedback_id=?", (int(feedback_id),))
            conn.execute("DELETE FROM feedback_platform_msgs WHERE feedback_id=?", (int(feedback_id),))
            return bool(conn.execute("DELETE FROM utterance_feedback WHERE id=?", (int(feedback_id),)).rowcount)

    def list_undistilled_cases(self, umo: str, *, persona_id: str = "", limit: int = 30) -> list[UtteranceFeedback]:
        where, params = _build_where(["window_status='evaluated'", "distilled=0", "status='active'"], ((True, "umo=?", umo), (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id)))
        rows = self.store.fetchall(f"SELECT * FROM utterance_feedback WHERE {where} ORDER BY replied_at ASC, id ASC LIMIT ?", (*params, max(1, min(int(limit), 200))))
        return [self._row_to_feedback(r) for r in rows]

    def mark_cases_distilled(self, feedback_ids: list[int]) -> None:
        clean = _clean_ids(feedback_ids)
        if clean:
            ph = ",".join("?" for _ in clean)
            self.store.execute(f"UPDATE utterance_feedback SET distilled=1,updated_at=? WHERE id IN ({ph})", (time.time(), *clean))

    def upsert_lesson(self, lesson: ExpressionLesson, *, reason: str = "", actor: str | None = None) -> tuple[ExpressionLesson, dict[str, Any]]:
        now, dm = time.time(), self.store.dumps_json
        if actor is None and not reason and not lesson.source_feedback_ids:
            reason = "seed"
        actor = actor or "system"
        scope = "persona_global" if lesson.scope_type == "persona_global" else "group"
        umo, mid = ("", "") if scope == "persona_global" else (str(lesson.umo or ""), str(lesson.member_id or ""))
        status, conf, ex_j = str(lesson.status or "active").strip() or "active", max(0.0, min(1.0, float(lesson.confidence))), dm(lesson.examples)
        with self.store.transaction() as conn:
            existing = conn.execute("SELECT * FROM expression_lessons WHERE scope_type=? AND umo=? AND persona_id=? AND member_id=? AND lesson_key=?", (scope, umo, lesson.persona_id, mid, lesson.lesson_key)).fetchone()
            before: dict[str, Any] = {}
            if existing is not None:
                prev = self._row_to_lesson(dict(existing))
                before, new_rev = prev.to_dict(), prev.revision + 1
                src_ids = _clean_ids([*prev.source_feedback_ids, *lesson.source_feedback_ids])
                src_j = dm(src_ids)
                conn.execute("UPDATE expression_lessons SET kind=?,situation=?,guidance=?,examples_json=?,source_feedback_ids_json=?,confidence=?,revision=?,status=?,outcome_archived=0,updated_at=? WHERE id=?", (lesson.kind, lesson.situation, lesson.guidance, ex_j, src_j, conf, new_rev, status, now, prev.id))
                lesson.id, lesson.revision, lesson.created_at = prev.id, new_rev, prev.created_at
            else:
                src_ids = _clean_ids(lesson.source_feedback_ids)
                src_j = dm(src_ids)
                cur = conn.execute("INSERT INTO expression_lessons(scope_type,umo,persona_id,member_id,lesson_key,kind,situation,guidance,examples_json,source_feedback_ids_json,confidence,revision,status,effectiveness_score,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?)", (scope, umo, lesson.persona_id, mid, lesson.lesson_key, lesson.kind, lesson.situation, lesson.guidance, ex_j, src_j, conf, status, float(lesson.effectiveness_score or 0.5), now, now))
                lesson.id, lesson.revision, lesson.created_at = int(cur.lastrowid or 0), 1, now
            lesson.scope_type, lesson.umo, lesson.member_id, lesson.status, lesson.source_feedback_ids, lesson.updated_at = scope, umo, mid, status, src_ids, now
            feedback_revisions.snapshot(conn, lesson.id, reason, actor)
        return lesson, before

    def get_lesson(self, lesson_id: int) -> ExpressionLesson | None:
        row = self.store.fetchone("SELECT * FROM expression_lessons WHERE id = ?", (int(lesson_id),))
        return self._row_to_lesson(row) if row else None

    def _eligible(self, rows, umo, lineage=None, *, persona_id="", member_id=None, take=None, accept=None):
        from ..services.feedback_lineage import FeedbackLineage
        lineage = lineage or FeedbackLineage(self.store)
        selected = []
        for row in rows:
            if take is not None and len(selected) >= take:
                break
            if (lineage.lesson(row, umo, persona_id=persona_id, member_id=member_id)
                    and (accept is None or accept(self._row_to_lesson(row)))):
                selected.append(row)
        return selected

    def list_active_lessons(self, umo: str, *, persona_id: str = "", include_global: bool = True, member_id: str | None = None, lineage=None, take=None, accept=None) -> list[ExpressionLesson]:
        grp_w, params = _build_where(
            ["scope_type='group'", "(member_id='' OR NOT EXISTS (SELECT 1 FROM privacy_hides ph WHERE ph.umo=expression_lessons.umo AND ph.target_type='member' AND ph.target_id=expression_lessons.member_id))"],
            ((True, "umo=?", umo), (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id), (bool(member_id), "(member_id='' OR member_id=? OR id IN (SELECT lesson_id FROM feedback_lesson_guard WHERE universal_revision>0))", member_id)),
        )
        branch = f"({grp_w})"
        if include_global:
            if persona_id:
                branch = f"({branch} OR (scope_type='persona_global' AND umo='' AND (persona_id='' OR persona_id=?)))"
                params.append(persona_id)
            else:
                branch = f"({branch} OR (scope_type='persona_global' AND umo=''))"
        rows = self.store.fetchall(f"SELECT * FROM expression_lessons WHERE status='active' AND {branch} ORDER BY CASE WHEN scope_type='group' THEN 0 ELSE 1 END, CASE WHEN member_id!='' THEN 0 ELSE 1 END, effectiveness_score DESC, confidence DESC, updated_at DESC", params)
        return [self._row_to_lesson(row) for row in self._eligible(
            rows, umo, lineage, persona_id=persona_id, member_id=member_id, take=take, accept=accept)]

    def paginate_lessons(
        self, umo: str = "", *, persona_id: str = "", scope_type: str = "all", status: str = "all",
        query: str = "", limit: int = 50, offset: int = 0,
    ) -> dict[str, Any]:
        sc, like = str(scope_type or "all").strip().lower(), f"%{query}%"
        where, params = _build_where([], (
            (sc == "group", "scope_type='group'", None), (sc == "group" and bool(umo), "umo=?", umo),
            (sc == "persona_global", "scope_type='persona_global'", None),
            (sc not in ("group", "persona_global") and bool(umo), "((scope_type='group' AND umo=?) OR scope_type='persona_global')", umo),
            (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id),
            (bool(status and str(status).strip().lower() != "all"), "status=?", str(status).strip().lower()),
            (bool(query), "(lesson_key LIKE ? OR situation LIKE ? OR guidance LIKE ?)", (like, like, like)),
        ))
        page = self.store.paginate("expression_lessons", where=where, params=params, order_by="CASE WHEN scope_type='group' THEN 0 ELSE 1 END, effectiveness_score DESC, updated_at DESC, id DESC", limit=max(1, min(int(limit), 200)), offset=max(0, int(offset)))
        page["items"] = [self._row_to_lesson(r).to_dict() for r in page["items"]]
        return page

    def update_lesson(
        self, lesson_id: int, *, guidance: str | None = None, situation: str | None = None, kind: str | None = None,
        scope_type: str | None = None, umo: str | None = None, status: str | None = None, reason: str = "manual_edit", actor: str = "admin",
    ) -> ExpressionLesson | None:
        now = time.time()
        with self.store.transaction() as conn:
            row = conn.execute("SELECT * FROM expression_lessons WHERE id=?", (int(lesson_id),)).fetchone()
            if row is None:
                return None
            cur = self._row_to_lesson(dict(row))
            ns = cur.scope_type if scope_type is None else ("persona_global" if scope_type == "persona_global" else "group")
            if ns == "persona_global":
                nu, nm = "", ""
            else:
                nu = str(umo).strip() if (umo is not None and str(umo).strip()) else cur.umo
                if not nu:
                    raise ValueError("Changing scope_type to 'group' requires a non-empty 'umo'.")
                nm = cur.member_id
            if (ns, nu) != (cur.scope_type, cur.umo):
                from ..services.feedback_lineage import check_move

                check_move(self.store, cur, nu)
            conflict = conn.execute(
                "SELECT id FROM expression_lessons WHERE scope_type=? AND umo=? AND persona_id=? AND member_id=? AND lesson_key=? AND id!=?",
                (ns, nu, cur.persona_id, nm, cur.lesson_key, cur.id),
            ).fetchone()
            if conflict is not None:
                raise ValueError(f"A {ns} lesson with key '{cur.lesson_key}' already exists in this scope (id={int(conflict['id'])}).")
            nk, nsit, nguid = (cur.kind if kind is None else str(kind).strip()), (cur.situation if situation is None else str(situation).strip()[:500]), (cur.guidance if guidance is None else str(guidance).strip()[:1000])
            nst, changed = (cur.status if status is None else str(status).strip()), any(x is not None for x in (guidance, situation, kind, scope_type)) or (nu != cur.umo)
            nrev = cur.revision + 1 if changed else cur.revision
            conn.execute("UPDATE expression_lessons SET scope_type=?,umo=?,member_id=?,kind=?,situation=?,guidance=?,revision=?,status=?,outcome_archived=0,updated_at=? WHERE id=?", (ns, nu, nm, nk, nsit, nguid, nrev, nst, now, cur.id))
            if changed:
                feedback_revisions.snapshot(conn, cur.id, reason, actor)
            return self._row_to_lesson(dict(conn.execute("SELECT * FROM expression_lessons WHERE id=?", (cur.id,)).fetchone()))

    def rollback_lesson(self, lesson_id: int, *, target_revision: int | None = None, actor: str = "admin") -> ExpressionLesson | None:
        return feedback_revisions.restore(self.store, lesson_id, target_revision, actor)

    def list_lesson_revisions(self, lesson_id: int) -> list[dict[str, Any]]:
        return feedback_revisions.list_revisions(self.store, lesson_id)

    def enforce_avoid_lesson_cap(self, umo: str = "", *, persona_id: str = "", max_avoid: int = 6) -> int:
        cap, now, archived = max(1, int(max_avoid)), time.time(), 0
        with self.store.transaction() as conn:
            for sc, sc_umo in ([("group", umo), ("persona_global", "")] if umo else [("persona_global", "")]):
                rows = conn.execute("""SELECT l.id FROM expression_lessons l
                    JOIN expression_lesson_revisions r ON r.lesson_id=l.id AND r.revision=l.revision
                    WHERE l.status='active' AND l.kind='avoid' AND l.scope_type=? AND l.umo=? AND l.persona_id=?
                    AND r.actor='system' AND r.reason='feedback_distill'
                    AND NOT EXISTS (SELECT 1 FROM feedback_lesson_guard g WHERE g.lesson_id=l.id)
                    ORDER BY l.effectiveness_score DESC, l.confidence DESC, l.updated_at DESC, l.id DESC""",
                    (sc, sc_umo, persona_id)).fetchall()
                if excess := [int(r["id"]) for r in self._eligible(rows, sc_umo)[cap:]]:
                    archived += int(conn.execute(f"UPDATE expression_lessons SET status='archived',outcome_archived=0,updated_at=? WHERE id IN ({','.join('?' for _ in excess)})", (now, *excess)).rowcount or 0)
        return archived

    def delete_lesson(self, lesson_id: int) -> bool:
        return bool(self.store.execute("DELETE FROM expression_lessons WHERE id = ?", (int(lesson_id),)).rowcount)

    def get_stats(self, umo: str = "", *, persona_id: str = "", reviewed_only: bool = False) -> dict[str, Any]:
        """Keep the legacy candidate view for callers. The panel requests the reviewed export defaults."""
        from .feedback_stats import feedback_stats

        return feedback_stats(self.store, umo, persona_id, reviewed_only=reviewed_only)

    def query_rl_records(
        self, *, umo: str = "", persona_id: str = "", min_confidence: float = 0.55, include_cold_room: bool = True,
        human_verified_only: bool = False, human_signal_only: bool = False, since_ts: float = 0.0, until_ts: float = 0.0, limit: int = 5000,
    ) -> list[UtteranceFeedback]:
        rows = self._query_rl_rows(
            umo=umo, persona_id=persona_id, min_confidence=min_confidence, include_cold_room=include_cold_room,
            human_verified_only=human_verified_only, human_signal_only=human_signal_only, since_ts=since_ts,
            until_ts=until_ts, limit=limit,
        )
        return list(decode_visible(self.store, rows))

    def _query_rl_rows(
        self, *, umo: str = "", persona_id: str = "", min_confidence: float = 0.55, include_cold_room: bool = True,
        human_verified_only: bool = False, human_signal_only: bool = False, since_ts: float = 0.0, until_ts: float = 0.0, limit: int = 5000,
        ids_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Raw candidates for scan accounting. Verify their source graph before decoding or exporting."""
        where, params = _build_where(
            ["window_status='evaluated'", "rl_excluded=0", VISIBLE_TARGET],
            ((bool(umo), "umo=?", umo), (bool(persona_id), "(persona_id='' OR persona_id=?)", persona_id),
             (float(min_confidence) > 0, "(human_verified=1 OR confidence>=?)", float(min_confidence)),
             (not include_cold_room, "is_cold_room=0", None), (human_verified_only, "human_verified=1", None),
             (human_signal_only, "(human_verified=1 OR emoji_reactions_json!='[]')", None),
             (float(since_ts) > 0, "replied_at>=?", float(since_ts)), (float(until_ts) > 0, "replied_at<=?", float(until_ts))),
        )
        columns = "id" if ids_only else "*"
        return self.store.fetchall(
            f"SELECT {columns} FROM utterance_feedback WHERE {where} ORDER BY replied_at ASC, id ASC LIMIT ?",
            (*params, max(1, min(int(limit), 20000))),
        )
