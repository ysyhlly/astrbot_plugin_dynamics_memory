"""Social relations & member intimacy repository operating on UnifiedMemoryStore."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .memory_store import UnifiedMemoryStore


def _intimacy_level(score: float, active_days: int) -> str:
    if score >= 200.0 or active_days >= 20:
        return "挚友"
    if score >= 60.0 or active_days >= 7:
        return "熟络"
    if score >= 15.0:
        return "常互动"
    return "初识"


def _relation_tone(friendly: float, hostile: float) -> str:
    if friendly > hostile * 1.5 and friendly >= 0.5:
        return "友好"
    if hostile > friendly * 1.5 and hostile >= 0.5:
        return "互怼"
    return "中性"


_FRIENDLY_CUES = ("谢谢", "感谢", "厉害", "牛", "点赞", "贴贴", "爱你", "辛苦", "太强", "好评", "支持", "开心", "赞")
_HOSTILE_CUES = ("菜", "滚", "爬", "离谱", "怼", "欠揍", "笨", "闭嘴", "气死", "胡说", "差评", "拉倒")


def _tone_deltas(text: str) -> tuple[float, float]:
    s = str(text or "")
    if not s:
        return 0.0, 0.0
    fr = 0.6 if any(w in s for w in _FRIENDLY_CUES) else 0.0
    ho = 0.6 if any(w in s for w in _HOSTILE_CUES) else 0.0
    return fr, ho


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    sa, sb = str(a).strip(), str(b).strip()
    return (sa, sb) if sa <= sb else (sb, sa)


class RelationStore:
    """Tracks member activity and pairwise group social relations on UnifiedMemoryStore."""

    def __init__(self, store: UnifiedMemoryStore) -> None:
        self.store = store
        self._last_speaker: dict[str, tuple[str, float]] = {}

    def upsert_member(
        self, umo: str, member_id: str, member_name: str = "", *, message_count: int = 1, last_seen: float | None = None
    ) -> None:
        ts = time.time() if last_seen is None else float(last_seen)
        self.store.execute(
            """
            INSERT INTO social_members(umo, member_id, member_name, message_count, last_seen)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(umo, member_id) DO UPDATE SET
                member_name = CASE WHEN excluded.member_name != '' THEN excluded.member_name ELSE social_members.member_name END,
                message_count = MAX(social_members.message_count, excluded.message_count),
                last_seen = MAX(social_members.last_seen, excluded.last_seen)
            """,
            (umo, str(member_id), str(member_name or "")[:80], max(0, int(message_count)), ts),
        )

    def upsert_relation(
        self,
        umo: str,
        member_a: str,
        member_b: str,
        *,
        score: float | None = None,
        hits: int | None = None,
        friendly_score: float | None = None,
        hostile_score: float | None = None,
        directed_hits: int | None = None,
        reply_hits: int | None = None,
        at_hits: int | None = None,
        active_days: int | None = None,
        reasons: str | None = None,
        last_ts: float | None = None,
        update_only: bool = False,
    ) -> dict[str, Any]:
        pa, pb = _canonical_pair(member_a, member_b)
        if not umo.strip() or not pa or not pb or pa == pb:
            raise ValueError("Select a conversation and two distinct members.")
        key = (umo, pa, pb)
        # Write only supplied fields. A note edit cannot round scores or undo
        # interactions that arrived after the editor loaded the original row.
        changes = {
            "score": score, "hits": hits, "friendly_score": friendly_score, "hostile_score": hostile_score,
            "directed_hits": directed_hits, "reply_hits": reply_hits, "at_hits": at_hits, "active_days": active_days,
            "reasons": str(reasons)[:240] if reasons is not None else None, "last_ts": last_ts,
        }
        fields = [k for k, v in changes.items() if v is not None]
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            if conn.execute(
                "SELECT 1 FROM privacy_hides WHERE umo=? AND target_type='member' AND target_id IN (?,?)", key,
            ).fetchone():
                raise ValueError("成员已隐藏，无法修改关系。")
            if not update_only:
                conn.execute("""
                    INSERT INTO social_relations(umo,member_a,member_b,last_ts) VALUES(?,?,?,?)
                    ON CONFLICT(umo,member_a,member_b) DO NOTHING
                """, (*key, time.time()))
            if fields:
                assignments = ", ".join(f"{field}=?" for field in fields)
                conn.execute(
                    f"UPDATE social_relations SET {assignments} WHERE umo=? AND member_a=? AND member_b=?",
                    (*(changes[k] for k in fields), *key),
                )
            row = conn.execute(
                "SELECT * FROM social_relations WHERE umo=? AND member_a=? AND member_b=?", key,
            ).fetchone()
            if row is None:
                raise ValueError("该会话的关系记录已不存在，请刷新后重试。")
            return self._format_row(dict(row), self._load_name_map(umo))

    def record_turn_interaction(
        self,
        umo: str,
        sender_id: str,
        sender_name: str,
        timestamp: float,
        *,
        text: str = "",
        adjacency_window_s: float = 90.0,
        adjacency_weight: float = 1.5,
        reply_to_id: str = "",
        reply_weight: float = 8.0,
        mentioned_ids: list[str] | None = None,
        at_weight: float = 5.0,
    ) -> None:
        """Incrementally update social_members and pairwise social_relations on a live turn."""
        if not umo or not sender_id:
            return
        now_ts = float(timestamp or time.time())
        fr_delta, ho_delta = _tone_deltas(text)
        with self.store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO social_members(umo, member_id, member_name, message_count, last_seen)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(umo, member_id) DO UPDATE SET
                    member_name = CASE WHEN excluded.member_name != '' THEN excluded.member_name ELSE social_members.member_name END,
                    message_count = social_members.message_count + 1,
                    last_seen = MAX(social_members.last_seen, excluded.last_seen)
                """,
                (umo, sender_id, str(sender_name or "")[:80], now_ts),
            )

            updates: list[tuple[str, float, int, int, int, str]] = []
            prev = self._last_speaker.get(umo)
            if prev and prev[0] != sender_id and 0 <= (now_ts - prev[1]) <= max(1.0, float(adjacency_window_s)):
                updates.append((prev[0], float(adjacency_weight), 0, 0, 0, "邻接"))
            if reply_to_id and reply_to_id != sender_id:
                updates.append((reply_to_id, float(reply_weight), 1, 1, 0, "回复"))
            for mid in (mentioned_ids or []):
                if mid and mid != sender_id:
                    updates.append((str(mid), float(at_weight), 1, 0, 1, "@"))

            for target, delta, d_hit, r_hit, a_hit, reason in updates:
                pa, pb = _canonical_pair(sender_id, target)
                row = conn.execute(
                    "SELECT score, hits, directed_hits, reply_hits, at_hits, active_days, reasons, last_ts "
                    "FROM social_relations WHERE umo = ? AND member_a = ? AND member_b = ?",
                    (umo, pa, pb),
                ).fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO social_relations(
                            umo, member_a, member_b, score, hits, friendly_score, hostile_score,
                            directed_hits, reply_hits, at_hits, active_days, reasons, last_ts
                        ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (umo, pa, pb, delta, fr_delta, ho_delta, d_hit, r_hit, a_hit, reason, now_ts),
                    )
                else:
                    old_day = int(float(row["last_ts"]) // 86400)
                    new_day = int(now_ts // 86400)
                    add_day = 1 if new_day > old_day else 0
                    reason_parts = [p for p in str(row["reasons"] or "").split("、") if p]
                    if reason and reason not in reason_parts:
                        reason_parts.append(reason)
                    conn.execute(
                        """
                        UPDATE social_relations
                        SET score = score + ?, hits = hits + 1,
                            friendly_score = friendly_score + ?, hostile_score = hostile_score + ?,
                            directed_hits = directed_hits + ?,
                            reply_hits = reply_hits + ?, at_hits = at_hits + ?,
                            active_days = active_days + ?, reasons = ?, last_ts = MAX(last_ts, ?)
                        WHERE umo = ? AND member_a = ? AND member_b = ?
                        """,
                        (
                            delta, fr_delta, ho_delta, d_hit, r_hit, a_hit,
                            add_day, "、".join(reason_parts[:6]), now_ts, umo, pa, pb,
                        ),
                    )
        self._last_speaker[umo] = (sender_id, now_ts)

    def paginate_relations(
        self,
        umo: str = "",
        *,
        member_id: str = "",
        member_a: str = "",
        member_b: str = "",
        query: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        lim = max(1, min(int(limit), 200))
        off = max(0, int(offset))
        hide_sql = "SELECT umo, target_id FROM privacy_hides WHERE target_type = 'member'" + (" AND umo = ?" if umo else "")
        hides = {(str(r["umo"]), str(r["target_id"])) for r in self.store.fetchall(hide_sql, (umo,) if umo else ())}

        name_map = self._load_name_map(umo)
        clauses: list[str] = []
        params: list[Any] = []
        if umo:
            clauses.append("umo = ?")
            params.append(umo)
        if member_id:
            clauses.append("(member_a = ? OR member_b = ?)")
            params.extend([member_id, member_id])
        if member_a or member_b:
            pa, pb = _canonical_pair(member_a, member_b)
            if not umo or not pa or not pb or pa == pb:
                raise ValueError("查询指定关系需要选择会话和两位成员。")
            clauses.append("member_a = ? AND member_b = ?")
            params.extend((pa, pb))
        if query:
            q_low = query.casefold()
            matched_ids = [uid for (u, uid), nm in name_map.items() if (not umo or u == umo) and q_low in nm.casefold()]
            if matched_ids:
                ph = ",".join("?" for _ in matched_ids[:50])
                clauses.append(
                    f"(member_a LIKE ? OR member_b LIKE ? OR reasons LIKE ? OR member_a IN ({ph}) OR member_b IN ({ph}))"
                )
                like = f"%{query}%"
                params.extend([like, like, like, *matched_ids[:50], *matched_ids[:50]])
            else:
                clauses.append("(member_a LIKE ? OR member_b LIKE ? OR reasons LIKE ?)")
                like = f"%{query}%"
                params.extend([like, like, like])

        clauses.append(
            "NOT EXISTS (SELECT 1 FROM privacy_hides ph "
            "WHERE ph.umo = social_relations.umo AND ph.target_type = 'member' "
            "AND (ph.target_id = social_relations.member_a OR ph.target_id = social_relations.member_b))"
        )
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        total_row = self.store.fetchone(f"SELECT COUNT(*) AS cnt FROM social_relations {where}", params)
        total = int(total_row["cnt"]) if total_row else 0
        rows = self.store.fetchall(
            f"SELECT * FROM social_relations {where}ORDER BY score DESC, hits DESC LIMIT ? OFFSET ?",
            (*params, lim, off),
        )
        items = [self._format_row(r, name_map) for r in rows]

        top_where = "WHERE umo = ? " if umo else ""
        top_rows = self.store.fetchall(
            f"SELECT umo, member_id, member_name, message_count, last_seen FROM social_members {top_where}ORDER BY message_count DESC LIMIT 12",
            (umo,) if umo else (),
        )
        top_members = [
            {
                "umo": str(r["umo"]),
                "member_id": str(r["member_id"]),
                "member_name": str(r["member_name"] or r["member_id"]),
                "message_count": int(r["message_count"]),
                "last_seen": float(r["last_seen"] or 0.0),
            }
            for r in top_rows
            if (str(r["umo"]), str(r["member_id"])) not in hides
        ]
        return {"items": items, "total": total, "limit": lim, "offset": off, "top_members": top_members}

    def _load_name_map(self, umo: str = "") -> dict[tuple[str, str], str]:
        where = "WHERE umo = ?" if umo else ""
        params = (umo,) if umo else ()
        names: dict[tuple[str, str], str] = {}
        for r in self.store.fetchall(f"SELECT umo, member_id, member_name FROM social_members {where}", params):
            if r["member_name"]:
                names[(str(r["umo"]), str(r["member_id"]))] = str(r["member_name"])
        for r in self.store.fetchall(
            "SELECT umo, sender_id, sender_name FROM evidence WHERE hidden=0 "
            + ("AND umo=? " if umo else "") + "ORDER BY timestamp DESC, id DESC LIMIT 2000",
            params,
        ):
            key = (str(r["umo"]), str(r["sender_id"]))
            if key not in names and r["sender_name"]:
                names[key] = str(r["sender_name"])
        return names

    def _format_row(self, r: dict[str, Any], name_map: dict[tuple[str, str], str]) -> dict[str, Any]:
        u, a, b = str(r["umo"]), str(r["member_a"]), str(r["member_b"])
        score = round(float(r["score"]), 2)
        friendly = round(float(r["friendly_score"]), 2)
        hostile = round(float(r["hostile_score"]), 2)
        days = int(r["active_days"])
        return {
            "umo": u,
            "member_a": a,
            "member_a_name": name_map.get((u, a), a),
            "member_b": b,
            "member_b_name": name_map.get((u, b), b),
            "score": score,
            "hits": int(r["hits"]),
            "friendly_score": friendly,
            "hostile_score": hostile,
            "directed_hits": int(r["directed_hits"]),
            "reply_hits": int(r["reply_hits"]),
            "at_hits": int(r["at_hits"]),
            "active_days": days,
            "reasons": str(r["reasons"] or ""),
            "intimacy_level": _intimacy_level(score, days),
            "tone": _relation_tone(friendly, hostile),
            "last_ts": float(r["last_ts"] or 0.0),
        }
