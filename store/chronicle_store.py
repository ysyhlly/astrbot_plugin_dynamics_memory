"""Chronicle & instant privacy storage operating on the shared UnifiedMemoryStore."""

from __future__ import annotations

import time
from typing import Any

from ..models import BiographyResult, ChronicleEvent, ChronicleVolume, CultureEntry
from . import chronicle_sources, culture_reviews, event_reviews, privacy_state
from .memory_store import UnifiedMemoryStore

_VISIBLE_BIOGRAPHIES = """
    SELECT b.* FROM chronicle_biographies b LEFT JOIN privacy_meta p ON p.umo=b.umo
    WHERE b.privacy_revision=COALESCE(p.revision,0)
      AND NOT EXISTS (SELECT 1 FROM chronicle_exclusions x WHERE x.umo=b.umo AND x.member=b.member_id)
      AND NOT EXISTS (SELECT 1 FROM privacy_hides h WHERE h.umo=b.umo
                      AND h.target_type='member' AND h.target_id=b.member_id)
"""
_VISIBLE_VOLUMES = """
    SELECT v.* FROM chronicle_volumes v LEFT JOIN privacy_meta p ON p.umo=v.umo
    WHERE v.privacy_revision=COALESCE(p.revision,0)
"""


class ChronicleStore:
    """Repository facade over chronicle_* and privacy_* tables in UnifiedMemoryStore."""

    def __init__(self, store: UnifiedMemoryStore) -> None:
        self.store = store
        with store.transaction() as conn:
            culture_reviews.initialize_guard(conn)
            conn.execute("""CREATE TABLE IF NOT EXISTS chronicle_exclusions(
                umo TEXT NOT NULL, member TEXT NOT NULL, PRIMARY KEY(umo,member))""")

    def excluded(self, umo: str) -> set[str]:
        return {r["member"] for r in self.store.fetchall("SELECT member FROM chronicle_exclusions WHERE umo=?", (umo,))}

    def withheld(
        self, umo: str, authors: list[Any], evidence: list[int], exclusions: dict, *, expected: str | None = None,
    ) -> bool:
        if umo not in exclusions:
            exclusions[umo] = self.excluded(umo)
        if exclusions[umo].intersection(str(uid) for uid in authors):
            return True
        key = (umo, "contributors")
        if key not in exclusions:
            exclusions[key] = exclusions[umo] | self.hidden_ids(umo, "member")
        try:
            chronicle_sources.checked_digest(self, umo, evidence, blocked=exclusions[key], expected=expected)
        except ValueError:
            return True
        return False

    def biography_visible(self, umo, member, revision):
        return (revision == self.privacy_revision(umo) and member not in self.excluded(umo)
                and not self.is_hidden(umo, "member", member))

    # ---- Instant Privacy Hiding -------------------------------------------

    def privacy_revision(self, umo: str) -> int:
        row = self.store.fetchone("SELECT revision FROM privacy_meta WHERE umo = ?", (umo,))
        return int(row["revision"]) if row else 0

    def is_hidden(self, umo: str, target_type: str, target_id: str) -> bool:
        row = self.store.fetchone(
            "SELECT 1 AS ok FROM privacy_hides WHERE umo = ? AND target_type = ? AND target_id = ?",
            (umo, target_type, str(target_id)),
        )
        return row is not None

    def hidden_pairs(self, umo: str, target_type: str) -> set[tuple[str, str]]:
        if umo:
            rows = self.store.fetchall(
                "SELECT umo, target_id FROM privacy_hides WHERE umo = ? AND target_type = ?",
                (umo, target_type),
            )
        else:
            rows = self.store.fetchall(
                "SELECT umo, target_id FROM privacy_hides WHERE target_type = ?",
                (target_type,),
            )
        return {(str(r["umo"]), str(r["target_id"])) for r in rows}

    def hidden_ids(self, umo: str, target_type: str) -> set[str]:
        return {tid for _, tid in self.hidden_pairs(umo, target_type)}

    def list_privacy_hides(self, umo: str = "") -> list[dict[str, Any]]:
        if umo:
            return self.store.fetchall(
                "SELECT * FROM privacy_hides WHERE umo = ? ORDER BY created_at DESC", (umo,)
            )
        return self.store.fetchall("SELECT * FROM privacy_hides ORDER BY created_at DESC LIMIT 200")

    def hide_target(
        self,
        umo: str,
        target_type: str,
        target_id: str,
        *,
        actor: str = "admin",
        note: str = "",
    ) -> int:
        """Instantly hide a member, event, or culture item and invalidate cached chronicle artifacts."""
        if target_type not in {"member", "event", "culture"}:
            raise ValueError(f"Unsupported privacy target_type: {target_type}")
        now = time.time()
        tid = str(target_id)
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO privacy_hides(umo, target_type, target_id, actor, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (umo, target_type, tid, actor, note, now),
            )
            if target_type == "member":
                privacy_state.hide_member(conn, umo, tid)
            elif target_type == "event":
                event_reviews.hide(conn, umo, int(tid))
            elif target_type == "culture":
                culture_reviews.set_privacy(self, conn, umo, int(tid), hidden=True)
            new_rev = privacy_state.bump_revision(conn, umo)
            conn.execute("DELETE FROM chronicle_biographies WHERE umo = ? AND privacy_revision < ?", (umo, new_rev))
            conn.execute("DELETE FROM chronicle_volumes WHERE umo = ? AND privacy_revision < ?", (umo, new_rev))
        return new_rev

    def unhide_target(self, umo: str, target_type: str, target_id: str) -> int:
        tid = str(target_id)
        with self.store.transaction() as conn:
            removed = conn.execute(
                "DELETE FROM privacy_hides WHERE umo = ? AND target_type = ? AND target_id = ?",
                (umo, target_type, tid),
            )
            if not removed.rowcount:
                return self.privacy_revision(umo)
            if target_type == "member":
                privacy_state.restore_member(conn, umo, tid)
            elif target_type == "event":
                event_reviews.restore(self, conn, umo, int(tid))
            elif target_type == "culture":
                culture_reviews.set_privacy(self, conn, umo, int(tid), hidden=False)
            return privacy_state.bump_revision(conn, umo)

    # ---- Chronicle Events -------------------------------------------------

    def add_event(self, event: ChronicleEvent, *, expected_digest: str | None = None) -> ChronicleEvent:
        now = time.time()
        event.created_at = event.created_at or now
        event.event_at = event.event_at or now
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            digest = chronicle_sources.checked_digest(self, event.umo, event.evidence_ids, expected=expected_digest)
            cur = conn.execute(
                """
                INSERT INTO chronicle_events(
                    umo, kind, title, detail, importance, positive, risk, corroborated,
                    participants_json, evidence_ids_json, status, event_at, created_at, source_digest
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.umo,
                    event.kind,
                    event.title,
                    event.detail,
                    int(event.importance),
                    1 if event.positive else 0,
                    1 if event.risk else 0,
                    1 if event.corroborated else 0,
                    self.store.dumps_json(event.participants),
                    self.store.dumps_json([int(i) for i in event.evidence_ids]),
                    event.status,
                    float(event.event_at),
                    float(event.created_at),
                    digest,
                ),
            )
            event.id = int(cur.lastrowid or 0)
        return event

    def get_event(self, event_id: int) -> ChronicleEvent | None:
        row = self.store.fetchone("SELECT * FROM chronicle_events WHERE id = ?", (int(event_id),))
        return self._row_to_event(row) if row else None

    def set_event_status(self, event_id: int, status: str) -> None:
        self.update_event(event_id, status=status)

    def update_event(self, event_id: int, **fields: Any) -> ChronicleEvent | None:
        allowed = {"kind", "title", "detail", "importance", "positive", "risk", "corroborated", "status"}
        sets: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            if k in {"positive", "risk", "corroborated"}:
                if isinstance(v, str):
                    v = 1 if v.strip().lower() in {"1", "true", "yes", "on"} else 0
                else:
                    v = 1 if v else 0
            elif k == "importance":
                try:
                    v = max(1, min(3, int(v)))
                except (TypeError, ValueError):
                    continue
            sets.append(f"{k} = ?")
            params.append(v)
        if not sets:
            return self.get_event(event_id)
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM chronicle_events WHERE id=?", (int(event_id),)).fetchone()
            if not row:
                return None
            if row["status"] == "hidden" or self.is_hidden(row["umo"], "event", str(event_id)):
                raise ValueError("Event hidden.")
            if fields.get("status") == "admitted" and not event_reviews.visible_sources(self, row):
                raise ValueError("Event evidence unavailable.")
            params.append(int(event_id))
            conn.execute(f"UPDATE chronicle_events SET {', '.join(sets)} WHERE id = ?", params)
            if row["status"] == "admitted" and fields.get("status") not in (None, "admitted"):
                privacy_state.bump_revision(conn, row["umo"])
            return self.get_event(event_id)

    def delete_event(self, event_id: int) -> bool:
        return bool(self.store.execute("DELETE FROM chronicle_events WHERE id = ?", (int(event_id),)).rowcount)

    def list_events(
        self,
        umo: str = "",
        *,
        status: str = "admitted",
        member_id: str = "",
        since: float = 0.0,
        limit: int = 100,
    ) -> list[ChronicleEvent]:
        clauses: list[str] = ["status != 'hidden'"]
        params: list[Any] = []
        if umo:
            clauses.append("umo = ?")
            params.append(umo)
        if status and str(status).strip().lower() != "all":
            clauses.append("status = ?")
            params.append(str(status).strip())
        if since > 0:
            clauses.append("event_at >= ?")
            params.append(float(since))
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        cap = max(1, int(limit))
        excluded: dict = {}
        out: list[ChronicleEvent] = []
        sql = f"SELECT * FROM chronicle_events {where}ORDER BY event_at DESC, id DESC"
        with self.store.transaction() as db:
            hidden_events = self.hidden_pairs(umo, "event")
            hidden_members = self.hidden_pairs(umo, "member")
            for r in db.execute(sql, params):
                try:
                    ev = self._row_to_event(r)
                except ValueError:
                    continue
                if (ev.umo, str(ev.id)) in hidden_events:
                    continue
                raw_parts = [p for p in ev.participants if isinstance(p, dict)]
                if self.withheld(ev.umo, [p.get("uid") for p in raw_parts], ev.evidence_ids, excluded,
                                 expected=r["source_digest"]):
                    continue
                had_participants = bool(raw_parts)
                ev.participants = [p for p in raw_parts if (ev.umo, str(p.get("uid", ""))) not in hidden_members]
                if had_participants and not ev.participants:
                    continue
                if member_id and not any(str(p.get("uid", "")) == member_id for p in ev.participants):
                    continue
                out.append(ev)
                if len(out) >= cap:
                    break
        return out

    # ---- Group Culture / Memes --------------------------------------------

    def upsert_culture(self, entry: CultureEntry) -> CultureEntry:
        return culture_reviews.upsert(self, entry)

    def set_culture_status(self, culture_id: int, status: str) -> None:
        self.update_culture(culture_id, status=status)

    def get_culture(self, culture_id: int) -> CultureEntry | None:
        row = self.store.fetchone("SELECT * FROM chronicle_culture WHERE id = ?", (int(culture_id),))
        return self._row_to_culture(row) if row else None

    def update_culture(self, culture_id: int, **fields: Any) -> CultureEntry | None:
        sets: list[str] = ["updated_at = ?"]
        params: list[Any] = [time.time()]
        for k in ("name", "kind", "meaning", "usage", "status"):
            if fields.get(k) is not None:
                sets.append(f"{k} = ?")
                params.append(str(fields[k]).strip())
        if fields.get("aliases") is not None:
            raw_aliases = fields["aliases"]
            if not isinstance(raw_aliases, (list, tuple)):
                raise ValueError("'aliases' must be a list of strings.")
            sets.append("aliases_json = ?")
            params.append(self.store.dumps_json([str(a).strip() for a in raw_aliases if str(a or "").strip()][:10]))
        if fields.get("subjects") is not None:
            raw_subjects = fields["subjects"]
            if not isinstance(raw_subjects, (list, tuple)):
                raise ValueError("'subjects' must be a list of strings.")
            sets.append("subjects_json = ?")
            params.append(self.store.dumps_json([str(s).strip() for s in raw_subjects if str(s or "").strip()][:20]))
        if fields.get("risk") is not None:
            raw_risk = fields["risk"]
            risk_int = (1 if raw_risk.strip().lower() in {"1", "true", "yes", "on"} else 0) if isinstance(raw_risk, str) else (1 if raw_risk else 0)
            sets.append("risk = ?")
            params.append(risk_int)
        params.append(int(culture_id))
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            current = self.get_culture(culture_id)
            if current is None:
                return None
            if current.status == "hidden" or self.is_hidden(current.umo, "culture", str(current.id)):
                raise ValueError("Culture target hidden.")
            if fields.get("status") is not None and str(fields["status"]).strip() == "approved":
                if current.status != "approved" and conn.execute(
                    "SELECT 1 FROM review_queue WHERE kind='chronicle_culture' AND umo=? AND target_id=? "
                    "AND status='pending' LIMIT 1", (current.umo, str(current.id)),
                ).fetchone():
                    raise ValueError("Approve a specific culture review snapshot.")
                culture_reviews.check_sources(self, current)
            conn.execute(f"UPDATE chronicle_culture SET {', '.join(sets)} WHERE id = ?", params)
            return self.get_culture(culture_id)

    def delete_culture(self, culture_id: int) -> bool:
        return bool(self.store.execute("DELETE FROM chronicle_culture WHERE id = ?", (int(culture_id),)).rowcount)

    def list_culture(
        self, umo: str = "", *, status: str = "approved", kind: str = "", limit: int = 100, query: str = ""
    ) -> list[CultureEntry]:
        needle = str(query or "").strip().casefold()
        clauses = [
            "c.status != 'hidden'",
            "NOT EXISTS (SELECT 1 FROM privacy_hides h WHERE h.umo=c.umo AND h.target_type='culture' "
            "AND h.target_id=CAST(c.id AS TEXT))",
            f"(c.status != 'approved' OR c.id NOT IN ({culture_reviews.LEGACY_IDS}))",
        ]
        params: list[Any] = []
        if umo:
            clauses.append("c.umo = ?")
            params.append(umo)
        if status and str(status).strip().lower() != "all":
            clauses.append("c.status = ?")
            params.append(str(status).strip())
        if kind:
            clauses.append("c.kind = ?")
            params.append(kind)
        sql = f"""SELECT c.*, g.source_digest FROM chronicle_culture c
                  LEFT JOIN chronicle_culture_guard g ON g.culture_id=c.id
                  WHERE {' AND '.join(clauses)} ORDER BY c.updated_at DESC, c.id DESC"""
        excluded: dict = {}
        out: list[CultureEntry] = []
        cap = max(1, int(limit))
        with self.store.transaction() as conn:
            hidden_members = self.hidden_pairs(umo, "member")
            for row in conn.execute(sql, params):
                aliases = self.store.loads_json(row["aliases_json"], [])
                aliases = [a for a in aliases if isinstance(a, str)] if isinstance(aliases, list) else []
                if needle and not any(needle in field.casefold() for field in (row["name"], row["meaning"], *aliases)):
                    continue
                try:
                    item = self._row_to_culture(dict(row))
                except ValueError:
                    continue
                if self.withheld(item.umo, item.subjects, item.evidence_ids, excluded, expected=row["source_digest"]):
                    continue
                item.aliases = aliases
                item.subjects = [s for s in item.subjects if (item.umo, str(s)) not in hidden_members]
                out.append(item)
                if len(out) >= cap:
                    break
        return out

    # ---- Biographies & Volumes --------------------------------------------

    def save_biography(self, bio: BiographyResult) -> None:
        self._write_biography(bio)

    def edit_biography(
        self, bio: BiographyResult, *, biography_id: int | None = None,
        original_style: str = "", updated_at: float | None = None,
    ) -> dict[str, Any]:
        return self._write_biography(bio, manual=True, biography_id=biography_id,
                                     original_style=original_style, updated_at=updated_at)

    def _write_biography(
        self, bio: BiographyResult, *, manual: bool = False, biography_id: int | None = None,
        original_style: str = "", updated_at: float | None = None,
    ) -> dict[str, Any]:
        key = (bio.umo, bio.member_id)
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            if not self.biography_visible(*key, bio.privacy_revision):
                raise ValueError("成员可见性已变更，请重新生成。")
            # Compilation intentionally refreshes the requested style. Editors must
            # bind their original row before changing a style or writing any text.
            rows = conn.execute(
                "SELECT * FROM chronicle_biographies WHERE umo=? AND member_id=?", key,
            ).fetchall()
            target = next((r for r in rows if r["style"] == bio.style), None)
            if biography_id is not None or original_style:
                current = next((r for r in rows if (r["id"] == biography_id if biography_id is not None
                                                     else r["style"] == original_style)), None)
                if (not current or (original_style and current["style"] != original_style)
                        or (updated_at is not None and updated_at != current["updated_at"])
                        or current["privacy_revision"] != bio.privacy_revision):
                    raise ValueError("原传记已变化或不可见，请刷新后重新编辑。")
                if target and target["id"] != current["id"]:
                    raise ValueError("目标文风已有独立传记，请打开该版本单独编辑。")
                target = current
            elif manual and target:
                # Legacy clients identify a single document by its natural key only.
                if len(rows) > 1 or updated_at is not None or target["privacy_revision"] != bio.privacy_revision:
                    raise ValueError("请刷新并指定原传记和文风后再编辑。")
            values = (bio.member_name, bio.tier, int(bio.points), int(bio.event_count), float(bio.span_days),
                      bio.style, bio.content, int(bio.privacy_revision), time.time())
            if target:
                conn.execute("""
                    UPDATE chronicle_biographies SET member_name=?, tier=?, points=?, event_count=?, span_days=?,
                        style=?, content=?, privacy_revision=?, updated_at=? WHERE id=? AND umo=? AND member_id=?
                """, (*values, target["id"], *key))
                tid = target["id"]
            else:
                cur = conn.execute("""
                    INSERT INTO chronicle_biographies(umo,member_id,member_name,tier,points,event_count,
                        span_days,style,content,privacy_revision,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """, (*key, *values))
                tid = cur.lastrowid
            return dict(conn.execute("SELECT * FROM chronicle_biographies WHERE id=?", (tid,)).fetchone())

    def get_cached_biography(self, umo: str, member_id: str, style: str, privacy_rev: int) -> BiographyResult | None:
        row = self.store.fetchone(
            _VISIBLE_BIOGRAPHIES + "AND b.umo=? AND b.member_id=? AND b.style=? AND b.privacy_revision=?",
            (umo, member_id, style, int(privacy_rev)),
        )
        if not row:
            return None
        return BiographyResult(
            umo=str(row["umo"]),
            member_id=str(row["member_id"]),
            member_name=str(row["member_name"]),
            tier=str(row["tier"]),
            points=int(row["points"]),
            event_count=int(row["event_count"]),
            span_days=float(row["span_days"]),
            style=str(row["style"]),
            content=str(row["content"]),
            hidden=False,
            privacy_revision=int(row["privacy_revision"]),
        )

    def list_biographies(self, umo: str = "") -> list[dict[str, Any]]:
        return self.store.fetchall(
            _VISIBLE_BIOGRAPHIES
            + ("AND b.umo=? ORDER BY points DESC,b.updated_at DESC" if umo else "ORDER BY b.updated_at DESC LIMIT 100"),
            (umo,) if umo else (),
        )

    def save_volume(self, vol: ChronicleVolume) -> ChronicleVolume:
        with self.store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            if vol.privacy_revision != self.privacy_revision(vol.umo):
                raise ValueError("群史可见性已变更，请重新生成。")
            if vol.volume_no <= 0:
                row = conn.execute("SELECT COALESCE(MAX(volume_no), 0) AS mx FROM chronicle_volumes WHERE umo = ?", (vol.umo,)).fetchone()
                vol.volume_no = int(row["mx"]) + 1
            cur = conn.execute(
                """
                INSERT INTO chronicle_volumes(
                    umo, volume_no, title, period_start, period_end, style,
                    content, event_ids_json, privacy_revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vol.umo, vol.volume_no, vol.title, float(vol.period_start), float(vol.period_end),
                    vol.style, vol.content, self.store.dumps_json([int(i) for i in vol.event_ids]),
                    int(vol.privacy_revision), float(vol.created_at),
                ),
            )
            vol.id = int(cur.lastrowid or 0)
        return vol

    def get_volume(self, volume_id: int) -> ChronicleVolume | None:
        row = self.store.fetchone(_VISIBLE_VOLUMES + "AND v.id=?", (int(volume_id),))
        return self._row_to_volume(row) if row else None

    def update_volume(
        self, volume_id: int, *, title: str | None = None, content: str | None = None, style: str | None = None
    ) -> ChronicleVolume | None:
        sets: list[str] = []
        params: list[Any] = []
        if title is not None:
            sets.append("title = ?")
            params.append(title.strip()[:120])
        if content is not None:
            sets.append("content = ?")
            params.append(content)
        if style is not None:
            sets.append("style = ?")
            params.append(style.strip())
        if sets:
            params.append(int(volume_id))
            self.store.execute(f"UPDATE chronicle_volumes SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_volume(volume_id)

    def delete_volume(self, volume_id: int) -> bool:
        return bool(self.store.execute("DELETE FROM chronicle_volumes WHERE id = ?", (int(volume_id),)).rowcount)

    def list_volumes(self, umo: str = "", *, limit: int = 20) -> list[ChronicleVolume]:
        cap = max(1, int(limit))
        rows = self.store.fetchall(
            _VISIBLE_VOLUMES + ("AND v.umo=? ORDER BY v.volume_no DESC LIMIT ?" if umo
                                else "ORDER BY v.created_at DESC, v.volume_no DESC LIMIT ?"),
            (umo, cap) if umo else (cap,),
        )
        return [self._row_to_volume(r) for r in rows]

    # ---- Decoders ---------------------------------------------------------

    def _row_to_event(self, row: dict[str, Any]) -> ChronicleEvent:
        return ChronicleEvent(
            id=int(row["id"]),
            umo=str(row["umo"]),
            kind=str(row["kind"]),
            title=str(row["title"]),
            detail=str(row["detail"]),
            importance=int(row["importance"]),
            positive=bool(row["positive"]),
            risk=bool(row["risk"]),
            corroborated=bool(row["corroborated"]),
            participants=self.store.loads_json(row["participants_json"], []),
            evidence_ids=chronicle_sources.citations(self.store.loads_json(row["evidence_ids_json"])),
            status=str(row["status"]),
            event_at=float(row["event_at"]),
            created_at=float(row["created_at"]),
        )

    def _row_to_culture(self, row: dict[str, Any]) -> CultureEntry:
        return CultureEntry(
            id=int(row["id"]),
            umo=str(row["umo"]),
            name=str(row["name"]),
            kind=str(row["kind"]),
            meaning=str(row["meaning"]),
            usage=str(row["usage"]),
            aliases=self.store.loads_json(row["aliases_json"], []),
            origin=self.store.loads_json(row["origin_json"], None),
            timeline=self.store.loads_json(row["timeline_json"], []),
            subjects=self.store.loads_json(row["subjects_json"], []),
            evidence_ids=chronicle_sources.citations(self.store.loads_json(row["evidence_ids_json"])),
            independent_count=int(row["independent_count"]),
            risk=bool(row["risk"]),
            status=str(row["status"]),
            updated_at=float(row["updated_at"]),
        )

    def _row_to_volume(self, row: dict[str, Any]) -> ChronicleVolume:
        return ChronicleVolume(
            id=int(row["id"]),
            umo=str(row["umo"]),
            volume_no=int(row["volume_no"]),
            title=str(row["title"]),
            period_start=float(row["period_start"]),
            period_end=float(row["period_end"]),
            style=str(row["style"]),
            content=str(row["content"]),
            event_ids=[int(i) for i in self.store.loads_json(row["event_ids_json"], [])],
            privacy_revision=int(row["privacy_revision"]),
            created_at=float(row["created_at"]),
        )
