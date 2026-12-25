"""Preference-specific chronicle exclusions, independent from administrator privacy hides."""
from __future__ import annotations

import time

from .command_helpers import normalize_persona_id
from .preference_access import _sdk, contributors


def bind(rt):
    def change(umo, member, allowed):
        with rt.store.transaction() as db:
            if allowed:
                changed = db.execute("DELETE FROM chronicle_exclusions WHERE umo=? AND member=?", (umo, member))
            else:
                changed = db.execute("INSERT OR IGNORE INTO chronicle_exclusions(umo,member) VALUES(?,?)", (umo, member))
            if changed.rowcount:
                db.execute("""INSERT INTO privacy_meta(umo,revision,updated_at) VALUES(?,1,?)
                    ON CONFLICT(umo) DO UPDATE SET revision=revision+1,updated_at=excluded.updated_at""", (umo, time.time()))
        rt._recent_injected_memories.pop(umo, None)

    def summary(umo, member, persona):
        persona = normalize_persona_id(persona, rt.config)
        if not rt._is_umo_allowed(umo, sender_id=member) or rt.chronicle_store.is_hidden(umo, "member", member):
            return "当前会话的记忆不可见。"
        rows = rt.store.fetchall(
            """SELECT m.id, m.content, m.evidence_ids_json FROM memories m WHERE m.umo=? AND m.persona_id=? AND m.status='active'
              AND json_valid(m.evidence_ids_json) AND json_array_length(m.evidence_ids_json)>0
              AND NOT EXISTS (SELECT 1 FROM json_each(m.evidence_ids_json) j
              LEFT JOIN evidence e ON e.id=j.value AND e.umo=m.umo AND e.persona_id=m.persona_id
              WHERE e.id IS NULL OR e.sender_id<>? OR e.hidden<>0 OR e.role<>'user')
              ORDER BY m.id DESC LIMIT 6""", (umo, persona, member)
        )
        def sole_source(row):
            ids = rt.store.loads_json(row["evidence_ids_json"], [])
            turns = rt.store.get_evidence_by_ids(umo, ids)
            return bool(turns) and all(
                isinstance(t.metadata, dict) and contributors(t.sender_id, t.metadata) == {member}
                and not t.metadata.get("no_learning") for t in turns
            )

        rows = [r for r in rows if sole_source(r)]
        if not rows:
            return "本会话暂无仅由你提供证据的可见记忆。"
        parts = umo.split(":")
        private = (len(parts) == 3 and parts[1].casefold() == "friendmessage" and parts[2] == member)
        if not private and umo != f"private:{member}":
            return "本群可见的本人来源记忆编号为 " + "、".join(f"#{r['id']}" for r in rows) + "。为保护隐私不在群里复述，可用 /隐私隐藏。"
        return "本次私聊最近的本人来源记忆\n" + "\n".join(
            f"#{r['id']} " + " ".join(r["content"].split())[:80] for r in rows
        )

    _sdk().bind_chronicle(rt.handle, change)
    rt.handle.hub._member_summary = (rt.handle, summary)
