"""Read-only member impressions for the optional Portrayal plugin, never a public HTTP route."""

from __future__ import annotations

from typing import Any

from chat_dynamics.sdk.growth import group_id, group_scope, plain, stamp

from ..defaults import IMPRESSION_TRAIT_KEY
from .command_helpers import event_sender, event_umo, normalize_persona_id, resolve_event_persona
from .feedback_utils import find_redline_violation
from .growth_sources import _SENSITIVE
from .speaker_recall import is_private_umo, resolve_recall_umos


def _clean(value: Any, limit: int) -> str:
    s = plain(value, limit)
    return "" if _SENSITIVE.search(s) or find_redline_violation(s) else s


class MemberPortraits:
    """Each call reads current permissions, impression and evidence from one Memory store."""

    def __init__(self, runtime: Any, context: Any):
        self.runtime = runtime
        self.context = context

    async def persona(self, event: Any) -> str:
        # Portrait disclosure always needs a concrete character, even if broad recall is enabled.
        return await resolve_event_persona(self.context, event, {"filtering_settings_use_persona_filtering": True})

    async def for_event(self, event: Any, uid: str, *, samples: int = 0) -> dict:
        umo = event_umo(event)
        gid = str(event.get_group_id() or "")
        sender = event_sender(event)[0]
        if not sender or not gid or sender == gid or gid != group_id(umo) or not group_scope(umo, gid):
            return {}
        pid = await self.persona(event)
        card = await self.runtime.store.arun(lambda: self.read(umo, uid, pid, requester=sender, samples=samples))
        return {} if self.runtime.handle.disposed else card

    def read(self, umo: str, uid: str, persona_id: str, *, requester: str = "",
             private_umo: str = "", samples: int = 0) -> dict:
        rt = self.runtime
        cfg = rt.config
        pid = normalize_persona_id(persona_id, cfg)
        gid = group_id(umo)
        if (rt.handle.disposed or not pid or not gid or not uid or uid in {gid, "all", "bot", "system"}
                or not group_scope(umo, gid) or umo.count(":") != 2
                or not cfg.get("learning_enabled", True) or not cfg.get("impression_enabled", True)
                or not rt._is_umo_allowed(umo, gid, sender_id=uid)
                or (requester and not rt._is_umo_allowed(umo, gid, sender_id=requester))):
            return {}
        if private_umo:
            origin = private_umo.split(":")
            if (not is_private_umo(private_umo) or len(origin) != 3 or origin[0] != umo.split(":")[0]
                    or origin[2] != uid or not rt._is_umo_allowed(private_umo, sender_id=uid)
                    or umo not in resolve_recall_umos(private_umo, persona_id=pid, config=cfg)):
                return {}
            samples = 0
        with rt.store.transaction():
            if rt.handle.disposed or rt.chronicle_store.is_hidden(umo, "member", uid):
                return {}
            if private_umo and rt.chronicle_store.is_hidden(private_umo, "member", uid):
                return {}
            trait = next((t for t in rt.store.list_traits(umo, persona_id=pid, member_id=uid, category="impression")
                          if t.persona_id == pid and t.trait_key == IMPRESSION_TRAIT_KEY), None)
            name = summary = ""
            highlights = []
            updated = 0.0
            if trait:
                evidence = rt.store.get_evidence_by_ids(umo, trait.evidence_ids)
                if len(evidence) != len(set(trait.evidence_ids)) or any(
                    e.group_id != gid or e.persona_id != pid or e.sender_id == gid or e.metadata.get("is_private")
                    or e.metadata.get("scope_kind") == "private"
                    or not rt._is_umo_allowed(umo, gid, sender_id=e.sender_id)
                    or (e.sender_id != uid and rt.chronicle_store.is_hidden(umo, "member", e.sender_id))
                    for e in evidence
                ):
                    return {}
                value = trait.value
                name = _clean(value.get("member_name"), 40)
                summary = _clean(value.get("summary"), 220)
                updated = trait.updated_at
                highlights = [(tag, detail) for h in (value.get("highlights") or [])[:5]
                              if isinstance(h, dict) and (tag := _clean(h.get("tag"), 20))
                              and (detail := _clean(h.get("detail"), 90))]
            rows = []
            if samples > 0:
                rows = rt.store.fetchall(
                    "SELECT id, sender_name, text, metadata_json FROM evidence WHERE umo=? AND group_id=? "
                    "AND persona_id=? AND sender_id=? AND role='user' AND hidden=0 "
                    "ORDER BY timestamp DESC, id DESC LIMIT ?", (umo, gid, pid, uid, min(1000, samples)))
            texts = []
            for row in reversed(rows):
                meta = rt.store.loads_json(row["metadata_json"], {})
                if not isinstance(meta, dict) or meta.get("is_private") or meta.get("scope_kind") == "private":
                    continue
                if (text := _clean(row["text"], 280)):
                    texts.append(text)
                    name = name or _clean(row["sender_name"], 40)
            if not (summary or highlights or texts):
                return {}
            rev = rt.chronicle_store.privacy_revision(umo)
            return {"source_umo": umo, "subject_id": uid, "persona_id": pid, "name": name,
                    "summary": summary, "highlights": highlights, "samples": texts, "updated_at": updated,
                    "revision": stamp(umo, uid, pid, rev, trait.id if trait else 0, trait.revision if trait else 0,
                                      name, summary, highlights, texts)}
