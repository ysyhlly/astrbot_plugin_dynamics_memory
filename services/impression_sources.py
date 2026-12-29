"""Pin the exact evidence and profile revision across an asynchronous impression refresh."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from ..models import LearningTrait
from ..store import trait_sources
from .learning import _format_member_trait_line

MAX_SOURCES = 64


@dataclass
class Sources:
    ids: set[int] = field(default_factory=set)
    trait_ids: set[int] = field(default_factory=set)

    def include(self, ids: list[int]) -> bool:
        # Do not keep the text of a trait or old card if we cannot verify its full lineage.
        if len(self.ids.union(ids)) > MAX_SOURCES:
            return False
        self.ids.update(ids)
        return True

    def trait_lines(self, traits: list[LearningTrait]) -> list[str]:
        lines = []
        for trait in traits:
            if trait.category == "impression":
                continue
            line = _format_member_trait_line(trait)
            if line and self.include(trait.evidence_ids):
                lines.append(line)
                if getattr(trait, "id", None):
                    self.trait_ids.add(int(trait.id))
                if len(lines) == 8:
                    break
        return lines


def _versions(store, room, member, persona, trait_ids: tuple[int, ...] = ()):
    if trait_ids:
        marks = ",".join("?" for _ in trait_ids)
        scope = f"(category='impression' OR id IN ({marks}))"
        params = (room, member, persona, persona, *trait_ids)
    else:
        scope = "category='impression'"
        params = (room, member, persona, persona)
    return store.fetchall(
        f"SELECT id,status,revision,updated_at FROM learning_traits WHERE umo=? AND member_id=? "
        f"AND (?='' OR persona_id IN ('',?)) AND {scope} ORDER BY id", params,
    )


@dataclass
class RefreshInputs:
    materials: dict[str, Any]
    existing: LearningTrait | None
    anchor: LearningTrait | None
    digest: str
    versions: list[dict]
    fingerprints: dict[str, str]
    watched_trait_ids: tuple[int, ...] = ()

    @classmethod
    def capture(cls, service, room, member, persona, name):
        store = service.store
        with store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            existing = service._find_impression_in_umo(room, member, persona_id=persona)
            materials = service.collect_member_materials(room, member, persona_id=persona, member_name=name)
            # Activity counters can increase on stickers alone. Compare the actual
            # materials before adding historical evidence used only by the old card.
            inputs = {k: v for k, v in materials.items() if k not in {"stats", "cue_turns"}}
            digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            sources = Sources(set(materials["evidence_ids"]))
            anchor = existing if existing and sources.include(existing.evidence_ids) else None
            fingerprints = trait_sources.check_sources(
                store, room, persona, member, sorted(sources.ids), category="impression",
            )
            cited_lines = set(materials.get("traits") or ())
            watched = tuple(sorted(
                int(t.id) for t in store.list_traits(room, persona_id=persona, member_id=member, status="active")
                if t.category != "impression" and getattr(t, "id", None) and _format_member_trait_line(t) in cited_lines
            )) if cited_lines else ()
            return cls(materials, existing, anchor, digest,
                       _versions(store, room, member, persona, watched), fingerprints, watched)

    def save(self, service, persona, payload, reason, actor):
        store = service.store
        room, member = self.materials["umo"], self.materials["member_id"]
        ids = list(map(int, self.fingerprints))
        with store.transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            if self.versions != _versions(store, room, member, persona, self.watched_trait_ids):
                raise ValueError("成员资料在生成期间已更新")
            trait_sources.check_sources(store, room, persona, member, ids, expected=self.fingerprints, category="impression")
            return service.save_impression(
                room, member, payload, persona_id=persona, evidence_ids=ids, reason=reason, actor=actor,
                nickname_sources=self.materials["nickname_sources"], materials_digest=self.digest,
            )
