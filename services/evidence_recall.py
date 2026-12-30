"""Recheck graded summaries at retrieval and before delivery without exporting internal snapshots."""
from __future__ import annotations

from .memory_evidence import effective_level
from .memory_mode import source_allowed

_LABELS = {
    "confirmed": "已核实",
    "probable": "有依据，保留语气",
    "impression": "仅当时印象，不能推断长期习惯",
}


def grade_label(hit):
    label = _LABELS.get(hit.metadata.get("evidence_level"))
    return f"[{label}]" if label else ""


def graded_hits(service, hits, records=None):
    """A changed grade requires a fresh prompt, never reuse an optimistic cached answer."""
    ids = [h.memory_id for h in hits if h.memory_id > 0 and "evidence_level" in h.metadata]
    if not ids:
        return hits
    recheck = records is None
    if recheck:
        records = {r.id: r for r in service.store.get_memories_by_ids(ids)}

    def allowed(turn):
        return source_allowed(service.handle.hub, service.config, turn, store=service.store, require_raw=False)

    result = []
    for hit in hits:
        if hit.memory_id > 0 and "evidence_level" in hit.metadata:
            record = records.get(hit.memory_id)
            level = effective_level(service.store, record, allowed=allowed)
            if level not in _LABELS or (recheck and level != hit.metadata["evidence_level"]):
                continue
            if not set(hit.evidence_ids).issubset(record.evidence_ids):
                continue
            hit.metadata["evidence_level"] = level
            if level == "probable" and record.metadata.get("evidence_support"):
                hit.atom_type = "preference"
            for key in ("evidence_versions", "evidence_support", "evidence_conflicts"):
                hit.metadata.pop(key, None)
            if level == "impression":
                hit.atom_type = "episodic"
        result.append(hit)
    return result
