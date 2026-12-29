"""Visibility and integrity of the complete source set behind public chronicle text."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..models import EvidenceTurn
    from .chronicle_store import ChronicleStore


def citations(value: Any) -> list[int]:
    # A corrupt reference list must not be decoded as an uncited manual entry.
    if not isinstance(value, list) or any(type(i) is not int or not 0 < i < 2**63 for i in value):
        raise ValueError("Invalid chronicle evidence.")
    return value


def revoked(meta: Any) -> bool:
    return (not isinstance(meta, dict)
            or meta.get("status") in ("hidden", "deleted", "recalled", "withdrawn")
            or any(meta.get(key) for key in (
                "hidden", "deleted", "recalled", "withdrawn", "is_hidden", "is_deleted", "is_recalled",
                "is_withdrawn", "deleted_at", "recalled_at", "no_learning",
            )))


def digest(repo: ChronicleStore, turns: list[EvidenceTurn]) -> str:
    # Keep the input format identical to existing culture review snapshots.
    data = sorted((t.id, t.persona_id, t.sender_id, t.role, t.text, float(t.timestamp), t.message_id) for t in turns)
    return hashlib.sha256(repo.store.dumps_json(data).encode()).hexdigest()


def checked_digest(
    repo: ChronicleStore, umo: str, ids: list[int], *, blocked: set[str] | None = None,
    persona: str = "", expected: str | None = None,
) -> str:
    turns = repo.store.get_evidence_by_ids(umo, citations(ids))
    return validate_turns(repo, umo, ids, turns, blocked=blocked, persona=persona, expected=expected)


def validate_turns(
    repo: ChronicleStore, umo: str, ids: list[int], turns: list[EvidenceTurn], *,
    blocked: set[str] | None, persona: str = "", expected: str | None = None,
) -> str:
    """Apply identical contributor, scope and snapshot checks to single and batched reads."""
    from ..services.preference_access import contributors

    personas = {t.persona_id for t in turns if t.persona_id}
    if persona:
        personas.add(persona)
    if len(turns) != len(set(ids)) or len(personas) > 1:
        raise ValueError("Missing or out-of-scope chronicle evidence.")
    if turns and blocked is None:
        blocked = repo.hidden_ids(umo, "member") | repo.excluded(umo)
    for t in turns:
        if revoked(t.metadata) or (blocked and blocked & contributors(t.sender_id, t.metadata)):
            raise ValueError("Hidden chronicle evidence or contributor.")
    current = digest(repo, turns)
    if expected is not None and current != expected:
        raise ValueError("Stale chronicle evidence conflict.")
    return current
