"""Atomic approval and revision-bound undo for social learning traits."""

from __future__ import annotations

from contextlib import contextmanager

from ..store.learning_signals import validate_review
from ..store.trait_sources import public_value


@contextmanager
def locked_review(store, review, expected):
    with store.transaction() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        actual = store.get_review(review.id)
        if (actual != review or actual.kind != "learning_trait" or actual.domain != "learning"
                or actual.status != expected):
            raise ValueError("Learning review conflict: status or proposal changed.")
        if expected == "pending":
            validate_review(store, actual)
        yield actual


def undo_approval(store, review, actor):
    """Only undo the exact active revision that this approval produced."""
    with locked_review(store, review, "approved") as item:
        before = item.before
        if not isinstance(before, dict) or not item.target_id.isascii() or not item.target_id.isdigit():
            raise ValueError("Learning review conflict: missing baseline.")
        tid = int(item.target_id)
        prev = before.get("revision", 0)
        if (not 0 < tid < 2**63 or type(prev) is not int or not 0 <= prev < 2**63
                or (before and before.get("id") != tid)):
            raise ValueError("Learning review conflict: invalid baseline.")
        current = store.get_trait(tid)
        payload = item.payload
        if (not current or current.status != "active" or current.revision != prev + 1
                or current.updated_at > item.updated_at or current.umo != item.umo or current.persona_id != item.persona_id
                or current.member_id != payload.get("member_id", "") or current.category != payload.get("category")
                or current.trait_key != payload.get("trait_key")):
            raise ValueError("Learning review conflict: target changed since approval.")
        if prev:
            snapshot = store.fetchone(
                "SELECT value_json,evidence_ids_json FROM learning_trait_revisions WHERE trait_id=? AND revision=?",
                (tid, prev),
            )
            if (not snapshot or public_value(store.loads_json(snapshot["value_json"])) != before.get("value")
                    or store.loads_json(snapshot["evidence_ids_json"]) != before.get("evidence_ids")):
                raise ValueError("Learning review conflict: missing or changed prior revision.")
        rolled = store.rollback_trait(tid, target_revision=prev or None, actor=actor)
        if prev and before.get("status", "active") != "active":
            rolled = store.traits.update_trait(tid, status=before["status"], actor=actor)
        store.set_review_status(item.id, "rolled_back", actor=actor)
        return {"review_id": item.id, "trait": rolled.to_dict()}
