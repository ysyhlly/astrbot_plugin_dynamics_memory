"""Read-only checks for feedback used by prompts, lessons and exports."""

from __future__ import annotations

import json
from types import SimpleNamespace

from .feedback_audience import summarize
from .feedback_quality import FeedbackVisibility, visible
from .feedback_verdict import conflict
from .speaker_recall import is_group_umo, is_private_umo


def source_ids(raw):
    if not isinstance(raw, list) or any(type(i) is not int or not 0 < i < 2**63 for i in raw):
        raise ValueError("Invalid feedback sources")
    return set(raw)


def _manual(row):
    actor = row["actor"].strip().lower()
    reason = row["reason"].strip().lower()
    if "distill" in reason or "review" in reason or "提炼" in reason:
        return False
    return actor in {"admin", "manual", "human", "operator"} or reason in {"manual", "manual_create", "seed"}


def check_move(store, lesson, destination):
    if lesson.umo and not is_group_umo(lesson.umo):
        raise ValueError("Conversation-local lessons cannot be transferred")
    if destination and (not is_group_umo(destination) or lesson.umo):
        raise ValueError("Cannot move lessons between conversations")
    lineage = FeedbackLineage(store)
    if not lineage.lesson(lesson.to_dict(), lesson.umo):
        raise ValueError("Lesson has unavailable sources")
    if not destination and lesson.source_feedback_ids and (
            lesson.member_id or not lineage.audience(lesson.id)[1].general):
        raise ValueError("跨群策略需多成员、多时段来源")


class FeedbackLineage:
    """Request-local cache. Verify the full graph, including previous revisions.

    A case can use a lesson that later absorbs that same case. Walk each node
    once per traversal rather than assuming a tree or recursing on cycles.
    """

    def __init__(self, store):
        self.store = store
        self.visibility = FeedbackVisibility(store)
        self._nodes = {}
        self._safe = set()
        self._conflicts = set()
        self._targets = {}
        self._ineligible_sources = set()
        self._guards = {}
        self._audiences = {}
        self.reason = ""
        self.depth = 0

    def case(self, rec, *, persona_id="", allow_conflict=False):
        return self._check(("case", rec.id, rec.umo, persona_id or rec.persona_id),
                           allow_conflict=allow_conflict)

    def case_row(self, row, *, allow_conflict=False):
        """Validate the original source JSON before the general codec can coerce IDs."""
        node = ("case", row["id"])
        if node not in self._nodes:
            try:
                self._nodes[node] = self._case_sources(row)
            except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
                return False
        return self._check((*node, row["umo"], row["persona_id"]), allow_conflict=allow_conflict)

    def lesson(self, row, target, *, persona_id="", member_id=None, inspect=False):
        return self._check(("lesson", row["id"], target, persona_id or None),
                           member_id=member_id, inspect=inspect)

    def audience(self, key):
        """Return the live restriction and counts only for a source-checked lesson."""
        if key not in self._audiences:
            row, guard, ids = self._guards[key]
            stats = summarize([self._targets[i] for i in ids])
            restricted = ""
            if guard and guard["universal_revision"] == row["revision"] and row["umo"]:
                restricted = "universal"
            elif row["member_id"]:
                restricted = "member" if not ids or row["member_id"] in stats.members else "recipient_mismatch"
            elif ids and (not row["umo"] or is_group_umo(row["umo"])) and not stats.general:
                restricted = "sole_source" if stats.sole and row["umo"] else "insufficient_support"
            self._audiences[key] = (restricted, stats)
        return self._audiences[key]

    def _allowed(self, key, member):
        restriction, stats = self.audience(key)
        if restriction == "member":
            return member == self._guards[key][0]["member_id"]
        if restriction == "sole_source":
            return member == stats.sole
        return restriction in ("", "universal")

    def _check(self, root, *, member_id=None, allow_conflict=False, inspect=False):
        self.reason = ""
        pending = [(root, 0)]
        recipients = []
        seen = set()
        try:
            while pending:
                edge, depth = pending.pop()
                self.depth = depth
                kind, key, target, persona = edge[:4]
                node = kind, key
                self.reason = "invalid_source"
                if node not in self._nodes:
                    load = self._case if kind == "case" else self._lesson
                    self._nodes[node] = load(key)
                result = self._nodes[node]
                if result is None:
                    self.reason = "unavailable_source"
                    return False
                umo, owner, edges = result
                if kind == "case":
                    if depth and key in self._ineligible_sources:
                        self.reason = "unavailable_source"
                        return False
                    if key in self._conflicts and not (allow_conflict and depth == 0):
                        self.reason = "rating_conflict"
                        return False
                    if len(edge) > 4 and self._targets[key][0] and self._targets[key][0] != edge[4]:
                        self.reason = "recipient_mismatch"
                        return False
                else:
                    guard = self._guards[key][1]
                    if guard and guard["quarantined"] and not (inspect and depth == 0):
                        self.reason = "quarantined"
                        return False
                    if len(edge) > 4 or (not depth and member_id is not None):
                        recipients.append((key, edge[4] if depth else member_id, depth))
                # Scope and persona belong to the incoming edge. Even a previously
                # verified node must be checked against each new consumer.
                if owner and persona is not None and owner != persona:
                    self.reason = "persona_mismatch"
                    return False
                if is_private_umo(umo) and target != umo:
                    self.reason = "private_source"
                    return False
                self.reason = "conversation_mismatch"
                if kind == "case" and not target:
                    if not is_group_umo(umo) or not all(s.strip() for s in umo.split(":", 2)):
                        return False
                elif umo and umo != target:
                    return False
                if node in seen or node in self._safe:
                    continue
                seen.add(node)
                pending.extend((e, depth + 1) for e in edges)
            for key, member, depth in recipients:
                if not self._allowed(key, member):
                    self.reason, self.depth = self.audience(key)[0], depth
                    return False
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            return False
        if not (allow_conflict or inspect):
            self._safe.update(seen)
        self.reason, self.depth = "", 0
        return True

    def _case(self, key):
        row = self.store.fetchone("SELECT * FROM utterance_feedback WHERE id=?", (key,))
        return self._case_sources(row) if row else None

    def _case_sources(self, row):
        evidence = source_ids(json.loads(row["evidence_ids_json"]))
        cases = source_ids(json.loads(row["injected_case_ids_json"]))
        lessons = source_ids(json.loads(row["injected_lesson_ids_json"]))
        # Decode only the projection used by visibility, without the general
        # codec's fallback to empty lists for unreadable source snapshots.
        snapshots = {}
        for field in ("history_messages", "reaction_window", "emoji_reactions"):
            entries = json.loads(row[field + "_json"])
            if not isinstance(entries, list) or not all(isinstance(r, dict) for r in entries):
                return None
            snapshots[field] = entries
        rec = SimpleNamespace(
            umo=row["umo"], persona_id=row["persona_id"], is_private=row["is_private"],
            target_member_id=row["target_member_id"], user_prompt=row["user_prompt"], status=row["status"],
            evidence_ids=evidence, bot_evidence_id=row["bot_evidence_id"], **snapshots,
        )
        if rec.is_private and not is_private_umo(rec.umo):
            return None
        if not rec.umo.strip() or not visible(self.store, rec, visibility=self.visibility):
            return None
        if "[expression_feedback]" in rec.user_prompt and not (cases or lessons):
            return None
        self._targets[row["id"]] = (rec.target_member_id, row["replied_at"], row["human_verdict"] or row["verdict"])
        breakdown = json.loads(row["reward_breakdown_json"])
        if not isinstance(breakdown, dict):
            return None
        if row["window_status"] != "evaluated" or row["rl_excluded"] or breakdown.get("manual_layer") == "discard":
            self._ineligible_sources.add(row["id"])
        if row["window_status"] == "evaluated" and conflict(
            row["verdict"], row["signal_type"], row["reward"], row["human_verdict"], breakdown,
        ):
            self._conflicts.add(row["id"])
        edges = [("case", i, rec.umo, rec.persona_id, rec.target_member_id) for i in cases]
        edges.extend(("lesson", i, rec.umo, rec.persona_id, rec.target_member_id) for i in lessons)
        return rec.umo, rec.persona_id, edges

    def _lesson(self, key):
        row = self.store.fetchone("SELECT * FROM expression_lessons WHERE id=?", (key,))
        if not row or row["status"] == "hidden":
            return None
        local = row["scope_type"] == "group"
        if local and not row["umo"].strip():
            return None
        if row["member_id"] and row["member_id"] in self.visibility.hidden(row["umo"]):
            return None
        history = self.store.fetchall(
            "SELECT * FROM expression_lesson_revisions WHERE lesson_id=? ORDER BY revision", (key,)
        )
        if not history or len(history) != row["revision"]:
            return None
        ids = source_ids(json.loads(row["source_feedback_ids_json"]))
        latest = history[-1]
        if any(latest[field] != row[field] for field in ("scope_type", "umo", "persona_id", "member_id",
                                                        "kind", "situation", "guidance", "examples_json")):
            return None
        current = ids.copy()
        for n, rev in enumerate(history, 1):
            if rev["revision"] != n or rev["persona_id"] != row["persona_id"]:
                return None
            if rev["member_id"] and rev["member_id"] in self.visibility.hidden(rev["umo"]):
                return None
            refs = source_ids(json.loads(rev["source_feedback_ids_json"]))
            if n == len(history) and refs != current:
                return None
            if rev["scope_type"] == "group":
                if not rev["umo"] or (rev["umo"] != row["umo"] and not is_group_umo(rev["umo"])):
                    return None
            elif rev["scope_type"] != "persona_global" or rev["umo"]:
                return None
            if not refs and (not local or rev["scope_type"] == "persona_global") and not _manual(rev):
                return None
            ids.update(refs)
        if not local and (row["umo"] or row["member_id"]):
            return None
        persona = row["persona_id"]
        edges = [("case", i, row["umo"], persona) for i in ids]
        # Old approval code could mistake evidence IDs for feedback IDs.
        for review in self.store.fetchall(
            "SELECT umo,persona_id,payload_json,evidence_ids_json FROM review_queue WHERE kind='expression_lesson' AND target_id=?", (str(key),)
        ):
            origin = review["umo"]
            if origin != row["umo"] and (local or not is_group_umo(origin)):
                return None
            payload = json.loads(review["payload_json"])
            refs = source_ids(payload.get("source_feedback_ids"))
            if (not refs or payload.get("umo") not in (None, "", origin)
                    or any(p and p != persona for p in (review["persona_id"], payload.get("persona_id")))):
                return None
            evidence = source_ids(json.loads(review["evidence_ids_json"]))
            if not self.visibility.evidence(origin, persona, evidence):
                return None
            edges.extend(("case", i, origin, persona) for i in refs)
        guard = self.store.fetchone("SELECT * FROM feedback_lesson_guard WHERE lesson_id=?", (key,))
        self._guards[key] = (row, guard, current)
        return row["umo"], persona, edges
