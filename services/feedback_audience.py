"""Recipient rules shared by generation, review and request-local lineage checks."""

from __future__ import annotations

from dataclasses import dataclass

from .speaker_recall import is_group_umo

# Two messages either side of a clock boundary are still one interaction.
MIN_SPAN = 3600


@dataclass(frozen=True)
class Support:
    members: frozenset[str]
    span: float
    unknown: int
    negative: int
    positive: int

    @property
    def general(self):
        return len(self.members) >= 2 and self.span >= MIN_SPAN

    @property
    def sole(self):
        return next(iter(self.members)) if len(self.members) == 1 else ""

    def summary(self):
        return dict(source_members=len(self.members), span_hours=round(self.span / 3600, 2),
                    unknown=self.unknown, positive=self.positive, negative=self.negative)


def summarize(samples):
    known = [(m.strip(), ts) for m, ts, _ in samples if m.strip() and ts > 0]
    times = [ts for _, ts in known]
    return Support(frozenset(m for m, _ in known), max(times, default=0) - min(times, default=0),
                   len(samples) - len(known), sum(v == "negative" for _, _, v in samples),
                   sum(v == "positive" for _, _, v in samples))


def support(cases):
    return summarize([(c.target_member_id, c.replied_at, c.effective_verdict) for c in cases])


def recipient(room, requested, sources):
    if not is_group_umo(room):
        return requested
    if requested and requested not in sources.members:
        raise ValueError("策略对象与来源成员不符")
    return requested or sources.sole


def check_existing(store, lesson, *, automatic):
    """Never revive, replace or merge into an operator decision during background work."""
    row = store.fetchone("""SELECT l.id,l.status,l.revision,r.actor,r.reason,
        coalesce(g.quarantined,0) AS blocked,coalesce(g.universal_revision,0) AS universal
        FROM expression_lessons l LEFT JOIN expression_lesson_revisions r
        ON r.lesson_id=l.id AND r.revision=l.revision
        LEFT JOIN feedback_lesson_guard g ON g.lesson_id=l.id
        WHERE l.scope_type=? AND l.umo=? AND l.persona_id=? AND l.member_id=? AND l.lesson_key=?""",
        (lesson.scope_type, lesson.umo, lesson.persona_id, lesson.member_id, lesson.lesson_key))
    if row and (row["status"] != "active" or row["blocked"] or row["universal"] == row["revision"]
                or automatic and (row["actor"] != "system" or row["reason"] != "feedback_distill")):
        raise ValueError("已有策略由人工管理，不能覆盖")
