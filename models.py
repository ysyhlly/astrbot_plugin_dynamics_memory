"""Domain models and temporal decay helpers for dynamics_memory."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class AtomType(str, Enum):
    EPISODIC = "episodic"
    FACTUAL = "factual"
    RELATIONAL = "relational"
    PREFERENCE = "preference"
    PLANNED = "planned"
    UNKNOWN = "unknown"


class DecayType(str, Enum):
    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    STEP = "step"


_ATOM_TTL_DEFAULTS: dict[AtomType, tuple[float, DecayType]] = {
    AtomType.EPISODIC: (45.0, DecayType.EXPONENTIAL),
    AtomType.PLANNED: (3.0, DecayType.STEP),
    AtomType.FACTUAL: (180.0, DecayType.EXPONENTIAL),
    AtomType.RELATIONAL: (150.0, DecayType.EXPONENTIAL),
    AtomType.PREFERENCE: (120.0, DecayType.EXPONENTIAL),
    AtomType.UNKNOWN: (60.0, DecayType.EXPONENTIAL),
}


def compute_decay_score(decay_type: DecayType | str, ttl_days: float, days_since: float) -> float:
    """Return a temporal decay multiplier in [0.0, 1.0]."""
    effective_ttl = max(1.0, float(ttl_days))
    age = max(0.0, float(days_since))
    kind = decay_type.value if isinstance(decay_type, DecayType) else str(decay_type)
    if kind == DecayType.LINEAR.value:
        return max(0.0, 1.0 - age / effective_ttl)
    if kind == DecayType.STEP.value:
        return 1.0 if age <= effective_ttl else 0.05
    half_life = max(0.5, effective_ttl / 2.0)
    return math.exp(-math.log(2.0) * age / half_life)


def compute_ttl(
    atom_type: AtomType | str,
    importance: float = 0.5,
    reinforcement_count: int = 0,
) -> tuple[float, DecayType]:
    """Compute (ttl_days, decay_type) from atom type, importance, and reinforcements."""
    try:
        enum_type = atom_type if isinstance(atom_type, AtomType) else AtomType(str(atom_type))
    except ValueError:
        enum_type = AtomType.UNKNOWN
    base_ttl, decay = _ATOM_TTL_DEFAULTS[enum_type]
    imp_factor = 0.5 + max(0.0, min(1.0, float(importance)))
    reinf_factor = 1.0 + min(0.5, max(0, int(reinforcement_count)) * 0.1)
    return max(1.0, base_ttl * imp_factor * reinf_factor), decay


@dataclass(slots=True)
class EvidenceTurn:
    umo: str
    sender_id: str
    text: str
    group_id: str = ""
    persona_id: str = ""
    sender_name: str = ""
    role: str = "user"
    message_id: str = ""
    timestamp: float = field(default_factory=time.time)
    extracted: bool = False
    hidden: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MemoryRecord:
    umo: str
    content: str
    persona_id: str = ""
    atom_type: str = AtomType.FACTUAL.value
    entities: list[str] = field(default_factory=list)
    evidence_ids: list[int] = field(default_factory=list)
    importance: float = 0.5
    confidence: float = 0.7
    decay_type: str = DecayType.EXPONENTIAL.value
    ttl_days: float = 60.0
    reinforcement_count: int = 0
    status: str = "active"
    superseded_by: int | None = None
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int = 0

    # created_at anchors the statement's age. Zero means legacy insertion time unknown.
    stored_at: float = 0.0

    def temporal_score(self, now: float | None = None) -> float:
        """Gentle created_at-anchored decay that breaks the last_accessed_at Matthew Effect."""
        ref = time.time() if now is None else float(now)
        try:
            enum_type = AtomType(str(self.atom_type))
        except ValueError:
            enum_type = AtomType.UNKNOWN
        base_ttl, default_decay = _ATOM_TTL_DEFAULTS[enum_type]
        if enum_type == AtomType.PLANNED:
            effective_ttl = max(1.0, float(self.ttl_days or base_ttl))
            decay_kind = self.decay_type or default_decay.value
        else:
            effective_ttl = max(float(self.ttl_days or 0.0), base_ttl)
            decay_kind = (
                DecayType.EXPONENTIAL.value
                if (enum_type == AtomType.RELATIONAL and self.decay_type == DecayType.LINEAR.value)
                else (self.decay_type or default_decay.value)
            )

        anchor_ts = (
            float(self.created_at)
            if self.created_at and self.created_at > 0
            else float(self.last_accessed_at or ref)
        )
        age_days = max(0.0, (ref - anchor_ts) / 86400.0)
        base_score = compute_decay_score(decay_kind, effective_ttl, age_days)
        reinf_bonus = min(0.10, math.log1p(max(0, int(self.reinforcement_count))) * 0.035)
        score = min(1.0, base_score + reinf_bonus)
        if enum_type != AtomType.PLANNED:
            imp = max(0.0, min(1.0, float(self.importance)))
            floor = (0.45 + 0.15 * ((imp - 0.45) / 0.55)) if imp >= 0.45 else 0.25
            score = max(floor, score)
        return min(1.0, max(0.0, score))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RecallHit:
    memory_id: int
    content: str
    score: float
    bm25_score: float | None = None
    vector_score: float | None = None
    rerank_score: float | None = None
    temporal_score: float = 1.0
    atom_type: str = AtomType.FACTUAL.value
    evidence_ids: list[int] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReviewItem:
    umo: str
    domain: str
    kind: str
    title: str
    payload: dict[str, Any]
    persona_id: str = ""
    target_id: str = ""
    before: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[int] = field(default_factory=list)
    reason: str = ""
    status: str = "pending"
    actor: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LearningTrait:
    umo: str
    category: str
    trait_key: str
    value: dict[str, Any]
    persona_id: str = ""
    member_id: str = ""
    evidence_ids: list[int] = field(default_factory=list)
    revision: int = 1
    status: str = "active"
    updated_at: float = field(default_factory=time.time)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChronicleEvent:
    umo: str
    kind: str
    title: str
    detail: str
    importance: int = 1
    positive: bool = True
    risk: bool = False
    corroborated: bool = False
    participants: list[dict[str, Any]] = field(default_factory=list)
    evidence_ids: list[int] = field(default_factory=list)
    status: str = "admitted"
    event_at: float = field(default_factory=time.time)
    created_at: float = field(default_factory=time.time)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CultureEntry:
    umo: str
    name: str
    kind: str
    meaning: str
    usage: str = ""
    aliases: list[str] = field(default_factory=list)
    origin: dict[str, Any] | None = None
    timeline: list[dict[str, Any]] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    evidence_ids: list[int] = field(default_factory=list)
    independent_count: int = 0
    risk: bool = False
    status: str = "pending"
    updated_at: float = field(default_factory=time.time)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BiographyResult:
    umo: str
    member_id: str
    member_name: str
    tier: str
    points: int
    event_count: int
    span_days: float
    style: str
    content: str
    hidden: bool = False
    privacy_revision: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChronicleVolume:
    umo: str
    volume_no: int
    title: str
    period_start: float
    period_end: float
    style: str
    content: str
    event_ids: list[int] = field(default_factory=list)
    privacy_revision: int = 0
    created_at: float = field(default_factory=time.time)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class UtteranceFeedback:
    umo: str
    reply_text: str = ""
    group_id: str = ""
    persona_id: str = ""
    is_private: bool = False
    bot_evidence_id: int = 0
    bot_msg_id: str = ""
    platform_msg_ids: list[str] = field(default_factory=list)
    trigger_msg_id: str = ""
    target_member_id: str = ""
    target_member_name: str = ""
    context_summary: str = ""
    trigger_text: str = ""
    draft_text: str = ""
    sent_segments: list[str] = field(default_factory=list)
    vibe_mode: str = ""
    is_direct: bool = False
    is_ongoing: bool = False
    replied_at: float = field(default_factory=time.time)
    window_status: str = "pending"
    window_closed_at: float = 0.0
    followup_count: int = 0
    reaction_summary: str = ""
    reaction_window: list[dict[str, Any]] = field(default_factory=list)
    emoji_reactions: list[dict[str, Any]] = field(default_factory=list)
    emoji_reaction_bonus: float = 0.0
    evidence_ids: list[int] = field(default_factory=list)
    verdict: str = ""
    signal_type: str = ""
    is_cold_room: bool = False
    confidence: float = 0.0
    reward: float = 0.0
    reward_breakdown: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    diagnosis: str = ""
    suggested_rewrite: str = ""
    eval_model: str = ""
    eval_error: str = ""
    human_verdict: str = ""
    human_rewrite: str = ""
    human_note: str = ""
    human_verified: bool = False
    pinned: bool = False
    status: str = "active"
    rl_excluded: bool = False
    injected_case_ids: list[int] = field(default_factory=list)
    injected_lesson_ids: list[int] = field(default_factory=list)
    hit_count: int = 0
    outcome_pos: int = 0
    outcome_neu: int = 0
    outcome_neg: int = 0
    outcome_cold: int = 0
    effectiveness_score: float = 0.5
    last_injected_at: float = 0.0
    provider_id: str = ""
    model_name: str = ""
    persona_prompt_hash: str = ""
    system_prompt_hash: str = ""
    user_prompt: str = ""
    history_messages: list[dict[str, Any]] = field(default_factory=list)
    distilled: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    id: int = 0

    @property
    def effective_verdict(self) -> str:
        return self.human_verdict or self.verdict

    @property
    def effective_rewrite(self) -> str:
        return self.human_rewrite or self.suggested_rewrite

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExpressionLesson:
    scope_type: str = "group"  # "group" | "persona_global"
    umo: str = ""
    persona_id: str = ""
    member_id: str = ""
    lesson_key: str = ""
    kind: str = "do"  # "do" | "avoid" | "rhythm" | "tone"
    situation: str = ""
    guidance: str = ""
    examples: list[dict[str, Any]] = field(default_factory=list)
    source_feedback_ids: list[int] = field(default_factory=list)
    confidence: float = 0.7
    revision: int = 1
    status: str = "active"  # active | pending_review | disabled | rolled_back
    hit_count: int = 0
    outcome_pos: int = 0
    outcome_neu: int = 0
    outcome_neg: int = 0
    outcome_cold: int = 0
    effectiveness_score: float = 0.5
    last_injected_at: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
