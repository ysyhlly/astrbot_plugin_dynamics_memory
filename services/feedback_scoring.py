"""Deterministic, repeatable scoring of the current reaction set."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..models import UtteranceFeedback
from . import feedback_quality as quality
from .feedback_utils import (
    cfg_float,
    classify_feedback_layer,
    compute_reward,
    is_perfunctory_followup,
    is_timing_miss,
)
from .feedback_verdict import contrary, needs_review

DOWNGRADE_NOTE = "（无后续回应证据，已降级为中性）"


def judge_input(verdict: str, signal: str, cold: bool, confidence: float, entry: dict) -> dict:
    """Persist only normalized scoring inputs. No free text, prompts, or raw model reply."""
    dims = entry.get("dimensions")
    return {
        "verdict": verdict, "signal_type": signal, "is_cold_room": cold, "confidence": confidence,
        "dimensions": {k: v for k, v in dims.items() if k in quality.DIMENSIONS and type(v) is int and v in (-1, 0, 1)}
        if isinstance(dims, dict) else {},
    }


def _calibrate(fb: UtteranceFeedback, judge: dict, emoji: dict) -> tuple:
    verdict, sig = judge["verdict"], judge["signal_type"]
    cold, conf = judge["is_cold_room"], judge["confidence"]
    rows = fb.reaction_window
    if verdict == "positive" and not emoji["has_clear_positive"]:
        if not rows:
            verdict, sig, cold, conf = "neutral", "natural_closure", False, min(conf, .45)
        elif all(is_perfunctory_followup(f) for f in quality.attributed(rows)):
            conf = min(conf, .48)
            if sig == "explicit_positive":
                sig = "continued_engagement"
    if cold:
        conf = min(conf, .85)
    return quality.calibrate(fb, rows, judge, verdict, sig, cold, conf, emoji)


def _legacy_origin(fb: UtteranceFeedback) -> dict:
    """Recover the original calibrated score for rows saved before judge inputs existed."""
    bd = fb.reward_breakdown
    verdict = bd.get("verdict") or fb.verdict
    signal = bd.get("signal_type") or fb.signal_type
    cold = bool(bd.get("is_cold_room", fb.is_cold_room))
    conf = cfg_float(bd, "auto_confidence", cfg_float(bd, "confidence", fb.confidence))
    reward = cfg_float(bd, "base_reward_before_emoji", fb.reward - fb.emoji_reaction_bonus)
    if fb.human_verdict or (verdict, signal, cold) != (fb.verdict, fb.signal_type, fb.is_cold_room):
        reward = compute_reward(verdict, signal, cold, conf)[0]
    return dict(verdict=verdict, signal_type=signal, is_cold_room=cold, confidence=conf,
                reward=cfg_float(bd, "auto_reward", reward), legacy_outcome="is_timing_miss" not in bd)


def set_layer(fb: UtteranceFeedback) -> None:
    fb.reward_breakdown.update(is_timing_miss=is_timing_miss(fb), feedback_layer=classify_feedback_layer(fb))


def score_reactions(fb: UtteranceFeedback, emoji: dict[str, Any], *, judge: dict | None = None) -> UtteranceFeedback:
    """Project from an immutable judge input or legacy base, never the previous emoji override."""
    bd = dict(fb.reward_breakdown)
    judge = judge or bd.get("judge_input")
    if not judge and needs_review(fb):
        bd.update(rating_conflict=True, insufficient=True, original_verdict=fb.verdict,
                  original_signal=fb.signal_type, final=0., previous_reward=fb.reward)
        return replace(fb, reward_breakdown=bd, reward=0., emoji_reaction_bonus=0.)
    if judge and contrary(judge["verdict"], judge["signal_type"]):
        bd.update(judge_input=judge, original_verdict=judge["verdict"], original_signal=judge["signal_type"],
                  rating_conflict=True, insufficient=True, dimensions={}, base=0., final=0.,
                  verdict="neutral", signal_type="insufficient_evidence", is_cold_room=False)
        result = replace(fb, verdict="neutral", signal_type="insufficient_evidence", is_cold_room=False,
                         confidence=0., reward=0., reward_breakdown=bd, emoji_reaction_bonus=0.)
        set_layer(result)
        return result
    if judge:
        verdict, sig, cold, conf, evidence = _calibrate(fb, judge, emoji)
        base, breakdown = compute_reward(verdict, sig, cold, conf)
        bd.update(breakdown, **evidence, judge_input=judge)
    else:
        origin = bd.get("emoji_origin") or _legacy_origin(fb)
        bd["emoji_origin"] = origin
        verdict, sig = origin["verdict"], origin["signal_type"]
        cold, conf, base = origin["is_cold_room"], origin["confidence"], origin["reward"]
    bd.update(auto_reward=base, auto_confidence=conf)
    bonus = 0.0 if bd.get("soft_boundary") else float(emoji["bonus"])
    if cold and emoji["has_clear_positive"] and bonus >= .15:
        verdict, sig, cold, base = "positive", "explicit_positive", False, .55
    elif verdict == "neutral" and emoji["has_clear_negative"] and bonus <= -.18:
        verdict, sig, cold, base = "negative", "explicit_negative", False, -.35
    reward = round(max(-1.0, min(1.0, base + bonus)), 4)
    # Keep the observed bonus for audit. A weak reaction cannot reverse a label.
    reward = max(0., reward) if verdict == "positive" else min(0., reward) if verdict == "negative" else 0.
    bd.update(verdict=verdict, signal_type=sig, is_cold_room=cold, final=reward)
    if fb.emoji_reactions or bonus:
        bd.update(base_reward_before_emoji=base, emoji_reaction_bonus=bonus, emoji_summary=emoji["summary"])
    else:
        for key in ("base_reward_before_emoji", "emoji_reaction_bonus", "emoji_summary"):
            bd.pop(key, None)
    result = replace(fb, verdict=verdict, signal_type=sig, is_cold_room=cold, confidence=conf,
                     reward=reward, reward_breakdown=bd, emoji_reaction_bonus=bonus)
    set_layer(result)
    return result


def contribution(fb: UtteranceFeedback) -> tuple[str, bool]:
    """The evaluator never credits a natural closure, timing error or insufficient evidence."""
    bd = fb.reward_breakdown
    origin = bd.get("rating_origin") or {}
    if needs_review(fb) or bd.get("rating_conflict") and not fb.human_verdict:
        return "", False
    if fb.human_verdict:
        if "outcome_verdict" in origin and not origin.get("settled"):
            return origin["outcome_verdict"], origin["outcome_cold"]
        if bd.get("manual_layer") in ("timing", "discard") or is_timing_miss(fb):
            return "", False
        return fb.human_verdict, fb.is_cold_room
    if bd.get("insufficient") or fb.signal_type == "natural_closure":
        return "", False
    # Early stores credited cold-room outcomes, before timing errors were separated.
    origin = bd.get("emoji_origin") or {}
    legacy = origin.get("legacy_outcome") and fb.signal_type == origin.get("signal_type")
    if bd.get("is_timing_miss") and not legacy:
        return "", False
    return fb.verdict, fb.is_cold_room


def reconcile(feedback, before: UtteranceFeedback, after: UtteranceFeedback) -> None:
    """Apply only the changed automatic contribution, including reactions deferred during review."""
    if not (before.injected_case_ids or before.injected_lesson_ids):
        return
    old, old_cold = contribution(before)
    new, new_cold = contribution(after)
    if (old, old_cold) != (new, new_cold):
        feedback.apply_closed_loop_delta(
            before.injected_case_ids, before.injected_lesson_ids,
            old_verdict=old, old_cold=old_cold, new_verdict=new, new_cold=new_cold,
        )
