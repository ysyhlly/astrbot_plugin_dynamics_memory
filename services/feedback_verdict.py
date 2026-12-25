"""One decision for learning, export and operator review, including legacy scores."""

from __future__ import annotations

import math

from .feedback_utils import SIGNAL_TO_VERDICT

SIGNALS = {"negative": "explicit_negative", "neutral": "natural_closure", "positive": "explicit_positive"}


def effective_signal(case):
    if case.human_verdict:
        if case.reward_breakdown.get("manual_layer") == "timing" and case.human_verdict == "negative":
            return "cold_room_ignored"
        return SIGNALS.get(case.human_verdict, "")
    return case.signal_type


def contrary(verdict, signal):
    return isinstance(signal, str) and signal in SIGNAL_TO_VERDICT and SIGNAL_TO_VERDICT[signal] != verdict


def conflict(verdict, signal, reward, human, breakdown):
    """A demonstration alone never clears an inconsistent rating."""
    if not isinstance(breakdown, dict) or not math.isfinite(reward):
        return True
    if not human:
        judge = breakdown.get("judge_input") or {}
        if (not isinstance(judge, dict) or breakdown.get("rating_conflict")
                or contrary(verdict, signal) or contrary(judge.get("verdict"), judge.get("signal_type"))
                or contrary(breakdown.get("original_verdict"), breakdown.get("original_signal"))):
            return True
    effective = human or verdict
    return (effective not in SIGNALS and bool(effective)
            or reward > 0 and effective != "positive" or reward < 0 and effective != "negative")


def needs_review(case):
    return case.window_status == "evaluated" and conflict(
        case.verdict, case.signal_type, case.reward, case.human_verdict, case.reward_breakdown
    )
