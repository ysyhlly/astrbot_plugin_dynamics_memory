"""Apply an operator edit as a single feedback state transition."""

from __future__ import annotations

from dataclasses import replace

from ..models import UtteranceFeedback
from ..store.feedback_codec import _HUMAN_REWARD
from .feedback_emoji import compute_emoji_score_for_config
from .feedback_scoring import contribution, score_reactions, set_layer
from .feedback_utils import cfg_float, compute_reward


def _restore(fb: UtteranceFeedback, config: dict) -> UtteranceFeedback:
    bd = fb.reward_breakdown
    origin = bd.pop("rating_origin", {})
    # Older reviews did not save an exact snapshot. Prefer their automatic fields.
    conf = cfg_float(origin, "confidence", cfg_float(bd, "auto_confidence", cfg_float(bd, "confidence", fb.confidence)))
    cold = bool(origin.get("is_cold_room", bd.get("is_cold_room", fb.is_cold_room)))
    base = cfg_float(bd, "base_reward_before_emoji",
                     cfg_float(bd, "auto_reward", compute_reward(fb.verdict, fb.signal_type, cold, conf)[0]))
    fb.window_status = origin.get("window_status") or ("evaluated" if fb.verdict else "pending")
    fb.reward = cfg_float(origin, "reward", round(max(-1., min(1., base + fb.emoji_reaction_bonus)), 4))
    fb.is_cold_room, fb.confidence = cold, max(0., min(1., conf))
    fb.emoji_reaction_bonus = cfg_float(origin, "bonus", fb.emoji_reaction_bonus)
    bd.pop("human_verdict", None)
    if bd.pop("reactions_during_review", False):
        emoji = compute_emoji_score_for_config(fb.emoji_reactions, config)
        if fb.window_status == "evaluated":
            fb = score_reactions(fb, emoji)
        else:
            fb.emoji_reaction_bonus = emoji["bonus"]
    fb.reward_breakdown.update(source="auto", confidence=fb.confidence, reward=fb.reward, final=fb.reward)
    return fb


def review_case(
    current: UtteranceFeedback, *, human_verdict, human_rewrite, manual_layer, review, config,
) -> UtteranceFeedback:
    """A demo verifies the rewrite. Only a rating replaces a verdict and closes the window."""
    fb = replace(current, reward_breakdown=dict(current.reward_breakdown))
    bd = fb.reward_breakdown
    if human_rewrite is not None:
        fb.human_rewrite = str(human_rewrite).strip()[:2000]
    if human_verdict is not None:
        fb.human_verdict = str(human_verdict).strip().lower()
        if fb.human_verdict and fb.human_verdict not in _HUMAN_REWARD:
            raise ValueError("无效的人工评级")
        if (not fb.human_verdict or fb.human_verdict != current.human_verdict
                or (fb.human_verdict != "negative" and bd.get("manual_layer") == "timing")):
            bd.pop("manual_layer", None)
        if fb.human_verdict:
            if not current.human_verdict:
                old, old_cold = contribution(current)
                bd["rating_origin"] = dict(
                    outcome_verdict=old, outcome_cold=old_cold,
                    window_status=current.window_status, reward=current.reward, confidence=current.confidence,
                    is_cold_room=current.is_cold_room, bonus=current.emoji_reaction_bonus,
                )
                bd["auto_confidence"] = current.confidence
            fb.reward = _HUMAN_REWARD[fb.human_verdict]
            fb.confidence, fb.window_status = 1.0, "evaluated"
            fb.is_cold_room = fb.human_verdict == "negative" and bool(
                bd.get("rating_origin", {}).get("is_cold_room", current.is_cold_room)
            )
            bd.update(source="human_override", human_verdict=fb.human_verdict, reward=fb.reward, final=fb.reward)
        elif current.human_verdict:
            fb = _restore(fb, config or {})
            bd = fb.reward_breakdown
    if manual_layer is not None:
        if manual_layer not in ("timing", "content", "discard", ""):
            raise ValueError("无效的审核类型")
        if manual_layer == "timing" and fb.human_verdict != "negative":
            raise ValueError("时机误判需要负向评级")
        if manual_layer:
            bd["manual_layer"] = manual_layer
        else:
            bd.pop("manual_layer", None)
        if review is not None:
            bd["review"] = review
    if human_verdict is not None or human_rewrite is not None:
        fb.human_verified = bool(fb.human_verdict or fb.human_rewrite)
    set_layer(fb)
    return fb
