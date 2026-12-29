"""Persist one platform turn and its synchronous side effects atomically."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from chat_dynamics.sdk import TurnEvent

from ..models import EvidenceTurn
from ..store.evidence_ingress import save_turn
from ..store.quote_links import record
from . import continuation
from .command_helpers import normalize_persona_id
from .preference_access import contributors, learnable
from .runtime_bg import cfg_float
from .runtime_helpers import _clean_mentioned_ids
from .text_utils import index_text

if TYPE_CHECKING:
    from .runtime import DynamicsMemoryRuntime


def ingest_turn(runtime: DynamicsMemoryRuntime, event: TurnEvent) -> EvidenceTurn | None:
    store, cfg = runtime.store, runtime.config
    turn = EvidenceTurn(
        umo=event.umo, group_id=event.group_id, persona_id=normalize_persona_id(event.persona_id, cfg),
        sender_id=event.sender_id, sender_name=event.sender_name, role="assistant" if event.is_bot else "user",
        text=event.text[:4000], message_id=str(event.message_id or "").strip(),
        timestamp=event.timestamp, metadata=dict(event.metadata or {}),
    )
    if event.mentions_bot:
        turn.metadata["mentions_bot"] = True
    tokens = index_text(turn.text, tokenizer=str(cfg.get("tokenizer", "builtin")))
    with store.transaction() as conn:
        # Lock before checking so two simultaneous deliveries (including separate
        # SQLite connections) cannot both insert. Hidden rows still count as seen.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if not learnable(runtime._hub, turn.umo, turn.sender_id, turn.metadata):
            return None
        if cfg.get("learning_enabled") is False:
            turn.metadata["social_learning_disabled"] = True
        saved, inserted = save_turn(store, turn, tokens)
        if not inserted:
            return None
        if event.is_bot or turn.hidden:
            return saved
        continuation.capture(runtime.followup_queue, saved)
        meta = turn.metadata
        if cfg.get("feedback_learning_enabled", True) and meta.get("reply_to_id"):
            wait = max(0, cfg_float(cfg, "feedback_window_min_seconds", 60),
                       cfg_float(cfg, "feedback_window_max_seconds", 300))
            record(store, saved, wait, config=cfg)
        if cfg.get("learning_enabled", True) and cfg.get("learning_group_relations_enabled", True):
            runtime.relation_store.record_turn_interaction(
                turn.umo, turn.sender_id, turn.sender_name, turn.timestamp, text=turn.text[:400],
                adjacency_window_s=max(0.0, cfg_float(cfg, "learning_relation_adjacency_window_seconds", 90.0)),
                adjacency_weight=max(0.0, cfg_float(cfg, "learning_relation_adjacency_weight", 1.5)),
                reply_to_id=str(meta.get("reply_to_sender_id") or meta.get("reply_sender_id") or "").strip(),
                reply_weight=max(0.0, cfg_float(cfg, "learning_relation_reply_weight", 8.0)),
                mentioned_ids=_clean_mentioned_ids(meta.get("mentioned_ids")),
                at_weight=max(0.0, cfg_float(cfg, "learning_relation_at_weight", 5.0)),
            )
        return saved


def claim_delivery(conn, event, store):
    """Reserve every segment atomically with the delivered evidence and its derived state."""
    meta = event.metadata or {}
    keys = {"platform:" + str(mid).strip() for mid in (meta.get("platform_msg_ids") or []) if str(mid or "").strip()}
    if bot_id := str(meta.get("bot_msg_id") or "").strip():
        keys.add("internal:" + bot_id)
    if not keys:
        fingerprint = store.dumps_json([event.persona_id, event.timestamp, meta.get("trigger_msg_id"), event.reply_text])
        keys.add("legacy:" + hashlib.sha256(fingerprint.encode()).hexdigest())
    seen = any(conn.execute("SELECT 1 FROM memory_delivery_keys WHERE umo=? AND receipt=?",
                            (event.umo, key)).fetchone() for key in keys)
    conn.executemany("INSERT OR IGNORE INTO memory_delivery_keys VALUES(?,?)", [(event.umo, k) for k in keys])
    return not seen


def delivery_allowed(runtime, event):
    meta = event.metadata or {}
    target = str(meta.get("trigger_sender_id") or "")
    if not runtime._is_umo_allowed(event.umo, event.group_id, sender_id=target):
        return False
    if not learnable(runtime._hub, event.umo, target, meta):
        return False
    if runtime.config.get("access_control_whitelist_enabled") or runtime.config.get("access_control_disabled_ids"):
        authors = contributors(target, meta) - {"bot", "self"}
        return all(runtime._is_umo_allowed(event.umo, event.group_id, sender_id=uid) for uid in authors)
    return True
