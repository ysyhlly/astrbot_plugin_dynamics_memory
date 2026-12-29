"""Batch policy and bounded, content-free operating counters for local extraction."""
from __future__ import annotations

import re
import time
from collections import Counter, deque

from ..store.chronicle_sources import revoked

TAIL_SECONDS = 1800.0
# Coalesce neighbours only when the oldest item is due. Preserve recent context.
TAIL_NEIGHBOR_SECONDS = 900.0
BUSY_BATCH = 10
BASE_BATCH = 7
_MAX_DENSE_CHARS = 1000
_HIGH_VALUE = re.compile(r"记住|不是|改成|更正|纠正|从不|不喜欢|以后|搬到|承诺|约定|取消|改期|计划|答应|宠物|叫做")
_MEDIA_ONLY = re.compile(r"(?:\[(?:图片|表情|动画表情|Image|Sticker|Emoji)\]\s*)+", re.I)


def text_evidence(turns):
    """Exclude unaddressed media placeholders from the text model, never from the evidence store."""
    visible = [t for t in turns if not revoked(t.metadata)]
    quoted = {str(t.metadata["reply_to_id"]) for t in visible if t.metadata.get("reply_to_id")}
    anchored = ("reply_to_id", "reply_to_sender_id", "reply_sender_id", "quoted_author_id", "reply_text",
                "reply_to_text", "mentioned_ids", "mentions_bot", "reply_to_bot")
    return [t for t in visible if not _MEDIA_ONLY.fullmatch(t.text.strip()) or t.message_id in quoted
            or any(t.metadata.get(key) for key in anchored)]


def local_limit(turns, threshold: int, limit: int) -> int:
    """Only widen short bursts. Keep strong factual signals and long turns in smaller batches."""
    if limit < BUSY_BATCH or len(turns) < max(BUSY_BATCH, threshold):
        return BASE_BATCH
    first = turns[:BUSY_BATCH]
    if (first[-1].timestamp - first[0].timestamp > 240 and len(turns) < max(24, threshold * 2)
            or len({t.persona_id for t in first}) > 1
            or sum(len(t.text[:400]) for t in first) > _MAX_DENSE_CHARS
            or sum(bool(_HIGH_VALUE.search(t.text)) for t in first) > 4):
        return BASE_BATCH
    return BUSY_BATCH


class BatchStats:
    """In-memory only: no prompts, UMO, sender IDs, generated content or keys."""
    def __init__(self):
        self.totals = Counter()
        self.recent = deque(maxlen=80)

    def note(self, result, elapsed):
        size = int(result.get("batch_size") or result.get("processed_turns") or 0)
        if not size:
            return
        if result.get("error"):
            status = "split" if result.get("split") else "deferred" if result.get("deferred") else "retry"
        elif result.get("skipped"):
            status = "filtered"
        elif not any(result.get(k) for k in ("memories_added", "traits_queued", "events_admitted",
                                              "events_queued", "culture_approved", "culture_queued")):
            status = "empty"
        else:
            status = "stored"
        self.totals[status] += 1
        self.totals["processed"] += result.get("processed_turns", 0)
        self.totals["widened"] += int(size > BASE_BATCH)
        self.totals.update({f"relation_{k}": v for k, v in result.get("relations", {}).items()})
        self.recent.append({"at": int(time.time()), "size": size, "outcome": status,
                            "memories": result.get("memories_added", 0), "duration_ms": round(elapsed * 1000)})

    def summary(self):
        return {"totals": self.totals.copy(), "recent": list(self.recent.copy())[-16:]}
