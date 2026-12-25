"""Select attributed, high-signal memories for one member's impression."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .learning import _clip
from .text_utils import scoring_excerpt

_CROWD_CUES = ("群里", "大家", "众人", "群友们", "讨论起", "聊起", "话题", "全员", "集体", "热议", "刷屏", "大讨论")
_ATOM_PRIORITY = {"relational": 3.2, "preference": 3.0, "factual": 2.4, "episodic": 1.0, "unknown": 0.7, "planned": 0.4}


def _loads_list(raw: Any, *, as_int: bool = False) -> list[Any]:
    try:
        data = json.loads(raw or "[]")
        if not isinstance(data, list):
            return []
        return [int(i) for i in data if int(i) > 0] if as_int else [str(x).strip() for x in data if str(x).strip()]
    except Exception:
        return []


def _score_member_memory(
    row: dict[str, Any], *, name_idents: list[str], ident_cf_set: set[str], member_ev_ids: set[int]
) -> tuple[float, str, list[int]] | None:
    """Score memory for personal impression relevance; return None to filter crowd-recap bystander logs."""
    content = str(row.get("content") or "").strip()
    if not content:
        return None
    entities, ev_ids = _loads_list(row.get("entities_json")), _loads_list(row.get("evidence_ids_json"), as_int=True)
    content_cf = content.casefold()
    by_ev = bool(member_ev_ids and (set(ev_ids) & member_ev_ids))
    in_entities = any(e.casefold() in ident_cf_set for e in entities)
    mentions = sum(content_cf.count(nm.casefold()) for nm in name_idents)
    if not by_ev and not in_entities and mentions == 0:
        return None

    atom_type = str(row.get("atom_type") or "unknown").strip().lower()
    crowd_hits = sum(1 for cue in _CROWD_CUES if cue in content)
    is_lead = any(nm.casefold() in content[:45].casefold() for nm in name_idents)
    if (len(content) >= 280 and mentions <= 1 and not is_lead and (not by_ev or crowd_hits >= 2)) or (
        atom_type == "episodic" and len(content) >= 240 and crowd_hits >= 2 and mentions <= 1 and not is_lead
    ):
        return None

    score = (
        _ATOM_PRIORITY.get(atom_type, 0.7) + float(row.get("importance") or 0.5)
        + (1.2 if is_lead else 0.0) + (0.8 if in_entities else 0.0) + (0.7 if by_ev else 0.0)
        + min(1.2, mentions * 0.4) - 0.5 * crowd_hits
        + (0.6 if len(content) <= 140 else (-0.8 if len(content) >= 260 else 0.0))
    )
    excerpt = scoring_excerpt(" ".join(name_idents[:3]), content, target_chars=180) if (len(content) > 200 and name_idents) else _clip(content, 200)
    return score, excerpt, ev_ids


def select_memories(store, umo, mid, mem_rows, name_idents, ident_cf_set, names):
    """Return personal excerpts and only their first-party evidence."""
    sample_ev_ids = []
    linked_ids = list({eid for row in mem_rows for eid in _loads_list(row.get("evidence_ids_json"), as_int=True)})
    by_author = set()
    for offset in range(0, len(linked_ids), 400):
        part = linked_ids[offset:offset + 400]
        marks = ",".join("?" for _ in part)
        by_author.update(r["id"] for r in store.fetchall(
            f"SELECT id FROM evidence WHERE umo=? AND sender_id=? AND role='user' AND hidden=0 AND id IN ({marks})",
            (umo, mid, *part),
        ))

    def attributed(row):
        ids = _loads_list(row.get("evidence_ids_json"), as_int=True)
        if ids:
            return bool(by_author.intersection(ids))
        # Keep a clearly attributed historical note, but not unlinked crowd recaps or
        # a v1 summary whose only match is a mention of somebody else.
        text = row["content"]
        if len(text) > 180 or row["atom_type"] in {"planned", "unknown"}:
            return False
        if re.search(r"(?<![0-9])" + re.escape(mid) + r"(?![0-9])", text[:48]):
            return True
        entities = _loads_list(row.get("entities_json"))
        return any(name in entities and text.startswith(name) for name in names)

    scored_mems = [
        (res[0], float(r["created_at"] or 0.0), str(r["atom_type"]), res[1], res[2])
        for r in mem_rows
        if attributed(r)
        if (res := _score_member_memory(r, name_idents=name_idents, ident_cf_set=ident_cf_set, member_ev_ids=by_author)) is not None
    ]
    scored_mems.sort(key=lambda x: (-x[0], -x[1]))
    chosen_mems, seen_mem, old_cutoff = [], set(), time.time() - 14.0 * 86400.0
    for _, _, atype, ex, m_eids in scored_mems:
        if len(chosen_mems) >= 10:
            break
        if ex.casefold() not in seen_mem:
            seen_mem.add(ex.casefold())
            chosen_mems.append(f"[{atype}] {ex}")
            sample_ev_ids.extend([i for i in m_eids if i in by_author][:2])
    for _, cts, atype, ex, m_eids in scored_mems:
        if len(chosen_mems) >= 14:
            break
        if 0 < cts < old_cutoff and ex.casefold() not in seen_mem:
            seen_mem.add(ex.casefold())
            chosen_mems.append(f"[{atype}·历史] {ex}")
            sample_ev_ids.extend([i for i in m_eids if i in by_author][:2])
    return chosen_mems, sample_ev_ids
