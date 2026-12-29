"""Bounded exact-name lookup for dashboard previews, including nickname subjects."""

from __future__ import annotations

import json

from chat_dynamics.sdk.growth import group_id

from ..store import trait_sources

_MAX_MATCHES = 64


def preview_rows(store, room, persona, name):
    """A partial roster cannot establish uniqueness. Return no match on overflow."""
    limit = _MAX_MATCHES + 1
    needle = name.casefold()
    nicknames = store.fetchall(
        """SELECT id,umo,name,aliases_json,subjects_json FROM chronicle_culture
           WHERE umo=? AND kind='nickname' AND status='approved' AND (
               memory_fold(name)=? OR EXISTS (
                   SELECT 1 FROM json_each(CASE WHEN json_valid(aliases_json) THEN aliases_json ELSE '[]' END)
                   WHERE type='text' AND memory_fold(value)=?))
           ORDER BY updated_at DESC LIMIT ?""",
        (room, needle, needle, limit),
    )
    terms = {needle}
    for row in nicknames:
        subjects = store.loads_json(row["subjects_json"], [])
        if isinstance(subjects, list):
            terms.update(x.strip().casefold() for x in subjects if isinstance(x, str) and x.strip())
    if max(len(terms), len(nicknames)) > _MAX_MATCHES:
        return None
    keys = json.dumps(sorted(terms))
    social = store.fetchall(
        """SELECT umo,member_id,member_name,message_count FROM social_members
           WHERE umo=? AND (memory_fold(member_name) IN (SELECT value FROM json_each(?))
               OR memory_fold(member_id) IN (SELECT value FROM json_each(?)))
           ORDER BY last_seen DESC LIMIT ?""",
        (room, keys, keys, limit),
    )
    # An ID can anchor a subject but is not itself a new display name.
    evidence = store.fetchall(
        """SELECT DISTINCT umo, sender_id, CASE WHEN memory_fold(sender_name) IN (SELECT value FROM json_each(?))
                 THEN trim(sender_name) ELSE '' END AS sender_name, 0 AS cnt
           FROM evidence WHERE umo=? AND group_id IN ('',?) AND hidden=0 AND role='user'
           AND (?='' OR persona_id IN ('',?)) AND (memory_fold(sender_name) IN (SELECT value FROM json_each(?))
               OR memory_fold(sender_id) IN (SELECT value FROM json_each(?)))
           LIMIT ?""",
        (keys, room, group_id(room), persona, persona, keys, keys, limit),
    )
    cards = store.fetchall(
        f"""SELECT id,revision,umo,member_id,value_json,status FROM learning_traits
           WHERE umo=? AND category='impression' AND status IN ('active','hidden')
           AND (?='' OR persona_id IN ('',?)) AND CASE WHEN json_valid(value_json) THEN (
               memory_fold(member_id) IN (SELECT value FROM json_each(?))
               OR memory_fold(json_extract(value_json,'$.member_name')) IN (SELECT value FROM json_each(?))
               OR EXISTS (SELECT 1 FROM json_each(value_json,'$.aliases') WHERE type='text'
                   AND memory_fold(value) IN (SELECT value FROM json_each(?)))) ELSE 0 END
           AND (status='hidden' OR ({trait_sources.VISIBLE}))
           ORDER BY updated_at DESC LIMIT ?""",
        (room, persona, persona, keys, keys, keys, limit),
    )
    if max(len(social), len(evidence), len(cards)) > _MAX_MATCHES:
        return None
    return social, evidence, cards, nicknames
