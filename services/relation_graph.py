"""Social relations graph builder (label propagation clusters) & lazy-Pillow PNG renderer."""

from __future__ import annotations

import io
import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..store import UnifiedMemoryStore

_TONE_ALIASES = {"all": "all", "全部": "all", "friendly": "友好", "友好": "友好", "hostile": "互怼", "互怼": "互怼", "neutral": "中性", "中性": "中性"}
_PALETTE_LIGHT = ("#2d6a4f", "#c96a3a", "#3a6ea5", "#8a5a8c", "#b5832b", "#2a8a8a", "#b5423f", "#5b7c42")
_PALETTE_DARK = ("#52b788", "#e88d5a", "#6ca6dc", "#c28ec4", "#dfb055", "#56bdbd", "#e06c68", "#8eb868")


def _intimacy_level(score: float, active_days: int) -> str:
    if score >= 200.0 or active_days >= 20:
        return "挚友"
    if score >= 60.0 or active_days >= 7:
        return "熟络"
    return "常互动" if score >= 15.0 else "初识"


def _relation_tone(friendly: float, hostile: float) -> str:
    if friendly > hostile * 1.5 and friendly >= 0.5:
        return "友好"
    if hostile > friendly * 1.5 and hostile >= 0.5:
        return "互怼"
    return "中性"


def _load_graph_inputs(
    store: UnifiedMemoryStore, umo: str
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    where = "WHERE umo = ?" if umo else ""
    params = (umo,) if umo else ()
    hide_sql = "SELECT umo, target_id FROM privacy_hides WHERE target_type = 'member'" + (" AND umo = ?" if umo else "")
    hidden_pairs = {(str(r["umo"]), str(r["target_id"])) for r in store.fetchall(hide_sql, params)}

    names: dict[str, str] = {}
    msg_counts: dict[str, int] = defaultdict(int)
    for r in store.fetchall(
        f"SELECT umo, member_id, member_name, message_count FROM social_members {where} ORDER BY last_seen DESC",
        params,
    ):
        ru, uid = str(r["umo"]), str(r["member_id"])
        if (ru, uid) in hidden_pairs:
            continue
        if uid not in names and r["member_name"]:
            names[uid] = str(r["member_name"])
        msg_counts[uid] += int(r["message_count"] or 0)
    for r in store.fetchall(
        "SELECT umo, sender_id, sender_name FROM evidence WHERE hidden=0 "
        + ("AND umo=? " if umo else "") + "ORDER BY timestamp DESC, id DESC LIMIT 2000",
        params,
    ):
        ru, uid = str(r["umo"]), str(r["sender_id"])
        if (ru, uid) in hidden_pairs:
            continue
        if uid not in names and r["sender_name"]:
            names[uid] = str(r["sender_name"])

    if umo:
        raw_edges = store.fetchall("SELECT * FROM social_relations WHERE umo = ? ORDER BY score DESC", (umo,))
    else:
        raw_edges = store.fetchall(
            """
            SELECT CASE WHEN COUNT(*)=1 THEN MIN(sr.umo) ELSE '' END AS umo, COUNT(*) AS scope_count,
                   sr.member_a, sr.member_b, SUM(sr.score) AS score, SUM(sr.hits) AS hits,
                   SUM(sr.friendly_score) AS friendly_score, SUM(sr.hostile_score) AS hostile_score,
                   SUM(sr.directed_hits) AS directed_hits, SUM(sr.reply_hits) AS reply_hits,
                   SUM(sr.at_hits) AS at_hits, MAX(sr.active_days) AS active_days,
                   CASE WHEN COUNT(*)=1 THEN MIN(sr.reasons) ELSE '' END AS reasons, MAX(sr.last_ts) AS last_ts
            FROM social_relations sr
            WHERE NOT EXISTS (
                SELECT 1 FROM privacy_hides ph
                WHERE ph.umo = sr.umo AND ph.target_type = 'member'
                  AND (ph.target_id = sr.member_a OR ph.target_id = sr.member_b)
            )
            GROUP BY sr.member_a, sr.member_b ORDER BY score DESC
            """
        )
    edges: list[dict[str, Any]] = []
    for r in raw_edges:
        ru = str(r.get("umo") or umo or "")
        a, b = str(r["member_a"]), str(r["member_b"])
        if a == b or (umo and ((umo, a) in hidden_pairs or (umo, b) in hidden_pairs)):
            continue
        score = float(r["score"] or 0.0)
        fr, ho = float(r["friendly_score"] or 0.0), float(r["hostile_score"] or 0.0)
        days = int(r["active_days"] or 0)
        edges.append({
            "umo": ru, "read_only": not umo, "aggregated": r.get("scope_count", 1) > 1,
            "source": a, "target": b, "source_name": names.get(a, a), "target_name": names.get(b, b),
            "score": round(score, 2), "hits": int(r["hits"] or 0),
            "friendly_score": round(fr, 2), "hostile_score": round(ho, 2),
            "directed_hits": int(r["directed_hits"] or 0), "reply_hits": int(r["reply_hits"] or 0),
            "at_hits": int(r["at_hits"] or 0), "active_days": days,
            "intimacy_level": _intimacy_level(score, days), "tone": _relation_tone(fr, ho),
            "reasons": str(r["reasons"] or ""), "last_ts": float(r["last_ts"] or 0.0),
        })
    return edges, names, msg_counts


def _resolve_center(center_query: str, candidates: set[str], names: dict[str, str], activity: dict[str, float]) -> str:
    q = str(center_query or "").strip()
    if not q:
        return ""
    if q in candidates:
        return q
    q_low = q.casefold()
    exact = [u for u in candidates if names.get(u, "").casefold() == q_low]
    if exact:
        return max(exact, key=lambda u: (activity.get(u, 0.0), u))
    partial = [u for u in candidates if q_low in names.get(u, "").casefold() or q_low in u.casefold()]
    return max(partial, key=lambda u: (activity.get(u, 0.0), u)) if partial else ""


def _label_propagation(
    node_ids: list[str], edges: list[dict[str, Any]], weighted: dict[str, float], degrees: dict[str, int], names: dict[str, str]
) -> tuple[dict[str, int], dict[int, str], list[dict[str, Any]]]:
    """Deterministic weighted label propagation (max 12 iterations)."""
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for e in edges:
        w = max(0.01, float(e["score"]))
        adj[e["source"]].append((e["target"], w))
        adj[e["target"]].append((e["source"], w))

    ordered = sorted(node_ids, key=lambda u: (-weighted.get(u, 0.0), u))
    rank = {u: idx for idx, u in enumerate(ordered)}
    labels = {u: u for u in ordered}
    for _ in range(12):
        changed = False
        for u in ordered:
            nbrs = adj.get(u)
            if not nbrs:
                continue
            votes: dict[str, float] = defaultdict(float)
            for v, w in nbrs:
                votes[labels[v]] += w
            best = max(votes, key=lambda lbl: (votes[lbl], -rank.get(lbl, 999999)))
            if best != labels[u]:
                labels[u] = best
                changed = True
        if not changed:
            break

    groups: dict[str, list[str]] = defaultdict(list)
    for u, lbl in labels.items():
        groups[lbl].append(u)
    sorted_groups = sorted(
        groups.values(),
        key=lambda ms: (-len(ms), -max(weighted.get(m, 0.0) for m in ms), min(ms)),
    )
    node_cluster: dict[str, int] = {}
    cluster_labels: dict[int, str] = {}
    clusters_meta: list[dict[str, Any]] = []
    for cid, members in enumerate(sorted_groups):
        rep = max(members, key=lambda m: (degrees.get(m, 0), weighted.get(m, 0.0), m))
        label_str = f"小圈子·{names.get(rep, rep)[:12]}"
        cluster_labels[cid] = label_str
        for m in members:
            node_cluster[m] = cid
        clusters_meta.append({"id": cid, "label": label_str, "count": len(members)})
    return node_cluster, cluster_labels, clusters_meta


def build_social_graph(
    store: UnifiedMemoryStore,
    *,
    umo: str = "",
    mode: str = "group",
    center_id: str = "",
    hops: int = 1,
    top_n: int = 36,
    min_score: float = 0.0,
    tone: str = "all",
) -> dict[str, Any]:
    """Build group core-circle or member ego-network graph payload with community clusters."""
    eff_mode = "ego" if str(mode).strip().lower() == "ego" else "group"
    eff_hops = 2 if int(hops) == 2 else 1
    eff_top = max(10, min(int(top_n), 100))
    eff_min = max(0.0, float(min_score or 0.0))
    eff_tone = _TONE_ALIASES.get(str(tone or "all").strip().lower(), "all")

    all_edges, names, msg_counts = _load_graph_inputs(store, umo.strip())
    all_members: set[str] = set(msg_counts)
    total_weighted: dict[str, float] = defaultdict(float)
    for e in all_edges:
        all_members.update((e["source"], e["target"]))
        total_weighted[e["source"]] += e["score"]
        total_weighted[e["target"]] += e["score"]

    filtered = [e for e in all_edges if e["score"] >= eff_min and (eff_tone == "all" or e["tone"] == eff_tone)]
    activity = {u: total_weighted.get(u, 0.0) + 0.05 * msg_counts.get(u, 0) for u in all_members}

    resolved_center, selected = "", []
    if eff_mode == "ego":
        resolved_center = _resolve_center(center_id, all_members, names, activity)
        if resolved_center:
            sel_set = {resolved_center}
            hop1_scores: dict[str, float] = defaultdict(float)
            for e in filtered:
                if e["source"] == resolved_center:
                    hop1_scores[e["target"]] = max(hop1_scores[e["target"]], e["score"])
                elif e["target"] == resolved_center:
                    hop1_scores[e["source"]] = max(hop1_scores[e["source"]], e["score"])
            hop1 = sorted(hop1_scores, key=lambda u: (-hop1_scores[u], u))[: max(0, eff_top - 1)]
            sel_set.update(hop1)
            if eff_hops == 2 and len(sel_set) < eff_top:
                hop2_scores: dict[str, float] = defaultdict(float)
                hop1_set = set(hop1)
                for e in filtered:
                    a, b = e["source"], e["target"]
                    if a in hop1_set and b not in sel_set:
                        hop2_scores[b] += e["score"]
                    elif b in hop1_set and a not in sel_set:
                        hop2_scores[a] += e["score"]
                sel_set.update(sorted(hop2_scores, key=lambda u: (-hop2_scores[u], u))[: eff_top - len(sel_set)])
            selected = sorted(sel_set, key=lambda u: (u != resolved_center, -activity.get(u, 0.0), u))
    else:
        edge_nodes: set[str] = set()
        filt_w: dict[str, float] = defaultdict(float)
        for e in filtered:
            edge_nodes.update((e["source"], e["target"]))
            filt_w[e["source"]] += e["score"]
            filt_w[e["target"]] += e["score"]
        pool = edge_nodes or all_members
        selected = sorted(pool, key=lambda u: (-(filt_w.get(u, 0.0) + 0.05 * msg_counts.get(u, 0)), u))[:eff_top]

    sel_set = set(selected)
    sub_edges = [e for e in filtered if e["source"] in sel_set and e["target"] in sel_set][:400]

    degrees: dict[str, int] = defaultdict(int)
    sub_w: dict[str, float] = defaultdict(float)
    friends_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rivals_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in sub_edges:
        a, b = e["source"], e["target"]
        degrees[a] += 1
        degrees[b] += 1
        sub_w[a] += e["score"]
        sub_w[b] += e["score"]
        for u, v, vn in ((a, b, e["target_name"]), (b, a, e["source_name"])):
            if e["tone"] != "互怼":
                friends_map[u].append({"id": v, "name": vn, "score": e["score"], "tone": e["tone"]})
            if e["hostile_score"] > 0:
                rivals_map[u].append({"id": v, "name": vn, "score": e["score"], "hostile_score": e["hostile_score"]})

    node_cluster, cluster_labels, clusters_meta = _label_propagation(selected, sub_edges, sub_w, degrees, names)
    nodes = [
        {
            "id": uid, "name": names.get(uid, uid), "message_count": int(msg_counts.get(uid, 0)),
            "degree": int(degrees.get(uid, 0)), "weighted_score": round(sub_w.get(uid, 0.0), 2),
            "cluster_id": (cid := node_cluster.get(uid, 0)), "cluster_label": cluster_labels.get(cid, "小圈子"),
            "is_center": bool(resolved_center and uid == resolved_center),
            "top_friends": sorted(friends_map.get(uid, []), key=lambda x: (-x["score"], x["id"]))[:5],
            "top_rivals": sorted(rivals_map.get(uid, []), key=lambda x: (-x["hostile_score"], -x["score"], x["id"]))[:5],
        }
        for uid in selected
    ]
    scores = [e["score"] for e in sub_edges]
    return {
        "umo": umo.strip(), "mode": eff_mode, "center_id": resolved_center, "hops": eff_hops,
        "nodes": nodes, "edges": sub_edges, "clusters": clusters_meta,
        "stats": {
            "node_count": len(nodes), "edge_count": len(sub_edges), "cluster_count": len(clusters_meta),
            "avg_score": round(sum(scores) / len(scores), 2) if scores else 0.0,
            "max_score": round(max(scores), 2) if scores else 0.0,
            "total_members": len(all_members), "total_relations": len(all_edges),
        },
    }


def _find_cjk_font(size: int) -> Any:
    from PIL import ImageFont  # type: ignore[import-not-found]

    candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/Deng.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    linux_fonts = Path("/usr/share/fonts")
    if linux_fonts.is_dir():
        for f in sorted(linux_fonts.rglob("*")):
            if f.suffix.lower() in {".ttc", ".ttf", ".otf"} and any(k in f.name.lower() for k in ("cjk", "wqy", "zenhei", "microhei", "sc", "hans", "dejavu")):
                try:
                    return ImageFont.truetype(str(f), size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _clean_bitmap_text(text: str, fallback: str = "?") -> str:
    """Strip non-BMP emoji and symbol codepoints that CJK bitmap fonts draw as tofu boxes."""
    cleaned = "".join(
        ch for ch in str(text or "")
        if ord(ch) <= 0xFFFF and not (0xFE00 <= ord(ch) <= 0xFE0F) and ord(ch) != 0x200D
        and not (0x2300 <= ord(ch) <= 0x23FF) and not (0x2600 <= ord(ch) <= 0x27BF)
    ).strip()
    return cleaned or (str(fallback or "?").strip() or "?")


def _compute_node_radii(nodes: list[dict[str, Any]]) -> dict[str, float]:
    max_nw = max((float(nd.get("weighted_score") or 0.0) for nd in nodes), default=1.0) or 1.0
    return {
        str(nd["id"]): (34.0 if nd.get("is_center") else round(20.0 + math.sqrt(max(0.0, float(nd.get("weighted_score") or 0.0) / max_nw)) * 12.0, 1))
        for nd in nodes
    }


def _prune_visual_edges(edges: list[dict[str, Any]], *, center_id: str = "", max_per_node: int = 4) -> list[dict[str, Any]]:
    """Keep strongest top-K edges per node (plus all ego-center edges) to avoid dense hairballs."""
    if len(edges) <= 24:
        return list(edges)
    kept: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for e in sorted(edges, key=lambda x: (-float(x["score"]), str(x["source"]), str(x["target"]))):
        u, v = str(e["source"]), str(e["target"])
        is_c = bool(center_id and (u == center_id or v == center_id))
        if is_c or (counts[u] < max_per_node and counts[v] < max_per_node) or counts[u] == 0 or counts[v] == 0:
            kept.append(e)
            counts[u] += 1
            counts[v] += 1
    return kept


def _layout_graph(
    nodes: list[dict[str, Any]], edges: list[dict[str, Any]], *, mode: str, width: float = 1600.0, height: float = 1100.0
) -> dict[str, tuple[float, float]]:
    """Spacious Fruchterman-Reingold layout with 3.5x repulsion, degree-damped springs & collision separation."""
    n = len(nodes)
    if n == 0:
        return {}
    margin_x, top_y, bottom_y = 120.0, 148.0, 132.0
    cx, cy = width / 2.0, top_y + (height - top_y - bottom_y) / 2.0
    rx, ry = (width - 2.0 * margin_x) * 0.44, (height - top_y - bottom_y) * 0.44
    radii = _compute_node_radii(nodes)

    pos: dict[str, list[float]] = {}
    pinned: set[str] = set()
    ordered = sorted(nodes, key=lambda nd: (not nd.get("is_center"), nd.get("cluster_id", 0), -float(nd.get("weighted_score", 0.0)), nd["id"]))
    if mode == "ego" and ordered and ordered[0].get("is_center"):
        center = str(ordered[0]["id"])
        pos[center], _ = [cx, cy], pinned.add(center)
        rest = ordered[1:]
        inner_n, outer_n = min(10, len(rest)), max(0, len(rest) - min(10, len(rest)))
        for idx, nd in enumerate(rest):
            if idx < inner_n:
                ang, sc = 2.0 * math.pi * idx / max(1, inner_n) - math.pi / 2.0, 0.56
            else:
                ang, sc = 2.0 * math.pi * (idx - inner_n) / max(1, outer_n) - math.pi / 2.0 + math.pi / max(1, outer_n), 0.94
            pos[str(nd["id"])] = [cx + rx * sc * math.cos(ang), cy + ry * sc * math.sin(ang)]
    else:
        clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for nd in ordered:
            clusters[int(nd.get("cluster_id", 0))].append(nd)
        cids = sorted(clusters)
        num_c = max(1, len(cids))
        for c_idx, cid in enumerate(cids):
            members = clusters[cid]
            if num_c == 1:
                ccx, ccy, sub_rx, sub_ry = cx, cy, rx * 0.9, ry * 0.9
            else:
                c_ang = 2.0 * math.pi * c_idx / num_c - math.pi / 2.0
                ccx, ccy, sub_rx, sub_ry = cx + rx * 0.52 * math.cos(c_ang), cy + ry * 0.52 * math.sin(c_ang), rx * 0.42, ry * 0.42
            for m_idx, nd in enumerate(members):
                m_ang = 2.0 * math.pi * m_idx / max(1, len(members)) - math.pi / 3.0
                ring = 0.35 + 0.62 * math.sqrt((m_idx + 1) / max(1, len(members)))
                pos[str(nd["id"])] = [
                    min(width - margin_x, max(margin_x, ccx + sub_rx * ring * math.cos(m_ang))),
                    min(height - bottom_y, max(top_y, ccy + sub_ry * ring * math.sin(m_ang))),
                ]
    if n <= 1:
        return {k: (v[0], v[1]) for k, v in pos.items()}

    deg: dict[str, int] = defaultdict(int)
    for e in edges:
        deg[str(e["source"])] += 1
        deg[str(e["target"])] += 1
    area = max(1.0, (width - 2.0 * margin_x) * (height - top_y - bottom_y))
    k_opt, max_e, ids = math.sqrt(area / n) * 1.15, max((float(e["score"]) for e in edges), default=1.0) or 1.0, [str(nd["id"]) for nd in ordered]

    for step in range(72):
        disp = {u: [0.0, 0.0] for u in ids}
        for i in range(n):
            u, ux, uy = ids[i], pos[ids[i]][0], pos[ids[i]][1]
            for j in range(i + 1, n):
                v = ids[j]
                dx, dy = ux - pos[v][0], uy - pos[v][1]
                dist = math.hypot(dx, dy) or 0.01
                f = (k_opt * k_opt * 3.5) / dist
                fx, fy = (dx / dist) * f, (dy / dist) * f
                disp[u][0], disp[u][1] = disp[u][0] + fx, disp[u][1] + fy
                disp[v][0], disp[v][1] = disp[v][0] - fx, disp[v][1] - fy
        for e in edges:
            u, v = str(e["source"]), str(e["target"])
            if u not in pos or v not in pos:
                continue
            dx, dy = pos[u][0] - pos[v][0], pos[u][1] - pos[v][1]
            dist = math.hypot(dx, dy) or 0.01
            deg_scale = 1.0 / math.sqrt(max(1, deg.get(u, 1) * deg.get(v, 1)))
            f = (dist * dist / k_opt) * (0.35 + 0.65 * (float(e["score"]) / max_e)) * deg_scale * 0.55
            fx, fy = (dx / dist) * f, (dy / dist) * f
            disp[u][0], disp[u][1] = disp[u][0] - fx, disp[u][1] - fy
            disp[v][0], disp[v][1] = disp[v][0] + fx, disp[v][1] + fy
        temp = max(2.0, (width * 0.11) * (1.0 - step / 75.0))
        for u in ids:
            if u in pinned:
                continue
            dx, dy = disp[u][0] + (cx - pos[u][0]) * 0.025, disp[u][1] + (cy - pos[u][1]) * 0.025
            mag = math.hypot(dx, dy) or 0.01
            s = min(mag, temp)
            pos[u] = [min(width - margin_x, max(margin_x, pos[u][0] + (dx / mag) * s)), min(height - bottom_y, max(top_y, pos[u][1] + (dy / mag) * s))]

    # Hard pairwise collision separation (24 passes) so no two avatar rings or name pills overlap.
    for _ in range(24):
        moved = False
        for i in range(n):
            u = ids[i]
            for j in range(i + 1, n):
                v = ids[j]
                dx, dy = pos[u][0] - pos[v][0], pos[u][1] - pos[v][1]
                dist, min_dist = math.hypot(dx, dy), radii[u] + radii[v] + 56.0
                if dist < min_dist:
                    moved = True
                    if dist < 1e-4:
                        ang = 2.0 * math.pi * ((i * 31 + j * 17) % 360) / 360.0
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = dx / dist, dy / dist
                    push = (min_dist - dist) + 1.0
                    if u in pinned:
                        pos[v][0], pos[v][1] = pos[v][0] - ux * push, pos[v][1] - uy * push
                    elif v in pinned:
                        pos[u][0], pos[u][1] = pos[u][0] + ux * push, pos[u][1] + uy * push
                    else:
                        pos[u][0], pos[u][1] = pos[u][0] + ux * push * 0.5, pos[u][1] + uy * push * 0.5
                        pos[v][0], pos[v][1] = pos[v][0] - ux * push * 0.5, pos[v][1] - uy * push * 0.5
                    for node_id in (u, v):
                        if node_id not in pinned:
                            pos[node_id][0] = min(width - margin_x, max(margin_x, pos[node_id][0]))
                            pos[node_id][1] = min(height - bottom_y, max(top_y, pos[node_id][1]))
        if not moved:
            break
    return {u: (xy[0], xy[1]) for u, xy in pos.items()}


def _paste_circular_avatar(base_img: Any, avatar_bytes: bytes, cx: float, cy: float, radius: int) -> bool:
    from PIL import Image, ImageDraw, ImageOps  # type: ignore[import-not-found]

    diam = max(12, int(radius * 2))
    try:
        with Image.open(io.BytesIO(avatar_bytes)) as src:
            fitted = ImageOps.fit(src.convert("RGBA"), (diam, diam), method=Image.Resampling.LANCZOS)
    except Exception:
        return False
    mask_hi = Image.new("L", (diam * 4, diam * 4), 0)
    ImageDraw.Draw(mask_hi).ellipse((0, 0, diam * 4 - 1, diam * 4 - 1), fill=255)
    mask = mask_hi.resize((diam, diam), Image.Resampling.LANCZOS)
    base_img.paste(fitted, (int(round(cx - radius)), int(round(cy - radius))), mask)
    return True


def render_social_graph_png(
    graph: dict[str, Any],
    *,
    title: str = "",
    dark: bool = False,
    avatars: dict[str, bytes] | None = None,
) -> bytes:
    """Render a spacious 1600x1100 Botanical Paper PNG with circular QQ avatars (lazy-imports Pillow)."""
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    w, h = 1600, 1100
    bg, card = ("#121714", "#1a221d") if dark else ("#f3f4ef", "#fafbf8")
    border, ink, muted = ("#2d3a33", "#eef2ed", "#94a69b") if dark else ("#d8dfd6", "#1e2923", "#5e6e64")
    palette = _PALETTE_DARK if dark else _PALETTE_LIGHT
    tone_colors = {
        "友好": "#52b788" if dark else "#246246",
        "互怼": "#e06c68" if dark else "#b5423f",
        "中性": "#5c6f65" if dark else "#9aa89f",
    }

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img, "RGBA")
    f_title, f_sub, f_node, f_mono = _find_cjk_font(30), _find_cjk_font(17), _find_cjk_font(15), _find_cjk_font(20)

    draw.rounded_rectangle((32, 24, w - 32, 102), radius=16, fill=card, outline=border, width=2)
    draw.rounded_rectangle((32, h - 80, w - 32, h - 24), radius=14, fill=card, outline=border, width=2)

    nodes = list(graph.get("nodes") or [])
    all_edges = list(graph.get("edges") or [])
    clusters = list(graph.get("clusters") or [])
    stats = graph.get("stats") or {}
    mode_str = "个人关系星图" if graph.get("mode") == "ego" else "群核心圈层关系图"
    clean_title = _clean_bitmap_text(title.strip() or f"群间记忆 · {mode_str}", fallback=f"群间记忆 · {mode_str}")
    draw.text((56, 36), clean_title, fill=ink, font=f_title)
    draw.text(
        (56, 72),
        f"节点 {stats.get('node_count', len(nodes))} · 关系边 {stats.get('edge_count', len(all_edges))} · "
        f"自动圈层 {stats.get('cluster_count', len(clusters))} · 最高亲密度 {stats.get('max_score', 0)}",
        fill=muted,
        font=f_sub,
    )

    center_id = str(graph.get("center_id") or "")
    vis_edges = _prune_visual_edges(all_edges, center_id=center_id, max_per_node=4)
    pos = _layout_graph(nodes, vis_edges, mode=str(graph.get("mode", "group")), width=float(w), height=float(h))
    radii = _compute_node_radii(nodes)
    max_score = max((float(e["score"]) for e in vis_edges), default=1.0) or 1.0
    avatar_map = avatars or {}

    for e in sorted(vis_edges, key=lambda x: float(x["score"])):
        p1, p2 = pos.get(str(e["source"])), pos.get(str(e["target"]))
        if not p1 or not p2:
            continue
        ratio = min(1.0, float(e["score"]) / max_score)
        hc = tone_colors.get(str(e.get("tone", "中性")), tone_colors["中性"]).lstrip("#")
        rgba = (int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16), int(58 + ratio * 135))
        draw.line((p1[0], p1[1], p2[0], p2[1]), fill=rgba, width=max(1, int(round(1.4 + ratio * 4.2))))

    label_boxes: list[tuple[float, float, float, float]] = []
    shadow_rgba = (0, 0, 0, 85) if dark else (24, 38, 30, 42)
    for nd in sorted(nodes, key=lambda x: (bool(x.get("is_center")), float(x.get("weighted_score", 0.0)))):
        uid = str(nd["id"])
        xy = pos.get(uid)
        if not xy:
            continue
        x, y = xy
        r = int(round(radii.get(uid, 24.0)))
        ring_r = r + 4
        color = palette[int(nd.get("cluster_id", 0)) % len(palette)]
        draw.ellipse((x - ring_r, y - ring_r + 3, x + ring_r, y + ring_r + 3), fill=shadow_rgba)
        if nd.get("is_center"):
            draw.ellipse((x - ring_r - 6, y - ring_r - 6, x + ring_r + 6, y + ring_r + 6), outline="#d4a017", width=4)
        draw.ellipse((x - ring_r, y - ring_r, x + ring_r, y + ring_r), fill=color, outline=card, width=2)

        raw_name = str(nd.get("name") or uid)
        clean_name = _clean_bitmap_text(raw_name, fallback=uid[-4:] if len(uid) >= 4 else uid)
        av_bytes = avatar_map.get(uid)
        drew_avatar = bool(av_bytes) and _paste_circular_avatar(img, av_bytes, x, y, r)
        if drew_avatar:
            draw = ImageDraw.Draw(img, "RGBA")
        else:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
            mono = clean_name[:1]
            bb = draw.textbbox((0, 0), mono, font=f_mono)
            draw.text((x - (bb[2] - bb[0]) / 2, y - (bb[3] - bb[1]) / 2 - 2), mono, fill="#ffffff", font=f_mono)

        lbl = clean_name if len(clean_name) <= 10 else clean_name[:9] + "…"
        lb = draw.textbbox((0, 0), lbl, font=f_node)
        pw, ph = (lb[2] - lb[0]) + 14, (lb[3] - lb[1]) + 8
        candidates = (
            (x - pw / 2, y + ring_r + 6, x + pw / 2, y + ring_r + 6 + ph),
            (x - pw / 2, y - ring_r - 6 - ph, x + pw / 2, y - ring_r - 6),
        )
        chosen = candidates[0]
        for box in candidates:
            if not any(not (box[2] < ox0 or box[0] > ox1 or box[3] < oy0 or box[1] > oy1) for ox0, oy0, ox1, oy1 in label_boxes):
                chosen = box
                break
        label_boxes.append(chosen)
        pill_bg = (26, 34, 29, 224) if dark else (250, 251, 248, 232)
        draw.rounded_rectangle(chosen, radius=7, fill=pill_bg, outline=border, width=1)
        draw.text((chosen[0] + 7, chosen[1] + 2), lbl, fill=ink, font=f_node)

    lx, ly = 56, h - 60
    for tn in ("友好", "互怼", "中性"):
        draw.rectangle((lx, ly + 6, lx + 20, ly + 12), fill=tone_colors[tn])
        draw.text((lx + 26, ly), tn, fill=muted, font=f_sub)
        lx += 82
    lx += 18
    for cl in clusters[:6]:
        draw.ellipse((lx, ly + 3, lx + 15, ly + 18), fill=palette[int(cl["id"]) % len(palette)])
        txt = _clean_bitmap_text(f"{cl['label']} ({cl['count']})", fallback=f"圈层 {cl['id']}")
        draw.text((lx + 22, ly), txt, fill=muted, font=f_sub)
        tb = draw.textbbox((0, 0), txt, font=f_sub)
        lx += (tb[2] - tb[0]) + 38
        if lx > w - 200:
            break

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
