"""Concurrent QQ avatar fetcher with bounded 7-day disk cache (stdlib-only, zero eager heavy deps)."""

from __future__ import annotations

import asyncio
import base64
import re
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

_QQ_RE = re.compile(r"^\d{5,13}$")
_QQ_AVATAR_URL = "https://q1.qlogo.cn/g?b=qq&nk={qq}&s=100"
AVATAR_TTL_SECONDS = 7 * 86400
MAX_CACHE_FILES = 500
MAX_BATCH_IDS = 100


_QQ_PLATFORM_PREFIXES = ("qq", "aiocqhttp", "napcat", "onebot", "gocq", "llonebot", "lagrange")


def is_valid_qq(member_id: str) -> bool:
    """Return True iff member_id is a pure ASCII QQ number (5-13 digits)."""
    return bool(_QQ_RE.fullmatch(str(member_id or "").strip()))


def is_qq_umo(umo: str) -> bool:
    """Return True when umo is empty/unknown or clearly belongs to a QQ-compatible platform."""
    raw = str(umo or "").strip().lower()
    if not raw or ":" not in raw:
        return True
    platform = raw.split(":", 1)[0]
    return any(platform.startswith(p) for p in _QQ_PLATFORM_PREFIXES)


def _detect_image_mime(data: bytes) -> str | None:
    if len(data) < 32:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _default_http_fetch(qq: str, timeout: float = 4.0) -> bytes | None:
    url = _QQ_AVATAR_URL.format(qq=qq)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (AstrBot-Dynamics-v2)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            if getattr(resp, "status", 200) != 200:
                return None
            data = resp.read(256 * 1024)
            return data if _detect_image_mime(data) is not None else None
    except Exception:
        return None


def _prune_cache_dir(cache_dir: Path, max_files: int = MAX_CACHE_FILES) -> None:
    try:
        files = sorted(cache_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in files[max_files:]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def _load_cached_avatars(cache_dir: Path, clean_ids: list[str], ttl_seconds: float) -> tuple[dict[str, bytes], list[str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    result: dict[str, bytes] = {}
    missing: list[str] = []
    for uid in clean_ids:
        p = cache_dir / f"{uid}.jpg"
        try:
            if p.is_file() and (now - p.stat().st_mtime) <= ttl_seconds:
                data = p.read_bytes()
                if _detect_image_mime(data) is not None:
                    result[uid] = data
                    continue
        except OSError:
            pass
        missing.append(uid)
    return result, missing


def _write_cached_avatar(cache_dir: Path, uid: str, data: bytes) -> None:
    try:
        (cache_dir / f"{uid}.jpg").write_bytes(data)
    except OSError:
        pass


async def fetch_qq_avatars(
    cache_dir: Path,
    member_ids: Sequence[str],
    *,
    umo: str = "",
    fetcher: Callable[[str], bytes | None] | None = None,
    concurrency: int = 8,
    timeout: float = 4.0,
    ttl_seconds: float = AVATAR_TTL_SECONDS,
) -> dict[str, bytes]:
    """Fetch & disk-cache QQ avatars concurrently, skipping non-QQ IDs/platforms and failures gracefully."""
    if umo and not is_qq_umo(umo):
        return {}
    clean_ids: list[str] = []
    seen: set[str] = set()
    for raw in member_ids:
        uid = str(raw or "").strip()
        if uid and uid not in seen and is_valid_qq(uid):
            seen.add(uid)
            clean_ids.append(uid)
        if len(clean_ids) >= MAX_BATCH_IDS:
            break
    if not clean_ids:
        return {}

    result, missing = await asyncio.to_thread(_load_cached_avatars, cache_dir, clean_ids, ttl_seconds)
    if not missing:
        return result

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    fetch_fn = fetcher if fetcher is not None else (lambda qq: _default_http_fetch(qq, timeout=timeout))

    async def _fetch_one(uid: str) -> tuple[str, bytes | None]:
        async with sem:
            try:
                data = await asyncio.wait_for(asyncio.to_thread(fetch_fn, uid), timeout=timeout + 0.5)
            except Exception:
                return uid, None
            if not data or _detect_image_mime(data) is None:
                return uid, None
            await asyncio.to_thread(_write_cached_avatar, cache_dir, uid, data)
            return uid, data

    fetched = await asyncio.gather(*(_fetch_one(uid) for uid in missing))
    wrote_any = False
    for uid, data in fetched:
        if data is not None:
            result[uid] = data
            wrote_any = True
    if wrote_any:
        await asyncio.to_thread(_prune_cache_dir, cache_dir, MAX_CACHE_FILES)
    return result


def encode_avatar_data_urls(raw_avatars: dict[str, bytes]) -> dict[str, str]:
    """Convert raw avatar image bytes into same-origin-safe `data:<mime>;base64,...` URLs."""
    out: dict[str, str] = {}
    for uid, data in raw_avatars.items():
        mime = _detect_image_mime(data)
        if mime is not None:
            b64 = base64.b64encode(data).decode("ascii")
            out[uid] = f"data:{mime};base64,{b64}"
    return out
