"""Explicit review of edited sources. Never send raw evidence for embedding."""

from __future__ import annotations

from .defaults import API_PREFIX
from .services.text_utils import index_text
from .store import source_checks


def bind_sources(handle, store, recall):
    async def inspect(body=None, **_):
        q = body if isinstance(body, dict) else {}
        return await store.arun(lambda: source_checks.inspect_sources(store, q))

    async def recheck(body=None, **_):
        q = body if isinstance(body, dict) else {}
        content = q.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > 2000 or q.get("confirmed") is not True:
            raise ValueError("请核对来源并明确确认 1 至 2000 字的结论。")
        content = content.strip()
        await store.arun(lambda: source_checks.precheck(store, q, content))
        emb = None
        if recall.config.get("enable_vectors", True):
            try:
                vectors = await handle.llm.embed(
                    [content], provider_id=str(recall.config.get("embedding_provider_id", "")).strip(),
                    umo=q["expected_umo"],
                )
                emb = vectors[0] if vectors else None
            except Exception:
                pass  # Always clear the stale vector. The new text index remains usable.
        tokens = index_text(content, tokenizer=str(recall.config.get("tokenizer", "builtin")))
        saved = await store.arun(lambda: source_checks.revalidate(store, q, content, tokens, emb))
        return {"memory": saved, "vector_ready": bool(emb)}

    handle.register_api("POST", API_PREFIX + "/memories/sources", inspect, summary="核对同范围可见证据及记忆版本")
    handle.register_api("POST", API_PREFIX + "/memories/revalidate", recheck, summary="按当前来源版本确认结论并重建索引")
