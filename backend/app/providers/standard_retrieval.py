"""
Normal Search (Standard Mode) Parallel 3-Provider Retrieval Module.

Strictly isolated from Deep Research providers (Serper, Exa, Firecrawl, DataForSEO,
Bright Data, Apify, Scrapfly are NEVER imported or called here).

Providers (executed concurrently via asyncio.gather with per-provider timeouts):
  1. Tavily (`TAVILY_API_KEY`) — search_depth="advanced", include_raw_content="markdown",
     with bilingual Arabic + English expansion for Arabic prompts.
  2. Linkup (`LINKUP_API_KEY`) — POST https://api.linkup.so/v1/search (depth="standard", maxResults=8).
  3. Jina Search (`JINA_API_KEY`) — GET https://s.jina.ai/?q=... (at most 1 request per run,
     X-Token-Budget: 40000, X-Retain-Images: none, X-Timeout: 10).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
from urllib.parse import parse_qsl, quote_plus, urlencode, urlparse, urlunparse

import httpx
from tavily import TavilyClient

from app.config import (
    STANDARD_PROVIDER_TIMEOUT_SECONDS,
    get_jina_api_key,
    get_linkup_api_key,
    get_tavily_api_key,
)
from app.guardrails import (
    build_bilingual_arabic_queries,
    contains_arabic,
    extract_query_terms,
    is_root_or_archive_url,
    is_safe_http_url,
    redact_secrets,
    score_search_hit_relevance,
)

logger = logging.getLogger("jobtruth.standard_retrieval")

MAX_SOURCE_TEXT_CHARS = 3200
_TRACKING_PARAM_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref")


@dataclass
class StandardSource:
    title: str
    url: str
    text: str
    provider: str
    source_id: int = 0


@dataclass
class StandardRetrievalResult:
    sources: list[StandardSource] = field(default_factory=list)
    source_id_map: dict[int, str] = field(default_factory=dict)
    source_text_map: dict[int, str] = field(default_factory=dict)
    providers_used: list[str] = field(default_factory=list)
    provider_counts: dict[str, int] = field(default_factory=dict)
    queries_executed: list[str] = field(default_factory=list)
    pages_fetched: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def normalize_dedup_url(url: str) -> str:
    """Normalize a URL for cross-provider deduplication (strip trailing slash, utm_* params, fragments)."""
    parsed = urlparse((url or "").strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not any(k.lower().startswith(pfx) for pfx in _TRACKING_PARAM_PREFIXES)
    ]
    clean_query = urlencode(sorted(kept_params))
    return urlunparse((scheme, netloc, path, "", clean_query, ""))


async def _fetch_tavily_one(
    query: str,
    *,
    tavily_client: TavilyClient,
    timeout: float,
    max_results: int = 6,
) -> list[StandardSource]:
    def _call() -> dict:
        try:
            return tavily_client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
                include_raw_content="markdown",
                timeout=timeout,
            )
        except (TypeError, ValueError):
            # Fallback for older tavily-python SDK versions expecting bool include_raw_content=True
            return tavily_client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
                include_raw_content=True,
                timeout=timeout,
            )

    resp = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout + 2.0)
    raw_results = resp.get("results", []) if isinstance(resp, dict) else []
    sources: list[StandardSource] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        if not is_safe_http_url(url):
            continue
        title = (item.get("title") or "Untitled").strip()
        raw_md = (item.get("raw_content") or "").strip()
        snippet = (item.get("content") or "").strip()
        # Prefer richer raw markdown (truncated to ~4,000 chars), falling back to snippet
        body = (raw_md if len(raw_md) >= len(snippet) else snippet)[:MAX_SOURCE_TEXT_CHARS]
        if not body:
            continue
        sources.append(
            StandardSource(
                title=title,
                url=url,
                text=body,
                provider="Tavily",
            )
        )
    return sources


async def _fetch_linkup(
    client: httpx.AsyncClient,
    query: str,
    api_key: str,
    *,
    timeout: float,
) -> list[StandardSource]:
    resp = await client.post(
        "https://api.linkup.so/v1/search",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "q": query,
            "depth": "standard",
            "outputType": "searchResults",
            "maxResults": 8,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    raw_results = data.get("results", []) if isinstance(data, dict) else []
    sources: list[StandardSource] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type is not None and str(item_type).strip().lower() != "text":
            continue
        url = (item.get("url") or "").strip()
        content = (item.get("content") or "").strip()
        if not url or not content or not is_safe_http_url(url):
            continue
        title = (item.get("name") or item.get("title") or "Untitled").strip()
        sources.append(
            StandardSource(
                title=title,
                url=url,
                text=content[:MAX_SOURCE_TEXT_CHARS],
                provider="Linkup",
            )
        )
    return sources


async def _fetch_jina_search(
    client: httpx.AsyncClient,
    query: str,
    api_key: str,
    *,
    timeout: float,
) -> list[StandardSource]:
    encoded_q = quote_plus(query.strip())
    url = f"https://s.jina.ai/?q={encoded_q}"
    resp = await client.get(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "X-Token-Budget": "40000",
            "X-Retain-Images": "none",
            "X-Timeout": str(max(1, int(round(timeout)))),
        },
        timeout=timeout,
    )
    if resp.status_code in (401, 402, 403, 429):
        logger.warning("Jina Search returned HTTP %s; degrading gracefully.", resp.status_code)
        return []
    resp.raise_for_status()
    data = resp.json()
    items = data.get("data", []) if isinstance(data, dict) else []
    sources: list[StandardSource] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_url = (item.get("url") or "").strip()
        content = (item.get("content") or item.get("description") or "").strip()
        if not item_url or not content or not is_safe_http_url(item_url):
            continue
        title = (item.get("title") or "Untitled").strip()
        sources.append(
            StandardSource(
                title=title,
                url=item_url,
                text=content[:MAX_SOURCE_TEXT_CHARS],
                provider="Jina",
            )
        )
    return sources


def merge_and_index_sources(
    raw_sources: list[StandardSource],
    *,
    prompt: str = "",
    max_sources: int = 12,
) -> tuple[list[StandardSource], dict[int, str], dict[int, str]]:
    """
    Deduplicate sources across providers by normalized URL (keeping richer/longer content),
    filter out root homepages & archive/category pages ONLY when at least 2 deep article URLs
    remain (never wiping the source pool), rank by query relevance + richness, and assign
    sequential 1-based integer IDs [1..K].
    """
    deduped: dict[str, StandardSource] = {}
    for src in raw_sources:
        if not is_safe_http_url(src.url):
            continue
        norm_key = normalize_dedup_url(src.url)
        existing = deduped.get(norm_key)
        if existing is None or len(src.text) > len(existing.text):
            deduped[norm_key] = StandardSource(
                title=src.title,
                url=src.url,
                text=src.text[:MAX_SOURCE_TEXT_CHARS],
                provider=src.provider,
            )

    merged_list = list(deduped.values())
    # Only strip homepages/archive URLs when at least 2 deep article URLs remain (prevents wiping pool)
    deep_candidates = [s for s in merged_list if not is_root_or_archive_url(s.url)]
    working = deep_candidates if len(deep_candidates) >= 2 else merged_list

    # Rank by query-term relevance first, then content richness, so Arabic Top-10 pages rank at the top
    q_terms = extract_query_terms(prompt) if prompt else set()
    if q_terms:
        working.sort(
            key=lambda s: (
                score_search_hit_relevance(q_terms, title=s.title, snippet=s.text[:500], text=s.text, url=s.url)[0],
                min(len(s.text), MAX_SOURCE_TEXT_CHARS) / MAX_SOURCE_TEXT_CHARS,
            ),
            reverse=True,
        )
    else:
        working.sort(key=lambda s: len(s.text), reverse=True)

    selected = working[:max_sources]

    source_id_map: dict[int, str] = {}
    source_text_map: dict[int, str] = {}
    indexed: list[StandardSource] = []
    for idx, src in enumerate(selected, start=1):
        src.source_id = idx
        source_id_map[idx] = src.url
        source_text_map[idx] = f"{src.title}\n{src.text}".strip()
        indexed.append(src)

    return indexed, source_id_map, source_text_map


async def retrieve_standard_sources_async(
    prompt: str,
    *,
    tavily_client: TavilyClient | None = None,
    timeout: float = STANDARD_PROVIDER_TIMEOUT_SECONDS,
    http_client: httpx.AsyncClient | None = None,
) -> StandardRetrievalResult:
    """
    Execute parallel 3-provider retrieval (Tavily + Linkup + Jina Search) for Normal Search.
    Any failed, timed-out, rate-limited, or missing-key provider degrades gracefully.
    """
    cleaned_prompt = " ".join((prompt or "").strip().split())
    primary_query = cleaned_prompt[:240]
    is_arabic = contains_arabic(cleaned_prompt)
    en_companion_query: str | None = None
    if is_arabic:
        en_queries = build_bilingual_arabic_queries(cleaned_prompt)
        if en_queries:
            en_companion_query = en_queries[0]

    tavily_key = get_tavily_api_key()
    linkup_key = get_linkup_api_key()
    jina_key = get_jina_api_key()

    queries_executed: list[str] = []
    providers_used: list[str] = []
    warnings: list[str] = []

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(connect=4.0, read=timeout, write=6.0, pool=4.0),
    )

    try:
        tasks: list[tuple[str, str, object]] = []

        # 1. Tavily (primary + bilingual English companion query if Arabic)
        if tavily_client is not None or tavily_key:
            t_client = tavily_client or TavilyClient(api_key=tavily_key)
            queries_executed.append(primary_query)
            tasks.append(
                (
                    "Tavily",
                    primary_query,
                    _fetch_tavily_one(primary_query, tavily_client=t_client, timeout=timeout, max_results=6),
                )
            )
            if en_companion_query:
                queries_executed.append(en_companion_query)
                tasks.append(
                    (
                        "Tavily",
                        en_companion_query,
                        _fetch_tavily_one(en_companion_query, tavily_client=t_client, timeout=timeout, max_results=5),
                    )
                )

        # 2. Linkup (optional — skip cleanly if LINKUP_API_KEY is unset)
        if linkup_key:
            if primary_query not in queries_executed:
                queries_executed.append(primary_query)
            tasks.append(
                (
                    "Linkup",
                    primary_query,
                    _fetch_linkup(client, primary_query, linkup_key, timeout=timeout),
                )
            )

        # 3. Jina Search (optional — strictly AT MOST 1 request per Normal Search run!)
        if jina_key:
            if primary_query not in queries_executed:
                queries_executed.append(primary_query)
            tasks.append(
                (
                    "Jina",
                    primary_query,
                    _fetch_jina_search(client, primary_query, jina_key, timeout=timeout),
                )
            )

        if not tasks:
            return StandardRetrievalResult(
                queries_executed=queries_executed,
                warnings=["No Normal Search retrieval providers configured."],
            )

        raw_outcomes = await asyncio.gather(
            *(coro for _, _, coro in tasks),
            return_exceptions=True,
        )

        collected: list[StandardSource] = []
        provider_counts: dict[str, int] = {}
        errors: list[str] = []
        for (provider_name, _q, _), outcome in zip(tasks, raw_outcomes):
            provider_counts.setdefault(provider_name, 0)
            if isinstance(outcome, BaseException):
                err_msg = f"{provider_name}: {redact_secrets(type(outcome).__name__)}({redact_secrets(str(outcome))[:140]})"
                logger.warning("Retrieval degraded — %s", err_msg)
                warnings.append(err_msg)
                errors.append(err_msg)
                continue
            if outcome:
                provider_counts[provider_name] = provider_counts.get(provider_name, 0) + len(outcome)
                if provider_name not in providers_used:
                    providers_used.append(provider_name)
                collected.extend(outcome)

        indexed_sources, source_id_map, source_text_map = merge_and_index_sources(
            collected,
            prompt=cleaned_prompt,
        )
        pages_fetched = [s.url for s in indexed_sources]

        return StandardRetrievalResult(
            sources=indexed_sources,
            source_id_map=source_id_map,
            source_text_map=source_text_map,
            providers_used=providers_used,
            provider_counts=provider_counts,
            queries_executed=list(dict.fromkeys(queries_executed)),
            pages_fetched=pages_fetched,
            warnings=warnings,
            errors=errors,
        )
    finally:
        if owns_client:
            await client.aclose()


def retrieve_standard_sources_sync(
    prompt: str,
    *,
    tavily_client: TavilyClient | None = None,
    timeout: float = STANDARD_PROVIDER_TIMEOUT_SECONDS,
) -> StandardRetrievalResult:
    """Synchronous entry point for Normal Search parallel 3-provider retrieval (safe in worker threads)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            retrieve_standard_sources_async(
                prompt,
                tavily_client=tavily_client,
                timeout=timeout,
            )
        )
    # Fallback if somehow called from an active event loop: run in a dedicated thread
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            asyncio.run,
            retrieve_standard_sources_async(
                prompt,
                tavily_client=tavily_client,
                timeout=timeout,
            ),
        ).result()
