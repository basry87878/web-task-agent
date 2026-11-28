"""
Normal Search (Standard Mode) Parallel 3-Provider Retrieval Module.

Strictly isolated from Deep Research providers (Serper, Exa, Firecrawl, DataForSEO,
Bright Data, Apify, Scrapfly are NEVER imported or called here).

Providers (executed concurrently via asyncio.gather with per-provider timeouts):
  1. Tavily (`TAVILY_API_KEY`) — search_depth="advanced", include_raw_content="markdown",
     with bilingual Arabic + English expansion for Arabic prompts.
  2. Linkup (`LINKUP_API_KEY`) — POST https://api.linkup.so/v1/search (depth="standard", maxResults=8).
  3. Jina Search (`JINA_API_KEY`) — GET https://s.jina.ai/?q=... (at most 1 request per run,
     X-Retain-Images: none, X-Timeout: 10; truncated in Python to 3,200 chars/page).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import re
from urllib.parse import parse_qsl, quote_plus, unquote, urlencode, urlparse, urlunparse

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
    normalize_multilingual_text,
    redact_secrets,
    score_search_hit_relevance,
)

logger = logging.getLogger("jobtruth.standard_retrieval")

MAX_SOURCE_TEXT_CHARS = 3200
DEFAULT_MAX_MERGED_SOURCES = 14
PROVIDER_SLOT_QUOTAS: dict[str, int] = {
    "Tavily": 6,
    "Linkup": 4,
    "Jina": 4,
}
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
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
    jina_timeout = max(1, min(10, int(round(timeout))))
    resp = await client.get(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "X-Retain-Images": "none",
            "X-Timeout": str(jina_timeout),
        },
        timeout=timeout,
    )
    if resp.status_code >= 400:
        body_preview = redact_secrets(" ".join((resp.text or "").split()))[:160]
        msg = f"HTTP {resp.status_code}" + (f": {body_preview}" if body_preview else "")
        logger.warning("Jina Search returned %s; degrading gracefully.", msg)
        raise RuntimeError(msg)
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


def _expand_arabic_normalized_terms(terms: set[str]) -> set[str]:
    """Expand Arabic query terms with normalized prefix-stripped stems (e.g. 'السوق' -> 'سوق', 'المصري' -> 'مصري')."""
    expanded: set[str] = set()
    for term in terms:
        norm = normalize_multilingual_text(term)
        if not norm:
            continue
        expanded.add(norm)
        if _ARABIC_CHAR_RE.search(norm):
            # Strip common Arabic definite article / proclitics (ال، وال، بال، لل، فال)
            for prefix in ("وال", "بال", "كال", "فال", "ال", "لل"):
                if norm.startswith(prefix) and len(norm) - len(prefix) >= 3:
                    stem = norm[len(prefix) :]
                    expanded.add(stem)
                    if stem.endswith("ي") and len(stem) >= 4:
                        expanded.add(stem[:-1])  # e.g. 'مصري' -> 'مصر'
                    break
            else:
                if norm.endswith("ي") and len(norm) >= 4:
                    expanded.add(norm[:-1])
    return expanded


def _score_standard_source(
    src: StandardSource,
    q_terms: set[str],
    expanded_terms: set[str],
) -> tuple[float, float]:
    """
    Score a retrieved source primarily by normalized query-term relevance (including Arabic stems
    and percent-decoded Arabic URL slugs), using only a tiny capped length tie-breaker so long
    generic articles never crowd out concise, highly relevant ranking pages.
    """
    if not q_terms and not expanded_terms:
        return (0.0, min(len(src.text), 1200) / 1200.0)

    decoded_url = unquote(src.url or "")
    base_score, _ = score_search_hit_relevance(
        q_terms,
        title=src.title,
        snippet=src.text[:600],
        text=src.text[:1600],
        url=decoded_url,
    )

    stem_bonus = 0.0
    if expanded_terms:
        title_norm = normalize_multilingual_text(f"{src.title} {decoded_url}")
        body_norm = normalize_multilingual_text(f"{src.title} {src.text[:1600]} {decoded_url}")
        hits = 0
        title_hits = 0
        for term in expanded_terms:
            if _ARABIC_CHAR_RE.search(term):
                in_body = term in body_norm
                in_title = term in title_norm
            else:
                pat = rf"\b{re.escape(term)}"
                in_body = bool(re.search(pat, body_norm))
                in_title = bool(re.search(pat, title_norm))
            if in_body:
                hits += 1
                if in_title:
                    title_hits += 1
        stem_ratio = hits / max(1, len(expanded_terms))
        stem_title_ratio = title_hits / max(1, len(expanded_terms))
        stem_bonus = 0.6 * stem_ratio + 0.25 * stem_title_ratio

    relevance = round(base_score + stem_bonus, 4)
    # Very gentle length tie-breaker capped at 1,200 chars so 3,200-char generic pages never outrank concise matches
    tiny_richness = round(min(len(src.text), 1200) / 1200.0, 3)
    return (relevance, tiny_richness)


def merge_and_index_sources(
    raw_sources: list[StandardSource],
    *,
    prompt: str = "",
    max_sources: int = DEFAULT_MAX_MERGED_SOURCES,
) -> tuple[list[StandardSource], dict[int, str], dict[int, str]]:
    """
    Deduplicate sources across providers by normalized URL (keeping richer/longer content),
    filter out root homepages & archive/category pages ONLY when at least 2 deep article URLs
    remain (never wiping the source pool), perform provider-balanced selection (reserving up to
    6 Tavily, 4 Linkup, and 4 Jina slots up to `max_sources=14`, then backfilling unused quota
    by relevance), rank by normalized query-term relevance (incl. Arabic stems), and assign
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

    q_terms = extract_query_terms(prompt) if prompt else set()
    expanded_terms = _expand_arabic_normalized_terms(q_terms) if q_terms else set()

    # Score every candidate once (relevance first, tiny length tie-breaker)
    scored_map: dict[int, tuple[float, float]] = {
        id(s): _score_standard_source(s, q_terms, expanded_terms) for s in working
    }

    # Group by provider and rank within each provider by relevance (preserving provider order on ties)
    by_provider: dict[str, list[StandardSource]] = {}
    for s in working:
        by_provider.setdefault(s.provider or "Unknown", []).append(s)
    for prov_items in by_provider.values():
        prov_items.sort(key=lambda s: scored_map[id(s)], reverse=True)

    # Phase 1: Provider-balanced reserved slots (Tavily: 6, Linkup: 4, Jina: 4)
    selected: list[StandardSource] = []
    selected_ids: set[int] = set()
    provider_order = [p for p in ("Tavily", "Linkup", "Jina") if p in by_provider] + [
        p for p in by_provider if p not in ("Tavily", "Linkup", "Jina")
    ]
    for prov in provider_order:
        quota = PROVIDER_SLOT_QUOTAS.get(prov, 4)
        for src in by_provider[prov][:quota]:
            if len(selected) >= max_sources:
                break
            if id(src) not in selected_ids:
                selected.append(src)
                selected_ids.add(id(src))

    # Phase 2: Backfill any unused slots up to `max_sources` from remaining candidates by relevance
    if len(selected) < max_sources:
        leftovers = [s for s in working if id(s) not in selected_ids]
        leftovers.sort(key=lambda s: scored_map[id(s)], reverse=True)
        for src in leftovers:
            if len(selected) >= max_sources:
                break
            selected.append(src)
            selected_ids.add(id(src))

    # Final ordering puts highest-relevance sources at [1], [2], [3]...
    selected.sort(key=lambda s: scored_map[id(s)], reverse=True)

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
