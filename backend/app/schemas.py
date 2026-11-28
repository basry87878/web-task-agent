from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, HttpUrl, field_validator

from app.guardrails import is_safe_http_url

REPORT_COLUMNS: list[str] = [
    "Name",
    "Category",
    "Key Details",
    "Pricing / Metrics",
    "Notes",
    "Entity Type",
    "Confidence",
    "Evidence Quote",
    "Source URL",
]


StandardEntityType = Literal[
    "Drug / Product",
    "Therapeutic Category",
    "Company",
    "Distributor",
    "Market Total",
    "Service / Tool",
    "Other",
]

_STANDARD_ENTITY_CANON_MAP: dict[str, str] = {
    "drug / product": "Drug / Product",
    "drug/product": "Drug / Product",
    "drug_product": "Drug / Product",
    "drug": "Drug / Product",
    "medicine": "Drug / Product",
    "medication": "Drug / Product",
    "product": "Drug / Product",
    "brand": "Drug / Product",
    "therapeutic category": "Therapeutic Category",
    "therapeutic_category": "Therapeutic Category",
    "category": "Therapeutic Category",
    "company": "Company",
    "manufacturer": "Company",
    "vendor": "Company",
    "agency": "Company",
    "distributor": "Distributor",
    "wholesaler": "Distributor",
    "market total": "Market Total",
    "market_total": "Market Total",
    "total market": "Market Total",
    "service / tool": "Service / Tool",
    "service/tool": "Service / Tool",
    "saas_tool": "Service / Tool",
    "saas / tool": "Service / Tool",
    "saas": "Service / Tool",
    "software": "Service / Tool",
    "tool": "Service / Tool",
    "service": "Service / Tool",
    "platform": "Service / Tool",
    "other": "Other",
}


class StandardExtractedItem(BaseModel):
    """
    Lean Gemini-safe Normal Search LLM extraction row schema.
    NOTE: Intentionally omits JSON-schema minLength/maxLength/minimum constraints so Gemini's
    grammar-constrained decoder never hits 400 'too many states for serving'. All bounds and
    defensive parsing are enforced in Python validators below.
    """

    name: str = Field(..., description="Entity name.")
    category: str = Field(..., description="Segment or therapeutic class.")
    entity_type: StandardEntityType = Field(..., description="Strict entity type enum.")
    matches_requested_entity: bool = Field(..., description="True only if entity matches REQUESTED_ENTITY_TYPE.")
    key_details: str = Field(..., description="Qualitative insights from assigned source_id.")
    pricing_or_metrics: str = Field(default="Not publicly listed", description="Numeric metric + period from ONE source_id, or 'Not publicly listed'.")
    time_period: str = Field(default="", description="Exact time period stated in source, or empty.")
    notes: str = Field(default="", description="Period or source caveat ONLY. Zero advice.")
    evidence_quote: str = Field(default="", description="Short verbatim quote from assigned source_id.")
    source_id: int = Field(..., description="1-based integer source ID [1..K].")

    @field_validator("source_id", mode="before")
    @classmethod
    def _parse_source_id_defensively(cls, value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("source_id must be an integer >= 1")
        if isinstance(value, int):
            if value < 1:
                raise ValueError("source_id must be >= 1")
            return value
        if isinstance(value, str):
            import re as _re

            m = _re.search(r"\d+", value)
            if m:
                parsed = int(m.group(0))
                if parsed >= 1:
                    return parsed
        raise ValueError("source_id must be a positive integer")

    @field_validator("entity_type", mode="before")
    @classmethod
    def _normalize_standard_entity_type(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = " ".join(value.strip().split())
        mapped = _STANDARD_ENTITY_CANON_MAP.get(cleaned.lower())
        return mapped if mapped is not None else cleaned

    @field_validator("name", mode="after")
    @classmethod
    def _clamp_name(cls, v: str) -> str:
        c = v.strip()[:160]
        if not c:
            raise ValueError("name must be non-empty")
        return c

    @field_validator("category", mode="after")
    @classmethod
    def _clamp_category(cls, v: str) -> str:
        return v.strip()[:120] or "General"

    @field_validator("key_details", mode="after")
    @classmethod
    def _clamp_details(cls, v: str) -> str:
        return v.strip()[:500] or "Mentioned in retrieved source"

    @field_validator("pricing_or_metrics", mode="after")
    @classmethod
    def _clamp_metrics(cls, v: str) -> str:
        return v.strip()[:250] or "Not publicly listed"

    @field_validator("time_period", mode="after")
    @classmethod
    def _clamp_period(cls, v: str) -> str:
        return v.strip()[:80]

    @field_validator("notes", mode="after")
    @classmethod
    def _clamp_notes(cls, v: str) -> str:
        return v.strip()[:400]

    @field_validator("evidence_quote", mode="after")
    @classmethod
    def _clamp_quote(cls, v: str) -> str:
        return v.strip()[:320]


class StandardExtractedReport(BaseModel):
    """Lean Gemini-safe structured report schema using `source_id` and `StandardEntityType`."""

    title: str = Field(..., description="Short report title.")
    executive_summary: str = Field(..., description="2-3 sentence summary.")
    entity_level: StandardEntityType = Field(..., description="Primary entity type.")
    data_limitation_notice: str | None = Field(default=None, description="Optional paywall notice.")
    items: list[StandardExtractedItem] = Field(default_factory=list, description="Verified rows.")

    @field_validator("entity_level", mode="before")
    @classmethod
    def _normalize_standard_entity_level(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = " ".join(value.strip().split())
        mapped = _STANDARD_ENTITY_CANON_MAP.get(cleaned.lower())
        return mapped if mapped is not None else cleaned

    @field_validator("title", mode="after")
    @classmethod
    def _clamp_title(cls, v: str) -> str:
        return v.strip()[:140] or "Market Research Report"

    @field_validator("executive_summary", mode="after")
    @classmethod
    def _clamp_summary(cls, v: str) -> str:
        return v.strip()[:800] or "Verified market research findings."

    @field_validator("items", mode="after")
    @classmethod
    def _clamp_items(cls, v: list[StandardExtractedItem]) -> list[StandardExtractedItem]:
        return v[:25]


class ExtractedResearchItem(BaseModel):
    """
    LLM-facing extraction row schema.
    Forces the LLM to cite an integer `source_id` from the numbered SOURCES list (NEVER a raw URL string),
    declare `entity_type` + `matches_requested_entity`, supply `time_period` + verbatim `evidence_quote`,
    and restrict `notes` strictly to Source Period & Caveats.
    """

    name: str = Field(..., min_length=1, max_length=160)
    category: str = Field(..., min_length=1, max_length=120)
    entity_type: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="Exact entity type of this row (e.g., drug_product, company, therapeutic_category, saas_tool).",
    )
    matches_requested_entity: bool = Field(
        ...,
        description="True ONLY if this row strictly matches the user's requested_entity_type (False for distributors, macro market totals, or off-type entities).",
    )
    key_details: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Qualitative insights strictly supported by the assigned source_id text (no numbers repeated from pricing_or_metrics).",
    )
    pricing_or_metrics: str = Field(
        default="Not found in retrieved sources",
        max_length=250,
        description="Exact numeric figure/pricing from ONE single source_id with its time_period, or 'Not found in retrieved sources'. No qualitative filler and no cross-source range merging.",
    )
    time_period: str = Field(
        default="",
        max_length=80,
        description="Exact time period stated in the source for the metric (e.g., 'H1 2026', 'Jan-Apr 2026', 'FY 2025', 'monthly'), or empty if not stated.",
    )
    notes: str = Field(
        default="",
        max_length=400,
        description="Source Period & Caveats ONLY (exact time window, scope mismatch vs. prompt, or verbatim source caveat). ZERO generic advice or recommendations.",
    )
    confidence: Literal["High", "Medium", "Low"] = Field(default="Medium")
    evidence_quote: str = Field(
        default="",
        max_length=320,
        description="Short verbatim snippet copied directly from the assigned source_id text.",
    )
    source_id: int = Field(
        ...,
        ge=1,
        description="Exact integer ID [1], [2], [3]... of the SINGLE source in SOURCES that supports this row.",
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_ext_confidence(cls, value: object) -> str:
        raw = str(value or "Medium").strip().lower()
        if raw == "high":
            return "High"
        if raw == "low":
            return "Low"
        return "Medium"


class ExtractedResearchReport(BaseModel):
    """LLM-facing structured report schema using integer `source_id` citations instead of raw URLs."""

    title: str = Field(..., min_length=3, max_length=140)
    executive_summary: str = Field(..., min_length=10, max_length=800)
    entity_level: str = Field(default="", max_length=80)
    data_limitation_notice: str | None = Field(default=None, max_length=600)
    items: list[ExtractedResearchItem] = Field(default_factory=list, min_length=0, max_length=25)


class ResearchItem(BaseModel):
    """A single structured row in a business research spreadsheet (post source_id mapping)."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=160,
        description="Company, competitor, vendor, brand, or category name matching the run's single entity_level.",
    )
    category: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="Industry, product tier, segment, or role.",
    )
    key_details: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description=(
            "Qualitative insights, core offering, positioning, or key growth drivers ONLY, strictly "
            "supported by fetched source content. Do NOT repeat exact dollar figures, percentages, "
            "or pricing numbers placed in pricing_or_metrics."
        ),
    )
    pricing_or_metrics: str = Field(
        default="Not found in retrieved sources",
        max_length=250,
        description=(
            "Concise quantitative numbers, pricing tiers, limits, or percentages ONLY supported by "
            "ONE fetched source with exact time_period. Leave empty or use 'Not found in retrieved sources' if absent."
        ),
    )
    notes: str = Field(
        default="—",
        max_length=400,
        description="Source Period & Caveats ONLY (exact time window, scope mismatch, or verbatim source caveat).",
    )
    entity_type: str = Field(
        default="Company",
        max_length=80,
        description="Consistent entity level for this row (e.g., 'drug_product', 'Company', 'Brand', 'therapeutic_category').",
    )
    matches_requested_entity: bool = Field(
        default=True,
        description="Whether this row matches the planner's requested_entity_type.",
    )
    time_period: str = Field(
        default="",
        max_length=80,
        description="Exact time period stated in the source for the row's metric.",
    )
    confidence: Literal["High", "Medium", "Low"] = Field(
        default="Medium",
        description=(
            "High: direct figure/quote verified on a specific non-homepage URL; "
            "Medium: supported from a specific fetched page, missing exact figures; "
            "Low: weak source, root/unverified URL, qualitative-only metric, or proximity mismatch."
        ),
    )
    evidence_quote: str = Field(
        default="",
        max_length=320,
        description="Short verbatim snippet copied directly from the fetched source page supporting the row's claims.",
    )
    source_id: int | None = Field(
        default=None,
        ge=1,
        description="Integer ID [1], [2], ... referencing the single assigned source.",
    )
    source_status: Literal["verified_deep_url", "homepage_url", "domain_fallback", "unverified_or_root"] = Field(
        default="verified_deep_url",
        description="Provenance quality of source_url.",
    )
    source_url: HttpUrl | None = Field(
        default=None,
        description="Exact verified http:// or https:// URL mapped from source_id (None if missing/invalid/root).",
    )

    @field_validator("source_url", mode="before")
    @classmethod
    def _enforce_http_scheme(cls, value: object) -> object:
        if value is None:
            return None
        raw = str(value).strip()
        if not raw:
            return None
        if not is_safe_http_url(raw):
            raise ValueError("source_url must use an http:// or https:// scheme with a valid host.")
        return raw

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: object) -> str:
        raw = str(value or "Medium").strip().lower()
        if raw == "high":
            return "High"
        if raw == "low":
            return "Low"
        return "Medium"

    @field_validator("entity_type", mode="before")
    @classmethod
    def _normalize_entity_type(cls, value: object) -> str:
        from app.guardrails import format_entity_type_label

        cleaned = " ".join(str(value or "").strip().split())
        return format_entity_type_label(cleaned) if cleaned else "Entity"

    @field_validator("evidence_quote", mode="before")
    @classmethod
    def _normalize_evidence_quote(cls, value: object) -> str:
        cleaned = " ".join(str(value or "").strip().split())
        return cleaned[:320]


class ResearchReport(BaseModel):
    """Structured research deliverable guaranteed to render cleanly as a table and .xlsx/.csv export."""

    title: str = Field(
        ...,
        min_length=3,
        max_length=140,
        description="Short, clear title for the research report.",
    )
    executive_summary: str = Field(
        ...,
        min_length=10,
        max_length=800,
        description="2-4 sentence executive summary highlighting the main findings.",
    )
    entity_level: str = Field(
        default="",
        max_length=80,
        description="Single consistent entity level enforced across all rows in this report (e.g., 'Brand', 'Company', 'Therapeutic Category').",
    )
    data_limitation_notice: str | None = Field(
        default=None,
        max_length=600,
        description="Optional notice explaining paywalled/non-public data limitations and publishable reframing.",
    )
    items: list[ResearchItem] = Field(
        default_factory=list,
        min_length=0,
        max_length=25,
        description=(
            "List of strictly verified, deduplicated research rows at one consistent entity level. "
            "Never pad to hit a quota; return an empty list [] if zero sources strictly satisfy the criteria."
        ),
    )


class FlaggedRow(BaseModel):
    row_index: int
    reasons: list[str]


class RunAudit(BaseModel):
    """Transparent stage-by-stage audit trail of retrieval, extraction, filtering, and errors."""

    queries_executed: list[str] = Field(default_factory=list)
    pages_fetched_count: int = 0
    pages_fetched: list[str] = Field(default_factory=list)
    dropped_or_flagged_count: int = 0
    providers_used: list[str] = Field(default_factory=list)
    provider_counts: dict[str, int] = Field(default_factory=dict)
    merged_sources_count: int = 0
    raw_rows_count: int = 0
    filtered_rows_count: int = 0
    drop_reasons: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


def compute_row_confidence(
    *,
    source_url: str | None,
    source_status: str,
    pricing_or_metrics: str,
    evidence_quote: str,
    source_text: str,
    cap_low: bool = False,
    expects_numeric_metric: bool = False,
    period_mismatch: bool = False,
) -> Literal["High", "Medium", "Low"]:
    """
    Deterministically assign row confidence:
      - High: Specific non-homepage URL + grounded numeric metric matching query intent + evidence quote
              (no period mismatch, no cap_low). For non-numeric briefs, deep URL + verified quote.
      - Medium: Specific non-homepage URL + grounded qualitative info or period mismatch caveat
                (or grounded metric without verbatim quote).
      - Low: Domain-level fallback / homepage / missing URL, or missing requested numeric metric,
             or cap_low=True.
    """
    from app.guardrails import (
        evidence_quote_supported,
        has_concrete_metric,
        is_root_or_archive_url,
    )

    if cap_low or not source_url or source_status in ("domain_fallback", "unverified_or_root"):
        return "Low"

    is_deep = source_status == "verified_deep_url" and not is_root_or_archive_url(source_url)
    if not is_deep:
        return "Low"

    has_metric = has_concrete_metric(pricing_or_metrics)
    quote_ok = bool(evidence_quote and (not source_text or evidence_quote_supported(evidence_quote, source_text)))

    if expects_numeric_metric:
        if not has_metric:
            return "Low"
        if period_mismatch:
            return "Medium"
        if quote_ok or not source_text:
            return "High"
        return "Medium"

    if period_mismatch:
        return "Medium"
    if has_metric and (quote_ok or not source_text):
        return "High"
    if quote_ok:
        return "High"
    return "Medium"


def rank_and_trim_rows(
    rows: list[dict[str, str]],
    target_n: int | None,
    *,
    requested_metric_type: str = "general",
    requested_period: str | None = None,
) -> list[dict[str, str]]:
    """
    Sort candidate rows by quality and trim strictly to `rows[:target_n]` (never padding):
      1. Confidence: High (3) > Medium (2) > Low (1)
      2. Has a grounded numeric metric matching `requested_metric_type`
      3. Matches requested time period (exact > mismatch with caveat > unstated)
    """
    from app.guardrails import compare_time_periods, has_concrete_metric, is_retail_box_price

    if not rows:
        return []

    conf_rank = {"high": 3, "medium": 2, "low": 1}
    period_rank = {"exact": 2, "mismatch": 1, "unstated": 0}

    def _score(indexed: tuple[int, dict[str, str]]) -> tuple[int, int, int, int]:
        orig_idx, r = indexed
        c_score = conf_rank.get(str(r.get("Confidence") or "Low").strip().lower(), 1)
        metrics_val = str(r.get("Pricing / Metrics") or "")
        url_val = str(r.get("Source URL") or "")
        metric_ok = has_concrete_metric(metrics_val)
        if metric_ok and requested_metric_type == "sales_or_market_share":
            if is_retail_box_price(metrics_val, source_url=url_val):
                metric_ok = False
        p_status, _ = compare_time_periods(
            f"{metrics_val} {r.get('Notes', '')}",
            requested_period,
        )
        p_score = period_rank.get(p_status, 0)
        return (c_score, 1 if metric_ok else 0, p_score, -orig_idx)

    ranked = [r for _, r in sorted(enumerate(rows), key=_score, reverse=True)]
    if target_n is not None and target_n > 0:
        return ranked[:target_n]
    return ranked


def map_extracted_report_to_research_report(
    extracted: ExtractedResearchReport,
    source_id_map: dict[int, str],
) -> ResearchReport:
    """
    Deterministically map an LLM ExtractedResearchReport (`source_id: int`) into a ResearchReport
    by resolving `source_id -> exact_url` in Python.
    If `source_id` is missing, invalid, or resolves to a root/archive URL, sets `source_url = None`,
    `confidence = "Low"`, and `source_status = "unverified_or_root"` (NEVER fabricates a domain fallback).
    """
    from app.guardrails import is_root_or_archive_url

    mapped_items: list[ResearchItem] = []
    for ext in extracted.items:
        resolved_url = source_id_map.get(ext.source_id)
        if not resolved_url or not is_safe_http_url(resolved_url) or is_root_or_archive_url(resolved_url):
            final_url: str | None = None
            status: Literal["verified_deep_url", "homepage_url", "domain_fallback", "unverified_or_root"] = "unverified_or_root"
            conf: Literal["High", "Medium", "Low"] = "Low"
        else:
            final_url = resolved_url
            status = "verified_deep_url"
            conf = ext.confidence

        mapped_items.append(
            ResearchItem(
                name=ext.name,
                category=ext.category,
                entity_type=ext.entity_type,
                matches_requested_entity=ext.matches_requested_entity,
                key_details=ext.key_details,
                pricing_or_metrics=ext.pricing_or_metrics,
                time_period=ext.time_period,
                notes=ext.notes,
                confidence=conf,
                evidence_quote=ext.evidence_quote,
                source_id=ext.source_id,
                source_status=status,
                source_url=final_url,
            )
        )

    return ResearchReport(
        title=extracted.title,
        executive_summary=extracted.executive_summary,
        entity_level=extracted.entity_level,
        data_limitation_notice=extracted.data_limitation_notice,
        items=mapped_items,
    )


def _normalize_entity_level_key(label: str) -> str:
    low = " ".join((label or "").strip().lower().split())
    aliases = {
        "companies": "company",
        "vendor": "vendor",
        "vendors": "vendor",
        "provider": "vendor",
        "providers": "vendor",
        "agency": "agency",
        "agencies": "agency",
        "startup": "company",
        "startups": "company",
        "manufacturer": "company",
        "manufacturers": "company",
        "brands": "brand",
        "drug brand": "drug_product",
        "drug": "drug_product",
        "drugs": "drug_product",
        "medicine": "drug_product",
        "medication": "drug_product",
        "drug / product": "drug_product",
        "drug_product": "drug_product",
        "saas / tool": "saas_tool",
        "saas_tool": "saas_tool",
        "saas": "saas_tool",
        "software": "saas_tool",
        "platform": "saas_tool",
        "platforms": "saas_tool",
        "tool": "saas_tool",
        "tools": "saas_tool",
        "product": "product",
        "products": "product",
        "tier": "product",
        "therapeutic categories": "therapeutic_category",
        "therapeutic category": "therapeutic_category",
        "therapeutic_category": "therapeutic_category",
        "category": "therapeutic_category",
        "categories": "therapeutic_category",
        "market total": "market_total",
        "market_total": "market_total",
        "segment": "market segment",
        "segments": "market segment",
    }
    return aliases.get(low, low)


def normalize_url(url: str) -> str:
    """Normalize a URL for reliable comparison against search-returned URLs."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{scheme}://{netloc}{path}{query}"


def _has_materially_different_pricing(pricing_a: str, pricing_b: str) -> bool:
    """Return True when two rows for the same canonical entity have genuinely distinct concrete pricing tiers."""
    from app.guardrails import is_sparse_metric

    a = " ".join((pricing_a or "").strip().lower().split())
    b = " ".join((pricing_b or "").strip().lower().split())
    if is_sparse_metric(a) or is_sparse_metric(b):
        return False
    return a != b


def verify_and_flag_report(
    report: ResearchReport,
    verified_url_map: dict[str, str],
    exclusions: list[str] | None = None,
    url_content_map: dict[str, str] | None = None,
    *,
    prompt: str = "",
    source_id_map: dict[int, str] | None = None,
    source_text_map: dict[int, str] | None = None,
    requested_entity_type: str | None = None,
    requested_metric_type: str | None = None,
    requested_period: str | None = None,
) -> tuple[ResearchReport, list[FlaggedRow], int]:
    """
    Deterministic post-extraction validator & post-processor:
      1. `source_id` URL mapping: when `source_id_map` is provided, resolves `source_id -> exact_url`
         in Python. Missing, invalid, or root/archive URLs set `source_url = None`, `confidence = "Low"`,
         and NEVER show a fake domain-fallback link.
      2. Entity consistency: filters out rows where `matches_requested_entity == False` OR deterministic
         off-type checks trigger (e.g., distributors, company directories, or total-market rows in a
         'drug_product' table). Surfaces dropped macro-market facts in `executive_summary`.
      3. Grounding & anti-snippet-bleed proximity check: verifies entity appearance AND checks that
         extracted metric numbers appear within ~300 chars of the entity in the SINGLE assigned source.
      4. Numeric metrics, retail box-price rejection on sales queries, & time-period mismatch caveats.
      5. Notes sanitization: strips generic consultant/marketing advice (English & Arabic), retaining
         only Source Period & Caveats (or '—').
      6. Deterministic High/Medium/Low confidence scoring and accurate display `entity_type`.
    Returns (cleaned_report, flagged_rows, unverified_dropped_count).
    """
    from app.guardrails import (
        canonical_entity_key,
        classify_requested_metric_type,
        compare_time_periods,
        enforce_numeric_metrics_and_period,
        entity_grounded_in_text,
        evidence_quote_supported,
        extract_best_evidence_snippet,
        extract_requested_time_period,
        format_entity_type_label,
        is_homepage_or_root_url,
        is_off_type_entity,
        is_retail_box_price,
        is_root_or_archive_url,
        is_sparse_metric,
        matches_excluded_entity,
        query_expects_numeric_metrics,
        sanitize_source_notes,
        verify_numbers_near_entity,
    )

    if not report.items:
        return report, [], 0

    metric_type = requested_metric_type or (classify_requested_metric_type(prompt) if prompt else "general")
    req_period = requested_period if requested_period is not None else (extract_requested_time_period(prompt) if prompt else None)
    expects_numeric = bool(prompt and query_expects_numeric_metrics(prompt))

    domain_fallback: dict[str, str] = {}
    domain_text_map: dict[str, list[str]] = {}
    for norm_u, orig_url in verified_url_map.items():
        if is_safe_http_url(orig_url):
            host = urlparse(orig_url).netloc.lower().removeprefix("www.")
            domain_fallback.setdefault(host, orig_url)
            if url_content_map and norm_u in url_content_map:
                domain_text_map.setdefault(host, []).append(url_content_map[norm_u])

    verified_items: list[ResearchItem] = []
    item_flags: list[list[str]] = []
    seen_entities: dict[str, list[str]] = {}  # canonical_key -> list of kept pricing_or_metrics
    dropped_macro_facts: list[str] = []
    unverified_dropped = 0
    excl_list = exclusions or []

    # Determine target entity level (formatted cleanly, never forced to 'Company' if specific type exists)
    raw_target_level = (requested_entity_type or report.entity_level or "").strip()
    if not raw_target_level:
        counts: dict[str, tuple[int, str]] = {}
        for it in report.items:
            raw_et = (it.entity_type or "").strip()
            if not raw_et or raw_et == "Entity":
                continue
            k = _normalize_entity_level_key(raw_et)
            prev_c, prev_lbl = counts.get(k, (0, raw_et))
            counts[k] = (prev_c + 1, prev_lbl)
        if counts:
            raw_target_level = max(counts.values(), key=lambda pair: pair[0])[1]
    target_entity_level = format_entity_type_label(raw_target_level) if raw_target_level else ""
    target_level_key = _normalize_entity_level_key(raw_target_level) if raw_target_level else ""

    use_strict_source_id = source_id_map is not None

    for item in report.items:
        # 1. Negative exclusions
        if excl_list and matches_excluded_entity(item.name, excl_list):
            unverified_dropped += 1
            continue

        item_url_preview = (
            (source_id_map or {}).get(item.source_id, "")
            if (use_strict_source_id and item.source_id is not None)
            else (str(item.source_url) if item.source_url else "")
        )

        # 2. Entity-type consistency enforcement in Python
        if not item.matches_requested_entity:
            unverified_dropped += 1
            _, kind = is_off_type_entity(
                item.name, item.category, item.entity_type, requested_entity_type or "", source_url=item_url_preview
            )
            if kind == "macro_market_total" and item.pricing_or_metrics and not is_sparse_metric(item.pricing_or_metrics):
                dropped_macro_facts.append(f"{item.name}: {item.pricing_or_metrics}")
            continue

        if requested_entity_type:
            is_off, kind = is_off_type_entity(
                item.name, item.category, item.entity_type, requested_entity_type, source_url=item_url_preview
            )
            if is_off:
                unverified_dropped += 1
                if kind == "macro_market_total" and item.pricing_or_metrics and not is_sparse_metric(item.pricing_or_metrics):
                    dropped_macro_facts.append(f"{item.name}: {item.pricing_or_metrics}")
                continue

        reasons: list[str] = []
        chosen_item: ResearchItem | None = None
        source_status: Literal["verified_deep_url", "homepage_url", "domain_fallback", "unverified_or_root"] = "verified_deep_url"
        cited_corpus = ""
        cap_low = False

        if use_strict_source_id and item.source_id is not None:
            mapped_url = (source_id_map or {}).get(item.source_id)
            mapped_text = (source_text_map or {}).get(item.source_id, "")
            if not mapped_text and mapped_url and url_content_map:
                mapped_text = url_content_map.get(normalize_url(mapped_url), "")

            if not mapped_url or not is_safe_http_url(mapped_url) or is_root_or_archive_url(mapped_url):
                cited_corpus = mapped_text
                if cited_corpus and not entity_grounded_in_text(item.name, cited_corpus):
                    unverified_dropped += 1
                    continue
                chosen_item = item.model_copy(update={"source_url": None})
                source_status = "unverified_or_root"
                cap_low = True
                reasons.append("Unverified or root-domain source — deep article URL not found")
            else:
                cited_corpus = mapped_text
                if cited_corpus and not entity_grounded_in_text(item.name, cited_corpus):
                    unverified_dropped += 1
                    continue
                chosen_item = item.model_copy(update={"source_url": mapped_url})
                source_status = "verified_deep_url"
        else:
            raw_url = str(item.source_url) if item.source_url is not None else ""
            if not raw_url:
                if use_strict_source_id:
                    chosen_item = item.model_copy(update={"source_url": None})
                    source_status = "unverified_or_root"
                    cap_low = True
                    reasons.append("Missing source_id — source URL unverified")
                else:
                    unverified_dropped += 1
                    continue
            elif not is_safe_http_url(raw_url):
                unverified_dropped += 1
                continue
            elif not verified_url_map:
                source_status = "homepage_url" if is_homepage_or_root_url(raw_url) else "verified_deep_url"
                chosen_item = item
            else:
                norm = normalize_url(raw_url)
                if norm in verified_url_map and is_safe_http_url(verified_url_map[norm]):
                    if url_content_map is not None:
                        cited_corpus = url_content_map.get(norm, "")
                        if not entity_grounded_in_text(item.name, cited_corpus):
                            unverified_dropped += 1
                            continue
                    resolved_url = verified_url_map[norm]
                    if use_strict_source_id and is_root_or_archive_url(resolved_url):
                        chosen_item = item.model_copy(update={"source_url": None})
                        source_status = "unverified_or_root"
                        cap_low = True
                        reasons.append("Root/archive URL rejected — deep article URL required")
                    else:
                        source_status = "homepage_url" if is_homepage_or_root_url(resolved_url) else "verified_deep_url"
                        chosen_item = item.model_copy(update={"source_url": resolved_url})
                else:
                    if use_strict_source_id:
                        chosen_item = item.model_copy(update={"source_url": None})
                        source_status = "unverified_or_root"
                        cap_low = True
                        reasons.append("Source URL did not match an assigned source_id")
                    else:
                        host = urlparse(raw_url).netloc.lower().removeprefix("www.")
                        if host in domain_fallback:
                            if url_content_map is not None:
                                cited_corpus = "\n".join(domain_text_map.get(host, []))
                                if not entity_grounded_in_text(item.name, cited_corpus):
                                    unverified_dropped += 1
                                    continue
                            chosen_item = item.model_copy(update={"source_url": domain_fallback[host]})
                            source_status = "domain_fallback"
                            cap_low = True
                            reasons.append("source_status=domain_fallback — domain-level URL match only")
                        else:
                            unverified_dropped += 1
                            continue

        if chosen_item is not None:
            resolved_url_str = str(chosen_item.source_url) if chosen_item.source_url else ""
            # 3. Deterministic qualitative-filler rejection, retail box-price filter, & time-period enforcement
            processed_metrics = chosen_item.pricing_or_metrics
            extra_caveat = ""
            if metric_type == "sales_or_market_share" and is_retail_box_price(
                processed_metrics, source_url=resolved_url_str, source_text=cited_corpus
            ):
                processed_metrics = "Not found in retrieved sources"
                cap_low = True
                extra_caveat = "Retail unit price excluded (requested sales/market share)"
                reasons.append(extra_caveat)
            elif prompt:
                processed_metrics, qual_rejected, metric_reasons = enforce_numeric_metrics_and_period(
                    processed_metrics,
                    prompt=prompt,
                    source_text=cited_corpus,
                    time_period=chosen_item.time_period,
                )
                if qual_rejected:
                    cap_low = True
                reasons.extend(metric_reasons)

            # 4. Anti-snippet-bleed proximity check (~300 chars around entity in SINGLE source_id text)
            if cited_corpus and not is_sparse_metric(processed_metrics):
                near_ok, bad_nums = verify_numbers_near_entity(
                    chosen_item.name,
                    processed_metrics,
                    cited_corpus,
                    window_chars=300,
                )
                if not near_ok:
                    processed_metrics = "Not found in retrieved sources"
                    cap_low = True
                    reasons.append(
                        f"Rejected metric number(s) ({', '.join(bad_nums[:3])}) not found within 300 chars of entity in assigned source"
                    )

            # 5. Period mismatch caveat detection (e.g., September 2026 vs requested April 2026)
            period_status, period_caveat = compare_time_periods(
                f"{chosen_item.time_period} {processed_metrics}",
                req_period,
            )
            period_mismatch = period_status == "mismatch"
            if period_mismatch and period_caveat:
                reasons.append(period_caveat)

            # 6. Deduplication (multilingual canonical entity key)
            canon_key = canonical_entity_key(chosen_item.name)
            existing_pricings = seen_entities.get(canon_key, [])
            if existing_pricings:
                if not all(
                    _has_materially_different_pricing(processed_metrics, prev_p)
                    for prev_p in existing_pricings
                ):
                    continue
            seen_entities.setdefault(canon_key, []).append(processed_metrics)

            # 7. Verify evidence_quote against the SINGLE assigned source text
            verified_quote = (chosen_item.evidence_quote or "").strip()
            if cited_corpus:
                if verified_quote and not evidence_quote_supported(verified_quote, cited_corpus):
                    verified_quote = ""
                if not verified_quote:
                    verified_quote = extract_best_evidence_snippet(chosen_item.name, cited_corpus)

            # 8. Sanitize Notes -> Source Period & Caveats ONLY (zero generic advice)
            combined_caveat = " | ".join(c for c in (period_caveat, extra_caveat) if c)
            sanitized_notes = sanitize_source_notes(
                chosen_item.notes,
                time_period="" if period_caveat else chosen_item.time_period,
                scope_caveat=combined_caveat,
            )

            # 9. Accurate display entity_type (never hardcoded to 'Company')
            raw_row_et = (chosen_item.entity_type or "").strip()
            if target_level_key and (
                not raw_row_et
                or raw_row_et == "Entity"
                or _normalize_entity_level_key(raw_row_et) == target_level_key
            ):
                row_entity_type = target_entity_level
            elif raw_row_et and raw_row_et != "Entity":
                row_entity_type = format_entity_type_label(raw_row_et)
                if target_level_key and _normalize_entity_level_key(raw_row_et) != target_level_key:
                    reasons.append(f"Entity level differs from primary run level ({target_entity_level})")
            else:
                row_entity_type = target_entity_level or "Entity"

            row_confidence = compute_row_confidence(
                source_url=resolved_url_str or None,
                source_status=source_status,
                pricing_or_metrics=processed_metrics,
                evidence_quote=verified_quote,
                source_text=cited_corpus,
                cap_low=cap_low,
                expects_numeric_metric=expects_numeric,
                period_mismatch=period_mismatch,
            )

            pm_lower = processed_metrics.strip().lower()
            if pm_lower in ("not publicly listed", "n/a", "unknown", "tbd", "none"):
                reasons.append("Pricing or metrics not publicly listed")
            elif is_sparse_metric(processed_metrics):
                if not any("not found" in r.lower() or "rejected" in r.lower() or "excluded" in r.lower() for r in reasons):
                    reasons.append("Metrics not found in retrieved sources")
            if source_status == "homepage_url":
                reasons.append("Homepage URL only — verify deep source page")
            if len(chosen_item.key_details.strip()) < 15:
                reasons.append("Brief key details — may need manual review")

            chosen_item = chosen_item.model_copy(
                update={
                    "pricing_or_metrics": processed_metrics,
                    "notes": sanitized_notes,
                    "entity_type": row_entity_type,
                    "confidence": row_confidence,
                    "evidence_quote": verified_quote[:320],
                    "source_status": source_status,
                }
            )
            verified_items.append(chosen_item)
            item_flags.append(reasons)

    summary_text = report.executive_summary
    if dropped_macro_facts:
        macro_note = " Macro-market context excluded from entity rows: " + "; ".join(dropped_macro_facts[:3]) + "."
        if len(summary_text) + len(macro_note) <= 800:
            summary_text = (summary_text.rstrip() + macro_note).strip()

    if not verified_items:
        abstention_summary = (
            "No verified records strictly matched all criteria, grounding, and URL provenance checks for this request."
        )
        return (
            report.model_copy(
                update={
                    "items": [],
                    "entity_level": target_entity_level,
                    "executive_summary": summary_text or abstention_summary,
                }
            ),
            [],
            unverified_dropped,
        )

    flagged_rows: list[FlaggedRow] = [
        FlaggedRow(row_index=idx, reasons=reasons)
        for idx, reasons in enumerate(item_flags)
        if reasons
    ]

    return (
        report.model_copy(
            update={
                "items": verified_items,
                "entity_level": target_entity_level,
                "executive_summary": summary_text,
            }
        ),
        flagged_rows,
        unverified_dropped,
    )


def report_to_rows(report: ResearchReport) -> list[dict[str, str]]:
    """Convert a validated ResearchReport into clean JSON-serializable row dicts."""
    return [
        {
            "Name": item.name.strip(),
            "Category": item.category.strip(),
            "Key Details": item.key_details.strip(),
            "Pricing / Metrics": item.pricing_or_metrics.strip(),
            "Notes": item.notes.strip() if item.notes else "—",
            "Entity Type": item.entity_type.strip(),
            "Confidence": item.confidence,
            "Evidence Quote": item.evidence_quote.strip(),
            "Source URL": str(item.source_url) if item.source_url is not None else "",
        }
        for item in report.items
    ]


# ---------------------------------------------------------------------------
# FastAPI Request / Response Models
# ---------------------------------------------------------------------------


class PresetOut(BaseModel):
    id: str
    label: str
    badge: str
    description: str
    prompt: str


class PresetsResponse(BaseModel):
    presets: list[PresetOut]
    runs_remaining: int
    replies_remaining: int | None = None
    ga_measurement_id: str | None = None


class ResearchRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    preset_id: str | None = None
    session_id: str | None = None


class ResearchResponse(BaseModel):
    title: str
    executive_summary: str
    columns: list[str]
    rows: list[dict[str, str]]
    flagged_rows: list[FlaggedRow]
    model_used: str
    verified_url_count: int
    unverified_dropped: int
    duration_sec: float
    cached: bool
    filename: str
    runs_remaining: int
    entity_level: str | None = None
    data_limitation_notice: str | None = None
    requested_count: int | None = None
    run_audit: RunAudit | None = None


class ExportRequest(BaseModel):
    title: str = Field(default="Research Report", min_length=1, max_length=200)
    executive_summary: str = Field(default="", max_length=2000)
    rows: list[dict[str, str]] = Field(..., min_length=1, max_length=100)
    format: Literal["xlsx", "csv"] = "xlsx"


class CoachMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class CoachRequest(BaseModel):
    messages: list[CoachMessage] = Field(..., min_length=1, max_length=20)
    session_id: str | None = None


class CoachResponse(BaseModel):
    reply: str
    suggested_prompt: str | None = None
    model_used: str
    replies_remaining: int | None = None


class DeepResearchStartRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    target_rows: int | None = Field(default=100, ge=0, le=5000)
    target_rows_manual: bool = False
    session_id: str | None = None


class DeepResearchStartResponse(BaseModel):
    job_id: str
    status: str
    active_providers: list[str]
    target_rows: int | None = None


class DeepResearchStatusResponse(BaseModel):
    job_id: str
    status: str
    wave: int
    queries_completed: int
    urls_discovered: int
    rows_collected: int
    target_rows: int | None = None
    providers_used: list[str]
    providers_exhausted: list[str]
    preview_rows: list[dict[str, str]]
    has_export: bool
    elapsed_seconds: float
    error: str | None = None
    title: str | None = None
    executive_summary: str | None = None
    filename: str | None = None
    entity_level: str | None = None
    data_limitation_notice: str | None = None
    run_audit: RunAudit | None = None
