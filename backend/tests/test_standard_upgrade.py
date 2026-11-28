"""
Verification Test Suite for Normal Search (Standard Mode) 3-Provider Upgrade.

Verifies:
  1. Parallel `asyncio.gather` retrieval with Tavily + Linkup + Jina Search (URL dedup keeping richer
     content, utm/fragment/trailing-slash stripping, Arabic URL-encoding for Jina, max 1 Jina request,
     root/category URL filtering, and graceful degradation when 1 or 2 providers fail/timeout/429).
  2. Strict `StandardEntityType` enum filtering (dropping Distributor & Market Total from a "top 10 drugs"
     query, surfacing Market Total in executive_summary, rejecting hardcoded "Entity").
  3. Zero domain-fallback URLs via `source_id` mapping + qualitative filler -> "Not publicly listed"
     + retail pharmacy box-price blocking on sales queries.
  4. Advisory Arabic & English strings scrubbed from `Notes` to "—".
  5. `STANDARD_EXTRACTION_MODEL` defaults to `gemini-3.8-flash` with failover intact.
  6. Standard Search `.xlsx` & `.csv` exports include `Entity Type`, `Confidence`, `Evidence Quote`.
  7. Frontend `docs/` checks (`Verified Sources`, Sparse-Result Handoff Banner, active providers in Run Audit)
     and strict isolation from Deep Research providers.

Run directly:
    python backend/tests/test_standard_upgrade.py
"""

from __future__ import annotations

import asyncio
import csv
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import quote_plus

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
DOCS_DIR = REPO_ROOT / "docs"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
import httpx
import openpyxl
from pydantic import ValidationError

import app.agent as agent_mod
import app.config as config_mod
import app.guardrails as guardrails_mod
import app.main as main_mod
import app.providers.standard_retrieval as std_ret
from app.schemas import (
    REPORT_COLUMNS,
    ResearchItem,
    ResearchReport,
    StandardExtractedItem,
    StandardExtractedReport,
)


class TestStandardSearchUpgrade(unittest.TestCase):
    def setUp(self) -> None:
        with agent_mod._CACHE_LOCK:
            agent_mod._RESULT_CACHE.clear()
        main_mod.api_ip_limiter.reset()
        self.client = TestClient(main_mod.app)

    # -----------------------------------------------------------------------
    # 1. Parallel 3-Provider Retrieval, Dedup, Arabic Encoding, Graceful Fallback
    # -----------------------------------------------------------------------
    def test_parallel_3_provider_retrieval_dedup_arabic_encoding_and_graceful_fallback(self) -> None:
        ar_prompt = "أكثر ١٠ أدوية مبيعا في السوق المصري أبريل 2026"
        expected_encoded = quote_plus(ar_prompt)

        # Mock Tavily client (returns deep article with shorter snippet + a root homepage + utm dup)
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {
            "results": [
                {
                    "title": "Souq Al Dawaa Home",
                    "url": "https://souqaldawaa.com/",
                    "content": "Homepage listing.",
                },
                {
                    "title": "Pharma Category",
                    "url": "https://souqaldawaa.com/category/drugs/",
                    "content": "Archive page.",
                },
                {
                    "title": "Top 10 Drugs Egypt (Tavily short)",
                    "url": "https://souqaldawaa.com/articles/top-10-drugs-egypt?utm_source=google#top",
                    "content": "Short snippet from Tavily.",
                    "raw_content": "Short markdown from Tavily about Augmentin.",
                },
            ]
        }

        jina_calls: list[str] = []
        linkup_calls: list[dict] = []

        def mock_transport_handler(request: httpx.Request) -> httpx.Response:
            url_str = str(request.url)
            if url_str.startswith("https://api.linkup.so/v1/search"):
                linkup_calls.append({"headers": dict(request.headers), "body": request.read().decode("utf-8")})
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "type": "text",
                                "name": "Top 10 Drugs Egypt (Linkup richer)",
                                "url": "https://souqaldawaa.com/articles/top-10-drugs-egypt/",
                                "content": "Much richer Linkup full-page text about Augmentin reaching EGP 1.4B in April 2026 across Egyptian retail pharmacies. " * 3,
                            },
                            {
                                "type": "image",
                                "name": "Ignored image",
                                "url": "https://souqaldawaa.com/img.png",
                                "content": "binary",
                            },
                        ]
                    },
                )
            if url_str.startswith("https://s.jina.ai/"):
                jina_calls.append(url_str)
                self.assertIn(expected_encoded, url_str)
                self.assertIsNone(request.headers.get("x-token-budget"))
                self.assertEqual(request.headers.get("x-retain-images"), "none")
                self.assertEqual(request.headers.get("x-timeout"), "10")
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "title": "Almal Egypt Pharma H1 2026",
                                "url": "https://almalnews.com/2026/04/egypt-pharma-sales",
                                "content": "Panadol recorded EGP 920M in retail pharmacy sales in April 2026. " + ("X" * 4000),
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async def _run_all_3() -> std_ret.StandardRetrievalResult:
            transport = httpx.MockTransport(mock_transport_handler)
            async with httpx.AsyncClient(transport=transport) as hc:
                with (
                    patch.object(std_ret, "get_tavily_api_key", return_value="tvly-test"),
                    patch.object(std_ret, "get_linkup_api_key", return_value="linkup-test"),
                    patch.object(std_ret, "get_jina_api_key", return_value="jina-test"),
                ):
                    return await std_ret.retrieve_standard_sources_async(
                        ar_prompt,
                        tavily_client=mock_tavily,
                        http_client=hc,
                    )

        res = asyncio.run(_run_all_3())
        # All 3 providers succeeded in parallel
        self.assertEqual(set(res.providers_used), {"Tavily", "Linkup", "Jina"})
        # Jina called AT MOST ONCE
        self.assertEqual(len(jina_calls), 1)
        # Tavily ran bilingual Arabic + English queries (2 calls) with search_depth="advanced" & include_raw_content="markdown"
        self.assertEqual(mock_tavily.search.call_count, 2)
        first_kwargs = mock_tavily.search.call_args_list[0].kwargs
        self.assertEqual(first_kwargs.get("search_depth"), "advanced")
        self.assertEqual(first_kwargs.get("include_raw_content"), "markdown")
        # Root homepage and /category/ filtered out; utm/trailing-slash dup merged keeping richer Linkup content!
        self.assertEqual(len(res.sources), 2)
        urls = [s.url for s in res.sources]
        self.assertNotIn("https://souqaldawaa.com/", urls)
        self.assertNotIn("https://souqaldawaa.com/category/drugs/", urls)
        souq_src = next(s for s in res.sources if "souqaldawaa.com" in s.url)
        self.assertIn("Much richer Linkup full-page text", souq_src.text)
        almal_src = next(s for s in res.sources if "almalnews.com" in s.url)
        self.assertLessEqual(len(almal_src.text), std_ret.MAX_SOURCE_TEXT_CHARS)
        self.assertEqual(list(res.source_id_map.keys()), [1, 2])

        # Graceful degradation when Linkup times out and Jina returns HTTP 429
        def failing_handler(request: httpx.Request) -> httpx.Response:
            if "linkup.so" in str(request.url):
                raise httpx.ReadTimeout("Linkup timeout")
            if "s.jina.ai" in str(request.url):
                return httpx.Response(429, text="Rate limited for token jina-test")
            return httpx.Response(404)

        async def _run_degraded() -> std_ret.StandardRetrievalResult:
            transport = httpx.MockTransport(failing_handler)
            async with httpx.AsyncClient(transport=transport) as hc:
                with (
                    patch.object(std_ret, "get_tavily_api_key", return_value="tvly-test"),
                    patch.object(std_ret, "get_linkup_api_key", return_value="linkup-test"),
                    patch.object(std_ret, "get_jina_api_key", return_value="jina-test"),
                ):
                    return await std_ret.retrieve_standard_sources_async(
                        ar_prompt,
                        tavily_client=mock_tavily,
                        http_client=hc,
                    )

        degraded = asyncio.run(_run_degraded())
        self.assertEqual(degraded.providers_used, ["Tavily"])
        self.assertGreaterEqual(len(degraded.sources), 1)
        # Jina HTTP 429 status is captured in errors for Run Audit observability
        self.assertTrue(any("Jina" in err and "429" in err for err in degraded.errors))

    # -----------------------------------------------------------------------
    # 2, 3, 4, 5, 6: Strict Enum Filtering, Zero Domain Fallback, Notes Scrub,
    # gemini-3.8-flash Default, & 9-Column Standard .xlsx/.csv Export
    # -----------------------------------------------------------------------
    def test_standard_pipeline_enum_source_id_notes_scrub_model_and_export(self) -> None:
        # Verify default STANDARD_EXTRACTION_MODEL == "gemini-3.5-flash-lite" and 12s timeout cap
        self.assertEqual(config_mod.STANDARD_EXTRACTION_MODEL, "gemini-3.5-flash-lite")
        self.assertEqual(config_mod.STANDARD_EXTRACTION_TIMEOUT_SECONDS, 12.0)

        # Strict Literal enum rejects hardcoded "Entity"
        with self.assertRaises(ValidationError):
            StandardExtractedItem(
                name="BadRow",
                category="Pharma",
                entity_type="Entity",  # type: ignore[arg-type]
                matches_requested_entity=True,
                key_details="Details",
                pricing_or_metrics="100M",
                source_id=1,
            )

        prompt = "أكثر ١٠ أدوية مبيعا في السوق المصري أبريل 2026"
        fake_retrieval = std_ret.StandardRetrievalResult(
            sources=[
                std_ret.StandardSource(
                    source_id=1,
                    title="أكثر الأدوية مبيعا في مصر أبريل 2026",
                    url="https://souqaldawaa.com/articles/top-drugs-april-2026",
                    text=(
                        "حقق دواء أوجمنتين مبيعات 1.4 مليار جنيه في أبريل 2026 في السوق المصري. "
                        "ينافس بانادول في الصيدليات المصرية. "
                        "بلغ إجمالي سوق الدواء المصري 180 مليار جنيه في أبريل 2026."
                    ),
                    provider="Tavily",
                ),
                std_ret.StandardSource(
                    source_id=2,
                    title="سعر كونكور 5 مجم",
                    url="https://www.dwaprice.com/drug/concor-5mg",
                    text="سعر عبوة كونكور 5 مجم هو 231 ج.م في الصيدليات المصرية.",
                    provider="Linkup",
                ),
            ],
            source_id_map={
                1: "https://souqaldawaa.com/articles/top-drugs-april-2026",
                2: "https://www.dwaprice.com/drug/concor-5mg",
            },
            source_text_map={
                1: (
                    "أكثر الأدوية مبيعا في مصر أبريل 2026\n"
                    "حقق دواء أوجمنتين مبيعات 1.4 مليار جنيه في أبريل 2026 في السوق المصري. "
                    "ينافس بانادول في الصيدليات المصرية. "
                    "بلغ إجمالي سوق الدواء المصري 180 مليار جنيه في أبريل 2026."
                ),
                2: "سعر كونكور 5 مجم\nسعر عبوة كونكور 5 مجم هو 231 ج.م في الصيدليات المصرية.",
            },
            providers_used=["Tavily", "Linkup"],
            queries_executed=[prompt],
            pages_fetched=[
                "https://souqaldawaa.com/articles/top-drugs-april-2026",
                "https://www.dwaprice.com/drug/concor-5mg",
            ],
        )

        llm_report = StandardExtractedReport(
            title="أكثر 10 أدوية مبيعا في مصر أبريل 2026",
            executive_summary="ملخص مبيعات الأدوية الموثقة في مصر.",
            entity_level="Drug / Product",
            items=[
                StandardExtractedItem(
                    name="أوجمنتين",
                    category="مضاد حيوي",
                    entity_type="Drug / Product",
                    matches_requested_entity=True,
                    key_details="مضاد حيوي واسع المجال متصدر في الصيدليات.",
                    pricing_or_metrics="1.4 مليار جنيه",
                    time_period="أبريل 2026",
                    notes="فرصة جيدة والتركيز على أهمية توجيه الحملات؛ يجب تأمين المخزون.",
                    evidence_quote="حقق دواء أوجمنتين مبيعات 1.4 مليار جنيه في أبريل 2026",
                    source_id=1,
                ),
                StandardExtractedItem(
                    name="بانادول",
                    category="مسكن",
                    entity_type="Drug / Product",
                    matches_requested_entity=True,
                    key_details="مسكن واسع الانتشار في الصيدليات.",
                    pricing_or_metrics="ينافس بقوة على مراكز الصدارة",  # qualitative filler -> Not publicly listed + Low
                    time_period="",
                    notes="يستوجب التنسيق ويتطلب مراقبة سلاسل الإمداد؛ قطاع واعد.",
                    evidence_quote="ينافس بانادول في الصيدليات المصرية",
                    source_id=1,
                ),
                StandardExtractedItem(
                    name="كونكور 5 مجم",
                    category="قلب",
                    entity_type="Drug / Product",
                    matches_requested_entity=True,
                    key_details="دواء للقلب والضغط.",
                    pricing_or_metrics="231 ج.م",  # retail box price -> blocked -> Not publicly listed + Low
                    time_period="أبريل 2026",
                    notes="Opportunity to focus on pharmacies and ensure stock.",
                    evidence_quote="سعر عبوة كونكور 5 مجم هو 231 ج.م",
                    source_id=2,
                ),
                StandardExtractedItem(
                    name="ابن سينا فارما",
                    category="توزيع أدوية",
                    entity_type="Distributor",  # MUST BE DROPPED!
                    matches_requested_entity=False,
                    key_details="شركة توزيع أدوية.",
                    pricing_or_metrics="24% share (April 2026)",
                    time_period="أبريل 2026",
                    notes="",
                    evidence_quote="",
                    source_id=1,
                ),
                StandardExtractedItem(
                    name="إجمالي سوق الدواء المصري",
                    category="السوق الكلي",
                    entity_type="Market Total",  # MUST BE DROPPED & surfaced in summary!
                    matches_requested_entity=False,
                    key_details="حجم السوق الإجمالي.",
                    pricing_or_metrics="180 مليار جنيه (أبريل 2026)",
                    time_period="أبريل 2026",
                    notes="",
                    evidence_quote="",
                    source_id=1,
                ),
            ],
        )

        called_models: list[str] = []

        def fake_build_llm(provider, model_name, gemini_key, groq_key):
            called_models.append(model_name)
            llm = MagicMock()
            runner = MagicMock()
            runner.invoke.return_value = llm_report
            llm.with_structured_output.return_value = runner
            return llm

        with (
            patch.object(agent_mod, "get_gemini_api_key", return_value="fake-gem"),
            patch.object(agent_mod, "get_tavily_api_key", return_value="fake-tav"),
            patch.object(agent_mod, "retrieve_standard_sources_sync", return_value=fake_retrieval),
            patch.object(agent_mod, "_build_llm", side_effect=fake_build_llm),
        ):
            outcome = agent_mod.run_research(prompt)

        # Used gemini-3.5-flash-lite first (fast default)!
        self.assertEqual(called_models[0], "gemini-3.5-flash-lite")
        self.assertEqual(outcome.requested_count, 10)
        self.assertEqual(outcome.run_audit.providers_used, ["Tavily", "Linkup"])

        names = [r["Name"] for r in outcome.rows]
        # Distributor & Market Total dropped!
        self.assertNotIn("ابن سينا فارما", names)
        self.assertNotIn("إجمالي سوق الدواء المصري", names)
        self.assertEqual(set(names), {"أوجمنتين", "بانادول", "كونكور 5 مجم"})
        # Market Total surfaced in executive_summary!
        self.assertIn("180 مليار جنيه", outcome.executive_summary)

        by_name = {r["Name"]: r for r in outcome.rows}
        # Augmentin: High confidence, deep URL, advisory Arabic text scrubbed
        self.assertEqual(by_name["أوجمنتين"]["Entity Type"], "Drug / Product")
        self.assertEqual(by_name["أوجمنتين"]["Confidence"], "High")
        self.assertEqual(by_name["أوجمنتين"]["Source URL"], "https://souqaldawaa.com/articles/top-drugs-april-2026")
        self.assertNotIn("فرصة جيدة", by_name["أوجمنتين"]["Notes"])
        self.assertNotIn("يجب تأمين", by_name["أوجمنتين"]["Notes"])

        # Panadol: qualitative filler -> "Not publicly listed", Low confidence, advisory Notes -> "—"
        self.assertEqual(by_name["بانادول"]["Pricing / Metrics"], "Not publicly listed")
        self.assertEqual(by_name["بانادول"]["Confidence"], "Low")
        self.assertEqual(by_name["بانادول"]["Notes"], "—")

        # Concor: retail box price blocked -> "Not publicly listed", Low confidence, English advice scrubbed
        self.assertEqual(by_name["كونكور 5 مجم"]["Pricing / Metrics"], "Not publicly listed")
        self.assertEqual(by_name["كونكور 5 مجم"]["Confidence"], "Low")
        self.assertNotIn("ensure stock", by_name["كونكور 5 مجم"]["Notes"].lower())

        # Verify Standard Search .xlsx & .csv exports contain Entity Type, Confidence, Evidence Quote
        rx = self.client.post(
            "/api/export",
            json={
                "title": outcome.title,
                "executive_summary": outcome.executive_summary,
                "rows": outcome.rows,
                "format": "xlsx",
            },
        )
        self.assertEqual(rx.status_code, 200)
        wb = openpyxl.load_workbook(io.BytesIO(rx.content))
        ws = wb["Research"]
        headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        self.assertEqual(headers, REPORT_COLUMNS)
        self.assertIn("Entity Type", headers)
        self.assertIn("Confidence", headers)
        self.assertIn("Evidence Quote", headers)

        rc = self.client.post(
            "/api/export",
            json={
                "title": outcome.title,
                "executive_summary": outcome.executive_summary,
                "rows": outcome.rows,
                "format": "csv",
            },
        )
        self.assertEqual(rc.status_code, 200)
        reader = csv.DictReader(io.StringIO(rc.content.decode("utf-8-sig")))
        self.assertEqual(reader.fieldnames, REPORT_COLUMNS)

    # -----------------------------------------------------------------------
    # 7. Advisory Scrubber Coverage + UI Checks + Deep Research Isolation
    # -----------------------------------------------------------------------
    def test_advisory_notes_scrubber_and_ui_and_provider_isolation(self) -> None:
        advisory_samples = [
            "التركيز على الصيدليات الكبرى.",
            "فرصة جيدة للنمو.",
            "فرصة تسويقية قوية.",
            "أهمية توجيه الحملات للأطباء.",
            "يجب تأمين المخزون مبكراً.",
            "يستوجب التنسيق مع الموزعين.",
            "يتطلب مراقبة الأسعار.",
            "قطاع واعد للاستثمار.",
            "Opportunity to expand market share.",
            "Focus on digital outreach.",
            "We recommend targeting enterprise clinics.",
            "Ensure stock levels ahead of Q4.",
            "Monitor supply chain bottlenecks.",
        ]
        for sample in advisory_samples:
            self.assertEqual(
                guardrails_mod.sanitize_source_notes(sample),
                "—",
                f"Advisory filler was not scrubbed: {sample!r}",
            )

        # Verify zero Deep Research providers in standard_retrieval.py
        ret_src = (BACKEND_DIR / "app" / "providers" / "standard_retrieval.py").read_text(encoding="utf-8").lower()
        # Only check code (skip docstring lines 1-15)
        code_body = "\n".join(ret_src.splitlines()[15:])
        for forbidden in ("serper", "exa", "firecrawl", "dataforseo", "brightdata", "apify", "scrapfly"):
            self.assertNotIn(forbidden, code_body, f"Deep Research provider {forbidden!r} found in standard_retrieval.py")

        # Verify docs/ UI updates
        html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
        js = (DOCS_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("Verified Sources", html)
        self.assertNotIn("Verified Tavily URLs", html)
        self.assertIn("sparse-handoff-banner", html)
        self.assertIn("providers_used", js)
        self.assertIn("Fast Search found", js)
        self.assertIn("drop_reasons", js)
        self.assertIn("provider_counts", js)

    # -----------------------------------------------------------------------
    # 8. Gemini Schema FSA Safety, Defensive Parsing, Safety Valve & RunAudit
    # -----------------------------------------------------------------------
    def test_gemini_schema_no_length_bounds_defensive_parsing_and_safety_valve(self) -> None:
        # 1. Verify StandardExtractedReport JSON schema has ZERO maxLength/minLength/minimum/maximum
        #    (prevents Gemini 400 "too many states for serving" FSA compiler crashes)
        def _find_forbidden_keys(node, found=None):
            if found is None:
                found = []
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in ("maxLength", "minLength", "minimum", "maximum", "maxItems", "minItems"):
                        found.append(k)
                    _find_forbidden_keys(v, found)
            elif isinstance(node, list):
                for item in node:
                    _find_forbidden_keys(item, found)
            return found

        schema = StandardExtractedReport.model_json_schema()
        self.assertEqual(
            _find_forbidden_keys(schema),
            [],
            "StandardExtractedReport JSON schema must not include length/range bounds that trigger Gemini 400 FSA errors",
        )

        # 2. Defensive source_id parsing ("1", "[2]", "Source 3") and case-insensitive entity_type
        item = StandardExtractedItem(
            name="Mounjaro",
            category="Diabetes / Weight Loss",
            entity_type="drug / product",  # type: ignore[arg-type]
            matches_requested_entity=True,
            key_details="Top-selling injectable therapy.",
            pricing_or_metrics="621M EGP (Sep 2026)",
            source_id="[2]",  # type: ignore[arg-type]
        )
        self.assertEqual(item.entity_type, "Drug / Product")
        self.assertEqual(item.source_id, 2)

        # 3. Safety valve: when strict entity filter would drop 100% of grounded items,
        #    retain top grounded candidates at Confidence="Low" instead of returning 0 rows
        raw_report = ResearchReport(
            title="Egypt Pharma Market",
            executive_summary="Egypt pharma market overview summary.",
            entity_level="Drug / Product",
            items=[
                ResearchItem(
                    name="GSK Egypt",
                    category="Pharma Company",
                    entity_type="Company",
                    matches_requested_entity=True,
                    key_details="Manufacturer of Augmentin in Egypt.",
                    pricing_or_metrics="1.2B EGP (2026)",
                    time_period="2026",
                    evidence_quote="GSK Egypt achieved 1.2B EGP in 2026.",
                    source_id=1,
                ),
            ],
        )
        drop_reasons: dict[str, int] = {}
        ar_prompt = "أكثر ١٠ أدوية مبيعا في السوق المصري"
        cleaned_report, flagged, unverified_dropped = agent_mod.postprocess_standard_report(
            raw_report,
            prompt=ar_prompt,
            source_id_map={1: "https://nabd.com/s/181334463/egypt-pharma-2026"},
            source_text_map={1: "GSK Egypt achieved 1.2B EGP in 2026 in Egypt pharma."},
            verified_url_map={},
            url_content_map={},
            exclusions=[],
            requested_entity_type=guardrails_mod.classify_requested_entity_type(ar_prompt),
            requested_metric_type=guardrails_mod.classify_requested_metric_type(ar_prompt),
            requested_period=None,
            requested_n=10,
            strict_source_id=True,
            drop_reasons_out=drop_reasons,
        )
        self.assertEqual(len(cleaned_report.items), 1, "Safety valve should retain grounded row instead of returning 0 rows")
        self.assertEqual(cleaned_report.items[0].name, "GSK Egypt")
        self.assertEqual(cleaned_report.items[0].confidence, "Low")
        self.assertGreaterEqual(drop_reasons.get("safety_valve_retained", 0), 1)
        self.assertGreaterEqual(unverified_dropped, 1)

    # -----------------------------------------------------------------------
    # 9. Provider-Balanced Merging (Tavily Arabic Survives 10 Long Linkup Hits)
    # -----------------------------------------------------------------------
    def test_provider_balanced_merging_preserves_tavily_arabic_over_long_linkup(self) -> None:
        ar_prompt = "قارن بين أكثر ١٠ أدوية مبيعا في السوق المصري، شهر ابريل ٢٠٢٦"
        # 10 long generic Linkup articles (3,200 chars each)
        long_linkup = [
            std_ret.StandardSource(
                title=f"Global Pharma Overview {i}",
                url=f"https://example-linkup.com/articles/global-pharma-overview-{i}",
                text=(f"Generic healthcare market overview article #{i}. " * 120)[:3200],
                provider="Linkup",
            )
            for i in range(1, 11)
        ]
        # 6 concise, high-relevance Tavily Arabic drug ranking articles
        tavily_arabic = [
            std_ret.StandardSource(
                title=f"أعلى 10 أدوية مبيعا في السوق المصري 2026 - تقرير {i}",
                url=f"https://nabd.com/s/18133446{i}/top-10-drugs-egypt-{i}",
                text=f"تصدر دواء مونجارو وهيبيوتك وأوجمنتين قائمة أكثر 10 أدوية مبيعا في سوق الدواء المصري خلال 2026 بقيمة 621 مليون جنيه.",
                provider="Tavily",
            )
            for i in range(1, 7)
        ]
        # 3 Jina sources
        jina_sources = [
            std_ret.StandardSource(
                title=f"Egypt Pharma Report {i}",
                url=f"https://almalnews.com/2026/pharma-report-{i}",
                text="تقرير مبيعات الدواء في السوق المصري 2026.",
                provider="Jina",
            )
            for i in range(1, 4)
        ]

        merged, id_map, _text_map = std_ret.merge_and_index_sources(
            long_linkup + tavily_arabic + jina_sources,
            prompt=ar_prompt,
        )
        self.assertLessEqual(len(merged), 14)
        tavily_kept = [s for s in merged if s.provider == "Tavily"]
        linkup_kept = [s for s in merged if s.provider == "Linkup"]
        jina_kept = [s for s in merged if s.provider == "Jina"]
        # All 6 Tavily Arabic results MUST survive (guaranteed quota = 6)
        self.assertEqual(len(tavily_kept), 6)
        # Linkup is balanced (at least 4 reserved slots) and Jina gets its 3
        self.assertGreaterEqual(len(linkup_kept), 4)
        self.assertEqual(len(jina_kept), 3)
        # Top-ranked sources [1..6] must be the high-relevance Arabic Tavily articles, NOT long generic Linkup
        self.assertTrue(all(s.provider == "Tavily" for s in merged[:6]))
        self.assertEqual(len(id_map), len(merged))

    # -----------------------------------------------------------------------
    # 10. Zero-Row Recovery Retry Triggers on items=[] with Non-Empty Sources
    # -----------------------------------------------------------------------
    def test_zero_row_recovery_retry_when_first_pass_returns_empty_items(self) -> None:
        prompt = "قارن بين أكثر ١٠ أدوية مبيعا في السوق المصري، شهر ابريل ٢٠٢٦"
        fake_retrieval = std_ret.StandardRetrievalResult(
            sources=[
                std_ret.StandardSource(
                    source_id=1,
                    title="أعلى 10 أدوية مبيعا في مصر خلال سبتمبر 2026",
                    url="https://nabd.com/s/181334463/top-10-drugs-sep-2026",
                    text="تصدر دواء مونجارو Mounjaro مبيعات السوق المصري بقيمة 621 مليون جنيه خلال سبتمبر 2026.",
                    provider="Tavily",
                )
            ],
            source_id_map={1: "https://nabd.com/s/181334463/top-10-drugs-sep-2026"},
            source_text_map={
                1: "أعلى 10 أدوية مبيعا في مصر خلال سبتمبر 2026\nتصدر دواء مونجارو Mounjaro مبيعات السوق المصري بقيمة 621 مليون جنيه خلال سبتمبر 2026."
            },
            providers_used=["Tavily"],
            provider_counts={"Tavily": 1},
            queries_executed=[prompt],
            pages_fetched=["https://nabd.com/s/181334463/top-10-drugs-sep-2026"],
        )

        empty_first_pass = StandardExtractedReport(
            title="أكثر 10 أدوية مبيعا في مصر",
            executive_summary="لم تتوفر بيانات دقيقة لشهر أبريل 2026.",
            entity_level="Drug / Product",
            items=[],
        )
        recovered_second_pass = StandardExtractedReport(
            title="أكثر 10 أدوية مبيعا في مصر",
            executive_summary="أقرب بيانات متاحة من سبتمبر 2026 في السوق المصري.",
            entity_level="Drug / Product",
            items=[
                StandardExtractedItem(
                    name="مونجارو Mounjaro",
                    category="أدوية السكري والسمنة",
                    entity_type="Drug / Product",
                    matches_requested_entity=True,
                    key_details="دواء متصدر لمبيعات الصيدليات المصرية.",
                    pricing_or_metrics="621 مليون جنيه (سبتمبر 2026)",
                    time_period="سبتمبر 2026",
                    notes="Source period: September 2026 (requested: April 2026)",
                    evidence_quote="تصدر دواء مونجارو Mounjaro مبيعات السوق المصري بقيمة 621 مليون جنيه خلال سبتمبر 2026",
                    source_id=1,
                )
            ],
        )

        invoke_count = {"n": 0}
        models_called: list[str] = []

        def fake_build_llm(provider, model_name, gemini_key, groq_key):
            models_called.append(model_name)
            llm = MagicMock()
            runner = MagicMock()

            def _invoke(messages):
                invoke_count["n"] += 1
                if invoke_count["n"] == 1:
                    return empty_first_pass
                # Second call MUST include the recovery instruction
                self.assertIn("ZERO-ROW RECOVERY PASS", messages[1].content)
                return recovered_second_pass

            runner.invoke.side_effect = _invoke
            llm.with_structured_output.return_value = runner
            return llm

        with (
            patch.object(agent_mod, "get_gemini_api_key", return_value="fake-gem"),
            patch.object(agent_mod, "get_tavily_api_key", return_value="fake-tav"),
            patch.object(agent_mod, "retrieve_standard_sources_sync", return_value=fake_retrieval),
            patch.object(agent_mod, "_build_llm", side_effect=fake_build_llm),
        ):
            outcome = agent_mod.run_research(prompt)

        self.assertEqual(invoke_count["n"], 2)
        self.assertEqual(models_called[-1], "gemini-3.5-flash-lite")
        self.assertEqual(len(outcome.rows), 1)
        self.assertEqual(outcome.rows[0]["Name"], "مونجارو Mounjaro")
        self.assertEqual(outcome.run_audit.drop_reasons.get("zero_row_retry_used"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
