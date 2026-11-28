"""
Verification Test Suite for JobTruth Grounding, Multilingual Normalization,
Domain-Fallback Retries, Paywall Reframing, Deep Research Loop, Run Audit, and Exports.

Run directly:
    python backend/tests/test_upgrades.py
"""

from __future__ import annotations

import asyncio
import csv
import io
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
DOCS_DIR = REPO_ROOT / "docs"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
import httpx
import openpyxl

import app.agent as agent_mod
import app.deep_research as deep_mod
import app.guardrails as guardrails_mod
import app.main as main_mod
import app.providers.deep_router as router_mod
from app.schemas import (
    REPORT_COLUMNS,
    ResearchItem,
    ResearchReport,
    compute_row_confidence,
    verify_and_flag_report,
)


class TestJobTruthUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        with agent_mod._CACHE_LOCK:
            agent_mod._RESULT_CACHE.clear()
        deep_mod._JOBS.clear()
        main_mod.api_ip_limiter.reset()
        self.client = TestClient(main_mod.app)

    # -----------------------------------------------------------------------
    # 1. Arabic & German Normalization + Bilingual Search Queries
    # -----------------------------------------------------------------------
    def test_arabic_and_german_normalization_and_deduplication(self) -> None:
        # Arabic: أ/إ/آ -> ا, ة -> ه, ى -> ي, diacritics & tatweel stripped
        a1 = guardrails_mod.normalize_multilingual_text("شَرِكَة إيفا فـارما للأدوية")
        a2 = guardrails_mod.normalize_multilingual_text("شركه ايفا فارما للادويه")
        self.assertEqual(a1, a2)
        self.assertEqual(
            guardrails_mod.canonical_entity_key("إيفا فارما للأدوية"),
            guardrails_mod.canonical_entity_key("ايفا فارما للادويه"),
        )
        self.assertEqual(
            guardrails_mod.normalize_multilingual_text("مُستشفى الشِفاء الكبرى"),
            guardrails_mod.normalize_multilingual_text("مستشفي الشفاء الكبري"),
        )

        # German: ä->ae, ö->oe, ü->ue, ß->ss
        self.assertEqual(
            guardrails_mod.normalize_multilingual_text("Müller & Söhne Straße GmbH"),
            "mueller & soehne strasse gmbh",
        )
        self.assertEqual(
            guardrails_mod.canonical_entity_key("Müller Straße GmbH"),
            guardrails_mod.canonical_entity_key("Mueller Strasse"),
        )

        # Grounding matches across Arabic diacritics/hamza & German umlauts
        self.assertTrue(
            guardrails_mod.entity_grounded_in_text(
                "إيفا فارما",
                "تعد ايفا فارما من اكبر شركات الدواء في مصر لعام 2026.",
            )
        )
        self.assertTrue(
            guardrails_mod.entity_grounded_in_text(
                "Müller Logistics",
                "Mueller Logistics operates temperature-controlled hubs across Germany.",
            )
        )

    def test_bilingual_arabic_query_generation(self) -> None:
        ar_prompt = "أكبر شركات سوق الدواء في مصر حسب المبيعات والحصة السوقية 2026"
        self.assertTrue(guardrails_mod.contains_arabic(ar_prompt))
        en_queries = guardrails_mod.build_bilingual_arabic_queries(ar_prompt)
        self.assertGreaterEqual(len(en_queries), 1)
        joined = " ".join(en_queries).lower()
        self.assertIn("egypt", joined)
        self.assertIn("pharmaceutical", joined)

    # -----------------------------------------------------------------------
    # 2. Schema, Confidence Scoring, Evidence Quote & Entity Consistency
    # -----------------------------------------------------------------------
    def test_confidence_scoring_and_evidence_quote_validation(self) -> None:
        # High: deep non-homepage URL + concrete metric or verified quote
        self.assertEqual(
            compute_row_confidence(
                source_url="https://stripe.com/pricing",
                source_status="verified_deep_url",
                pricing_or_metrics="2.9% + $0.30",
                evidence_quote="Standard card rate is 2.9% + 30 cents.",
                source_text="Stripe pricing: Standard card rate is 2.9% + 30 cents.",
            ),
            "High",
        )
        # Medium: deep non-homepage URL, missing concrete figures & quote
        self.assertEqual(
            compute_row_confidence(
                source_url="https://acme.example/about",
                source_status="verified_deep_url",
                pricing_or_metrics="Not found in retrieved sources",
                evidence_quote="",
                source_text="Acme operates enterprise warehousing across Germany.",
            ),
            "Medium",
        )
        # Low: domain_fallback always forces Low confidence
        self.assertEqual(
            compute_row_confidence(
                source_url="https://acme.example/",
                source_status="domain_fallback",
                pricing_or_metrics="$500/mo",
                evidence_quote="Acme starts at $500/mo",
                source_text="Acme starts at $500/mo",
            ),
            "Low",
        )

        # verify_and_flag_report clears fabricated quotes and extracts verbatim snippet from fetched text
        url_map = {"https://sopro.io/pricing": "https://sopro.io/pricing"}
        content_map = {
            "https://sopro.io/pricing": "Sopro offers managed UK outbound B2B campaigns starting at £2,400/month."
        }
        rep = ResearchReport(
            title="UK Lead Agencies",
            executive_summary="Verified UK lead generation agencies.",
            entity_level="Company",
            items=[
                ResearchItem(
                    name="Sopro",
                    category="Outbound Agency",
                    entity_type="Company",
                    key_details="Managed UK B2B email prospecting.",
                    pricing_or_metrics="£2,400/month",
                    notes="Transparent pricing",
                    confidence="High",
                    evidence_quote="Totally fabricated quote that never appeared on the page.",
                    source_url="https://sopro.io/pricing",
                )
            ],
        )
        cleaned, _, _ = verify_and_flag_report(rep, url_map, url_content_map=content_map)
        self.assertEqual(len(cleaned.items), 1)
        self.assertEqual(cleaned.items[0].confidence, "High")
        self.assertIn("Sopro offers managed UK outbound", cleaned.items[0].evidence_quote)
        self.assertNotIn("Totally fabricated", cleaned.items[0].evidence_quote)

    # -----------------------------------------------------------------------
    # 3. Domain-Fallback Targeted 1-Retry Logic (Standard + Deep Research)
    # -----------------------------------------------------------------------
    def test_standard_domain_fallback_retry_upgrades_to_deep_url_and_populates_audit(self) -> None:
        prompt = "Compare top European SaaS payroll vendors in 2026"
        # Initial Tavily search only returns homepage URL
        initial_hits = [
            {
                "title": "Deel Home",
                "url": "https://www.deel.com/",
                "content": "Deel is a global payroll and HR platform for European teams.",
                "score": 0.9,
            }
        ]
        # Targeted retry search returns a deep non-homepage pricing page!
        retry_hits = [
            {
                "title": "Deel Payroll Pricing 2026",
                "url": "https://www.deel.com/pricing/global-payroll",
                "content": "Deel Global Payroll starts at $29 per employee per month across Europe.",
                "score": 0.95,
            }
        ]

        mock_tavily = MagicMock()
        mock_tavily.search.side_effect = [
            {"results": initial_hits},
            {"results": retry_hits},
        ]
        mock_tavily.extract.return_value = {"results": []}

        def fake_react(llm, tools_list, prompt=None):
            fake_agent = MagicMock()

            def fake_stream(inputs, config=None, stream_mode=None):
                tools_list[0].invoke({"query": "European SaaS payroll vendors 2026", "max_results": 5})
                msg = MagicMock()
                msg.type = "ai"
                msg.content = "Deel global payroll."
                yield {"messages": [msg]}

            fake_agent.stream.side_effect = fake_stream
            return fake_agent

        structured_report = ResearchReport(
            title="European Payroll SaaS 2026",
            executive_summary="Verified payroll platforms operating in Europe.",
            entity_level="Company",
            items=[
                ResearchItem(
                    name="Deel",
                    category="Global Payroll",
                    entity_type="Company",
                    key_details="Global payroll and compliance platform for European teams.",
                    pricing_or_metrics="$29/employee/mo",
                    notes="Covers EU payroll entities",
                    confidence="Medium",
                    evidence_quote="Deel Global Payroll starts at $29 per employee per month",
                    source_url="https://www.deel.com/",
                )
            ],
        )

        def fake_build_llm(provider, model_name, gemini_key, groq_key):
            llm = MagicMock()
            runner = MagicMock()
            runner.invoke.return_value = structured_report
            llm.with_structured_output.return_value = runner
            return llm

        with patch.object(agent_mod, "get_gemini_api_key", return_value="fake-gem"), \
             patch.object(agent_mod, "get_tavily_api_key", return_value="fake-tav"), \
             patch.object(agent_mod, "TavilyClient", return_value=mock_tavily), \
             patch.object(agent_mod, "create_react_agent", side_effect=fake_react), \
             patch.object(agent_mod, "_build_llm", side_effect=fake_build_llm):
            outcome = agent_mod.run_research(prompt)

        self.assertEqual(len(outcome.rows), 1)
        self.assertEqual(outcome.rows[0]["Source URL"], "https://www.deel.com/pricing/global-payroll")
        self.assertEqual(outcome.rows[0]["Confidence"], "High")
        self.assertEqual(outcome.rows[0]["Entity Type"], "Company")
        self.assertIsNotNone(outcome.run_audit)
        self.assertEqual(len(outcome.run_audit.queries_executed), 2)
        self.assertIn("https://www.deel.com/pricing/global-payroll", outcome.run_audit.pages_fetched)

    def test_deep_research_domain_fallback_retry_failure_sets_low_and_flag(self) -> None:
        hit = router_mod.DiscoveryHit(
            url="https://vendorhub.example/",
            title="VendorHub Home",
            snippet="VendorHub lists AcmePay for B2B billing.",
            text="VendorHub lists AcmePay for B2B billing.",
            provider="serper",
            root_domain="vendorhub.example",
        )
        fake_router = MagicMock()
        fake_router.search_targeted_retry = AsyncMock(return_value=[])
        fake_router.enrich_hits = AsyncMock(return_value=[])

        async def fake_llm(*args, **kwargs):
            return {
                "items": [
                    {
                        "name": "AcmePay",
                        "category": "Billing",
                        "entity_type": "Company",
                        "key_details": "B2B billing platform.",
                        "pricing_or_metrics": "Not found in retrieved sources",
                        "notes": "Listed on VendorHub",
                        "confidence": "High",
                        "evidence_quote": "VendorHub lists AcmePay for B2B billing.",
                        "source_url": "https://vendorhub.example/guessed-slug",
                    }
                ]
            }

        audit_queries: list[str] = []
        dropped_counter = [0]
        with patch.object(deep_mod, "_call_llm_json", side_effect=fake_llm):
            rows = asyncio.run(
                deep_mod._extract_rows_from_batch(
                    MagicMock(),
                    "B2B billing platforms",
                    [hit],
                    router=fake_router,
                    entity_level="Company",
                    audit_queries=audit_queries,
                    dropped_counter=dropped_counter,
                )
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Confidence"], "Low")
        self.assertEqual(rows[0]["Source URL"], "")
        self.assertEqual(rows[0]["_source_status"], "unverified_or_root")
        self.assertIn("Unverified or root-domain source", rows[0]["Notes"])
        self.assertEqual(len(audit_queries), 1)
        self.assertGreaterEqual(dropped_counter[0], 1)

    # -----------------------------------------------------------------------
    # 4. Paywall / Unpublishable Query Reframing
    # -----------------------------------------------------------------------
    def test_paywall_query_detection_and_reframing_notice(self) -> None:
        q = "Get monthly IQVIA SKU-level sales for top pharmaceutical brands in Egypt 2026"
        info = guardrails_mod.detect_paywalled_query(q)
        self.assertIsNotNone(info)
        self.assertTrue(info["is_paywalled"])
        self.assertIn("paywalled", str(info["notice"]).lower())
        self.assertTrue(any("therapeutic" in a.lower() for a in info["reframed_angles"]))

        # Normal public B2B query does NOT trigger paywall notice
        self.assertIsNone(
            guardrails_mod.detect_paywalled_query("Compare pricing of 5 European payroll SaaS vendors")
        )

    # -----------------------------------------------------------------------
    # 5. Deep Research Full-Page Extraction + Stronger-Model Verification Pass
    # -----------------------------------------------------------------------
    def test_deep_router_full_page_extraction_prefers_article_and_records_fetched_pages(self) -> None:
        html = (
            "<html><body><nav>Menu links noise</nav>"
            "<article><h1>Pharma Market 2026</h1><p>"
            + ("Egypt oncology category grew 18% YoY reaching $420M in annual value. " * 10)
            + "</p></article><footer>Copyright footer</footer></body></html>"
        )
        cleaned = router_mod.clean_html_to_text(html)
        self.assertIn("oncology category grew 18% YoY", cleaned)
        self.assertNotIn("Menu links noise", cleaned)
        self.assertNotIn("Copyright footer", cleaned)

        async def _run() -> list[str]:
            async with router_mod.DeepRouter() as rtr:
                async def fake_get(url, **kwargs):
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/html; charset=utf-8"},
                        text=html,
                    )

                rtr._client.get = fake_get  # type: ignore[method-assign]
                hit = router_mod.DiscoveryHit(
                    url="https://pharma-report.example/egypt-2026",
                    title="Pharma Market 2026",
                    snippet="Short snippet without numbers",
                    text="Short snippet without numbers",
                    provider="serper",
                    root_domain="pharma-report.example",
                )
                public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
                with patch.object(socket, "getaddrinfo", return_value=public_dns):
                    await rtr.enrich_hits([hit], force_top_n=5)
                self.assertIn("$420M", hit.text)
                return list(rtr.fetched_pages)

        fetched = asyncio.run(_run())
        self.assertEqual(fetched, ["https://pharma-report.example/egypt-2026"])

    def test_deep_research_second_pass_verifier_uses_strong_model_and_upgrades_confidence(self) -> None:
        job = deep_mod.DeepJobState(
            job_id="verify123",
            prompt="Largest therapeutic categories in Egypt pharma 2026",
            target_rows=10,
            entity_level="Therapeutic Category",
            rows=[
                {
                    "Name": "Oncology",
                    "Category": "Therapeutic Category",
                    "Key Details": "Fastest growing hospital pharma segment in Egypt.",
                    "Pricing / Metrics": "Not found in retrieved sources",
                    "Notes": "Strong growth",
                    "Entity Type": "Therapeutic Category",
                    "Confidence": "Medium",
                    "Evidence Quote": "",
                    "Source URL": "https://pharma-report.example/egypt-2026",
                    "_source_status": "verified_deep_url",
                }
            ],
        )
        url_store = {
            "https://pharma-report.example/egypt-2026": (
                "Egypt Oncology therapeutic category reached $420M annual value (+18% YoY) in 2026."
            )
        }
        fake_router = MagicMock()
        fake_router.search_targeted_retry = AsyncMock(return_value=[])
        fake_router.enrich_hits = AsyncMock(return_value=[])
        strong_flags: list[bool] = []

        async def fake_llm(client, sys_p, user_p, **kwargs):
            strong_flags.append(bool(kwargs.get("prefer_strong_model")))
            return {
                "verified": True,
                "key_details": "Fastest growing hospital therapeutic segment in Egypt.",
                "pricing_or_metrics": "$420M annual value (+18% YoY)",
                "notes": "Driven by hospital oncology demand",
                "evidence_quote": "Egypt Oncology therapeutic category reached $420M annual value (+18% YoY) in 2026.",
                "source_url": "https://pharma-report.example/egypt-2026",
            }

        with patch.object(deep_mod, "_call_llm_json", side_effect=fake_llm):
            asyncio.run(deep_mod._verify_and_refine_rows(MagicMock(), fake_router, job, url_store))

        self.assertEqual(strong_flags, [True])
        self.assertEqual(job.rows[0]["Pricing / Metrics"], "$420M annual value (+18% YoY)")
        self.assertEqual(job.rows[0]["Confidence"], "High")
        self.assertIn("$420M", job.rows[0]["Evidence Quote"])

    # -----------------------------------------------------------------------
    # 6. Exports (.xlsx & .csv) Include New Columns + Backwards Compatibility
    # -----------------------------------------------------------------------
    def test_exports_include_entity_type_confidence_and_evidence_quote(self) -> None:
        # Include both full 9-col row AND legacy 6-col row to prove backwards compatibility
        rows = [
            {
                "Name": "Sopro",
                "Category": "Outbound Agency",
                "Key Details": "Managed UK prospecting",
                "Pricing / Metrics": "£2,400/mo",
                "Notes": "Transparent tiers",
                "Entity Type": "Company",
                "Confidence": "High",
                "Evidence Quote": "=Sopro starts at £2,400/mo",
                "Source URL": "https://sopro.io/pricing",
            },
            {
                "Name": "LegacyCo",
                "Category": "SaaS",
                "Key Details": "Legacy 6-column payload without new fields",
                "Pricing / Metrics": "$99/mo",
                "Notes": "Backwards compat check",
                "Source URL": "https://legacy.example/pricing",
            },
        ]

        rx = self.client.post(
            "/api/export",
            json={"title": "Upgrade Export", "executive_summary": "Summary", "rows": rows, "format": "xlsx"},
        )
        self.assertEqual(rx.status_code, 200)
        wb = openpyxl.load_workbook(io.BytesIO(rx.content))
        ws = wb["Research"]
        headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        self.assertEqual(headers, REPORT_COLUMNS)
        self.assertIn("Entity Type", headers)
        self.assertIn("Confidence", headers)
        self.assertIn("Evidence Quote", headers)
        # Verify formula injection in Evidence Quote is escaped
        quote_col = headers.index("Evidence Quote") + 1
        self.assertTrue(str(ws.cell(row=2, column=quote_col).value).startswith("'="))
        # Verify legacy row got safe defaults
        self.assertEqual(ws.cell(row=3, column=headers.index("Confidence") + 1).value, "Medium")

        rc = self.client.post(
            "/api/export",
            json={"title": "Upgrade Export", "executive_summary": "Summary", "rows": rows, "format": "csv"},
        )
        self.assertEqual(rc.status_code, 200)
        reader = csv.DictReader(io.StringIO(rc.content.decode("utf-8-sig")))
        self.assertEqual(reader.fieldnames, REPORT_COLUMNS)
        csv_rows = list(reader)
        self.assertEqual(len(csv_rows), 2)
        self.assertEqual(csv_rows[0]["Confidence"], "High")
        self.assertEqual(csv_rows[0]["Entity Type"], "Company")
        self.assertTrue(csv_rows[0]["Evidence Quote"].startswith("'="))

    # -----------------------------------------------------------------------
    # 7. Frontend docs/ Run Audit Drawer, Badges & Filter/Sort Controls
    # -----------------------------------------------------------------------
    def test_frontend_docs_has_run_audit_badges_and_confidence_controls(self) -> None:
        html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
        js = (DOCS_DIR / "app.js").read_text(encoding="utf-8")
        css = (DOCS_DIR / "styles.css").read_text(encoding="utf-8")

        for marker in ("run-audit-drawer", "deep-run-audit-drawer", "confidence-filter-pills", "confidence-sort-btn"):
            self.assertIn(marker, html)
        for marker in ("renderRunAudit", "renderConfidenceBadge", "renderEntityTypeBadge", "confidenceRank"):
            self.assertIn(marker, js)
        for marker in (".run-audit-drawer", ".conf-badge.conf-high", ".entity-type-badge"):
            self.assertIn(marker, css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
