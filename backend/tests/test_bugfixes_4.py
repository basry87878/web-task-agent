"""
Verification Script for the 4 Surgical Bug Fixes:
  Bug 1: Exact requested row count N (English + Arabic-Indic digits), full-list extraction, early stop, Best-N ranking
  Bug 2: Non-hardcoded Entity Type & deterministic Confidence + 9-column .xlsx/.csv exports (both modes)
  Bug 3: Standard Search Python guardrails wired before JSON & Excel output (no qualitative filler, no Arabic marketing advice, no fake domain fallbacks)
  Bug 4: Deep Research post-extraction entity/metric-type filtering (reject company directories & retail box prices on sales queries) + period mismatch caveats

Run directly:
    python backend/tests/test_bugfixes_4.py
"""

from __future__ import annotations

import asyncio
import csv
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
import openpyxl

import app.agent as agent_mod
import app.deep_research as deep_mod
import app.guardrails as guardrails_mod
import app.main as main_mod
import app.providers.deep_router as router_mod
from app.schemas import (
    ExtractedResearchItem,
    ExtractedResearchReport,
    REPORT_COLUMNS,
    rank_and_trim_rows,
)


class TestFourSurgicalBugFixes(unittest.TestCase):
    def setUp(self) -> None:
        with agent_mod._CACHE_LOCK:
            agent_mod._RESULT_CACHE.clear()
        deep_mod._JOBS.clear()
        main_mod.api_ip_limiter.reset()
        self.client = TestClient(main_mod.app)

    # -----------------------------------------------------------------------
    # Bug 1: Arabic-Indic digit parsing -> exact target_rows == 10
    # -----------------------------------------------------------------------
    def test_bug1_arabic_indic_digit_parsing_and_target_rows_override(self) -> None:
        ar_prompt = "أكثر ١٠ أدوية مبيعا في السوق المصري أبريل 2026"
        self.assertEqual(guardrails_mod.parse_requested_row_count(ar_prompt), 10)
        self.assertEqual(guardrails_mod.parse_requested_row_count("أكثر 15 دواء مبيعا في مصر"), 15)
        self.assertEqual(guardrails_mod.parse_requested_row_count("Top 8 European payroll SaaS vendors"), 8)
        self.assertIsNone(guardrails_mod.parse_requested_row_count("Compare European payroll SaaS vendors 2026"))

        # Default target_rows=100 (not manually overridden) -> resolves to exact 10
        self.assertEqual(
            deep_mod.resolve_deep_target_rows(ar_prompt, target_rows=100, target_rows_manual=False),
            10,
        )
        # Explicit manual override (user clicked 250 pill) -> respects 250
        self.assertEqual(
            deep_mod.resolve_deep_target_rows(ar_prompt, target_rows=250, target_rows_manual=True),
            250,
        )

    # -----------------------------------------------------------------------
    # Bug 1 + Bug 4: Rank & trim 15 mixed candidates -> exact best 10;
    # reject retail box prices & company directories; add period mismatch caveat
    # -----------------------------------------------------------------------
    def test_bug1_and_bug4_rank_trim_15_to_best_10_and_filter_box_price_and_directories(self) -> None:
        prompt = "أكثر ١٠ أدوية مبيعا في السوق المصري أبريل 2026"
        self.assertEqual(guardrails_mod.classify_requested_entity_type(prompt), "drug_product")
        self.assertEqual(guardrails_mod.classify_requested_metric_type(prompt), "sales_or_market_share")
        self.assertEqual(guardrails_mod.extract_requested_time_period(prompt), "April 2026")

        # 1. Batch extractor drops zoominfo company directory & downgrades dwaprice retail box price
        hits = [
            router_mod.DiscoveryHit(
                url="https://souqaldawaa.com/articles/top-10-drugs-egypt-2026",
                title="أكثر 10 أدوية مبيعا في مصر",
                snippet="Augmentin achieved EGP 1.4B in April 2026; Panadol achieved EGP 920M in September 2026.",
                text=(
                    "Augmentin achieved EGP 1.4B in sales during April 2026 in Egypt. "
                    "Panadol achieved EGP 920M in sales during September 2026 in Egypt."
                ),
                provider="serper",
                root_domain="souqaldawaa.com",
            ),
            router_mod.DiscoveryHit(
                url="https://www.dwaprice.com/drug/concor-5mg",
                title="سعر كونكور 5 مجم",
                snippet="Concor 5mg box price 231 EGP.",
                text="Concor 5mg retail pharmacy price is 231 EGP per box (800 ج.م).",
                provider="serper",
                root_domain="dwaprice.com",
            ),
            router_mod.DiscoveryHit(
                url="https://www.zoominfo.com/c/eva-pharma/12345",
                title="Eva Pharma Overview",
                snippet="Eva Pharma is a pharmaceutical company in Egypt.",
                text="Eva Pharma is a leading pharmaceutical manufacturer in Cairo.",
                provider="serper",
                root_domain="zoominfo.com",
            ),
        ]

        async def fake_llm(*args, **kwargs):
            return {
                "items": [
                    {
                        "name": "Augmentin",
                        "category": "Antibiotic",
                        "entity_type": "drug_product",
                        "matches_requested_entity": True,
                        "key_details": "Leading retail antibiotic in Egypt.",
                        "pricing_or_metrics": "EGP 1.4B sales",
                        "time_period": "April 2026",
                        "notes": "فرصة تسويقية قوية.",
                        "confidence": "High",
                        "evidence_quote": "Augmentin achieved EGP 1.4B in sales during April 2026 in Egypt.",
                        "source_id": 1,
                    },
                    {
                        "name": "Panadol",
                        "category": "Analgesic",
                        "entity_type": "drug_product",
                        "matches_requested_entity": True,
                        "key_details": "Top OTC analgesic brand in Egypt.",
                        "pricing_or_metrics": "EGP 920M sales",
                        "time_period": "September 2026",
                        "notes": "",
                        "confidence": "High",
                        "evidence_quote": "Panadol achieved EGP 920M in sales during September 2026 in Egypt.",
                        "source_id": 1,
                    },
                    {
                        "name": "Concor 5mg",
                        "category": "Cardiovascular",
                        "entity_type": "drug_product",
                        "matches_requested_entity": True,
                        "key_details": "Beta-blocker tablet.",
                        "pricing_or_metrics": "231 EGP",
                        "time_period": "April 2026",
                        "notes": "",
                        "confidence": "High",
                        "evidence_quote": "Concor 5mg retail pharmacy price is 231 EGP per box",
                        "source_id": 2,
                    },
                    {
                        "name": "Eva Pharma",
                        "category": "Pharmaceuticals",
                        "entity_type": "drug_product",  # even if LLM mislabels it, zoominfo/manufacturer filter drops it!
                        "matches_requested_entity": True,
                        "key_details": "Pharma manufacturer.",
                        "pricing_or_metrics": "$200M revenue",
                        "time_period": "2026",
                        "notes": "",
                        "confidence": "High",
                        "evidence_quote": "Eva Pharma is a leading pharmaceutical manufacturer",
                        "source_id": 3,
                    },
                ]
            }

        with patch.object(deep_mod, "_call_llm_json", side_effect=fake_llm):
            extracted = asyncio.run(
                deep_mod._extract_rows_from_batch(MagicMock(), prompt, hits, entity_level="drug_product")
            )

        names = [r["Name"] for r in extracted]
        self.assertNotIn("Eva Pharma", names, "Company directory / manufacturer must be dropped")
        self.assertEqual(names, ["Augmentin", "Panadol", "Concor 5mg"])

        by_name = {r["Name"]: r for r in extracted}
        # Augmentin: exact April 2026 period match -> High, Drug / Product, marketing advice stripped
        self.assertEqual(by_name["Augmentin"]["Entity Type"], "Drug / Product")
        self.assertEqual(by_name["Augmentin"]["Confidence"], "High")
        self.assertNotIn("فرصة تسويقية", by_name["Augmentin"]["Notes"])

        # Panadol: September 2026 vs requested April 2026 -> Medium + explicit period mismatch caveat
        self.assertEqual(by_name["Panadol"]["Entity Type"], "Drug / Product")
        self.assertEqual(by_name["Panadol"]["Confidence"], "Medium")
        self.assertIn("Source period: September 2026 (requested: April 2026)", by_name["Panadol"]["Notes"])

        # Concor 5mg: retail box price from dwaprice.com -> rejected to 'Not found in retrieved sources' & Low
        self.assertEqual(by_name["Concor 5mg"]["Pricing / Metrics"], "Not found in retrieved sources")
        self.assertEqual(by_name["Concor 5mg"]["Confidence"], "Low")

        # 2. Rank & trim 15 mixed candidates -> exact best 10
        candidates: list[dict[str, str]] = []
        # 5 Low rows (retail box prices / missing metrics)
        for i in range(5):
            candidates.append(
                {
                    "Name": f"LowBoxDrug_{i}",
                    "Category": "OTC",
                    "Key Details": "Retail listing",
                    "Pricing / Metrics": "Not found in retrieved sources",
                    "Notes": "Retail unit price excluded",
                    "Entity Type": "Drug / Product",
                    "Confidence": "Low",
                    "Evidence Quote": "",
                    "Source URL": f"https://dwaprice.com/drug/{i}",
                }
            )
        # 4 Medium rows (period mismatch September 2026)
        for i in range(4):
            candidates.append(
                {
                    "Name": f"MedPeriodDrug_{i}",
                    "Category": "Rx",
                    "Key Details": "Verified drug with nearby period",
                    "Pricing / Metrics": f"EGP {500 + i * 10}M (September 2026)",
                    "Notes": "Source period: September 2026 (requested: April 2026)",
                    "Entity Type": "Drug / Product",
                    "Confidence": "Medium",
                    "Evidence Quote": f"MedPeriodDrug_{i} reached EGP {500 + i * 10}M",
                    "Source URL": f"https://souqaldawaa.com/articles/med-{i}",
                }
            )
        # 6 High rows (exact April 2026 sales match)
        for i in range(6):
            candidates.append(
                {
                    "Name": f"HighSalesDrug_{i}",
                    "Category": "Rx",
                    "Key Details": "Top selling drug in April 2026",
                    "Pricing / Metrics": f"EGP {1000 + i * 50}M (April 2026)",
                    "Notes": "Period: April 2026",
                    "Entity Type": "Drug / Product",
                    "Confidence": "High",
                    "Evidence Quote": f"HighSalesDrug_{i} reached EGP {1000 + i * 50}M in April 2026",
                    "Source URL": f"https://souqaldawaa.com/articles/high-{i}",
                }
            )

        self.assertEqual(len(candidates), 15)
        best_10 = rank_and_trim_rows(
            candidates,
            10,
            requested_metric_type="sales_or_market_share",
            requested_period="April 2026",
        )
        self.assertEqual(len(best_10), 10)
        # First 6 are High, next 4 are Medium, 0 LowBoxDrug rows make the top 10!
        self.assertEqual([r["Confidence"] for r in best_10[:6]], ["High"] * 6)
        self.assertEqual([r["Confidence"] for r in best_10[6:]], ["Medium"] * 4)
        self.assertFalse(any(r["Name"].startswith("LowBoxDrug_") for r in best_10))

        # Never pad when fewer than N valid rows exist
        trimmed_small = rank_and_trim_rows(best_10[:4], 10)
        self.assertEqual(len(trimmed_small), 4)

    # -----------------------------------------------------------------------
    # Bug 2 & Bug 3: Standard Search post-processor kills Arabic filler & advice,
    # sets non-hardcoded Entity Type & Confidence, and exports all 9 columns
    # -----------------------------------------------------------------------
    def test_bug2_and_bug3_standard_search_guardrails_and_9col_xlsx_csv_exports(self) -> None:
        prompt = "أكثر ١٠ أدوية مبيعا في السوق المصري أبريل 2026"
        tavily_hits = [
            {
                "title": "أكثر الأدوية مبيعا في مصر أبريل 2026",
                "url": "https://souqaldawaa.com/articles/top-drugs-april-2026",
                "content": "حقق دواء أوجمنتين مبيعات 1.4 مليار جنيه في أبريل 2026 بينما ينافس بانادول في الصيدليات المصرية.",
                "score": 0.95,
            }
        ]
        extracted_report = ExtractedResearchReport(
            title="أكثر 10 أدوية مبيعا في مصر 2026",
            executive_summary="ملخص مبيعات الأدوية الموثقة في السوق المصري.",
            entity_level="drug_product",
            items=[
                ExtractedResearchItem(
                    name="أوجمنتين",
                    category="مضاد حيوي",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="مضاد حيوي واسع المجال متصدر في الصيدليات.",
                    pricing_or_metrics="1.4 مليار جنيه",
                    time_period="أبريل 2026",
                    notes="فرصة تسويقية قوية لتعزيز الحملات.",
                    confidence="High",
                    evidence_quote="حقق دواء أوجمنتين مبيعات 1.4 مليار جنيه في أبريل 2026",
                    source_id=1,
                ),
                ExtractedResearchItem(
                    name="بانادول",
                    category="مسكن",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="مسكن واسع الانتشار في الصيدليات المصرية.",
                    pricing_or_metrics="ينافس بقوة على مراكز الصدارة",  # zero-digit qualitative filler!
                    time_period="",
                    notes="فرصة تسويقية قوية.",  # generic Arabic marketing advice!
                    confidence="High",
                    evidence_quote="ينافس بانادول في الصيدليات المصرية",
                    source_id=1,
                ),
                ExtractedResearchItem(
                    name="كونكور",
                    category="قلب",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="دواء للقلب والضغط.",
                    pricing_or_metrics="Not found in retrieved sources",
                    time_period="",
                    notes="",
                    confidence="High",
                    evidence_quote="",
                    source_id=99,  # invalid source_id -> must become empty URL + Low!
                ),
            ],
        )

        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {"results": tavily_hits}
        mock_tavily.extract.return_value = {"results": []}

        def fake_react(llm, tools_list, prompt=None):
            ag = MagicMock()

            def fake_stream(inputs, config=None, stream_mode=None):
                tools_list[0].invoke({"query": "أكثر 10 أدوية مبيعا مصر 2026", "max_results": 5})
                msg = MagicMock()
                msg.type = "ai"
                msg.content = "Verified dossier."
                yield {"messages": [msg]}

            ag.stream.side_effect = fake_stream
            return ag

        def fake_build_llm(provider, model_name, gemini_key, groq_key):
            llm = MagicMock()
            runner = MagicMock()
            runner.invoke.return_value = extracted_report
            llm.with_structured_output.return_value = runner
            return llm

        with patch.object(agent_mod, "get_gemini_api_key", return_value="fake-gem"), \
             patch.object(agent_mod, "get_tavily_api_key", return_value="fake-tav"), \
             patch.object(agent_mod, "TavilyClient", return_value=mock_tavily), \
             patch.object(agent_mod, "create_react_agent", side_effect=fake_react), \
             patch.object(agent_mod, "_build_llm", side_effect=fake_build_llm):
            outcome = agent_mod.run_research(prompt)

        by_name = {r["Name"]: r for r in outcome.rows}
        # Non-hardcoded Entity Type: "Drug / Product" (NOT "Company")
        for r in outcome.rows:
            self.assertEqual(r["Entity Type"], "Drug / Product")

        # Augmentin: High confidence, advice stripped, exact deep URL
        self.assertEqual(by_name["أوجمنتين"]["Confidence"], "High")
        self.assertEqual(by_name["أوجمنتين"]["Source URL"], "https://souqaldawaa.com/articles/top-drugs-april-2026")
        self.assertNotIn("فرصة تسويقية", by_name["أوجمنتين"]["Notes"])

        # Panadol: qualitative filler overwritten -> "Not found in retrieved sources", Confidence = Low, Notes = "—"
        self.assertEqual(by_name["بانادول"]["Pricing / Metrics"], "Not found in retrieved sources")
        self.assertEqual(by_name["بانادول"]["Confidence"], "Low")
        self.assertEqual(by_name["بانادول"]["Notes"], "—")

        # Concor: unresolved source_id -> empty URL (no fake domain fallback), Confidence = Low
        self.assertEqual(by_name["كونكور"]["Source URL"], "")
        self.assertEqual(by_name["كونكور"]["Confidence"], "Low")

        # Verify BOTH Standard (/api/export) and Deep Research (get_export_file_bytes) .xlsx/.csv have all 9 columns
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
        et_col = headers.index("Entity Type") + 1
        conf_col = headers.index("Confidence") + 1
        self.assertEqual(ws.cell(row=2, column=et_col).value, "Drug / Product")
        self.assertEqual(ws.cell(row=2, column=conf_col).value, "High")

        # Verify Deep Research checkpoint & download export also contains all 9 columns
        job = deep_mod.DeepJobState(
            job_id="exp9coltest",
            prompt=prompt,
            target_rows=10,
            title="Deep Pharma Report 2026",
            entity_level="Drug / Product",
            rows=list(outcome.rows),
            status="completed",
        )
        deep_mod._JOBS[job.job_id] = job
        deep_mod.save_job_checkpoint(job, write_exports=True)

        xlsx_pkg = deep_mod.get_export_file_bytes(job.job_id, fmt="xlsx")
        self.assertIsNotNone(xlsx_pkg)
        wb_deep = openpyxl.load_workbook(io.BytesIO(xlsx_pkg[0]))
        ws_deep = wb_deep["Research"]
        deep_headers = [ws_deep.cell(row=1, column=c).value for c in range(1, ws_deep.max_column + 1)]
        self.assertEqual(deep_headers, REPORT_COLUMNS)
        self.assertEqual(ws_deep.cell(row=2, column=et_col).value, "Drug / Product")
        self.assertEqual(ws_deep.cell(row=2, column=conf_col).value, "High")

        csv_pkg = deep_mod.get_export_file_bytes(job.job_id, fmt="csv")
        self.assertIsNotNone(csv_pkg)
        csv_reader = csv.DictReader(io.StringIO(csv_pkg[0].decode("utf-8-sig")))
        self.assertEqual(csv_reader.fieldnames, REPORT_COLUMNS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
