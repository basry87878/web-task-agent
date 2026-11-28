"""
Deterministic Post-Processor & Extraction Guardrails Verification Suite.

Verifies:
  (a) `source_id` URL mapping (archive/homepage filtering, deep ID resolution, invalid/root -> source_url=None + Low)
  (b) Qualitative metric rejection & exact time_period enforcement
  (c) Entity-type filtering (drops distributors, off-type rows, & macro-market totals; surfaces macro facts in summary)
  (d) Proximity grounding check (~300 chars) catching sidebar/unrelated snippet bleed (English & Arabic)
  (e) Generic advice stripping in Notes (English & Arabic) -> Source Period & Caveats only
  (f) Deep Research batch extractor & Standard Mode `ExtractedResearchReport` integration

Run directly:
    python backend/tests/test_deterministic_fixes.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.agent as agent_mod
import app.deep_research as deep_mod
import app.guardrails as guardrails_mod
import app.providers.deep_router as router_mod
from app.schemas import (
    ExtractedResearchItem,
    ExtractedResearchReport,
    ResearchItem,
    ResearchReport,
    map_extracted_report_to_research_report,
    verify_and_flag_report,
)


class TestDeterministicFixes(unittest.TestCase):
    # -----------------------------------------------------------------------
    # (a) Archive/Root Filtering & `source_id` -> Exact URL Mapping
    # -----------------------------------------------------------------------
    def test_a_filter_root_and_archive_urls_and_map_source_id(self) -> None:
        raw_hits = [
            {"url": "https://almalnews.com/", "title": "Almal Home"},
            {"url": "https://almalnews.com/category/pharma/", "title": "Pharma Category"},
            {"url": "https://almalnews.com/page/2/", "title": "Page 2"},
            {"url": "https://almalnews.com/2026/05/top-drugs-egypt-h1-2026", "title": "Top Drugs Egypt H1 2026"},
        ]
        filtered = guardrails_mod.filter_deep_article_urls(raw_hits)
        self.assertEqual(
            [h["url"] for h in filtered],
            ["https://almalnews.com/2026/05/top-drugs-egypt-h1-2026"],
        )

        # LLM schema has NO source_url field, only integer source_id
        self.assertNotIn("source_url", ExtractedResearchItem.model_fields)
        self.assertIn("source_id", ExtractedResearchItem.model_fields)

        source_id_map = {
            1: "https://almalnews.com/2026/05/top-drugs-egypt-h1-2026",
            2: "https://almalnews.com/",  # root homepage
            3: "https://almalnews.com/category/pharma/",  # archive/category page
        }
        source_text_map = {
            1: "Augmentin recorded EGP 1.4 billion in sales in H1 2026 across Egyptian retail pharmacies.",
            2: "Panadol is mentioned on the homepage.",
            3: "Concor is listed in the pharma category archive.",
        }

        extracted = ExtractedResearchReport(
            title="Top Selling Drugs in Egypt",
            executive_summary="Verified drug sales figures from public reports.",
            entity_level="drug_product",
            items=[
                ExtractedResearchItem(
                    name="Augmentin",
                    category="Antibiotic",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="Leading broad-spectrum antibiotic brand in retail pharmacies.",
                    pricing_or_metrics="EGP 1.4B sales (H1 2026)",
                    time_period="H1 2026",
                    notes="Retail pharmacy channel only.",
                    confidence="High",
                    evidence_quote="Augmentin recorded EGP 1.4 billion in sales in H1 2026",
                    source_id=1,
                ),
                ExtractedResearchItem(
                    name="Panadol",
                    category="Analgesic",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="Popular analgesic brand.",
                    pricing_or_metrics="Not found in retrieved sources",
                    time_period="",
                    notes="",
                    confidence="High",
                    evidence_quote="",
                    source_id=2,  # root homepage -> must become source_url=None, Low
                ),
                ExtractedResearchItem(
                    name="Voltaren",
                    category="NSAID",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="Topical anti-inflammatory gel.",
                    pricing_or_metrics="Not found in retrieved sources",
                    time_period="",
                    notes="",
                    confidence="High",
                    evidence_quote="",
                    source_id=99,  # invalid/non-existent ID -> must become source_url=None, Low
                ),
            ],
        )

        mapped = map_extracted_report_to_research_report(extracted, source_id_map)
        cleaned, _, _ = verify_and_flag_report(
            mapped,
            {v: v for v in source_id_map.values()},
            url_content_map={source_id_map[k]: v for k, v in source_text_map.items()},
            prompt="Top selling drugs in Egypt by sales in 2026",
            source_id_map=source_id_map,
            source_text_map=source_text_map,
            requested_entity_type="drug_product",
        )

        by_name = {i.name: i for i in cleaned.items}
        # Valid deep ID -> exact deep URL + High confidence
        self.assertEqual(
            str(by_name["Augmentin"].source_url),
            "https://almalnews.com/2026/05/top-drugs-egypt-h1-2026",
        )
        self.assertEqual(by_name["Augmentin"].confidence, "High")

        # Root homepage ID -> source_url=None, Low confidence, NO fake fallback URL
        self.assertIsNone(by_name["Panadol"].source_url)
        self.assertEqual(by_name["Panadol"].confidence, "Low")
        self.assertEqual(by_name["Panadol"].source_status, "unverified_or_root")

        # Invalid source_id -> source_url=None, Low confidence
        self.assertIsNone(by_name["Voltaren"].source_url)
        self.assertEqual(by_name["Voltaren"].confidence, "Low")

    # -----------------------------------------------------------------------
    # (b) Qualitative Metric Rejection & Time Period Enforcement
    # -----------------------------------------------------------------------
    def test_b_qualitative_metric_rejection_and_time_period_enforcement(self) -> None:
        prompt = "Top drugs in Egypt by sales and market share"
        self.assertTrue(guardrails_mod.query_expects_numeric_metrics(prompt))

        for filler in ("large share", "top ranks", "stable demand", "حصة سوقية كبيرة", "طلب مستقر"):
            cleaned, cap_low, reasons = guardrails_mod.enforce_numeric_metrics_and_period(
                filler,
                prompt=prompt,
                source_text="Some article text without figures",
            )
            self.assertEqual(cleaned, "Not found in retrieved sources")
            self.assertTrue(cap_low)
            self.assertTrue(reasons)

        # Numeric claim WITHOUT time period -> appends "(period not stated in source)"
        no_period_val, cap_low2, _ = guardrails_mod.enforce_numeric_metrics_and_period(
            "EGP 950M sales",
            prompt=prompt,
            source_text="Brand X reached EGP 950M in sales.",
            time_period="",
        )
        self.assertEqual(no_period_val, "EGP 950M sales (period not stated in source)")
        self.assertFalse(cap_low2)

        # Numeric claim WITH explicit time period -> preserved cleanly without suffix
        with_period_val, _, _ = guardrails_mod.enforce_numeric_metrics_and_period(
            "EGP 950M sales",
            prompt=prompt,
            source_text="Brand X reached EGP 950M in sales during Jan-Apr 2026.",
            time_period="Jan-Apr 2026",
        )
        self.assertEqual(with_period_val, "EGP 950M sales (Jan-Apr 2026)")

    # -----------------------------------------------------------------------
    # (c) Entity-Type Filtering (Drop Distributors & Total-Market Rows)
    # -----------------------------------------------------------------------
    def test_c_entity_type_filtering_drops_distributor_and_macro_total(self) -> None:
        prompt = "أكبر الأدوية مبيعاً في السوق المصري 2026"
        req_type = guardrails_mod.classify_requested_entity_type(prompt)
        self.assertEqual(req_type, "drug_product")

        url = "https://enterprise.news/2026/05/egypt-pharma-top-drugs"
        text = (
            "Total Egypt Pharma Market reached EGP 180B in H1 2026. "
            "Ibnsina Pharma distributor handled 24% of pharmacy deliveries. "
            "Augmentin led individual drugs with EGP 1.4B in H1 2026. "
            "Panadol recorded EGP 920M in H1 2026."
        )
        source_id_map = {1: url}
        source_text_map = {1: text}

        report = ResearchReport(
            title="Top Drugs in Egypt 2026",
            executive_summary="Overview of top drugs in Egypt.",
            entity_level="drug_product",
            items=[
                ResearchItem(
                    name="Augmentin",
                    category="Antibiotic",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="Broad-spectrum antibiotic.",
                    pricing_or_metrics="EGP 1.4B (H1 2026)",
                    time_period="H1 2026",
                    notes="Opportunity to boost marketing campaigns and monitor supply chain!",
                    source_id=1,
                    source_url=url,
                ),
                ResearchItem(
                    name="Ibnsina Pharma",
                    category="Pharma Distributor",
                    entity_type="company",
                    matches_requested_entity=True,  # Even if Flash-Lite falsely sets True, Python MUST drop!
                    key_details="Pharmaceutical distribution company.",
                    pricing_or_metrics="24% share (H1 2026)",
                    time_period="H1 2026",
                    notes="",
                    source_id=1,
                    source_url=url,
                ),
                ResearchItem(
                    name="Total Egypt Pharma Market",
                    category="Market Total",
                    entity_type="market_total",
                    matches_requested_entity=False,
                    key_details="Macro total market figure.",
                    pricing_or_metrics="EGP 180B (H1 2026)",
                    time_period="H1 2026",
                    notes="",
                    source_id=1,
                    source_url=url,
                ),
            ],
        )

        cleaned, _, dropped = verify_and_flag_report(
            report,
            {url: url},
            url_content_map={url: text},
            prompt=prompt,
            source_id_map=source_id_map,
            source_text_map=source_text_map,
            requested_entity_type=req_type,
        )

        # Only Augmentin survives; Ibnsina Pharma & Total Market are dropped
        self.assertEqual([i.name for i in cleaned.items], ["Augmentin"])
        self.assertEqual(dropped, 2)
        # Dropped macro-market fact surfaced in executive_summary instead of table
        self.assertIn("Total Egypt Pharma Market: EGP 180B (H1 2026)", cleaned.executive_summary)
        # Generic advice stripped from Augmentin Notes -> replaced with Period only
        self.assertNotIn("boost", cleaned.items[0].notes.lower())
        self.assertNotIn("supply chain", cleaned.items[0].notes.lower())
        self.assertIn("H1 2026", cleaned.items[0].notes)

    # -----------------------------------------------------------------------
    # (d) Proximity Check Catching Unrelated Sidebar Numbers (~300 chars)
    # -----------------------------------------------------------------------
    def test_d_proximity_check_catches_sidebar_snippet_bleed(self) -> None:
        filler_padding = " " + ("هذا نص عام طويل حول اخبار اقتصادية متنوعة في السوق. " * 14)  # > 600 chars
        article_text = (
            "دواء أوجمنتين يتصدر قائمة المضادات الحيوية في الصيدليات المصرية خلال النصف الأول 2026."
            + filler_padding
            + "أخبار جانبية: ارتفع مؤشر قطاع الأسمنت بنسبة 47.5% خلال العام الماضي."
        )

        # 47.5% is >600 chars away from أوجمنتين -> MUST be caught as snippet bleed!
        ok_bleed, bad_nums = guardrails_mod.verify_numbers_near_entity(
            "أوجمنتين", "47.5% growth (H1 2026)", article_text, window_chars=300
        )
        self.assertFalse(ok_bleed)
        self.assertIn("47.5", bad_nums)

        # Verify full pipeline rejects the bled metric and downgrades confidence to Low
        url = "https://pharma-news.example/articles/egypt-antibiotics-2026"
        rep = ResearchReport(
            title="Antibiotics Egypt",
            executive_summary="Summary of antibiotics in Egypt.",
            entity_level="drug_product",
            items=[
                ResearchItem(
                    name="أوجمنتين",
                    category="مضاد حيوي",
                    entity_type="drug_product",
                    matches_requested_entity=True,
                    key_details="مضاد حيوي واسع المجال في الصيدليات المصرية.",
                    pricing_or_metrics="نمو 47.5% (H1 2026)",
                    time_period="H1 2026",
                    notes="فرصة لتعزيز الحملات التسويقية والتركيز على متابعة المخزون.",
                    confidence="High",
                    source_id=1,
                    source_url=url,
                )
            ],
        )
        cleaned, _, _ = verify_and_flag_report(
            rep,
            {url: url},
            url_content_map={url: article_text},
            prompt="أكبر الأدوية مبيعاً في مصر",
            source_id_map={1: url},
            source_text_map={1: article_text},
            requested_entity_type="drug_product",
        )
        self.assertEqual(len(cleaned.items), 1)
        self.assertEqual(cleaned.items[0].pricing_or_metrics, "Not found in retrieved sources")
        self.assertEqual(cleaned.items[0].confidence, "Low")
        # Arabic generic advice stripped cleanly
        self.assertNotIn("فرصة لتعزيز", cleaned.items[0].notes)
        self.assertNotIn("متابعة المخزون", cleaned.items[0].notes)

        # Nearby figure (<300 chars) passes proximity check cleanly
        near_text = "حقق دواء اوجمنتين مبيعات بلغت 1.4 مليار جنيه خلال النصف الأول 2026 في السوق المصري."
        ok_near, bad_near = guardrails_mod.verify_numbers_near_entity(
            "أوجمنتين", "1.4 مليار جنيه (H1 2026)", near_text, window_chars=300
        )
        self.assertTrue(ok_near)
        self.assertEqual(bad_near, [])

    # -----------------------------------------------------------------------
    # (e) Notes Sanitizer (Generic Advice -> "—", Caveat Preserved)
    # -----------------------------------------------------------------------
    def test_e_notes_sanitizer_forbids_generic_advice(self) -> None:
        self.assertEqual(
            guardrails_mod.sanitize_source_notes("Opportunity to boost campaigns and monitor supply chain."),
            "—",
        )
        self.assertEqual(
            guardrails_mod.sanitize_source_notes("فرصة لتعزيز المبيعات والتركيز على متابعة المخزون."),
            "—",
        )
        kept = guardrails_mod.sanitize_source_notes(
            "Covers private retail pharmacies only; hospital tenders excluded. Opportunity to boost campaigns.",
            time_period="H1 2026",
        )
        self.assertIn("H1 2026", kept)
        self.assertIn("hospital tenders excluded", kept)
        self.assertNotIn("boost campaigns", kept.lower())

    # -----------------------------------------------------------------------
    # (f) Deep Research Batch Extractor `source_id` + Off-Type + Bleed Guards
    # -----------------------------------------------------------------------
    def test_f_deep_research_batch_extractor_source_id_and_guards(self) -> None:
        deep_hit = router_mod.DiscoveryHit(
            url="https://pharma-insights.example/articles/egypt-h1-2026",
            title="Egypt Pharma Sales H1 2026",
            snippet="Augmentin achieved EGP 1.4B in H1 2026.",
            text=(
                "Augmentin achieved EGP 1.4B in retail pharmacy sales during H1 2026. "
                "Panadol saw strong stable demand across pharmacies."
            ),
            provider="serper",
            root_domain="pharma-insights.example",
        )

        async def fake_llm(*args, **kwargs):
            return {
                "items": [
                    {
                        "name": "Augmentin",
                        "category": "Antibiotic",
                        "entity_type": "drug_product",
                        "matches_requested_entity": True,
                        "key_details": "Leading retail antibiotic brand.",
                        "pricing_or_metrics": "EGP 1.4B",
                        "time_period": "H1 2026",
                        "notes": "Retail pharmacies only. Opportunity to boost campaigns.",
                        "confidence": "High",
                        "evidence_quote": "Augmentin achieved EGP 1.4B in retail pharmacy sales during H1 2026.",
                        "source_id": 1,
                    },
                    {
                        "name": "Panadol",
                        "category": "Analgesic",
                        "entity_type": "drug_product",
                        "matches_requested_entity": True,
                        "key_details": "Over-the-counter analgesic.",
                        "pricing_or_metrics": "stable demand",  # qualitative filler -> rejected!
                        "time_period": "",
                        "notes": "Monitor supply chain.",
                        "confidence": "High",
                        "evidence_quote": "Panadol saw strong stable demand across pharmacies.",
                        "source_id": 1,
                    },
                    {
                        "name": "Ibnsina Pharma",
                        "category": "Distributor",
                        "entity_type": "company",
                        "matches_requested_entity": False,  # must be dropped!
                        "key_details": "Distributor.",
                        "pricing_or_metrics": "EGP 10B (H1 2026)",
                        "time_period": "H1 2026",
                        "notes": "",
                        "confidence": "High",
                        "evidence_quote": "",
                        "source_id": 1,
                    },
                ]
            }

        with patch.object(deep_mod, "_call_llm_json", side_effect=fake_llm):
            rows = asyncio.run(
                deep_mod._extract_rows_from_batch(
                    MagicMock(),
                    "Top selling drugs in Egypt by sales in 2026",
                    [deep_hit],
                    entity_level="drug_product",
                )
            )

        self.assertEqual([r["Name"] for r in rows], ["Augmentin", "Panadol"])
        # Augmentin: exact deep URL, High confidence, period appended, advice stripped
        self.assertEqual(rows[0]["Source URL"], "https://pharma-insights.example/articles/egypt-h1-2026")
        self.assertEqual(rows[0]["Confidence"], "High")
        self.assertEqual(rows[0]["Pricing / Metrics"], "EGP 1.4B (H1 2026)")
        self.assertNotIn("boost", rows[0]["Notes"].lower())

        # Panadol: qualitative filler rejected & confidence capped at Low, advice stripped to "—"
        self.assertEqual(rows[1]["Pricing / Metrics"], "Not found in retrieved sources")
        self.assertEqual(rows[1]["Confidence"], "Low")
        self.assertEqual(rows[1]["Notes"], "—")


if __name__ == "__main__":
    unittest.main(verbosity=2)
