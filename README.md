# 📊 AI Market Research & Excel Builder

**Live App:** [https://jobtruth.top](https://jobtruth.top)

JobTruth (`web-task-agent`) is an AI-powered research and structured extraction platform that turns natural-language research prompts into verified, download-ready **Excel (`.xlsx`)** and **CSV (`.csv`)** datasets.

---

## Key Features

- **Dual Research Modes**
  - **Standard Mode:** Fast, single-pass structured research for quick lookups and market scans.
  - **Deep Research Mode:** Multi-step (`plan → search → read → verify`) pipeline with full-page content extraction and multi-provider search support.
- **Strict Grounding & Data Quality**
  - **Pydantic Schema Validation:** Enforces clean, typed rows ready for BI tools and spreadsheets.
  - **Evidence & Confidence Scoring:** Flags rows by confidence (`High`, `Medium`, `Low`), attaches source URLs and evidence snippets, and avoids padding missing metrics from model memory.
  - **Domain-Fallback Handling:** Retries targeted queries when only root-domain URLs are matched.
  - **Entity Consistency:** Keeps rows at a consistent entity level (e.g., brands vs. categories) and includes an `Entity Type` column.
  - **Run Audit Trail:** Displays executed queries, pages fetched, and flagged rows directly in the UI.
- **Multilingual Normalization:** Supports Arabic and German character normalization alongside bilingual query expansion for regional market research.
- **Prompt Coach:** Built-in assistant to help refine vague or paywalled queries into publishable research angles.
- **Multi-Provider Failover:** Routes across Gemini, Groq, and OpenRouter (with multi-provider search/scraping integrations such as Tavily, Serper, Exa, and Apify).
- **Security & Guardrails:** Input validation and prompt-injection guardrails protecting API endpoints.
- **One-Click Exports:** Download validated `.xlsx` and `.csv` reports directly from the browser.

---

## Architecture

web-task-agent/
├── backend/                  # Active FastAPI backend (deployed on Render)
├── docs/                     # Active static frontend (GitHub Pages -> jobtruth.top)
├── agent.py                  # Core research agent logic
├── schemas.py                # Pydantic data validation schemas
├── config.py                 # App settings, model routing, and constants
├── render.yaml               # Render deployment configuration
├── .env.example              # Environment variable template
├── list_models.py            # Utility script to inspect available LLM models
├── CNAME                     # Custom domain configuration
├── app.py                    # Legacy Streamlit interface
├── .streamlit/               # Legacy Streamlit configuration
├── run_app.bat               # Windows quick-launch script (Streamlit)
├── how_to_run_instructions.txt # Local run notes
└── LICENSE                   # MIT License
