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

## Architecture & Repository Structure

The project uses a split frontend/backend deployment for fast page loads and clean separation of concerns:

- **Frontend:** Static HTML/CSS/JS served from `/docs` via **GitHub Pages** (`jobtruth.top`).
- **Backend:** **FastAPI** service hosted on **Render**, handling LLM orchestration, web search/extraction, validation, and file generation.

```text
web-task-agent/
├── backend/                    # Active FastAPI backend (deployed on Render)
├── docs/                       # Active static frontend (GitHub Pages -> jobtruth.top)
├── agent.py                    # Core research agent logic
├── schemas.py                  # Pydantic data validation schemas
├── config.py                   # App settings, model routing, and constants
├── render.yaml                 # Render deployment configuration
├── .env.example                # Environment variable template
├── list_models.py              # Utility script to inspect available LLM models
├── CNAME                       # Custom domain configuration
├── app.py                      # Legacy Streamlit interface
├── .streamlit/                 # Legacy Streamlit configuration
├── run_app.bat                 # Windows quick-launch script (Streamlit)
├── how_to_run_instructions.txt # Local run notes
└── LICENSE                     # MIT License
```

---

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, LangChain / LangGraph
- **LLMs & Routing:** Google Gemini, Groq (failover), OpenRouter
- **Search & Extraction:** Tavily, Serper, Exa, Apify (configurable per mode)
- **Data & Exports:** Pandas, OpenPyXL (`.xlsx` / `.csv`)
- **Hosting & Analytics:** GitHub Pages, Render, Google Analytics / Tag Manager

---

## Local Development

### 1. Clone the repository
```bash
git clone https://github.com/basry87878/web-task-agent.git
cd web-task-agent
```

### 2. Set up the Python environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows (Git Bash): source venv/Scripts/activate
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and fill in your API keys:
```env
GOOGLE_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
TAVILY_API_KEY=your_tavily_api_key

# Optional Deep Research providers
SERPER_API_KEY=
EXA_API_KEY=
APIFY_API_TOKEN=
```

### 4. Run the FastAPI backend
```bash
uvicorn backend.main:app --reload --port 8000
```
Health check: `GET http://127.0.0.1:8000/health`

### 5. Preview the frontend
Serve `docs/` locally (for example, with VS Code Live Server or `python -m http.server 5500 -d docs`) and point the API base URL to your local backend when testing locally.

---

## Deployment

- **Backend (Render):** Connected to `main` via `render.yaml`. Configure API keys and CORS `ALLOWED_ORIGINS` in the Render dashboard.
- **Frontend (GitHub Pages):** Published from the `/docs` directory on `main` with custom domain `jobtruth.top`.

---

## License

MIT License — see `LICENSE` for details.