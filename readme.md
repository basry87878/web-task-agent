<div align="center">

# 📊 JobTruth — AI Market Research & Excel Builder

**Turn a plain-language research question into a verified, download-ready Excel or CSV dataset.**

[![Live App](https://img.shields.io/badge/live-jobtruth.top-2563eb?style=for-the-badge)](https://jobtruth.top)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)

[Live App](https://jobtruth.top) · [Features](#-features) · [How It Works](#-how-it-works) · [Quick Start](#-quick-start) · [Configuration](#-configuration) · [Limitations](#-limitations) · [Roadmap](#-roadmap)

</div>

---

## 📖 Overview

JobTruth (`web-task-agent`) is an AI-powered research and structured-extraction platform. You describe what you want to know, the agent searches the web, reads the sources, and returns a **typed, source-linked table** you can download as `.xlsx` or `.csv`.

It is built to be honest about gaps: when a figure is not publicly available, the agent says so instead of filling it in from model memory.

<!-- TODO: add a screenshot or GIF of the results table here, e.g. docs/assets/demo.png -->
<!-- ![JobTruth demo](docs/assets/demo.png) -->

---

## ✨ Features

### Research modes

| Mode | Best for | How it works |
|------|----------|--------------|
| **Standard** | Quick lookups and market scans | Fast, single-pass structured research |
| **Deep Research** | Questions that need depth and verification | Multi-step `plan → search → read → verify` pipeline with full-page extraction and multi-provider search |

### Grounding and data quality

- **Schema validation:** Pydantic enforces clean, typed rows that drop straight into BI tools and spreadsheets.
- **Evidence and confidence scoring:** Each row carries a confidence level (`High`, `Medium`, `Low`), source URLs, and evidence snippets. Missing metrics are never padded from model memory.
- **Domain-fallback handling:** If only a root-domain URL is matched, the agent retries with targeted queries to find the exact page. Rows that still fall back are highlighted in amber for review.
- **Entity consistency:** Rows stay at one entity level (for example brands *or* categories), with an `Entity Type` column.
- **Run audit trail:** The UI shows executed queries, pages fetched, verified URLs, and flagged rows.

### Multilingual and regional support

- Arabic and German character normalization.
- Bilingual query expansion for regional market research.
- Output language can differ from search language.

### Reliability and safety

- **Multi-provider failover** across Gemini, Groq, and OpenRouter.
- **Multi-provider search and scraping** via Tavily, Serper, Exa, and Apify.
- **Input validation and prompt-injection guardrails** on all API endpoints.

### Usability

- **Prompt Coach:** refines vague or paywalled queries into angles that public sources can actually answer.
- **Preset queries:** cached for instant results.
- **One-click exports:** validated `.xlsx` and `.csv` downloads from the browser.
- **Run summary:** structured row count, verified URL count, model used, and run time shown with every result.

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A[Research prompt] --> B[Input validation<br/>and guardrails]
    B --> C{Mode}
    C -->|Standard| D[Single-pass<br/>search + extract]
    C -->|Deep Research| E[Plan] --> F[Search<br/>multi-provider] --> G[Read<br/>full-page fetch] --> H[Verify]
    D --> I[Pydantic validation]
    H --> I
    I --> J[Confidence scoring<br/>and source matching]
    J --> K[Results table + audit trail]
    K --> L[(.xlsx / .csv)]
```

### Output columns

| Column | Description |
|--------|-------------|
| **Name** | The entity (brand, product, company, etc.) |
| **Entity Type** | Level of the row, such as category or brand |
| **Category** | Grouping or segment |
| **Key Details** | Evidence-backed summary |
| **Pricing / Metrics** | Figures found in sources, or `Not publicly listed` |
| **Notes** | Context and caveats |
| **Confidence** | `High`, `Medium`, or `Low` |
| **Source URL** | Link to the supporting page |

> Rows highlighted in amber need a quick manual check, for example when pricing is not publicly listed or the source matched only at domain level.

---

## 🏗️ Architecture

The project uses a split deployment for fast page loads and a clean separation of concerns.

| Layer | Technology | Hosting |
|-------|-----------|---------|
| **Frontend** | Static HTML / CSS / JS in `/docs` | GitHub Pages → `jobtruth.top` |
| **Backend** | FastAPI: LLM orchestration, search and extraction, validation, file generation | Render |

```text
web-task-agent/
├── backend/                    # Active FastAPI backend (deployed on Render)
├── docs/                       # Active static frontend (GitHub Pages)
├── agent.py                    # Core research agent logic
├── schemas.py                  # Pydantic data validation schemas
├── config.py                   # App settings, model routing, constants
├── render.yaml                 # Render deployment configuration
├── .env.example                # Environment variable template
├── list_models.py              # Utility to inspect available LLM models
├── CNAME                       # Custom domain configuration
├── app.py                      # Legacy Streamlit interface
├── .streamlit/                 # Legacy Streamlit configuration
├── run_app.bat                 # Windows quick-launch script (Streamlit)
├── how_to_run_instructions.txt # Local run notes
└── LICENSE                     # MIT License
```

> `app.py`, `.streamlit/`, and `run_app.bat` belong to the legacy Streamlit interface. The active product is `backend/` + `docs/`.

---

## 🧰 Tech Stack

| Area | Tools |
|------|-------|
| **Backend** | Python, FastAPI, Pydantic, LangChain / LangGraph |
| **LLMs and routing** | Google Gemini, Groq (failover), OpenRouter |
| **Search and extraction** | Tavily, Serper, Exa, Apify (configurable per mode) |
| **Data and exports** | Pandas, OpenPyXL |
| **Hosting and analytics** | GitHub Pages, Render, Google Analytics / Tag Manager |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+ (adjust if your project targets a different version)
- API keys for at least one LLM provider (Gemini recommended) and one search provider (Tavily)

### 1. Clone the repository

```bash
git clone https://github.com/basry87878/web-task-agent.git
cd web-task-agent
```

### 2. Set up the Python environment

```bash
python -m venv venv
source venv/bin/activate        # Windows (Git Bash): source venv/Scripts/activate
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Then fill in your keys (see [Configuration](#-configuration)).

### 4. Run the backend

```bash
uvicorn backend.main:app --reload --port 8000
```

Check that it is running:

```bash
curl http://127.0.0.1:8000/health
```

### 5. Preview the frontend

Serve `docs/` locally and point the frontend's API base URL to your local backend:

```bash
python -m http.server 5500 -d docs
```

Then open `http://localhost:5500`. VS Code Live Server also works.

---

## 🔧 Configuration

| Variable | Required | Purpose |
|----------|:--------:|---------|
| `GOOGLE_API_KEY` | ✅ | Gemini models |
| `TAVILY_API_KEY` | ✅ | Default search and URL verification |
| `GROQ_API_KEY` | Recommended | LLM failover |
| `OPENROUTER_API_KEY` | Recommended | LLM failover |
| `SERPER_API_KEY` | Optional | Deep Research search provider |
| `EXA_API_KEY` | Optional | Deep Research search provider |
| `APIFY_API_TOKEN` | Optional | Deep Research scraping |
| `ALLOWED_ORIGINS` | Production | CORS allow-list (set in the Render dashboard) |

> Model routing and constants live in `config.py`. Run `python list_models.py` to see which models your keys can access.

---

## ☁️ Deployment

- **Backend (Render):** Connected to `main` via `render.yaml`. Set API keys and `ALLOWED_ORIGINS` in the Render dashboard.
- **Frontend (GitHub Pages):** Published from `/docs` on `main`, with custom domain `jobtruth.top` (see `CNAME`).

---

## ⚠️ Limitations

Knowing what the tool can and cannot do helps you write better prompts.

- **Paywalled data is not accessible.** Item-level sales and prescription data from commercial providers (for example IQVIA) is rarely published openly. In those cases the table shows `Not publicly listed` rather than invented numbers.
- **Public-source coverage varies.** Category-level figures, growth rates, press releases, and regulator data are usually easier to find than product-level data.
- **Standard mode is shallow by design.** It trades depth for speed. Use Deep Research when you need full-page reading and verification.
- **Amber rows are not errors, but they need a look.** They signal missing metrics or domain-level source matches.
- **Session limits apply** to custom runs on the hosted app.

### Tips for better results

- Ask for what is actually published: *"largest therapeutic categories by value and growth"* works better than *"top-selling products this month"*.
- Use the Prompt Coach to reshape vague or paywalled questions.
- For regional research, expect better coverage when queries run in both the local language and English.

---

## 🗺️ Roadmap

<!-- Edit this list to match your actual plans. -->

- [ ] Evaluation set with known-answer questions to track accuracy over time
- [ ] Per-row "search status" (searched and found nothing vs. not searched)
- [ ] Additional language normalization beyond Arabic and German
- [ ] Optional integrations (CRM, Power BI, internal data) for custom deployments
- [ ] Retire the legacy Streamlit interface

---

## 🤝 Contributing

Issues and pull requests are welcome.

1. Fork the repo and create a branch: `git checkout -b feature/your-change`
2. Make your changes and test locally against the FastAPI backend
3. Open a pull request describing what changed and why

For bugs, please include the prompt used, the mode (Standard or Deep Research), and the audit-trail output if possible.

---

## 📬 Contact

Want a custom version connected to your CRM, Power BI, or internal data?
Reach out on LinkedIn or by email: **o.basry404@gmail.com**

---

## 📄 License

Released under the **MIT License**. See [`LICENSE`](LICENSE) for details.
