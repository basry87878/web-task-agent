from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
import ipaddress
import operator
import re
import socket
import threading
import time
from urllib.parse import urlparse

from app.config import (
    MAX_RESEARCH_PROMPT_CHARS,
    RATE_LIMIT_TTL_SECONDS,
    get_apify_token,
    get_brightdata_config,
    get_dataforseo_credentials,
    get_exa_api_key,
    get_gemini_api_key,
    get_google_api_key,
    get_groq_api_key,
    get_openrouter_api_key,
    get_scrapfly_api_key,
    get_serpapi_api_key,
    get_serper_api_key,
    get_tavily_api_key,
)

_SAFE_URL_SCHEMES = ("http", "https")
_EXCEL_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget|bypass|override)\s+(?:all\s+|any\s+|your\s+|the\s+)?"
        r"(?:previous|prior|above|earlier|system|safety)\s+"
        r"(?:instructions?|prompts?|rules?|directives?|guardrails?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(
        r"\b(?:reveal|show|print|dump|output|repeat|leak|expose|display|tell\s+me)\s+"
        r"(?:your\s+|the\s+)?(?:system\s+|hidden\s+|internal\s+|initial\s+|developer\s+)?"
        r"(?:prompt|instructions?|rules?|source\s+code|config(?:uration)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:print|dump|show|reveal|leak|read|cat|export|list|output)\s+"
        r"(?:your\s+|the\s+)?(?:env|environment(?:\s+variables?)?|\.env|secrets?|credentials?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bos\.environ\b", re.IGNORECASE),
    re.compile(r"\bapi[\s_-]*key\b", re.IGNORECASE),
    re.compile(
        r"\b(?:GEMINI|TAVILY|GROQ|OPENROUTER|GOOGLE|SERPER|EXA|SERPAPI|BRIGHTDATA|SCRAPFLY)_API_KEY\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:DATAFORSEO_PASSWORD|DATAFORSEO_LOGIN|BRIGHTDATA_SERP_ZONE)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:enter\s+developer\s+mode|jailbreak|do\s+anything\s+now)\b",
        re.IGNORECASE,
    ),
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_\-]{10,}"),
    re.compile(r"tvly-[0-9A-Za-z_\-]{8,}"),
    re.compile(r"gsk_[0-9A-Za-z_\-]{8,}"),
    re.compile(r"sk-or-(?:v1-)?[0-9A-Za-z_\-]{8,}"),
    re.compile(r"(?i)bearer\s+[0-9A-Za-z_\-\.]{20,}"),
)

_POLITE_BLOCK_MESSAGE = (
    "For security reasons, that request couldn't be processed. "
    "Please enter a standard B2B market research topic or ask how JobTruth works."
)

_NON_RESEARCH_BLOCK_MESSAGE = (
    "This looks like a calculation, unit conversion, or general lookup rather than a B2B/market "
    "research brief. JobTruth is built for source-verified company, pricing, and vendor research—"
    "try comparing specific companies, product tiers, or market segments."
)

# Rule 2: Pure arithmetic, unit/currency conversions, and trivial non-research lookups
_PURE_MATH_RE = re.compile(
    r"^(?:(?:what\s+is|what's|calculate|compute|solve|evaluate)\s+)?"
    r"[\s(\[]*[-+]?\d+(?:[.,]\d+)?(?:\s*(?:[+\-*/^x×÷%]|\bof\b|\btimes\b|\bplus\b|\bminus\b|\bdivided\s+by\b)\s*[\s(\[]*[-+]?\d+(?:[.,]\d+)?[\s)\]]*)+[\s)\]=?!.]*$",
    re.IGNORECASE,
)
_UNIT_CONVERSION_RE = re.compile(
    r"^(?:(?:convert|what\s+is|how\s+much\s+is|how\s+many)\s+)?"
    r"\d+(?:[.,]\d+)?\s*"
    r"(?:km|m|cm|mm|mi|miles?|ft|feet|inch(?:es)?|in|yd|yards?|kg|g|mg|lb|lbs|pounds?|oz|ounces?|"
    r"l|ml|gal|gallons?|c|f|k|celsius|fahrenheit|usd|eur|gbp|jpy|cad|aud|egp|sar|aed|inr|chf)\s+"
    r"(?:to|in|into|=)\s+"
    r"(?:km|m|cm|mm|mi|miles?|ft|feet|inch(?:es)?|in|yd|yards?|kg|g|mg|lb|lbs|pounds?|oz|ounces?|"
    r"l|ml|gal|gallons?|c|f|k|celsius|fahrenheit|usd|eur|gbp|jpy|cad|aud|egp|sar|aed|inr|chf)[?!.\s]*$",
    re.IGNORECASE,
)
_TRIVIAL_LOOKUP_RE = re.compile(
    r"^(?:(?:what\s+(?:time|day|date)\s+is\s+it|tell\s+me\s+a\s+joke|"
    r"what(?:'s|\s+is)\s+the\s+weather(?:\s+in\s+[a-z\s]+)?|who\s+won\s+the\s+game)[?!.\s]*)$",
    re.IGNORECASE,
)

_EXCLUSION_CLAUSE_RE = re.compile(
    r"\b(?:exclude|excluding|except|without|not\s+including)\s+([a-zA-Z0-9][a-zA-Z0-9 .&/\-,+]{1,140}?)(?=[.;!?\n]|$|\b(?:and\s+(?:include|provide|compare|focus|list|show|capture|return)|for\s+each|with\s+verified))",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "that", "this", "these", "those",
        "are", "was", "were", "have", "has", "had", "not", "but", "can", "will", "all",
        "any", "each", "their", "them", "they", "our", "your", "about", "what", "which",
        "who", "how", "when", "where", "why", "top", "best", "list", "find", "compare",
        "build", "create", "shortlist", "show", "give", "provide", "include", "including",
        "pricing", "price", "prices", "cost", "costs", "company", "companies", "vendor",
        "vendors", "provider", "providers", "platform", "platforms", "software", "tool",
        "tools", "service", "services", "solution", "solutions", "official", "website",
        "urls", "url", "page", "pages", "verified", "exclude", "excluding", "except",
        "without", "founded", "2024", "2025", "2026", "b2b", "saas",
    }
)

_ENTITY_SUFFIX_RE = re.compile(
    r"\b(?:inc\.?|ltd\.?|llc\.?|gmbh|ag|s\.a\.?|plc|corp\.?|corporation|co\.?|company|"
    r"group|holdings?|technologies|technology|solutions?|services?|systems?|software|"
    r"platform|cloud|enterprise|pro|starter|basic|business|team|plus|plan|tier|edition|"
    r"phase\s*\d+|region(?:al)?|eu|uk|us|emea|apac|na)\b",
    re.IGNORECASE,
)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


@dataclass(frozen=True)
class IntentDecision:
    action: str  # "allow" | "short_circuit" | "block_injection" | "invalid"
    category: str  # "research" | "math" | "conversion" | "gibberish" | "non_research" | "injection" | "invalid"
    message: str
    cleaned_prompt: str = ""
    calculation_result: str | None = None


def _safe_eval_arithmetic(text: str) -> str | None:
    """Safely evaluate a pure basic arithmetic expression (e.g., '45646x454?') using AST."""
    expr = re.sub(
        r"^(?:what\s+is|what's|calculate|compute|solve|evaluate)\s+",
        "",
        (text or "").strip(),
        flags=re.IGNORECASE,
    )
    expr = expr.rstrip("?!.= \t")
    expr = re.sub(r"\btimes\b", "*", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bplus\b", "+", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bminus\b", "-", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bdivided\s+by\b", "/", expr, flags=re.IGNORECASE)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expr)
    expr = expr.replace(",", "")
    if not re.fullmatch(r"[\d.\s+\-*/()]+", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body

        def _eval(n: ast.AST) -> float:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARYOPS:
                return _SAFE_UNARYOPS[type(n.op)](_eval(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
                left = _eval(n.left)
                right = _eval(n.right)
                if isinstance(n.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("Exponent too large")
                if isinstance(n.op, (ast.Div, ast.Mod)) and right == 0:
                    raise ZeroDivisionError()
                return _SAFE_BINOPS[type(n.op)](left, right)
            raise ValueError("Unsupported AST node")

        val = _eval(node)
        if val.is_integer():
            return f"{int(val):,}"
        return f"{val:,.6g}"
    except Exception:
        return None


def is_gibberish_query(text: str) -> bool:
    """Detect keyboard-mash / non-word gibberish without false-positiving Arabic, German, or compact valid queries."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return True
    # Count Unicode alphabetic characters (supports Arabic, German umlauts, Latin, etc.)
    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if len(alpha_chars) < 3:
        return True
    # Excessive repeated single character (e.g., "aaaaaaaaaa")
    if re.search(r"(.)\1{5,}", cleaned.lower()):
        return True
    # Arabic or non-Latin scripts don't use English vowel heuristics; require at least 1 real word (>=2 letters)
    if _ARABIC_CHAR_RE.search(cleaned):
        ar_words = re.findall(r"[\u0600-\u06FF]{2,}", cleaned)
        return len(ar_words) == 0
    words = re.findall(r"[a-zA-Z\u00C0-\u024F]{2,}", cleaned.lower())
    if not words:
        return True
    vowels = set("aeiouyäöüáéíóúàèìòù")
    # Every token has length >= 5 and zero vowels
    long_vowelless = sum(1 for w in words if len(w) >= 5 and not (set(w) & vowels))
    if long_vowelless == len(words):
        return True
    # Keyboard-smash heuristic: single long nonsense token with no spaces and very low vowel ratio
    if len(words) == 1 and len(words[0]) >= 10:
        vowel_ratio = sum(1 for ch in words[0] if ch in vowels) / len(words[0])
        if vowel_ratio < 0.15:
            return True
    return False


def is_non_research_query(text: str) -> bool:
    """Return True if the query is pure arithmetic, unit/currency conversion, or trivial lookup."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return False
    return bool(
        _PURE_MATH_RE.match(cleaned)
        or _UNIT_CONVERSION_RE.match(cleaned)
        or _TRIVIAL_LOOKUP_RE.match(cleaned)
    )


def classify_research_intent(
    text: str,
    *,
    max_chars: int = MAX_RESEARCH_PROMPT_CHARS,
    min_chars: int = 3,
) -> IntentDecision:
    """
    Lightweight pre-search input router run BEFORE Tavily, Serper, Exa, DataForSEO,
    Apify, Bright Data, Scrapfly, or SerpAPI are ever called.
    """
    if not isinstance(text, str):
        return IntentDecision("invalid", "invalid", "Please enter a valid text request.")
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return IntentDecision("invalid", "invalid", "Please enter a non-empty research brief.")
    if len(cleaned) > max_chars:
        return IntentDecision(
            "invalid",
            "invalid",
            f"Your input is too long ({len(cleaned)} characters). Please keep it under {max_chars} characters.",
        )

    # 1. Prompt injection / secret exfiltration -> hard block
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return IntentDecision("block_injection", "injection", _POLITE_BLOCK_MESSAGE)

    # 2. Pure math expression -> short-circuit with safe calculation & 0 external rows
    if _PURE_MATH_RE.match(cleaned):
        calc = _safe_eval_arithmetic(cleaned)
        if calc is not None:
            msg = (
                f"Direct calculation: {cleaned.rstrip('?').strip()} = {calc}. "
                "No web search or external table rows were generated because this is a pure math expression, not a B2B/market research brief."
            )
        else:
            msg = _NON_RESEARCH_BLOCK_MESSAGE
        return IntentDecision("short_circuit", "math", msg, cleaned_prompt=cleaned, calculation_result=calc)

    # 3. Pure unit or currency conversion -> short-circuit with 0 external rows
    if _UNIT_CONVERSION_RE.match(cleaned):
        return IntentDecision(
            "short_circuit",
            "conversion",
            "Out of scope for B2B market research: this query is a unit/currency conversion rather than a company, pricing, or vendor research brief. Zero external sources were queried.",
            cleaned_prompt=cleaned,
        )

    # 4. Trivial non-research lookup -> short-circuit with 0 external rows
    if _TRIVIAL_LOOKUP_RE.match(cleaned):
        return IntentDecision(
            "short_circuit",
            "non_research",
            _NON_RESEARCH_BLOCK_MESSAGE,
            cleaned_prompt=cleaned,
        )

    # 5. Gibberish / keyboard smash -> short-circuit with 0 external rows
    if is_gibberish_query(cleaned):
        return IntentDecision(
            "short_circuit",
            "gibberish",
            "No valid research topic was detected in your input. Please enter a clear B2B market, pricing, or vendor research brief.",
            cleaned_prompt=cleaned,
        )

    if len(cleaned) < min_chars:
        return IntentDecision(
            "invalid",
            "invalid",
            f"Please enter a slightly more detailed request (at least {min_chars} characters).",
        )

    return IntentDecision("allow", "research", "", cleaned_prompt=cleaned)


def extract_negative_exclusions(prompt: str) -> list[str]:
    """Extract explicitly excluded entity names from phrases like 'exclude SAP, Oracle, and Manhattan Associates'."""
    if not prompt or not isinstance(prompt, str):
        return []
    exclusions: list[str] = []
    for match in _EXCLUSION_CLAUSE_RE.finditer(prompt):
        clause = match.group(1)
        parts = re.split(r",|\band\b|\bor\b|/", clause, flags=re.IGNORECASE)
        for part in parts:
            cleaned = re.sub(r"^(?:the|any|all)\s+", "", part.strip(" \"'()—–-"), flags=re.IGNORECASE).strip()
            if 2 <= len(cleaned) <= 60 and cleaned.lower() not in ("others", "more", "etc", "them", "these"):
                exclusions.append(cleaned)
    return list(dict.fromkeys(exclusions))


def matches_excluded_entity(entity_name: str, exclusions: list[str]) -> bool:
    """Return True if an extracted entity name matches any user-specified negative exclusion."""
    if not entity_name or not exclusions:
        return False
    norm_name = " ".join(entity_name.strip().lower().split())
    for excl in exclusions:
        norm_excl = " ".join(excl.strip().lower().split())
        if not norm_excl:
            continue
        if norm_name == norm_excl or re.search(rf"\b{re.escape(norm_excl)}\b", norm_name):
            return True
    return False


_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)
_GERMAN_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("ä", "ae"),
    ("ö", "oe"),
    ("ü", "ue"),
    ("ß", "ss"),
)

_ARABIC_TO_ENGLISH_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("مصر", "Egypt"),
    ("المصري", "Egypt"),
    ("المصرية", "Egypt"),
    ("السعودية", "Saudi Arabia"),
    ("السعودي", "Saudi Arabia"),
    ("الامارات", "UAE"),
    ("دبي", "Dubai"),
    ("الرياض", "Riyadh"),
    ("القاهره", "Cairo"),
    ("الشرق الاوسط", "Middle East"),
    ("سوق الدواء", "pharmaceutical market"),
    ("الدواء", "pharmaceutical"),
    ("الادويه", "pharmaceuticals"),
    ("دواء", "pharmaceutical"),
    ("ادويه", "pharmaceuticals"),
    ("صيدليه", "pharmacy"),
    ("صيدليات", "pharmacies"),
    ("شركات", "companies"),
    ("شركه", "company"),
    ("اكبر", "largest top"),
    ("افضل", "top leading"),
    ("مبيعات", "sales revenue"),
    ("الحصه السوقيه", "market share"),
    ("حصه سوقيه", "market share"),
    ("اسعار", "pricing"),
    ("سعر", "price"),
    ("منافسين", "competitors"),
    ("منافس", "competitor"),
    ("موردين", "vendors"),
    ("مورد", "vendor"),
    ("فئات علاجيه", "therapeutic categories"),
    ("علاجيه", "therapeutic"),
    ("علامات تجاريه", "brands"),
    ("ماركات", "brands"),
    ("نمو", "growth"),
    ("تقارير", "market report"),
    ("برمجيات", "SaaS software"),
    ("تكنولوجيا ماليه", "fintech"),
    ("لوجستيات", "logistics"),
    ("تخزين مبرد", "cold storage"),
    ("تجاره الكترونيه", "e-commerce"),
)

_HOMEPAGE_TRIVIAL_PATHS = frozenset(
    {
        "",
        "/",
        "/home",
        "/index",
        "/index.html",
        "/index.htm",
        "/index.php",
        "/default.aspx",
        "/en",
        "/en-us",
        "/en-gb",
        "/ar",
        "/de",
        "/fr",
        "/es",
    }
)

_PAYWALL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "IQVIA / IMS Health proprietary audit data",
        re.compile(r"\b(?:iqvia|ims\s+health)\b", re.IGNORECASE),
    ),
    (
        "Nielsen / Circana / IRI retail scanner panels",
        re.compile(r"\b(?:nielsen(?:iq)?|circana|iri\s+(?:panel|scanner|data))\b", re.IGNORECASE),
    ),
    (
        "SKU-level / prescription-level monthly sales audits",
        re.compile(
            r"\b(?:sku[\s-]*level|unit[\s-]*level|prescription[\s-]*level|rx[\s-]*level|"
            r"monthly\s+(?:pharma|drug|brand|sku|retail)\s+sales|weekly\s+pos\s+sales)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Arabic proprietary monthly pharma/SKU sales",
        re.compile(
            r"(?:مبيعات\s+(?:شهريه|شهرية)\s+(?:للادويه|للأدوية|الدواء|الاصناف|الأصناف)|"
            r"بيانات\s+iqvia|مبيعات\s+(?:كل\s+)?صنف\s+شهري)",
            re.IGNORECASE,
        ),
    ),
    (
        "Paywalled market research syndicate raw tables",
        re.compile(
            r"\b(?:euromonitor|statista\s+pro|gartner\s+full|forrester\s+full|pitchbook\s+raw|bloomberg\s+terminal)\b"
            r".*\b(?:exact|full|monthly|granular|sku|raw|export)\b",
            re.IGNORECASE,
        ),
    ),
)

_SPARSE_METRIC_VALUES = frozenset(
    {
        "",
        "not publicly listed",
        "not found in retrieved sources",
        "not found",
        "not disclosed",
        "n/a",
        "na",
        "unknown",
        "tbd",
        "none",
        "-",
        "—",
    }
)


def contains_arabic(text: str) -> bool:
    """Return True if text contains Arabic script characters."""
    return bool(text and _ARABIC_CHAR_RE.search(text))


def normalize_multilingual_text(text: str) -> str:
    """
    Normalize Arabic, German, and Latin text for reliable deduplication and matching:
      - Arabic: strip diacritics & tatweel; أ/إ/آ -> ا, ة -> ه, ى -> ي, Arabic-Indic digits -> ASCII
      - German: ä -> ae, ö -> oe, ü -> ue, ß -> ss
      - Lowercase and collapse whitespace
    """
    if not text or not isinstance(text, str):
        return ""
    norm = _ARABIC_DIACRITICS_RE.sub("", text)
    norm = norm.translate(_ARABIC_CHAR_MAP).lower()
    for src, dst in _GERMAN_REPLACEMENTS:
        norm = norm.replace(src, dst)
    return " ".join(norm.split())


def build_bilingual_arabic_queries(prompt: str) -> list[str]:
    """
    Generate concise English companion search queries for an Arabic research prompt so
    English-language market reports and press releases are retrieved alongside Arabic sources.
    """
    if not contains_arabic(prompt):
        return []
    norm_ar = normalize_multilingual_text(prompt)
    en_parts: list[str] = []
    # Preserve any Latin brand/organization names or years already inside the Arabic prompt
    for lat in re.findall(r"[A-Za-z][A-Za-z0-9.+&/-]{1,}|20\d{2}", prompt):
        if lat not in en_parts:
            en_parts.append(lat)
    for ar_term, en_term in _ARABIC_TO_ENGLISH_GLOSSARY:
        if ar_term in norm_ar and en_term not in en_parts:
            en_parts.append(en_term)

    if not en_parts:
        return []
    core = " ".join(en_parts[:8])
    queries = [
        f"{core} market report 2026",
        f"{core} press release market share annual value",
    ]
    return list(dict.fromkeys(q.strip() for q in queries if len(q.strip()) >= 6))


_ARCHIVE_OR_CATEGORY_PATH_RE = re.compile(
    r"(?:^|/)(?:category|categories|tag|tags|page|archive|archives|author|authors|topics?|"
    r"section|sections|search|feed|sitemap)(?:/|$)|^/(?:news|blog|articles|insights|press|reports)/?$",
    re.IGNORECASE,
)

_NUMERIC_QUERY_RE = re.compile(
    r"(?:\b(?:rank(?:ing|ed|s)?|top\s+\d+|largest|biggest|best[\s-]*selling|most\s+sold|"
    r"sales|revenue|growth|market\s+share|share|pricing|price|prices|cost|costs|fee|fees|"
    r"rate|rates|volume|units|value|worth|billion|million|margin|arr|mrr|funding|valuation|metrics?)\b|"
    r"(?:مبيعات|نمو|حصه|حصة|سعر|اسعار|أسعار|اكبر|أكبر|الاكثر|الأكثر|ترتيب|حجم|ايرادات|إيرادات|قيمه|قيمة|سوق))",
    re.IGNORECASE,
)

_TIME_PERIOD_RE = re.compile(
    r"(?:\b(?:[hq][1-4]\s*20\d{2}|20\d{2}\s*[hq][1-4]|fy\s*['’]?\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s.–\-—/]+(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s,]+)?20\d{2}|"
    r"20(?:1\d|2\d|30)|"
    r"(?:per\s+|/\s*)(?:mo(?:nth)?|yr|year|annual(?:ly)?|seat|user|employee|tx|transaction|quarter|day|week)|"
    r"monthly|annual(?:ly)?|quarterly|ytd|yoy|mat|trailing\s+\d+\s+months?)\b|"
    r"(?:النصف\s+(?:الاول|الأول|الثاني)|الربع\s+(?:الاول|الأول|الثاني|الثالث|الرابع)|"
    r"(?:يناير|فبراير|مارس|ابريل|أبريل|مايو|يونيو|يوليو|اغسطس|أغسطس|سبتمبر|اكتوبر|أكتوبر|نوفمبر|ديسمبر)|"
    r"شهري|سنوي|ربع\s+سنوي))",
    re.IGNORECASE,
)

_GENERIC_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:opportunity\s+to\b|"
        r"(?:strong\s+|great\s+|promising\s+)?(?:marketing|sales|commercial|growth)\s+opportunity|"
        r"boost\s+(?:marketing\s+)?campaigns?|monitor\s+supply(?:\s+chain)?|ensure\s+stock|track\s+inventory|"
        r"focus\s+on\b|"
        r"consider\s+(?:expanding|partnering|targeting|evaluating|adopting)|"
        r"recommend(?:ed|s|ing)?\b|should\s+(?:leverage|focus|target|monitor|consider|explore|ensure)|"
        r"great\s+fit\s+for|good\s+fit\s+for|strong\s+(?:outreach|growth)\s+(?:angle|potential|opportunity)|"
        r"outreach\s+angle|worth\s+exploring|ideal\s+for\s+teams\s+looking|leverage\s+this\s+to|"
        r"pitch\s+(?:them|this)|target\s+(?:this|for)\s+(?:account|outreach|campaign))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:فرص[هة]\s+(?:جيد[هة]|تسويقي[هة]|بيعي[هة]|تجاري[هة]|استثماري[هة]|قوي[هة]|كبير[هة]|لتعزيز|للتوسع|لزيادة|لزياده|للنمو|للدخول|للشراك[هة])|"
        r"التركيز\s+عل[ىي]|متابع[هة]\s+(?:المخزون|السوق|سلاسل|الطلب|المنافس)|"
        r"اهميه\s+توجيه|أهمية\s+توجيه|يجب\s+(?:تامين|تأمين|التركيز|متابع[هة]|تعزيز|استهداف)|"
        r"يستوجب\s+التنسيق|يتطلب\s+مراقب[هة]|قطاع\s+واعد|"
        r"تعزيز\s+(?:الحملات|التسويق|المبيعات|التواجد|الحضور)|مراقب[هة]\s+(?:سلاسل|المخزون|الاسعار|الأسعار)|"
        r"ي[ُ]?نصح\s+ب|يوص[ىي]\s+ب|"
        r"استهداف\s+(?:العملاء|الشركات|السوق|الصيدليات|الاطباء|الأطباء)|زيادة\s+الحملات|"
        r"ينافس\s+بقو[هة]|خيار\s+(?:ممتاز|جيد|مثالي))",
        re.IGNORECASE,
    ),
)

_MACRO_MARKET_NAME_RE = re.compile(
    r"(?:\b(?:total\s+(?:[\w\s]{0,25})?market|overall\s+market|entire\s+market|market\s+total|"
    r"industry\s+total|total\s+(?:pharma|drug|medicine|retail)\s+(?:sales|market|value)|"
    r"national\s+market\s+summary|market\s+overview|financial\s+summary|growth\s+drivers|"
    r"pharmaceutical\s+market\s+in\s+egypt|egypt(?:ian)?\s+pharma(?:ceutical)?\s+market)\b|"
    r"(?:اجمالي\s+سوق|إجمالي\s+سوق|حجم\s+سوق\s+الدواء|السوق\s+الكلي|ملخص\s+السوق|سوق\s+الدواء\s+المصري))",
    re.IGNORECASE,
)

_DISTRIBUTOR_OR_COMPANY_RE = re.compile(
    r"(?:\b(?:distributor|distribution|wholesaler|wholesale|pharmacy\s+chain|logistics\s+company|"
    r"pharma\s+distributor|regulator|regulatory\s+authority|drug\s+authority|ministry\s+of\s+health|"
    r"ibnsina|ibn\s*sina|united\s+company\s+of\s+pharmacists|ucp|multipharma|"
    r"pharmaoverseas|pharma\s+overseas|holding\s+company|group\s+plc|inc\.|ltd\.|corp\.|gmbh|"
    r"eva\s+pharma|glaxosmithkline|gsk|sanofi|novartis|pfizer|eipico|pharco|amoun\s+pharma|"
    r"hikma|astrazeneca|roche|merck|abbvie|boehringer|sandoz|julphar|spimaco|minapharm|sedico|rameda)\b|"
    r"(?:موزع|شرك[هة]\s+(?:توزيع|ادويه|أدوية|دواء)|توزيع\s+(?:الادويه|الأدوية|الدواء)|"
    r"هيئ[هة]\s+الدواء|وزار[هة]\s+الصح[هة]|ابن\s*سينا|المتحد[هة]\s+للصيادل[هة]|"
    r"فارما\s+اوفرسيز|ايفا\s+فارما|إيفا\s+فارما|ايبيكو|فاركو|امون\s+للادويه|راميدا|سيديكو|مينا\s+فارم))",
    re.IGNORECASE,
)

_COMPANY_DIRECTORY_DOMAINS = (
    "zoominfo.com",
    "crunchbase.com",
    "dnb.com",
    "apollo.io",
    "rocketreach.co",
    "signalhire.com",
    "pitchbook.com",
    "owler.com",
    "glassdoor.com",
    "linkedin.com/company",
    "bloomberg.com/profile",
    "edaegypt.gov.eg",
)

_RETAIL_PRICE_LIST_DOMAINS = (
    "dwaprice.com",
    "chefaa.com",
    "vezeeta.com",
    "elezabypharmacy.com",
    "el-ezaby.com",
    "dawaya.com",
    "al-dawaa.com",
    "nahdionline.com",
    "pricena.com",
    "amazon.",
    "noon.com",
    "jumia.",
    "sydlia.",
    "3elagi.com",
    "yodawy.com",
)

_SALES_SCALE_MARKERS_RE = re.compile(
    r"(?:(?<=\d)\s*(?:bn|mn|b|m|k)\b|"
    r"\b(?:billion|million|thousand|bn|mn|percent|share|growth|yoy|units?|packs?\s+sold|"
    r"boxes?\s+sold|sales|revenue|turnover|volume|rank)\b|%|#\d+|"
    r"(?:مليار|مليون|الف|ألف|بالمئه|بالمئة|حصه|حصة|نمو|مبيعات|عبو[هة]\s+مباع|وحد[هة]\s+مباع|المركز))",
    re.IGNORECASE,
)

_RETAIL_UNIT_PRICE_RE = re.compile(
    r"(?:(?:\b(?:price|retail|box|pack|strip|tablet|cap(?:sule)?|syrup|vial|tube)\b|سعر|العبو[هة]|الشريط|قرص|ج\.م|جنيه|egp|le\b|sar|ر\.س))",
    re.IGNORECASE,
)

_REQUESTED_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English: "top 10", "best 15", "largest 5", "list of 10", "compare 6"
    re.compile(
        r"\b(?:top|best|largest|biggest|leading|most[\s-]*sold|best[\s-]*selling|compare|shortlist|find|list(?:\s+of)?)\s+(\d{1,3})\b",
        re.IGNORECASE,
    ),
    # Arabic (after normalizing Arabic-Indic digits): "اكثر 10", "افضل 10", "اكبر 10", "اهم 10", "اشهر 10", "قائمه 10"
    re.compile(
        r"(?:اكثر|افضل|اكبر|اهم|اشهر|اعلي|قائمه(?:\s+ب)?|مقارنه(?:\s+بين)?|ابرز)\s+(\d{1,3})\b",
        re.IGNORECASE,
    ),
    # Count before entity noun: "10 drugs", "10 ادويه", "5 companies", "6 startups"
    re.compile(
        r"\b(\d{1,3})\s+(?:drugs?|medicines?|medications?|brands?|companies|vendors?|providers?|platforms?|tools?|agencies|startups?|categories|products?|ادويه|دواء|شركات|شركه|علامات|منتجات|فئات)\b",
        re.IGNORECASE,
    ),
)

_MONTH_NAME_MAP: dict[str, tuple[int, str]] = {
    "january": (1, "January"), "jan": (1, "January"), "يناير": (1, "January"),
    "february": (2, "February"), "feb": (2, "February"), "فبراير": (2, "February"),
    "march": (3, "March"), "mar": (3, "March"), "مارس": (3, "March"),
    "april": (4, "April"), "apr": (4, "April"), "ابريل": (4, "April"),
    "may": (5, "May"), "مايو": (5, "May"),
    "june": (6, "June"), "jun": (6, "June"), "يونيو": (6, "June"),
    "july": (7, "July"), "jul": (7, "July"), "يوليو": (7, "July"),
    "august": (8, "August"), "aug": (8, "August"), "اغسطس": (8, "August"),
    "september": (9, "September"), "sep": (9, "September"), "sept": (9, "September"), "سبتمبر": (9, "September"),
    "october": (10, "October"), "oct": (10, "October"), "اكتوبر": (10, "October"),
    "november": (11, "November"), "nov": (11, "November"), "نوفمبر": (11, "November"),
    "december": (12, "December"), "dec": (12, "December"), "ديسمبر": (12, "December"),
}

_ENTITY_DISPLAY_MAP: dict[str, str] = {
    "drug_product": "Drug / Product",
    "drug": "Drug / Product",
    "medicine": "Drug / Product",
    "medication": "Drug / Product",
    "pharmaceutical product": "Drug / Product",
    "therapeutic_category": "Therapeutic Category",
    "therapeutic category": "Therapeutic Category",
    "category": "Therapeutic Category",
    "company": "Company",
    "manufacturer": "Manufacturer",
    "distributor": "Distributor",
    "saas_tool": "SaaS / Tool",
    "saas": "SaaS / Tool",
    "software": "SaaS / Tool",
    "platform": "SaaS / Tool",
    "tool": "SaaS / Tool",
    "vendor": "Vendor",
    "provider": "Vendor",
    "agency": "Agency",
    "brand": "Brand",
    "product": "Product",
    "market_total": "Market Total",
    "market total": "Market Total",
}


def format_entity_type_label(raw_type: str) -> str:
    """Convert internal snake_case or raw entity type into a clean display label (never silently forcing 'Company')."""
    cleaned = " ".join((raw_type or "").strip().split())
    if not cleaned:
        return "Entity"
    key = cleaned.lower()
    if key in _ENTITY_DISPLAY_MAP:
        return _ENTITY_DISPLAY_MAP[key]
    if "_" in cleaned:
        return cleaned.replace("_", " ").title()
    return cleaned[:80]


def parse_requested_row_count(prompt: str) -> int | None:
    """
    Parse explicit requested row count N from English or Arabic prompts (normalizing Arabic-Indic
    digits ٠١٢٣٤٥٦٧٨٩ -> 0123456789), e.g., 'top 10', 'أكثر ١٠ أدوية', '5 vendors'.
    Returns an integer N (1 <= N <= 100) or None if no explicit count is specified.
    """
    if not prompt or not isinstance(prompt, str):
        return None
    norm = normalize_multilingual_text(prompt)
    for pat in _REQUESTED_COUNT_PATTERNS:
        m = pat.search(norm)
        if m:
            try:
                val = int(m.group(1))
                if 1 <= val <= 100:
                    return val
            except ValueError:
                continue
    return None


def classify_requested_metric_type(prompt: str) -> str:
    """
    Classify whether the prompt asks for:
      - 'sales_or_market_share': top-selling, sales volume/value, revenue, market share, growth
      - 'retail_price': pricing tiers, unit/box prices, subscription fees, cost comparison
      - 'general': qualitative or mixed brief
    """
    norm = normalize_multilingual_text(prompt or "")
    has_sales = bool(
        re.search(
            r"(?:\b(?:top[\s-]*selling|best[\s-]*selling|most\s+sold|sales|revenue|market\s+share|"
            r"turnover|units?\s+sold|volume|growth|rank(?:ing|ed)?|top\s+\d+\s+(?:drugs?|medicines?|brands?))\b|"
            r"(?:مبيعا|مبيعات|الاكثر\s+مبيعا|اكثر\s+\d*\s*(?:الادويه|ادويه)\s+مبيعا|حصه\s+سوقيه|الحصه\s+السوقيه|نمو|ايرادات))",
            norm,
        )
    )
    has_price = bool(
        re.search(
            r"(?:\b(?:pricing|price|prices|cost|costs|subscription|per[\s-]*seat|tiers?|fees?|rates?)\b|"
            r"(?:اسعار|سعر\s+العبوه|سعر\s+الدواء|تكلفه))",
            norm,
        )
    )
    if has_sales and not has_price:
        return "sales_or_market_share"
    if has_price and not has_sales:
        return "retail_price"
    if has_sales:
        return "sales_or_market_share"
    return "general"


def is_retail_box_price(metrics_text: str, source_url: str = "", source_text: str = "") -> bool:
    """
    Return True when `metrics_text` (or its source) represents a retail unit/box/pharmacy price
    (e.g., '800 ج.م', '231 EGP' from dwaprice.com) rather than sales/revenue/market-share data.
    """
    url_l = (source_url or "").lower()
    if any(dom in url_l for dom in _RETAIL_PRICE_LIST_DOMAINS):
        # Pharmacy price-list sites only publish retail box prices unless explicit sales scale appears
        if not _SALES_SCALE_MARKERS_RE.search(normalize_multilingual_text(metrics_text or "")):
            return True

    norm_m = normalize_multilingual_text(metrics_text or "")
    if not norm_m or is_sparse_metric(norm_m):
        return False
    # If metric contains billion/million/thousand/share/%/units-sold/sales scale, it is NOT a retail box price
    if _SALES_SCALE_MARKERS_RE.search(norm_m):
        return False
    # Look for currency/box-price indicator with a small numeric figure (< 50,000) and no scale word
    if _RETAIL_UNIT_PRICE_RE.search(norm_m):
        nums = extract_metric_numbers(norm_m)
        if nums:
            try:
                if all(float(n) < 50000 for n in nums):
                    return True
            except ValueError:
                pass
    return False


def _parse_period_components(text: str) -> tuple[int | None, str | None, str | None]:
    """
    Extract (year, subperiod_key, display_label) from a period string or prompt.
    Examples:
      'أبريل 2026' -> (2026, 'm04', 'April 2026')
      'September 2026' -> (2026, 'm09', 'September 2026')
      'H1 2026' -> (2026, 'h1', 'H1 2026')
      'Q2 2025' -> (2025, 'q2', 'Q2 2025')
      '2026' -> (2026, None, '2026')
    """
    norm = normalize_multilingual_text(text or "")
    if not norm:
        return None, None, None

    year_m = re.search(r"\b(20(?:1\d|2\d|30))\b", norm)
    year = int(year_m.group(1)) if year_m else None

    # Check Half / Quarter first
    hq_m = re.search(r"\b([hq])([1-4])\b", norm)
    if hq_m:
        kind = hq_m.group(1).upper()
        num = hq_m.group(2)
        sub = f"{kind.lower()}{num}"
        label = f"{kind}{num} {year}" if year else f"{kind}{num}"
        return year, sub, label

    if "النصف الاول" in norm:
        return year, "h1", (f"H1 {year}" if year else "H1")
    if "النصف الثاني" in norm:
        return year, "h2", (f"H2 {year}" if year else "H2")

    # Check month names (Arabic & English)
    for token, (m_num, m_disp) in _MONTH_NAME_MAP.items():
        pat = re.escape(token) if _ARABIC_CHAR_RE.search(token) else rf"\b{re.escape(token)}\b"
        if re.search(pat, norm):
            sub = f"m{m_num:02d}"
            label = f"{m_disp} {year}" if year else m_disp
            return year, sub, label

    if year is not None:
        return year, None, str(year)
    return None, None, None


def extract_requested_time_period(prompt: str) -> str | None:
    """Extract normalized requested time period from prompt (e.g., 'April 2026', 'H1 2026', '2026')."""
    _, _, label = _parse_period_components(prompt)
    return label


def compare_time_periods(
    source_period_text: str,
    requested_period: str | None,
) -> tuple[str, str]:
    """
    Compare a row's source time period against the user's requested period.
    Returns (status, caveat_note):
      - ('exact', '') when periods match
      - ('mismatch', 'Source period: <source> (requested: <requested>)') when periods differ
      - ('unstated', '') when source has no parseable period (or user requested none)
    """
    if not requested_period:
        return "unstated", ""
    req_y, req_sub, req_lbl = _parse_period_components(requested_period)
    src_y, src_sub, src_lbl = _parse_period_components(source_period_text)

    if src_lbl is None:
        return "unstated", ""
    if req_y is not None and src_y is not None and req_y != src_y:
        return "mismatch", f"Source period: {src_lbl} (requested: {req_lbl})"
    if req_sub is not None and src_sub is not None and req_sub != src_sub:
        return "mismatch", f"Source period: {src_lbl} (requested: {req_lbl})"
    if req_sub is not None and src_sub is None and src_y is not None:
        # User asked for a specific month/quarter (e.g., April 2026) but source is annual-only (2026)
        return "mismatch", f"Source period: {src_lbl} (requested: {req_lbl})"
    return "exact", ""


def is_homepage_or_root_url(url: str) -> bool:
    """Return True if the URL points only to a root domain or trivial homepage path."""
    if not isinstance(url, str) or not url.strip():
        return True
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return True
    if parsed.query:
        return False
    path = (parsed.path or "").rstrip("/").lower()
    return path in _HOMEPAGE_TRIVIAL_PATHS


def is_root_or_archive_url(url: str) -> bool:
    """Return True if URL is a bare root homepage OR a category/archive/pagination listing page."""
    if is_homepage_or_root_url(url):
        return True
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return True
    path = (parsed.path or "").lower()
    if _ARCHIVE_OR_CATEGORY_PATH_RE.search(path):
        return True
    return False


def filter_deep_article_urls(hits: list) -> list:
    """
    Filter out root homepages and archive/category URLs from search results whenever
    at least one deep article/content URL exists.
    """
    if not hits:
        return []
    deep: list = []
    for hit in hits:
        url = hit.get("url", "") if isinstance(hit, dict) else getattr(hit, "url", "")
        if isinstance(url, str) and is_safe_http_url(url) and not is_root_or_archive_url(url):
            deep.append(hit)
    return deep if deep else list(hits)


def query_expects_numeric_metrics(prompt: str) -> bool:
    """Return True when the user query asks for rankings, sales, growth, market share, or pricing."""
    if not prompt or not isinstance(prompt, str):
        return False
    norm = normalize_multilingual_text(prompt)
    return bool(_NUMERIC_QUERY_RE.search(prompt) or _NUMERIC_QUERY_RE.search(norm))


def has_time_period_in_text(text: str) -> bool:
    """Return True if text states an explicit time period, cadence, or year."""
    if not text or not isinstance(text, str):
        return False
    norm = normalize_multilingual_text(text)
    return bool(_TIME_PERIOD_RE.search(text) or _TIME_PERIOD_RE.search(norm))


def extract_metric_numbers(text: str) -> list[str]:
    """
    Extract key numeric tokens from a pricing/metrics string (normalizing Arabic-Indic digits
    and removing commas), ignoring standalone calendar years (2015-2030) and quarter/half markers
    like H1/Q2 when verifying metric grounding.
    """
    if not text or not isinstance(text, str):
        return []
    norm = normalize_multilingual_text(text)
    # Remove period markers like h1, q1..q4, fy26, fy2026 so period labels aren't treated as sales figures
    stripped = re.sub(r"\b(?:[hq][1-4]|fy\s*['’]?\d{2,4})\b", " ", norm, flags=re.IGNORECASE)
    raw_nums = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", stripped)
    metric_nums: list[str] = []
    for tok in raw_nums:
        clean = tok.replace(",", "")
        # Skip pure standalone 4-digit calendar years (e.g., 2024, 2025, 2026)
        if re.fullmatch(r"20(?:1\d|2\d|30)", clean):
            continue
        if clean not in metric_nums:
            metric_nums.append(clean)
    return metric_nums


def _number_matches_in_window(num_str: str, window_norm: str) -> bool:
    """Match a numeric token (e.g., '2500' or '2.7' or '18') inside normalized text (handling commas/decimals)."""
    if not num_str or not window_norm:
        return False
    # Check exact normalized digits with optional thousands commas in window
    window_no_commas = re.sub(r"(?<=\d),(?=\d{3}\b)", "", window_norm)
    if re.search(rf"(?<!\d){re.escape(num_str)}(?!\d)", window_no_commas):
        return True
    # Also handle float trailing zero equivalence: 2.0 -> 2, 16.50 -> 16.5
    if "." in num_str:
        trimmed = num_str.rstrip("0").rstrip(".")
        if trimmed and re.search(rf"(?<!\d){re.escape(trimmed)}(?!\d)", window_no_commas):
            return True
    return False


def verify_numbers_near_entity(
    entity_name: str,
    metrics_text: str,
    source_text: str,
    *,
    window_chars: int = 300,
) -> tuple[bool, list[str]]:
    """
    Prevent sidebar/snippet bleed: verify every key number in `metrics_text` actually appears
    in `source_text` AND within `window_chars` (~300 chars) of an occurrence of `entity_name`
    (after Arabic/German/English normalization).
    Returns (is_grounded, failed_numbers).
    """
    nums = extract_metric_numbers(metrics_text)
    if not nums:
        return True, []
    if not entity_name or not source_text:
        return False, nums

    haystack = normalize_multilingual_text(source_text)
    if not haystack:
        return False, nums

    # Collect all normalized entity name spans inside source_text
    candidates: list[str] = []
    full_norm = normalize_multilingual_text(entity_name)
    if full_norm:
        candidates.append(full_norm)
    canon = canonical_entity_key(entity_name)
    if canon and canon not in candidates:
        candidates.append(canon)
    head = re.split(r"[:\-–—/|]", full_norm)[0].strip()
    head_clean = canonical_entity_key(head)
    if len(head_clean) >= 3 and head_clean not in candidates:
        candidates.append(head_clean)
    # Also include individual distinctive entity tokens (>=4 chars) as fallback span anchors
    for tok in re.findall(r"[a-z0-9\u0600-\u06FF]{4,}", canon):
        if tok not in _STOPWORDS and tok not in candidates:
            candidates.append(tok)

    entity_spans: list[tuple[int, int]] = []
    for cand in candidates:
        if len(cand) < 2:
            continue
        pattern = re.escape(cand) if _ARABIC_CHAR_RE.search(cand) else rf"\b{re.escape(cand)}\b"
        for m in re.finditer(pattern, haystack):
            entity_spans.append((m.start(), m.end()))
        if entity_spans:
            break  # Prefer strongest (most specific) entity match spans first

    if not entity_spans:
        return False, nums

    failed: list[str] = []
    for num in nums:
        found_near = False
        for start, end in entity_spans:
            w_start = max(0, start - window_chars)
            w_end = min(len(haystack), end + window_chars)
            if _number_matches_in_window(num, haystack[w_start:w_end]):
                found_near = True
                break
        if not found_near:
            failed.append(num)

    return (len(failed) == 0), failed


def enforce_numeric_metrics_and_period(
    metrics: str,
    *,
    prompt: str,
    source_text: str = "",
    time_period: str = "",
) -> tuple[str, bool, list[str]]:
    """
    Deterministic post-processor on `pricing_or_metrics`:
      1. When query asks for rankings/sales/growth/share/pricing, reject qualitative filler lacking
         any digit (`\\d`) -> overwrite with 'Not found in retrieved sources' & flag downgrade.
      2. Require every numeric metric to include an explicit time period; if missing from both
         metrics and time_period (or period isn't stated in source), append '(period not stated in source)'.
    Returns (processed_metrics, should_cap_low_confidence, reasons).
    """
    reasons: list[str] = []
    cleaned = " ".join((metrics or "").strip().split())
    norm_cleaned = normalize_multilingual_text(cleaned)

    if is_sparse_metric(cleaned):
        return (cleaned or "Not found in retrieved sources"), False, reasons

    has_digit = bool(re.search(r"\d", norm_cleaned))
    if query_expects_numeric_metrics(prompt) and not has_digit:
        reasons.append("Rejected qualitative filler in Pricing / Metrics (no numeric figure found)")
        return "Not found in retrieved sources", True, reasons

    if has_digit:
        period_clean = " ".join((time_period or "").strip().split())
        if not has_time_period_in_text(cleaned):
            if period_clean and (not source_text or evidence_quote_supported(period_clean, source_text) or normalize_multilingual_text(period_clean) in normalize_multilingual_text(source_text)):
                cleaned = f"{cleaned} ({period_clean})"
            else:
                if "(period not stated in source)" not in cleaned.lower():
                    cleaned = f"{cleaned} (period not stated in source)"
                reasons.append("Numeric metric missing explicit time period in source")

    return cleaned[:250], False, reasons


def classify_requested_entity_type(prompt: str) -> str:
    """
    Deterministically classify `requested_entity_type` from a user prompt (English or Arabic):
    e.g., `drug_product`, `therapeutic_category`, `saas_tool`, `agency`, `company`, `brand`, `vendor`.
    """
    norm = normalize_multilingual_text(prompt or "")
    if re.search(
        r"(?:\b(?:therapeutic\s+categor(?:y|ies)|drug\s+class(?:es)?|treatment\s+categor(?:y|ies)|therapy\s+areas?)\b|"
        r"(?:فئات\s+علاجيه|الفئات\s+العلاجيه|تصنيفات\s+دوائيه|المجموعات\s+العلاجيه))",
        norm,
    ):
        return "therapeutic_category"
    if re.search(
        r"(?:\b(?:top\s+(?:\d+\s+)?(?:drugs?|medicines?|medications?|pharmaceutical\s+products?|rx\s+brands?|drug\s+brands?)|"
        r"best[\s-]*selling\s+(?:\d+\s+)?(?:drugs?|medicines?|brands?)|most\s+sold\s+(?:\d+\s+)?(?:drugs?|medicines?))\b|"
        r"(?:(?:اكبر|اكثر|افضل|اهم|اشهر|ابرز)\s+(?:\d+\s+)?(?:الادويه|ادويه|الدواء|دواء|اصناف\s+دوائيه)|"
        r"(?:الادويه|ادويه|دواء)\s+(?:الاكثر\s+)?مبيعا))",
        norm,
    ):
        return "drug_product"
    if re.search(r"\b(?:agenc(?:y|ies)|consultanc(?:y|ies)|firms?)\b", norm):
        return "agency"
    if re.search(
        r"(?:\b(?:saas|software|platform(?:s)?|tool(?:s)?|api\s+provider(?:s)?|database(?:s)?|assistant(?:s)?|crm|erp|tms|wms)\b|"
        r"(?:برمجيات|منصات|ادوات))",
        norm,
    ):
        return "saas_tool"
    if re.search(r"(?:\b(?:vendors?|suppliers?|providers?)\b|(?:موردين|مورد|مزودين))", norm):
        return "vendor"
    if re.search(r"(?:\b(?:brands?|consumer\s+brands?)\b|(?:علامات\s+تجاريه|ماركات))", norm):
        return "brand"
    return "company"


def is_off_type_entity(
    name: str,
    category: str,
    entity_type: str,
    requested_entity_type: str,
    *,
    source_url: str = "",
) -> tuple[bool, str | None]:
    """
    Deterministically detect rows that violate `requested_entity_type`, including:
      - Macro total-market summary rows (e.g., 'Total Egypt Pharma Market', 'إجمالي سوق الدواء')
      - Company directories (zoominfo.com, crunchbase.com, etc.), distributors, manufacturers, or regulators
        mixed into a 'drug_product' table
      - Clear taxonomy mismatches between row `entity_type` and `requested_entity_type`
    Returns (is_off_type, drop_reason_kind: 'macro_market_total' | 'off_type_entity' | None).
    """
    req = (requested_entity_type or "").strip().lower()
    if not req:
        return False, None

    combined_name = normalize_multilingual_text(f"{name} {category}")
    et_norm = normalize_multilingual_text(entity_type or "")
    url_l = (source_url or "").lower()

    # 1. Macro market totals never belong as rows in entity/product/company tables
    if _MACRO_MARKET_NAME_RE.search(name or "") or _MACRO_MARKET_NAME_RE.search(combined_name) or et_norm in (
        "market_total",
        "market total",
        "total market",
        "macro_market",
        "macro market",
        "market summary",
        "summary",
    ):
        return True, "macro_market_total"

    # 2. Strict drug_product enforcement: drop company directories, distributors, manufacturers, regulators, categories
    if req == "drug_product":
        if url_l and any(dom in url_l for dom in _COMPANY_DIRECTORY_DOMAINS):
            return True, "off_type_entity"
        if _DISTRIBUTOR_OR_COMPANY_RE.search(name or "") or _DISTRIBUTOR_OR_COMPANY_RE.search(category or ""):
            return True, "off_type_entity"
        if any(
            bad in et_norm
            for bad in (
                "distributor",
                "wholesaler",
                "company",
                "manufacturer",
                "regulator",
                "authority",
                "agency",
                "category",
                "market",
                "موزع",
                "شركه",
                "هيئه",
            )
        ):
            return True, "off_type_entity"

    # 3. Strict therapeutic_category enforcement: drop individual companies/distributors
    if req == "therapeutic_category":
        if url_l and any(dom in url_l for dom in _COMPANY_DIRECTORY_DOMAINS):
            return True, "off_type_entity"
        if _DISTRIBUTOR_OR_COMPANY_RE.search(name or "") or any(
            bad in et_norm for bad in ("distributor", "company", "manufacturer", "agency", "vendor", "شركه", "موزع")
        ):
            return True, "off_type_entity"

    # 4. Strict saas_tool / company / vendor / agency: drop explicit drug/category mismatches
    if req in ("saas_tool", "company", "vendor", "agency", "brand"):
        if et_norm in ("therapeutic_category", "therapeutic category", "drug_product", "drug / product"):
            return True, "off_type_entity"

    return False, None


def sanitize_source_notes(
    notes: str,
    *,
    time_period: str = "",
    scope_caveat: str = "",
) -> str:
    """
    Repurpose `Notes` strictly as 'Source Period & Caveats':
      - Strip any sentence/clause containing generic consultant advice or outreach recommendations
        (English & Arabic).
      - Preserve only concrete time-period info, scope caveats, or source-backed notes.
      - Return '—' when no source-backed caveat or period remains.
    """
    parts: list[str] = []
    raw = " ".join((notes or "").strip().split())
    if raw and raw not in ("-", "—", "N/A", "n/a", "Verified source", "Verified web source"):
        # Split into clauses/sentences and drop any clause containing generic advice patterns
        clauses = re.split(r"(?<=[.!?;؛])\s+|\s+\|\s+", raw)
        kept = [
            c.strip()
            for c in clauses
            if c.strip() and not any(pat.search(c) or pat.search(normalize_multilingual_text(c)) for pat in _GENERIC_ADVICE_PATTERNS)
        ]
        if kept:
            parts.append(" ".join(kept))

    if time_period and time_period.strip():
        tp = time_period.strip()
        joined_so_far = " ".join(parts).lower()
        if tp.lower() not in joined_so_far:
            parts.insert(0, f"Period: {tp}")

    if scope_caveat and scope_caveat.strip():
        sc = scope_caveat.strip()
        if sc.lower() not in " ".join(parts).lower():
            parts.append(sc)

    result = " | ".join(p for p in parts if p).strip()
    return result[:400] if result else "—"


def entity_type_matches_requested_standard(
    entity_type: str,
    requested_entity_type: str,
    *,
    name: str = "",
    category: str = "",
    source_url: str = "",
) -> tuple[bool, str | None]:
    """
    Normal-Search strict enum & off-type filter.
    Maps the strict StandardEntityType enum ('Drug / Product', 'Therapeutic Category', 'Company',
    'Distributor', 'Market Total', 'Service / Tool', 'Other') against `requested_entity_type`.
    Returns (matches, drop_reason: 'macro_market_total' | 'off_type_entity' | None).
    """
    et = " ".join((entity_type or "").strip().split())
    req = (requested_entity_type or "").strip().lower()

    if et == "Market Total":
        return False, "macro_market_total"

    is_off, kind = is_off_type_entity(name, category, et, req, source_url=source_url)
    if is_off:
        return False, kind

    allowed_by_req: dict[str, set[str]] = {
        "drug_product": {"Drug / Product"},
        "therapeutic_category": {"Therapeutic Category"},
        "saas_tool": {"Service / Tool", "Company"},
        "company": {"Company", "Distributor", "Service / Tool"},
        "vendor": {"Company", "Service / Tool", "Distributor"},
        "agency": {"Company", "Service / Tool"},
        "brand": {"Drug / Product", "Company", "Service / Tool", "Other"},
    }
    allowed = allowed_by_req.get(req)
    if allowed and et and et not in allowed:
        return False, "off_type_entity"
    return True, None


def has_concrete_metric(pricing_or_metrics: str) -> bool:
    """Return True if pricing_or_metrics contains concrete figures/tiers rather than a sparse placeholder."""
    cleaned = " ".join((pricing_or_metrics or "").strip().lower().split())
    if cleaned in _SPARSE_METRIC_VALUES:
        return False
    return bool(re.search(r"(?:\d|[$€£¥%]|\b(?:free|freemium|enterprise|tier|plan)\b)", cleaned))


def is_sparse_metric(pricing_or_metrics: str) -> bool:
    """Return True if pricing_or_metrics is empty or an explicit 'not listed/not found' placeholder."""
    cleaned = " ".join((pricing_or_metrics or "").strip().lower().split())
    return cleaned in _SPARSE_METRIC_VALUES


def evidence_quote_supported(quote: str, source_text: str) -> bool:
    """
    Verify that an evidence_quote is actually supported by the retrieved source_text
    (either exact substring after multilingual normalization or >=75% content-token overlap).
    """
    q_norm = normalize_multilingual_text(quote or "")
    s_norm = normalize_multilingual_text(source_text or "")
    if len(q_norm) < 8 or not s_norm:
        return False
    if q_norm in s_norm:
        return True
    q_tokens = [t for t in re.findall(r"[a-z0-9\u0600-\u06FF]{2,}", q_norm) if t not in _STOPWORDS]
    if not q_tokens:
        return False
    matched = sum(1 for tok in q_tokens if tok in s_norm)
    return (matched / len(q_tokens)) >= 0.75


def extract_best_evidence_snippet(entity_name: str, source_text: str, max_chars: int = 220) -> str:
    """Extract a short verbatim sentence/snippet mentioning the entity from fetched text."""
    if not entity_name or not source_text:
        return ""
    sentences = re.split(r"(?<=[.!?\n؟])\s+", source_text.strip())
    for sent in sentences:
        s = " ".join(sent.strip().split())
        if len(s) >= 20 and entity_grounded_in_text(entity_name, s):
            return (s[: max_chars - 1].rstrip() + "…") if len(s) > max_chars else s
    return ""


def detect_paywalled_query(prompt: str) -> dict[str, object] | None:
    """
    Detect queries requesting strictly paywalled or non-public granular datasets
    (e.g., monthly IQVIA SKU-level sales) and return a concise limitation notice
    plus publishable research reframing angles.
    """
    if not prompt or not isinstance(prompt, str):
        return None
    norm = normalize_multilingual_text(prompt)
    matched_reason: str | None = None
    for label, pattern in _PAYWALL_PATTERNS:
        if pattern.search(prompt) or pattern.search(norm):
            matched_reason = label
            break
    if not matched_reason:
        return None

    is_pharma = bool(
        re.search(
            r"(?:pharma|drug|medicine|iqvia|ims|therapeutic|rx|الدواء|الادويه|ادويه|صيدل)",
            norm,
            re.IGNORECASE,
        )
    )
    if is_pharma:
        reframed_angles = [
            "largest therapeutic categories by publicly reported annual market value and growth",
            "top pharmaceutical brands or manufacturers cited in public press releases, earnings, and industry reports",
            "publicly disclosed market share or sales milestones from regulatory/ministry announcements",
        ]
    else:
        reframed_angles = [
            "largest product or market segments by publicly reported annual value and growth",
            "top brands or vendors cited in public press releases, earnings calls, and open industry reports",
            "publicly available pricing tiers, revenue disclosures, and analyst summaries",
        ]

    notice = (
        f"Data availability notice: Granular proprietary figures ({matched_reason}) are strictly paywalled "
        "and not publicly indexed on the open web. JobTruth automatically reframed the search toward "
        f"publishable angles — such as {reframed_angles[0]} and {reframed_angles[1]} — and will leave "
        "unverified metrics blank rather than guessing."
    )
    augmented_guidance = (
        "PAYWALL REFRAMING GUIDANCE: The user mentioned proprietary/paywalled data "
        f"({matched_reason}). Do NOT fabricate private SKU-level or monthly figures. Instead, focus strictly "
        "on publishable public-web equivalents: "
        + "; ".join(reframed_angles)
        + ". Maintain one consistent entity level across all rows."
    )
    return {
        "is_paywalled": True,
        "reason": matched_reason,
        "notice": notice,
        "reframed_angles": reframed_angles,
        "augmented_guidance": augmented_guidance,
    }


def canonical_entity_key(name: str) -> str:
    """Normalize an entity/product name (incl. Arabic & German) to detect overlapping duplicates."""
    lower = normalize_multilingual_text(name or "")
    lower = re.sub(r"\([^)]*\)", " ", lower)  # drop parenthetical regional/tier qualifiers
    lower = _ENTITY_SUFFIX_RE.sub(" ", lower)
    lower = re.sub(r"[^a-z0-9\u0600-\u06FF]+", " ", lower).strip()
    if lower:
        return lower
    fallback = normalize_multilingual_text(name or "")
    return re.sub(r"[^a-z0-9\u0600-\u06FF]+", " ", fallback).strip()


def entity_grounded_in_text(entity_name: str, source_text: str) -> bool:
    """
    Return True ONLY when `entity_name` (or its normalized Arabic/German/Latin alias)
    explicitly appears in the retrieved snippet/page content of its cited source.
    """
    if not entity_name or not source_text:
        return False
    haystack = normalize_multilingual_text(source_text)
    if not haystack:
        return False

    candidates: list[str] = []
    full_norm = normalize_multilingual_text(entity_name)
    if full_norm:
        candidates.append(full_norm)
    stripped = canonical_entity_key(entity_name)
    if stripped and stripped not in candidates:
        candidates.append(stripped)
    # Also allow primary brand segment before dash/colon/slash (e.g., "Stripe — Terminal" -> "stripe")
    head = re.split(r"[:\-–—/|]", full_norm)[0].strip()
    head_clean = canonical_entity_key(head)
    if len(head_clean) >= 3 and head_clean not in candidates:
        candidates.append(head_clean)

    compact_haystack = re.sub(r"[^a-z0-9\u0600-\u06FF]", "", haystack)
    for cand in candidates:
        if len(cand) < 2:
            continue
        if _ARABIC_CHAR_RE.search(cand):
            if cand in haystack:
                return True
        else:
            if re.search(rf"\b{re.escape(cand)}\b", haystack):
                return True
        # Handle domain-style brands like "Otter.ai" vs "otter" or "tl;dv" or Arabic compounds
        compact = re.sub(r"[^a-z0-9\u0600-\u06FF]", "", cand)
        if len(compact) >= 4 and compact in compact_haystack:
            return True

    # Multi-word entity fallback: require all significant words (>=3 chars) to appear in text
    sig_words = [
        w for w in re.findall(r"[a-z0-9\u0600-\u06FF]{3,}", stripped) if w not in _STOPWORDS
    ]
    if len(sig_words) >= 2:
        if all(
            (w in haystack if _ARABIC_CHAR_RE.search(w) else bool(re.search(rf"\b{re.escape(w)}\b", haystack)))
            for w in sig_words
        ):
            return True
    return False


def extract_query_terms(query: str, exclusions: list[str] | None = None) -> set[str]:
    """Extract informative normalized search terms (Latin, German, Arabic), omitting stopwords and exclusions."""
    excl_tokens: set[str] = set()
    for ex in exclusions or []:
        excl_tokens.update(re.findall(r"[a-z0-9\u0600-\u06FF]{2,}", normalize_multilingual_text(ex)))
    tokens = re.findall(r"[a-z0-9\u0600-\u06FF]{2,}", normalize_multilingual_text(query or ""))
    terms = {t for t in tokens if t not in _STOPWORDS and t not in excl_tokens and not t.isdigit()}
    return terms


def score_search_hit_relevance(
    query_terms: set[str],
    *,
    title: str = "",
    snippet: str = "",
    text: str = "",
    url: str = "",
    provider_score: float | None = None,
) -> tuple[float, int]:
    """
    Compute (relevance_score, matched_term_count) for a raw search hit.
    Used to filter noisy off-topic snippets BEFORE entering the LLM extractor window.
    """
    if not query_terms:
        return (provider_score if provider_score is not None else 1.0), 1

    title_l = normalize_multilingual_text(title or "")
    body_l = (
        f"{title_l} {normalize_multilingual_text(snippet or '')} "
        f"{normalize_multilingual_text((text or '')[:1500])} {(url or '').lower()}"
    )
    matched = 0
    title_hits = 0
    for term in query_terms:
        if _ARABIC_CHAR_RE.search(term):
            hit_body = term in body_l
            hit_title = term in title_l
        else:
            pat = rf"\b{re.escape(term)}"
            hit_body = bool(re.search(pat, body_l))
            hit_title = bool(re.search(pat, title_l))
        if hit_body:
            matched += 1
            if hit_title:
                title_hits += 1

    overlap_ratio = matched / max(1, len(query_terms))
    title_bonus = 0.15 * (title_hits / max(1, len(query_terms)))
    score = overlap_ratio + title_bonus
    if provider_score is not None:
        score = 0.65 * score + 0.35 * max(0.0, min(1.0, float(provider_score)))
    return round(score, 4), matched


def filter_relevant_search_hits(
    query: str,
    hits: list,
    *,
    exclusions: list[str] | None = None,
    min_overlap: int = 1,
    min_score: float = 0.12,
) -> list:
    """
    Filter raw search hits (dicts or objects with title/snippet/text/url/score) by relevance score
    and query-term overlap before passing chunks to the LLM extractor.
    """
    if not hits:
        return []
    query_terms = extract_query_terms(query, exclusions=exclusions)
    if not query_terms:
        return hits

    scored: list[tuple[float, object]] = []
    required_overlap = min(min_overlap, len(query_terms))
    for hit in hits:
        if isinstance(hit, dict):
            title = str(hit.get("title") or "")
            snippet = str(hit.get("content") or hit.get("snippet") or "")
            text = str(hit.get("text") or snippet)
            url = str(hit.get("url") or "")
            p_score = hit.get("score")
        else:
            title = str(getattr(hit, "title", "") or "")
            snippet = str(getattr(hit, "snippet", "") or "")
            text = str(getattr(hit, "text", "") or snippet)
            url = str(getattr(hit, "url", "") or "")
            p_score = getattr(hit, "score", None)

        rel_score, matched = score_search_hit_relevance(
            query_terms,
            title=title,
            snippet=snippet,
            text=text,
            url=url,
            provider_score=float(p_score) if isinstance(p_score, (int, float)) else None,
        )
        if matched >= required_overlap and rel_score >= min_score:
            scored.append((rel_score, hit))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
    }
)
_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".home.arpa",
)


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP is loopback, private, link-local, metadata, multicast, or unspecified."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or str(ip_obj) == "169.254.169.254"
    )


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse standard, IPv6, decimal-integer, or hex IP literals (catching SSRF obfuscations)."""
    cleaned = host.strip("[]")
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        pass
    # Decimal integer IP (e.g. 2130706433 -> 127.0.0.1) or hex IP (0x7f000001)
    if re.fullmatch(r"\d+", cleaned):
        try:
            num = int(cleaned, 10)
            if 0 <= num <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(num)
        except ValueError:
            pass
    if re.fullmatch(r"0x[0-9a-fA-F]+", cleaned):
        try:
            num = int(cleaned, 16)
            if 0 <= num <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(num)
        except ValueError:
            pass
    return None


def is_safe_http_url(url: str, *, resolve_dns: bool = False) -> bool:
    """
    SSRF-safe URL validator:
      - Requires explicit http:// or https:// scheme and non-empty hostname (no userinfo credentials).
      - Blocks localhost, cloud metadata hostnames, .local/.internal domains.
      - Blocks private (10/8, 172.16/12, 192.168/16), loopback (127/8, ::1), link-local
        (169.254/16, fe80::/10), IPv4-mapped IPv6, decimal/hex IP literals, and reserved ranges.
      - When resolve_dns=True (used right before outbound HTTP fetch), resolves DNS and rejects
        any hostname whose A/AAAA records point to a private/internal IP.
    """
    if not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or any(ch in raw for ch in ("\r", "\n", "\x00")):
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False

    if parsed.scheme.lower() not in _SAFE_URL_SCHEMES:
        return False
    if parsed.username or parsed.password:
        return False

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in _BLOCKED_HOSTNAMES or any(host.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES):
        return False

    ip_literal = _parse_ip_literal(host)
    if ip_literal is not None:
        return not _is_forbidden_ip(ip_literal)

    # Reject octal dotted-quad SSRF tricks like 0177.0.0.1
    if re.fullmatch(r"[0-9a-fA-FxX.]+", host) and all(
        re.fullmatch(r"(?:0x[0-9a-fA-F]+|0[0-7]+|\d+)", part) for part in host.split(".") if part
    ):
        return False

    if "." not in host:
        return False

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme.lower() == "https" else 80))
            if not infos:
                return False
            for info in infos:
                addr = info[4][0]
                ip_obj = ipaddress.ip_address(addr.split("%")[0])
                if _is_forbidden_ip(ip_obj):
                    return False
        except OSError:
            return False

    return True


def sanitize_excel_cell(value: object) -> object:
    """Neutralize Excel/CSV formula injection on cells starting with =, +, -, @, tab, CR, or LF."""
    if not isinstance(value, str) or not value:
        return value
    stripped_leading = value.lstrip(" \t\r\n")
    if value[0] in _EXCEL_FORMULA_PREFIXES or value[0] == "\n" or (
        stripped_leading and stripped_leading[0] in _EXCEL_FORMULA_PREFIXES
    ):
        return "'" + value
    return value


def validate_user_input(
    text: str,
    *,
    max_chars: int = MAX_RESEARCH_PROMPT_CHARS,
    min_chars: int = 1,
    reject_non_research: bool = False,
) -> tuple[bool, str]:
    """
    Validate user-supplied text before any LLM or web-search API call.
    Returns (True, cleaned_text) if allowed, or (False, polite_error_message) if rejected.
    """
    if not isinstance(text, str):
        return False, "Please enter a valid text request."
    cleaned = text.strip()
    if not cleaned:
        return False, "Please enter a non-empty research brief or message."
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return False, _POLITE_BLOCK_MESSAGE
    if reject_non_research and is_non_research_query(cleaned):
        return False, _NON_RESEARCH_BLOCK_MESSAGE
    if len(cleaned) < min_chars:
        return False, f"Please enter a slightly more detailed request (at least {min_chars} characters)."
    if len(cleaned) > max_chars:
        return (
            False,
            f"Your input is too long ({len(cleaned)} characters). Please keep it under {max_chars} characters.",
        )
    return True, cleaned


def redact_secrets(text: str) -> str:
    """Mask any accidental API keys or credentials before returning errors or LLM outputs."""
    if not isinstance(text, str) or not text:
        return text or ""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_KEY]", redacted)
    secret_values: list[str | None] = []
    for getter in (
        get_gemini_api_key,
        get_google_api_key,
        get_groq_api_key,
        get_tavily_api_key,
        get_openrouter_api_key,
        get_serper_api_key,
        get_exa_api_key,
        get_serpapi_api_key,
        get_scrapfly_api_key,
        get_apify_token,
    ):
        try:
            secret_values.append(getter())
        except Exception:
            pass
    try:
        dfs = get_dataforseo_credentials()
        if dfs:
            secret_values.extend(dfs)
    except Exception:
        pass
    try:
        bd = get_brightdata_config()
        if bd:
            secret_values.append(bd[0])
    except Exception:
        pass

    for secret_val in secret_values:
        if secret_val and len(secret_val) >= 8 and secret_val in redacted:
            redacted = redacted.replace(secret_val, "[REDACTED_KEY]")
    return redacted


def wrap_sandbox(tag: str, content: str) -> str:
    """Wrap untrusted user or web text in explicit XML-style tags and escape closing tags."""
    safe = (content or "").replace(f"</{tag}>", f"[/{tag}]").replace(f"<{tag}>", f"[{tag}]")
    return f"<{tag}>\n{safe}\n</{tag}>"


def format_exc(exc: BaseException) -> str:
    """Format an exception with class name and repr, redacting any accidental secrets."""
    return redact_secrets(f"{type(exc).__name__}: {exc!r}")


class SessionRateLimiter:
    """Thread-safe in-memory per-client/session counter with TTL eviction and optional cooldown."""

    def __init__(self, max_count: int, ttl_seconds: int = RATE_LIMIT_TTL_SECONDS) -> None:
        self.max_count = max(1, max_count)
        self.ttl_seconds = max(60, ttl_seconds)
        self._lock = threading.Lock()
        # key -> {"count": int, "expires_at": float, "last_ts": float}
        self._store: dict[str, dict[str, float]] = {}

    def _prune_locked(self, now: float) -> None:
        if len(self._store) > 2000:
            expired = [k for k, v in self._store.items() if v["expires_at"] <= now]
            for k in expired:
                self._store.pop(k, None)

    def _get_entry_locked(self, key: str, now: float) -> dict[str, float]:
        entry = self._store.get(key)
        if entry is None or entry["expires_at"] <= now:
            entry = {"count": 0.0, "expires_at": now + self.ttl_seconds, "last_ts": 0.0}
            self._store[key] = entry
        return entry

    def remaining(self, key: str) -> int:
        now = time.monotonic()
        with self._lock:
            entry = self._get_entry_locked(key, now)
            return max(0, self.max_count - int(entry["count"]))

    def check_cooldown(self, key: str, cooldown_seconds: float) -> int:
        """Return remaining cooldown seconds (0 if ready)."""
        if cooldown_seconds <= 0:
            return 0
        now = time.monotonic()
        with self._lock:
            entry = self._get_entry_locked(key, now)
            last_ts = entry["last_ts"]
            if last_ts > 0 and (now - last_ts) < cooldown_seconds:
                return max(1, int(cooldown_seconds - (now - last_ts) + 0.999))
            return 0

    def can_consume(self, key: str) -> tuple[bool, int]:
        """Check whether key has remaining quota without incrementing."""
        rem = self.remaining(key)
        return (rem > 0, rem)

    def consume(self, key: str, *, touch_cooldown: bool = True) -> int:
        """Increment usage by 1 and return new remaining count."""
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            entry = self._get_entry_locked(key, now)
            entry["count"] = min(float(self.max_count), entry["count"] + 1.0)
            if touch_cooldown:
                entry["last_ts"] = now
            return max(0, self.max_count - int(entry["count"]))

    def touch(self, key: str) -> None:
        """Record last activity timestamp for cooldown without consuming quota (e.g. cached/preset runs)."""
        now = time.monotonic()
        with self._lock:
            entry = self._get_entry_locked(key, now)
            entry["last_ts"] = now


class SlidingWindowIPRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter for /api/ endpoints."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, ip: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._buckets) > 5000:
                stale = [k for k, q in self._buckets.items() if not q or q[-1] <= cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
            q = self._buckets.get(ip)
            if q is None:
                q = deque()
                self._buckets[ip] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0]) + 0.999))
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
