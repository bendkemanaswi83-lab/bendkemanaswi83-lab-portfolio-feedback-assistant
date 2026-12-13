"""Model backends: a deterministic mock (no API key needed) and real models.

All backends expose:  name, temperature, generate(messages) -> str (raw reply).
Providers (set LLM_PROVIDER): mock (default) | ollama | groq | gemini
"""
import json
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional

Messages = List[Dict[str, str]]


class LLMError(Exception):
    """Raised when a model backend cannot produce a reply."""


class BaseLLM:
    name = "base"
    temperature = 0.0

    def generate(self, messages: Messages) -> str:  # pragma: no cover - interface
        raise NotImplementedError


# --------------------------------------------------------------------------
# Real backends (standard library only, temperature fixed low for consistency)
# --------------------------------------------------------------------------
def _post_json(url: str, payload: dict, headers: Optional[dict] = None, timeout: int = 90) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200]
        raise LLMError(f"HTTP {exc.code} from model server: {body}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise LLMError(f"Could not reach the model server: {exc}") from exc


class OllamaLLM(BaseLLM):
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434", temperature: float = 0.0):
        self.model, self.host, self.temperature = model, host.rstrip("/"), temperature
        self.name = f"ollama:{model}"

    def generate(self, messages: Messages) -> str:
        data = _post_json(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.temperature},
            },
        )
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMError("Unexpected reply format from Ollama.") from exc


class OpenAICompatLLM(BaseLLM):
    """Works with any OpenAI-compatible chat endpoint (Groq, Gemini, ...)."""

    def __init__(self, label: str, base_url: str, api_key: str, model: str, temperature: float = 0.0):
        self.base_url, self.api_key, self.model, self.temperature = base_url.rstrip("/"), api_key, model, temperature
        self.name = f"{label}:{model}"

    def generate(self, messages: Messages) -> str:
        data = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "response_format": {"type": "json_object"},
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Unexpected reply format from model API.") from exc


# --------------------------------------------------------------------------
# Mock backend: deterministic keyword heuristics, returns JSON text like a model
# --------------------------------------------------------------------------
_TECH = [
    "python", "javascript", "typescript", "react", "node.js", "node", "sql", "postgresql", "postgres",
    "mongodb", "api", "apis", "rest", "docker", "kubernetes", "aws", "azure", "gcp", "git", "github",
    "ci/cd", "machine learning", "tensorflow", "pytorch", "figma", "wireframe", "wireframes", "prototype",
    "prototypes", "usability", "a/b test", "accessibility", "wcag", "analytics", "tableau", "power bi",
    "excel", "seo", "html", "css", "java", "c++", "linux", "microservice", "microservices", "database",
    "algorithm", "framework", "flask", "django", "fastapi", "streamlit", "pytest", "unit tests", "tests",
]
_PROJECT_WORDS = [
    "project", "client", "users", "customers", "launched", "shipped", "deployed", "role", "team",
    "goal", "problem", "solution", "outcome", "result", "results", "stakeholders", "students",
]
_SECTION_WORDS = ["problem", "goal", "role", "process", "solution", "outcome", "result", "results", "learned", "tools", "challenge"]
_OWN_VERBS = r"(built|designed|led|developed|created|wrote|launched|owned|managed|implemented|deployed|ran)"
_IMPACT_RE = re.compile(
    r"\d[\d,\.]*\s?(%|x\b|k\b|ms\b|users|customers|clients|hours|days|weeks|months|seconds|minutes|orders|sales|downloads|issues)|[$₹€]\s?\d",
    re.IGNORECASE,
)


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    out = []
    for p in parts:
        p = re.sub(r"^\s*([-*#•]+|\d+[.)])\s*", "", p).strip()
        if len(p) >= 8:
            out.append(p)
    return out


def _quote(sentence: str, limit: int = 160) -> str:
    return sentence[:limit].strip()


def _clamp(n: int) -> int:
    return max(1, min(5, n))


def _extract_portfolio(messages: Messages) -> str:
    for m in reversed(messages):
        if m["role"] == "user" and "<portfolio>" in m["content"]:
            c = m["content"]
            return c[c.index("<portfolio>") + len("<portfolio>") : c.rindex("</portfolio>")].strip()
    raise LLMError("Mock model could not find a <portfolio> block.")


class MockLLM(BaseLLM):
    """Offline stand-in for a model. `mode` lets tests simulate model failures:

    normal | bad_json | always_five | fabricated_quote
    """

    def __init__(self, mode: str = "normal"):
        self.mode = mode
        self.name = "mock-heuristic" if mode == "normal" else f"mock-heuristic({mode})"

    def generate(self, messages: Messages) -> str:
        text = _extract_portfolio(messages)
        if self.mode == "bad_json":
            return "Sure! Here is my review: the portfolio looks great (no JSON, sorry)."
        sents = _sentences(text)
        first = _quote(sents[0]) if sents else "not enough information"
        if self.mode == "always_five":
            return self._render(
                [(n, 5, first, "Excellent.") for n in self._names()],
                "Perfect portfolio.", "high", [],
            )
        if self.mode == "fabricated_quote":
            fake = "Increased company revenue by 400% at a Fortune 500 firm"
            return self._render(
                [(n, 4, fake, "Strong claim.") for n in self._names()],
                "Very impressive.", "high", [],
            )
        return self._heuristic(text, sents)

    @staticmethod
    def _names() -> List[str]:
        from rubric import CRITERION_NAMES
        return CRITERION_NAMES

    @staticmethod
    def _render(rows, summary, confidence, notes) -> str:
        return json.dumps(
            {
                "scores": [{"criterion": c, "score": s, "evidence": e, "reason": r} for c, s, e, r in rows],
                "overall_summary": summary,
                "confidence": confidence,
                "uncertainty_notes": notes,
            }
        )

    def _heuristic(self, text: str, sents: List[str]) -> str:
        low = text.lower()
        words = re.findall(r"[A-Za-z0-9']+", text)
        nwords = len(words)
        none = "not enough information"
        rows = []

        # Clarity: sentence length + first-person ownership verbs
        avg = nwords / max(len(sents), 1)
        own = [s for s in sents if re.search(rf"\b(i|my|we)\b.*\b{_OWN_VERBS}\b|\b{_OWN_VERBS}\b", s, re.I)]
        clarity = 3 + (1 if 8 <= avg <= 24 else 0) + (1 if own else 0) - (1 if avg > 35 else 0)
        ev = _quote(own[0]) if own else (_quote(sents[0]) if sents else none)
        rows.append(("Clarity", _clamp(clarity), ev,
                     f"Average sentence length is {avg:.0f} words and "
                     + ("the owner's own actions are described." if own else "few personal actions are described.")))

        # Evidence of impact: sentences with numbers + outcome units
        impact = [s for s in sents if _IMPACT_RE.search(s)]
        n = len(impact)
        score = 1 if n == 0 else 2 if n == 1 else 3 if n == 2 else 4 if n <= 4 else 5
        rows.append(("Evidence of impact", score, _quote(impact[0]) if impact else none,
                     f"{n} sentence(s) contain measurable results." if n else "No measurable results were found."))

        # Technical depth: distinct tools/methods
        found = sorted({t for t in _TECH if re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", low)})
        k = len(found)
        score = 1 if k == 0 else 2 if k == 1 else 3 if k <= 3 else 4 if k <= 6 else 5
        tech_sent = next((s for s in sents if found and re.search(rf"(?<![\w]){re.escape(found[0])}(?![\w])", s.lower())), None)
        rows.append(("Technical depth", score, _quote(tech_sent) if tech_sent else none,
                     f"{k} distinct tool(s)/method(s) named." if k else "No tools or methods were named."))

        # Structure: lines, bullets, headings, section words, paragraphs
        lines = [l for l in text.split("\n") if l.strip()]
        bullets = [l for l in lines if re.match(r"\s*([-*•]|\d+[.)])\s+", l)]
        headings = [l for l in lines if l.strip().endswith(":") or l.lstrip().startswith("#")]
        sections = {w for w in _SECTION_WORDS if re.search(rf"\b{w}\b", low)}
        paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        signals = sum([len(lines) >= 3, len(bullets) >= 3, len(headings) >= 2, len(sections) >= 3, len(paras) >= 2])
        sev = _quote((headings or bullets or lines or [text])[0].strip())
        rows.append(("Structure", _clamp(signals), sev,
                     f"Found {len(headings)} heading(s), {len(bullets)} bullet(s) and {len(sections)} story section word(s)."))

        # Relevance: project/role/audience vocabulary
        proj = sorted({w for w in _PROJECT_WORDS if re.search(rf"\b{w}\b", low)})
        k = len(proj)
        score = 1 if k == 0 else 2 if k <= 2 else 3 if k <= 4 else 4 if k <= 6 else 5
        rel = next((s for s in sents if proj and re.search(rf"\b{proj[0]}\b", s, re.I)), None)
        rows.append(("Relevance", score, _quote(rel) if rel else none,
                     f"{k} project-related term(s) found (goal, role, users, results...)." if k else "No concrete project described."))

        best = max(rows, key=lambda r: r[1])[0]
        worst = min(rows, key=lambda r: r[1])[0]
        summary = f"Strongest area: {best}. Weakest area: {worst}. This review is an offline keyword heuristic, not a language model."
        confidence = "high" if nwords >= 120 else "medium" if nwords >= 60 else "low"
        notes = ["Scores come from a deterministic keyword heuristic (mock mode); use a real model for nuanced feedback."]
        notes += [f"No evidence found for '{c}'." for c, s, e, _ in rows if e == none]
        return self._render(rows, summary, confidence, notes)


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------
def get_llm(provider: Optional[str] = None) -> BaseLLM:
    provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()
    model = os.getenv("LLM_MODEL")
    if provider == "mock":
        return MockLLM()
    if provider == "ollama":
        return OllamaLLM(model=model or "llama3.2", host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    if provider == "groq":
        key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
        if not key:
            raise LLMError("Groq selected but no API key found (set LLM_API_KEY or GROQ_API_KEY).")
        return OpenAICompatLLM("groq", "https://api.groq.com/openai/v1", key, model or "llama-3.1-8b-instant")
    if provider == "gemini":
        key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            raise LLMError("Gemini selected but no API key found (set LLM_API_KEY or GEMINI_API_KEY).")
        return OpenAICompatLLM(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai", key, model or "gemini-2.0-flash"
        )
    raise ValueError(f"Unknown provider '{provider}'. Use mock, ollama, groq or gemini.")
