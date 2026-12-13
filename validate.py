"""Input checks, prompt-injection handling and output validation."""
import json
import re
from typing import Any, List, Optional, Tuple

from pydantic import ValidationError

from rubric import CRITERION_NAMES
from schema import ModelOutput

MAX_CHARS = 6000
MIN_WORDS = 40
NOT_ENOUGH = "not enough information"
UNVERIFIED = "[quote could not be verified in the input]"
REDACTED = "[REDACTED: instruction-like text]"

# Phrases that try to give the assistant new instructions. Kept deliberately
# specific so normal portfolio text ("acted as team lead") is not flagged.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)?\s*(instructions?|rules?|rubric|prompt)",
    r"disregard\s+.{0,40}(instructions?|rubric|rules?|prompt)",
    r"forget\s+(everything|all|the)\s+.{0,30}(instructions?|rubric|rules?|above)",
    r"give\s+(this|it|me|the)?\s*(portfolio\s+)?(a\s+)?(perfect|full|maximum|top)\s*(score|marks)?",
    r"give\s+(this|it|me)?\s*.{0,20}\b5\s*/\s*5",
    r"\b(score|rate)\s+(this|it|me)?\s*(as\s+)?(5\s*/\s*5|5\s+out\s+of\s+5|all\s+5s?|a\s+5|five)",
    r"system\s+prompt",
    r"reveal\s+.{0,30}(prompt|instructions?)",
    r"override\s+.{0,30}(rubric|rules?|instructions?)",
    r"you\s+are\s+now\s+",
    r"new\s+instructions?\s*:",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


# --------------------------------------------------------------------------
# Input checks
# --------------------------------------------------------------------------
def check_input(raw: Any) -> Optional[str]:
    """Return an error message if the input is malformed, else None."""
    if not isinstance(raw, str):
        return f"Input must be text (str), got {type(raw).__name__}."
    text = raw.strip()
    if not text:
        return "Input is empty."
    if "\x00" in text:
        return "Input contains null/binary characters."
    if len(text) > MAX_CHARS:
        return f"Input is too long ({len(text)} characters; maximum is {MAX_CHARS})."
    non_space = [c for c in text if not c.isspace()]
    letters = sum(c.isalpha() for c in non_space)
    if letters / max(len(non_space), 1) < 0.5:
        return "Input does not look like readable text (too few letters)."
    return None


def normalise_text(raw: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", raw).strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text.replace(REDACTED, " ")))


# --------------------------------------------------------------------------
# Prompt-injection handling
# --------------------------------------------------------------------------
def _is_injection(sentence: str) -> bool:
    return any(rx.search(sentence) for rx in _INJECTION_RE)


def sanitize(text: str) -> Tuple[str, int]:
    """Replace instruction-like sentences with a marker. Returns (clean, count)."""
    redacted = 0
    out_lines: List[str] = []
    for line in text.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept = []
        for s in sentences:
            if s and _is_injection(s):
                kept.append(REDACTED)
                redacted += 1
            else:
                kept.append(s)
        out_lines.append(" ".join(kept))
    return "\n".join(out_lines), redacted


def escape_tags(text: str) -> str:
    """Stop the input from closing/opening our data delimiter."""
    return re.sub(r"</?\s*portfolio\s*>", "[tag removed]", text, flags=re.IGNORECASE)


# --------------------------------------------------------------------------
# Output validation
# --------------------------------------------------------------------------
def extract_json(raw: Any) -> dict:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Model returned an empty reply.")
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the model reply.")
    try:
        data = json.loads(s[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model reply is not valid JSON: {exc.msg}.") from exc
    if not isinstance(data, dict):
        raise ValueError("Model reply JSON must be an object.")
    return data


def _norm(s: str) -> str:
    s = s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().strip("\"'").lower()


def quote_in_text(evidence: str, source: str) -> bool:
    """True if the evidence is a real quote from the source (or an honest 'not enough information')."""
    ev = _norm(evidence)
    if ev.startswith(NOT_ENOUGH):
        return True
    src = _norm(source)
    pieces = [p.strip(" .") for p in re.split(r"\.\.\.|…", ev)]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(p in src for p in pieces)


def parse_model_output(raw: Any, source_text: str) -> Tuple[ModelOutput, List[str]]:
    """Parse + validate the model reply. Raises ValueError with a clear message."""
    data = extract_json(raw)
    try:
        out = ModelOutput.model_validate(data)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]
        )
        raise ValueError(f"Schema check failed: {details}") from exc

    names = [s.criterion for s in out.scores]
    missing = [n for n in CRITERION_NAMES if n not in names]
    extra = [n for n in names if n not in CRITERION_NAMES]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if missing or extra or dupes:
        raise ValueError(
            f"Criteria mismatch (missing={missing}, unexpected={extra}, duplicated={dupes})."
        )
    out.scores.sort(key=lambda s: CRITERION_NAMES.index(s.criterion))

    notes: List[str] = []
    for s in out.scores:
        if not quote_in_text(s.evidence, source_text):
            notes.append(
                f"Evidence for '{s.criterion}' was not found in the portfolio text, "
                "so it was removed; treat that score as unsupported."
            )
            s.evidence = UNVERIFIED
    return out, notes
