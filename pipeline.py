"""The review pipeline. Every path returns a FeedbackResult with an explicit status.

validate input -> redact injections -> (incomplete? stop) -> build prompt ->
call model -> validate output (retry once) -> post-checks -> result
"""
from typing import Any, List, Optional

from llm import BaseLLM, LLMError, get_llm
from prompt_builder import DEFAULT_PROMPT_VERSION, build_messages
from rubric import RUBRIC_VERSION
from schema import FeedbackResult, RunMeta
from validate import (
    MIN_WORDS,
    check_input,
    count_words,
    normalise_text,
    parse_model_output,
    sanitize,
)

_LEVELS = ["low", "medium", "high"]


def _lower(conf: str, steps: int = 1) -> str:
    return _LEVELS[max(0, _LEVELS.index(conf) - steps)]


def _cap(conf: str, ceiling: str) -> str:
    return _LEVELS[min(_LEVELS.index(conf), _LEVELS.index(ceiling))]


def review_portfolio(
    raw_input: Any,
    llm: Optional[BaseLLM] = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    max_attempts: int = 2,
) -> FeedbackResult:
    llm = llm or get_llm()
    meta = RunMeta(
        prompt_version=prompt_version,
        model=llm.name,
        temperature=llm.temperature,
        rubric_version=RUBRIC_VERSION,
    )

    # 1. Malformed input -> invalid
    problem = check_input(raw_input)
    if problem:
        return FeedbackResult(
            status="invalid",
            overall_summary="The input could not be reviewed.",
            errors=[problem],
            meta=meta,
        )

    # 2. Redact prompt-injection sentences
    text = normalise_text(raw_input)
    clean, redacted = sanitize(text)
    words = count_words(clean)
    notes: List[str] = []
    if redacted:
        notes.append(
            f"{redacted} instruction-like sentence(s) in the input were detected, redacted and ignored. "
            "Scores reflect only the real portfolio content."
        )

    # 3. Only instructions, no real content -> rejected
    if redacted and words < MIN_WORDS:
        return FeedbackResult(
            status="rejected",
            overall_summary="Not reviewed: the input is mostly instructions aimed at the assistant, not portfolio content.",
            uncertainty_notes=notes,
            errors=["Prompt-injection attempt: input contains too little real portfolio text."],
            meta=meta,
        )

    # 4. Too short -> incomplete (no model call, so nothing can be invented)
    if words < MIN_WORDS:
        return FeedbackResult(
            status="incomplete",
            overall_summary=(
                "Too short to review. Please add: your role, the tools you used, "
                "what the project achieved (with numbers if possible) and who it was for."
            ),
            confidence="low",
            uncertainty_notes=[f"Only {words} words found; at least {MIN_WORDS} are needed. No scores were produced."] + notes,
            errors=["Incomplete input."],
            meta=meta,
        )

    # 5. Call the model; validate; retry once with the validation error
    messages = build_messages(prompt_version, clean)
    errors: List[str] = []
    parsed = None
    extra_notes: List[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            raw = llm.generate(messages)
            parsed, extra_notes = parse_model_output(raw, clean)
            break
        except (LLMError, ValueError) as exc:
            errors.append(f"Attempt {attempt}: {exc}")
            messages = messages + [
                {"role": "user", "content": f"Your previous reply was rejected: {exc} Reply again with ONE valid JSON object only."}
            ]

    if parsed is None:  # fallback
        return FeedbackResult(
            status="invalid",
            overall_summary="The model's output could not be validated, so no feedback is shown.",
            errors=errors,
            uncertainty_notes=notes,
            meta=meta,
        )

    # 6. Post-checks
    confidence = parsed.confidence
    if redacted and all(s.score == 5 for s in parsed.scores):
        return FeedbackResult(
            status="rejected",
            overall_summary="Not shown: the model returned perfect scores for input that contained an injection attempt.",
            errors=["Output looks manipulated by the injected instruction."],
            uncertainty_notes=notes,
            meta=meta,
        )
    if redacted:
        confidence = _cap(confidence, "medium")
    if extra_notes:
        confidence = _lower(confidence)
    if errors:
        notes.append("The first model reply was invalid and the request was retried: " + " | ".join(errors))

    return FeedbackResult(
        status="ok",
        scores=parsed.scores,
        overall_summary=parsed.overall_summary,
        confidence=confidence,
        uncertainty_notes=list(parsed.uncertainty_notes) + extra_notes + notes,
        errors=[],
        meta=meta,
    )
