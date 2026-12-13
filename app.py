"""Streamlit front-end for the Portfolio Feedback Assistant (fictional demo, synthetic data only)."""
import json
import os
from pathlib import Path

import streamlit as st

# Streamlit Cloud: copy secrets into environment variables (never commit keys to Git)
try:
    for _k in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "OLLAMA_HOST"):
        if _k in st.secrets:
            os.environ.setdefault(_k, str(st.secrets[_k]))
except Exception:
    pass  # no secrets file locally - that's fine

from llm import LLMError, MockLLM, get_llm
from pipeline import review_portfolio
from prompt_builder import DEFAULT_PROMPT_VERSION, available_versions
from rubric import CRITERIA
from validate import MAX_CHARS, MIN_WORDS

st.set_page_config(page_title="Portfolio Feedback Assistant", page_icon="📝", layout="wide")

SAMPLES = json.loads((Path(__file__).parent / "sample_portfolios.json").read_text(encoding="utf-8"))
STATUS_STYLE = {"ok": st.success, "incomplete": st.warning, "invalid": st.error, "rejected": st.error}
STATUS_TEXT = {
    "ok": "OK - review completed",
    "incomplete": "INCOMPLETE - not enough text to review",
    "invalid": "INVALID - input or model output failed validation",
    "rejected": "REJECTED - prompt-injection attempt",
}

st.title("📝 Portfolio Feedback Assistant")
st.caption("Fictional prototype for a simulated client. Use synthetic text only - do not paste real personal data.")

with st.sidebar:
    st.header("Settings")
    default_provider = os.getenv("LLM_PROVIDER", "mock")
    providers = ["mock", "ollama", "groq", "gemini"]
    provider = st.selectbox("Model backend", providers, index=providers.index(default_provider) if default_provider in providers else 0,
                            help="'mock' is an offline heuristic and needs no API key.")
    versions = available_versions()
    version = st.selectbox("Prompt version", versions,
                           index=versions.index(DEFAULT_PROMPT_VERSION) if DEFAULT_PROMPT_VERSION in versions else 0)
    st.divider()
    st.subheader("Rubric")
    for c in CRITERIA:
        with st.expander(c.name):
            st.write(c.description)
            for score in sorted(c.anchors):
                st.write(f"**{score}** - {c.anchors[score]}")
    st.caption(f"Input limits: {MIN_WORDS}+ words, max {MAX_CHARS} characters.")

choice = st.selectbox("Load a sample", ["(write my own)"] + [s["label"] for s in SAMPLES])
sample_text = next((s["text"] for s in SAMPLES if s["label"] == choice), "")
text = st.text_area("Portfolio text", value=sample_text, height=260, key=f"text_{choice}")

if st.button("Review portfolio", type="primary"):
    try:
        llm = get_llm(provider)
    except (LLMError, ValueError) as exc:
        st.warning(f"{exc} Falling back to the offline mock model.")
        llm = MockLLM()

    with st.spinner("Reviewing..."):
        result = review_portfolio(text, llm=llm, prompt_version=version)

    STATUS_STYLE[result.status](f"**{STATUS_TEXT[result.status]}**")
    st.caption(f"Model: {result.meta.model} | Prompt: {result.meta.prompt_version} | "
               f"Temperature: {result.meta.temperature} | Rubric: v{result.meta.rubric_version}")

    left, right = st.columns([2, 1])
    with left:
        if result.overall_summary:
            st.subheader("Summary")
            st.write(result.overall_summary)
        if result.scores:
            st.subheader("Scores")
            st.dataframe(
                [{"Criterion": s.criterion, "Score (1-5)": s.score, "Reason": s.reason, "Evidence (quote)": s.evidence}
                 for s in result.scores],
                width="stretch", hide_index=True,
            )
    with right:
        st.metric("Confidence", result.confidence.upper())
        if result.scores:
            st.metric("Average score", f"{sum(s.score for s in result.scores) / len(result.scores):.1f} / 5")
        if result.uncertainty_notes:
            st.subheader("Uncertainty")
            for n in result.uncertainty_notes:
                st.write(f"- {n}")
        if result.errors:
            st.subheader("Errors")
            for e in result.errors:
                st.write(f"- {e}")

    with st.expander("Raw JSON (output contract)"):
        st.code(result.model_dump_json(indent=2), language="json")
    st.download_button("Download JSON", result.model_dump_json(indent=2), file_name="feedback.json", mime="application/json")
