"""Command-line interface.

Examples:
  python cli.py --sample valid_a
  python cli.py --file my_portfolio.txt --prompt v1
  python cli.py --all-samples
"""
import argparse
import json
import sys
from pathlib import Path

from llm import get_llm
from pipeline import review_portfolio
from prompt_builder import DEFAULT_PROMPT_VERSION, available_versions

SAMPLES_PATH = Path(__file__).parent / "sample_portfolios.json"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Portfolio Feedback Assistant (fictional demo)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="path to a text file containing the portfolio")
    src.add_argument("--sample", help="id of a sample in data/sample_portfolios.json")
    src.add_argument("--all-samples", action="store_true", help="run every sample and print a summary table")
    p.add_argument("--prompt", default=DEFAULT_PROMPT_VERSION, choices=available_versions())
    p.add_argument("--provider", default=None, help="mock | ollama | groq | gemini (default: LLM_PROVIDER or mock)")
    args = p.parse_args(argv)

    llm = get_llm(args.provider)
    samples = {s["id"]: s for s in json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))}

    if args.all_samples:
        print(f"{'sample':<16}{'expected':<12}{'actual':<12}{'confidence':<11}result")
        failures = 0
        for sid, s in samples.items():
            r = review_portfolio(s["text"], llm=llm, prompt_version=args.prompt)
            good = r.status == s["expected_status"]
            failures += not good
            print(f"{sid:<16}{s['expected_status']:<12}{r.status:<12}{r.confidence:<11}{'PASS' if good else 'FAIL'}")
        return 1 if failures else 0

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        if args.sample not in samples:
            print(f"Unknown sample '{args.sample}'. Choose from: {', '.join(samples)}", file=sys.stderr)
            return 2
        text = samples[args.sample]["text"]
    print(review_portfolio(text, llm=llm, prompt_version=args.prompt).model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
