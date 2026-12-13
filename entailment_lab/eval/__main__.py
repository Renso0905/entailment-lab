"""Command-line entry point for the unified benchmark runner."""

import argparse
import json
from pathlib import Path

from entailment_lab.eval.runner import BENCHMARKS, format_summary, run_evaluation
from entailment_lab.models.ollama_reference import DEFAULT_URL


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True, help="random, oracle, or ollama:<model>")
    parser.add_argument("--suites", default="all", help="all or a comma-separated subset of " + ", ".join(BENCHMARKS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="use one trial per item, cue, edge, letter or sort rung")
    parser.add_argument(
        "--max-items-per-rung", type=int, help="cap distinct items per rung (complete trials for sorting)"
    )
    parser.add_argument("--ollama-url", default=DEFAULT_URL)
    parser.add_argument("--timeout", type=float, default=120.0, help="Ollama request timeout in seconds")
    parser.add_argument(
        "--no-premises", action="store_true", help="omit entailment training premises and symbol legend"
    )
    parser.add_argument("--output", type=Path, help="write the structured JSON report here")
    args = parser.parse_args(argv)
    suites = tuple(BENCHMARKS) if args.suites == "all" else tuple(name.strip() for name in args.suites.split(","))
    try:
        report = run_evaluation(
            args.agent,
            suites,
            seed=args.seed,
            quick=args.quick,
            max_items_per_rung=args.max_items_per_rung,
            ollama_url=args.ollama_url,
            timeout=args.timeout,
            include_premises=not args.no_premises,
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(format_summary(report))


if __name__ == "__main__":
    main()
