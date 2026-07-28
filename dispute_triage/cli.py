"""Command line entry point.

    python -m dispute_triage.cli --classifier keyword
    python -m dispute_triage.cli --classifier bedrock --prompt v2 --save results/v2.json
    python -m dispute_triage.cli --compare results/v1.json results/v2.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .classifiers.bedrock import PROMPTS
from .dataset import load
from .evaluate import RESULTS, load_result, run, save
from .metrics import format_report


def _build(args: argparse.Namespace):
    if args.classifier == "keyword":
        from .classifiers.keyword import KeywordClassifier

        return KeywordClassifier()

    from .classifiers.bedrock import BedrockClassifier

    return BedrockClassifier(prompt_version=args.prompt, model_id=args.model)


def _compare(left: Path, right: Path) -> int:
    before, after = load_result(left), load_result(right)

    before_f1 = before["report"]["macro_f1"]
    after_f1 = after["report"]["macro_f1"]

    # Classifier names are long enough to overrun a fixed column, so the width
    # comes from the data rather than a guess.
    width = max(len(before["classifier"]), len(after["classifier"]), 12) + 2
    print(f"{before['classifier']:<{width}}macro F1 {before_f1:.3f}")
    print(f"{after['classifier']:<{width}}macro F1 {after_f1:.3f}")
    print(f"{'delta':<{width}}         {after_f1 - before_f1:+.3f}\n")

    before_by_id = {p["id"]: p["predicted"] for p in before["predictions"]}
    after_by_id = {p["id"]: p["predicted"] for p in after["predictions"]}

    changed = [
        (case_id, before_by_id[case_id], after_by_id[case_id])
        for case_id in sorted(before_by_id.keys() & after_by_id.keys())
        if before_by_id[case_id] != after_by_id[case_id]
    ]

    if not changed:
        print("no per-case changes")
        return 0

    print(f"{len(changed)} case(s) changed:")
    for case_id, was, now in changed:
        print(f"  {case_id}  {was}  ->  {now}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dispute-triage")
    parser.add_argument("--classifier", choices=["keyword", "bedrock"], default="keyword")
    parser.add_argument("--prompt", default="v2", help="prompt version for bedrock")
    parser.add_argument(
        "--model",
        default="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        help="bedrock model id",
    )
    parser.add_argument("--save", type=Path, help="write the full run to this path")
    parser.add_argument("--limit", type=int, help="only score the first N cases")
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="concurrent requests; 4 was enough to trip Bedrock throttling",
    )
    parser.add_argument(
        "--max-spend",
        type=float,
        default=0.25,
        help="refuse a run estimated to cost more than this, in USD",
    )
    parser.add_argument(
        "--yes", action="store_true", help="proceed past the spend guard"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="diff two saved runs instead of evaluating",
    )
    args = parser.parse_args(argv)

    if args.compare:
        return _compare(*args.compare)

    disputes = load()
    if args.limit:
        disputes = disputes[: args.limit]

    if args.classifier == "bedrock":
        from .cost import estimate

        template = (PROMPTS / f"{args.prompt}.txt").read_text(encoding="utf-8")
        projected = estimate(
            args.model, len(template), len(disputes), max_output=16
        )
        print(f"estimated: {projected.describe()}", file=sys.stderr)

        if projected.usd > args.max_spend and not args.yes:
            print(
                f"\nrefusing to spend ~${projected.usd:.2f} "
                f"(limit ${args.max_spend:.2f}).\n"
                "Pass --yes to proceed, --max-spend to raise the limit, "
                "or --limit N to score fewer cases.",
                file=sys.stderr,
            )
            return 2

    classifier = _build(args)
    print(f"scoring {len(disputes)} cases with {classifier.name}\n", file=sys.stderr)

    report, predictions = run(classifier, disputes, workers=args.workers)
    print(format_report(report))

    if args.save:
        if report.errored:
            # An incomplete run makes a dishonest baseline: later comparisons
            # would be against a subset that nobody remembers was a subset.
            print(
                f"\nNOT saving: {report.errored} call(s) failed, so this run is "
                "incomplete. Rerun once the cause is fixed.",
                file=sys.stderr,
            )
            return 1

        destination = args.save
        if not destination.is_absolute():
            destination = Path.cwd() / destination
        save(report, predictions, classifier.name, destination)
        print(f"\nwrote {destination.relative_to(Path.cwd())}", file=sys.stderr)
    else:
        RESULTS.mkdir(exist_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
