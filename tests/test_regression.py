"""The regression gate.

This is the point of the project. A committed baseline records how the current
prompt scores; if a change drops macro F1 by more than the tolerance, CI fails
and names the cases that moved.

The gate runs against the **keyword baseline**, not the model, so it executes
on every push with no credentials, no network, and no cost. The model runs are
scored separately and their results committed under results/ — see README.

Tolerance is not zero. The keyword classifier is deterministic so it could be,
but a zero-tolerance gate on a model run fails on ordinary sampling noise, and
a gate that cries wolf gets disabled within a fortnight.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispute_triage.classifiers.keyword import KeywordClassifier
from dispute_triage.dataset import load
from dispute_triage.evaluate import run

BASELINE = Path(__file__).resolve().parent.parent / "results" / "keyword-baseline.json"
TOLERANCE = 0.02


@pytest.fixture(scope="module")
def current():
    report, predictions = run(KeywordClassifier(), load(), workers=1)
    return report, predictions


def test_baseline_exists(current):
    if not BASELINE.exists():
        report, _ = current
        pytest.fail(
            f"no baseline at {BASELINE.name}. Current macro F1 is "
            f"{report.macro_f1:.3f} — regenerate with:\n"
            "  python -m dispute_triage.cli --classifier keyword "
            "--save results/keyword-baseline.json"
        )


def test_macro_f1_has_not_regressed(current):
    report, _ = current
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    recorded = baseline["report"]["macro_f1"]

    assert report.macro_f1 >= recorded - TOLERANCE, (
        f"macro F1 fell from {recorded:.3f} to {report.macro_f1:.3f} "
        f"(tolerance {TOLERANCE})"
    )


def test_no_case_regressed_silently(current):
    """Names the cases that changed.

    An aggregate that holds steady can still hide two classes swapping
    failures. Reviewing a diff of six case ids is tractable; noticing that
    macro F1 moved by 0.001 is not.
    """
    report, predictions = current
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    was = {p["id"]: p["predicted"] for p in baseline["predictions"]}
    now = {p.dispute_id: (p.predicted.value if p.predicted else None) for p in predictions}

    truth = {d.id: d.label.value for d in load()}

    broke = [
        case_id
        for case_id in was.keys() & now.keys()
        if was[case_id] == truth[case_id] and now[case_id] != truth[case_id]
    ]

    assert not broke, (
        "cases that used to be correct and now are not: "
        + ", ".join(f"{c} ({truth[c]} -> {now[c]})" for c in sorted(broke))
    )


def test_dataset_size_matches_baseline(current):
    """A baseline scored on a different dataset is not a baseline."""
    report, _ = current
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    assert report.total == baseline["dataset_size"], (
        "dataset changed since the baseline was recorded — rerun the baseline "
        "rather than comparing against a stale one"
    )
