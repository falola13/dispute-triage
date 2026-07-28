"""Classification metrics, implemented rather than imported.

scikit-learn would do this in three lines. It is written out here because the
whole point of the project is to show the measurement is understood, and
because the definitions carry decisions that a library hides behind defaults —
in particular what precision means for a class the model never predicted, and
whether unparseable output is excluded (it is not).

Every function here is unit-tested against hand-computed fixtures.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

from .schema import Label, Prediction


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    support: int
    """Cases whose true label is this class."""
    predicted: int
    """Cases the model assigned to this class."""
    true_positives: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class Report:
    total: int
    correct: int
    accuracy: float
    unparseable: int
    """Responses that were not a valid label. Counted as wrong, never dropped."""
    format_violations: int
    """Answers that were correct-ish but not the bare label the prompt asked for.

    Does not affect accuracy — the answer was recovered — but it is the metric
    that separates a prompt which merely gets the right answer from one that is
    safe to put behind a parser.
    """
    errored: int
    """Calls that never completed. Excluded from scoring, reported loudly.

    These are not model output, so scoring them as mistakes would understate
    the model. They are excluded from the denominator — which makes it
    essential that the count is visible, since a run where half the calls were
    throttled must not be mistaken for a clean one.
    """
    macro_f1: float
    """Unweighted mean of per-class F1 — the headline number.

    Macro rather than micro on purpose: the rare classes are the expensive ones
    to get wrong, and micro-averaging lets a model look good by nailing the
    majority class and failing everything else.
    """
    per_class: list[ClassMetrics] = field(default_factory=list)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            **{
                k: v
                for k, v in asdict(self).items()
                if k not in {"per_class", "confusion"}
            },
            "per_class": [asdict(c) for c in self.per_class],
            "confusion": self.confusion,
        }


def _divide(numerator: int, denominator: int) -> float:
    """Zero when undefined.

    A class the model never predicted has undefined precision (0/0). Reporting
    0.0 is the conservative reading: it refuses to award credit for a class the
    model never attempted, which is what an optimistic 1.0 would do.
    """
    return numerator / denominator if denominator else 0.0


def evaluate(
    truth: dict[str, Label], predictions: list[Prediction]
) -> Report:
    """Scores predictions against labels.

    `truth` maps dispute id to gold label. Predictions are matched by id, so
    ordering does not matter and a missing prediction is an error rather than a
    silent skip.
    """
    missing = {p.dispute_id for p in predictions} - truth.keys()
    if missing:
        raise ValueError(f"predictions reference unknown disputes: {sorted(missing)}")

    unscored = truth.keys() - {p.dispute_id for p in predictions}
    if unscored:
        raise ValueError(f"no prediction for disputes: {sorted(unscored)}")

    labels = [label.value for label in Label]

    confusion: dict[str, dict[str, int]] = {
        actual: {predicted: 0 for predicted in [*labels, "unparseable"]}
        for actual in labels
    }

    correct = 0
    unparseable = 0
    errored = 0
    format_violations = 0
    true_positives: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    support: Counter[str] = Counter()

    for prediction in predictions:
        actual = truth[prediction.dispute_id]

        # A failed call is not an answer. It contributes to neither the
        # numerator nor the denominator, so it cannot flatter or penalise the
        # model — it only shows up in the errored count.
        if prediction.error is not None:
            errored += 1
            continue

        support[actual.value] += 1
        if prediction.format_violation:
            format_violations += 1

        if prediction.predicted is None:
            unparseable += 1
            confusion[actual.value]["unparseable"] += 1
            continue

        predicted_counts[prediction.predicted.value] += 1
        confusion[actual.value][prediction.predicted.value] += 1

        if prediction.predicted is actual:
            correct += 1
            true_positives[actual.value] += 1

    per_class = [
        ClassMetrics(
            label=label,
            support=support[label],
            predicted=predicted_counts[label],
            true_positives=true_positives[label],
            precision=_divide(true_positives[label], predicted_counts[label]),
            recall=_divide(true_positives[label], support[label]),
            f1=_f1(
                _divide(true_positives[label], predicted_counts[label]),
                _divide(true_positives[label], support[label]),
            ),
        )
        for label in labels
    ]

    # Classes absent from the dataset would otherwise drag the macro average
    # toward zero for a model that never had a chance to predict them.
    present = [c for c in per_class if c.support > 0]
    macro_f1 = sum(c.f1 for c in present) / len(present) if present else 0.0

    # Scored cases only — errored calls are excluded from the denominator.
    total = len(predictions) - errored
    return Report(
        total=total,
        correct=correct,
        accuracy=_divide(correct, total),
        unparseable=unparseable,
        format_violations=format_violations,
        errored=errored,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion=confusion,
    )


def _f1(precision: float, recall: float) -> float:
    return _divide_float(2 * precision * recall, precision + recall)


def _divide_float(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def format_report(report: Report) -> str:
    """Fixed-width table. Read in CI logs far more often than the JSON is."""
    lines = [
        f"accuracy    {report.accuracy:.3f}  ({report.correct}/{report.total})",
        f"macro F1    {report.macro_f1:.3f}",
        f"unparseable {report.unparseable}",
        f"off-format  {report.format_violations}  "
        "(answer recovered, but not the bare label)",
    ]
    if report.errored:
        lines.append(
            f"ERRORED     {report.errored}  <- excluded from scoring; "
            "this run is incomplete"
        )
    lines += ["", f"{'class':<24}{'n':>4}{'prec':>8}{'rec':>8}{'f1':>8}"]
    for metrics in report.per_class:
        lines.append(
            f"{metrics.label:<24}{metrics.support:>4}"
            f"{metrics.precision:>8.3f}{metrics.recall:>8.3f}{metrics.f1:>8.3f}"
        )
    return "\n".join(lines)
