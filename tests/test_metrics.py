"""Metric correctness.

These are checked against values computed by hand in the comments rather than
against another library, because "matches sklearn" would only prove the two
agree, not that either matches the definition intended here.
"""

from __future__ import annotations

import pytest

from dispute_triage.metrics import evaluate
from dispute_triage.schema import Label, Prediction


def p(case_id: str, label: Label | None) -> Prediction:
    return Prediction(dispute_id=case_id, predicted=label, raw=str(label))


def test_perfect_classification():
    truth = {"a": Label.UNAUTHORISED, "b": Label.OTHER}
    report = evaluate(truth, [p("a", Label.UNAUTHORISED), p("b", Label.OTHER)])

    assert report.accuracy == 1.0
    assert report.macro_f1 == 1.0
    assert report.unparseable == 0


def test_everything_wrong():
    truth = {"a": Label.UNAUTHORISED, "b": Label.OTHER}
    report = evaluate(truth, [p("a", Label.OTHER), p("b", Label.UNAUTHORISED)])

    assert report.accuracy == 0.0
    assert report.macro_f1 == 0.0


def test_precision_recall_by_hand():
    """Three cases of A, one of B.

    Model says A, A, B, B.
      A: predicted twice, both correct  -> precision 2/2 = 1.0
         three actual, two found        -> recall    2/3 = 0.667
         f1 = 2*1*0.667 / 1.667         = 0.8
      B: predicted twice, one correct   -> precision 1/2 = 0.5
         one actual, one found          -> recall    1/1 = 1.0
         f1 = 2*0.5*1 / 1.5             = 0.667
      macro f1 = (0.8 + 0.667) / 2      = 0.733
    """
    truth = {
        "1": Label.ITEM_NOT_RECEIVED,
        "2": Label.ITEM_NOT_RECEIVED,
        "3": Label.ITEM_NOT_RECEIVED,
        "4": Label.DUPLICATE_CHARGE,
    }
    predictions = [
        p("1", Label.ITEM_NOT_RECEIVED),
        p("2", Label.ITEM_NOT_RECEIVED),
        p("3", Label.DUPLICATE_CHARGE),
        p("4", Label.DUPLICATE_CHARGE),
    ]

    report = evaluate(truth, predictions)
    by_label = {c.label: c for c in report.per_class}

    inr = by_label[Label.ITEM_NOT_RECEIVED.value]
    assert inr.precision == pytest.approx(1.0)
    assert inr.recall == pytest.approx(2 / 3)
    assert inr.f1 == pytest.approx(0.8)

    dup = by_label[Label.DUPLICATE_CHARGE.value]
    assert dup.precision == pytest.approx(0.5)
    assert dup.recall == pytest.approx(1.0)
    assert dup.f1 == pytest.approx(2 / 3)

    assert report.macro_f1 == pytest.approx((0.8 + 2 / 3) / 2)
    assert report.accuracy == pytest.approx(0.75)


def test_unparseable_counts_as_wrong_not_dropped():
    """The failure mode that would flatter the model most.

    Silently discarding off-schema output would leave a model that answers
    correctly 1 time in 2 and rambles the rest looking like 100% accuracy.
    """
    truth = {"a": Label.OTHER, "b": Label.OTHER}
    report = evaluate(truth, [p("a", Label.OTHER), p("b", None)])

    assert report.total == 2
    assert report.unparseable == 1
    assert report.accuracy == pytest.approx(0.5)
    assert report.confusion[Label.OTHER.value]["unparseable"] == 1


def test_class_never_predicted_scores_zero_not_one():
    """Precision is 0/0 for an unattempted class. It must not read as perfect."""
    truth = {"a": Label.UNAUTHORISED, "b": Label.OTHER}
    report = evaluate(truth, [p("a", Label.OTHER), p("b", Label.OTHER)])

    by_label = {c.label: c for c in report.per_class}
    unauth = by_label[Label.UNAUTHORISED.value]

    assert unauth.predicted == 0
    assert unauth.precision == 0.0
    assert unauth.f1 == 0.0


def test_absent_classes_excluded_from_macro_average():
    """Only classes present in the dataset count toward the macro average."""
    truth = {"a": Label.OTHER}
    report = evaluate(truth, [p("a", Label.OTHER)])

    # Five of six labels have no support here; a naive mean would give 1/6.
    assert report.macro_f1 == pytest.approx(1.0)


def test_missing_prediction_is_an_error():
    truth = {"a": Label.OTHER, "b": Label.OTHER}
    with pytest.raises(ValueError, match="no prediction"):
        evaluate(truth, [p("a", Label.OTHER)])


def test_unknown_dispute_is_an_error():
    truth = {"a": Label.OTHER}
    with pytest.raises(ValueError, match="unknown disputes"):
        evaluate(truth, [p("a", Label.OTHER), p("ghost", Label.OTHER)])


def test_confusion_matrix_records_direction():
    truth = {"a": Label.UNAUTHORISED}
    report = evaluate(truth, [p("a", Label.DUPLICATE_CHARGE)])

    assert report.confusion[Label.UNAUTHORISED.value][Label.DUPLICATE_CHARGE.value] == 1
    assert report.confusion[Label.DUPLICATE_CHARGE.value][Label.UNAUTHORISED.value] == 0
