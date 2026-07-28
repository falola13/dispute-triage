"""Failure handling and the spend guard.

Both exist because of things that actually went wrong during development: a
throttled run discarded eighty completed classifications, and a "cheap" sweep
is only cheap until it is run repeatedly.
"""

from __future__ import annotations

import pytest

from dispute_triage.cost import estimate
from dispute_triage.evaluate import run
from dispute_triage.metrics import evaluate
from dispute_triage.schema import Dispute, Label, Prediction


class ExplodingClassifier:
    """Fails on demand, succeeds otherwise."""

    name = "exploding"

    def __init__(self, fail_ids: set[str]) -> None:
        self.fail_ids = fail_ids

    def classify(self, dispute: Dispute) -> Prediction:
        if dispute.id in self.fail_ids:
            raise RuntimeError("ThrottlingException: too many requests")
        return Prediction(dispute.id, dispute.label, raw=dispute.label.value)


def disputes() -> list[Dispute]:
    return [
        Dispute("a", "never arrived", Label.ITEM_NOT_RECEIVED),
        Dispute("b", "charged twice", Label.DUPLICATE_CHARGE),
        Dispute("c", "not mine", Label.UNAUTHORISED),
    ]


def test_one_failure_does_not_discard_the_run():
    """The whole point: completed work survives a failing case."""
    report, predictions = run(ExplodingClassifier({"b"}), disputes(), workers=1, retry_delays=())

    assert len(predictions) == 3
    assert report.errored == 1
    # Two cases were scored, both correct.
    assert report.total == 2
    assert report.correct == 2
    assert report.accuracy == 1.0


def test_failed_calls_are_excluded_not_scored_as_wrong():
    """An infrastructure failure is not a model mistake.

    Scoring it as wrong would make a throttled run look like a worse prompt,
    which is exactly the wrong conclusion to hand someone.
    """
    report, _ = run(ExplodingClassifier({"a", "b", "c"}), disputes(), workers=1, retry_delays=())

    assert report.errored == 3
    assert report.total == 0
    assert report.accuracy == 0.0


def test_error_is_distinct_from_unparseable():
    truth = {"a": Label.OTHER, "b": Label.OTHER}
    predictions = [
        Prediction("a", None, raw="banana"),  # model said something odd
        Prediction("b", None, raw="", error="ThrottlingException"),  # call failed
    ]

    report = evaluate(truth, predictions)

    assert report.unparseable == 1
    assert report.errored == 1
    assert report.total == 1


def test_errors_survive_concurrency():
    report, predictions = run(ExplodingClassifier({"b"}), disputes(), workers=3, retry_delays=())

    assert report.errored == 1
    assert {p.dispute_id for p in predictions} == {"a", "b", "c"}


def test_retry_pass_reruns_only_failures():
    """And proves the retry actually happens, without sleeping to find out."""
    attempts: list[str] = []

    class FlakyOnce:
        name = "flaky"

        def classify(self, dispute: Dispute) -> Prediction:
            attempts.append(dispute.id)
            # Fails the first time it sees "b", succeeds on the retry.
            if dispute.id == "b" and attempts.count("b") == 1:
                raise RuntimeError("ThrottlingException")
            return Prediction(dispute.id, dispute.label, raw=dispute.label.value)

    report, _ = run(FlakyOnce(), disputes(), workers=1, retry_delays=(0.0,))

    assert report.errored == 0
    assert report.total == 3
    # Only the failed case was retried — a, b, c, then b again.
    assert attempts == ["a", "b", "c", "b"]


def test_default_retry_delays_are_not_used_in_tests():
    """Guards the suite's own runtime.

    The retry pass sleeps for real. When it was first added the default
    delays applied in tests too and the suite went from 0.1s to over two
    minutes in CI. Every test here passes retry_delays explicitly; this
    asserts the default is the slow one so nobody 'simplifies' it away.
    """
    import inspect

    default = inspect.signature(run).parameters["retry_delays"].default
    assert sum(default) > 5, "the production default should be genuinely slow"


@pytest.mark.parametrize(
    ("model", "cases", "ceiling"),
    [
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", 90, 0.10),
        ("us.anthropic.claude-sonnet-4-6", 90, 0.50),
    ],
)
def test_estimates_stay_in_a_sane_range(model, cases, ceiling):
    """Guards the guard: a broken estimator would wave through a real bill."""
    projected = estimate(model, prompt_chars=1800, cases=cases, max_output=16)

    assert 0 < projected.usd < ceiling
    assert projected.calls == cases


def test_sonnet_estimated_dearer_than_haiku():
    args = dict(prompt_chars=1800, cases=90, max_output=16)
    haiku = estimate("us.anthropic.claude-haiku-4-5-20251001-v1:0", **args)
    sonnet = estimate("us.anthropic.claude-sonnet-4-6", **args)

    assert sonnet.usd > haiku.usd


def test_unknown_model_falls_back_to_the_dearer_rate():
    """Unknown should not mean free — that is the direction that costs money."""
    args = dict(prompt_chars=1800, cases=90, max_output=16)
    unknown = estimate("some-new-model", **args)
    haiku = estimate("us.anthropic.claude-haiku-4-5-20251001-v1:0", **args)

    assert unknown.usd > haiku.usd
