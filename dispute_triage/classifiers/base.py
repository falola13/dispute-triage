"""Classifier interface.

Kept deliberately narrow so the evaluation harness never knows whether it is
scoring a model, a heuristic, or a stub. That is what lets the test suite run
the whole pipeline in CI with no credentials and no network.
"""

from __future__ import annotations

from typing import Protocol

from ..schema import Dispute, Prediction


class Classifier(Protocol):
    name: str

    def classify(self, dispute: Dispute) -> Prediction: ...
