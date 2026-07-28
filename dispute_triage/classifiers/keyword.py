"""Keyword baseline.

This exists to answer the question every LLM result should have to face: is the
model actually beating a stupid approach? A macro F1 of 0.7 sounds decent until
a bag of keywords gets 0.6.

It is also the classifier CI uses, since it needs no credentials and is
deterministic — the harness, the metrics, and the regression gate are all
exercised on every push without spending a cent.
"""

from __future__ import annotations

import re

from ..schema import Dispute, Label, Prediction

# Ordered: the first pattern to match wins, so the more specific signals are
# listed above the ones they would otherwise be swallowed by. "charged twice"
# must beat the generic refund language it usually appears alongside.
RULES: list[tuple[Label, re.Pattern[str]]] = [
    (
        Label.DUPLICATE_CHARGE,
        re.compile(r"\b(twice|two times|double[- ]?charged|duplicate|same charge)\b", re.I),
    ),
    (
        Label.UNAUTHORISED,
        re.compile(r"\b(didn'?t authorise|did not authorise|unauthorised|unauthorized|fraud|stolen|hacked|never made this|don'?t recognise)\b", re.I),
    ),
    (
        Label.REFUND_NOT_PROCESSED,
        re.compile(r"\b(refund|money back|reimburse)\b.{0,40}\b(not|never|still|hasn'?t|haven'?t|waiting)\b", re.I),
    ),
    (
        Label.ITEM_NOT_RECEIVED,
        re.compile(r"\b(never (arrived|came|showed)|not (arrived|delivered|received)|didn'?t arrive|no (parcel|package|delivery)|still waiting for)\b", re.I),
    ),
    (
        Label.NOT_AS_DESCRIBED,
        re.compile(r"\b(not as described|different (from|to)|wrong (item|colour|color|size)|damaged|broken|fake|counterfeit|not what)\b", re.I),
    ),
]


class KeywordClassifier:
    name = "keyword-baseline"

    def classify(self, dispute: Dispute) -> Prediction:
        for label, pattern in RULES:
            if pattern.search(dispute.text):
                return Prediction(
                    dispute_id=dispute.id, predicted=label, raw=label.value
                )

        return Prediction(
            dispute_id=dispute.id, predicted=Label.OTHER, raw=Label.OTHER.value
        )
