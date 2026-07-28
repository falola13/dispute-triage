"""Core types.

Labels are a closed set. A classifier that invents a category outside it is
wrong in a way that matters — routing to a queue that doesn't exist is worse
than routing to the wrong one — so parsing is strict and unknown labels are
recorded as failures rather than quietly coerced.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Label(StrEnum):
    ITEM_NOT_RECEIVED = "item_not_received"
    NOT_AS_DESCRIBED = "not_as_described"
    UNAUTHORISED = "unauthorised"
    DUPLICATE_CHARGE = "duplicate_charge"
    REFUND_NOT_PROCESSED = "refund_not_processed"
    OTHER = "other"

    @classmethod
    def parse(cls, raw: str) -> Label | None:
        """Strict-ish parse: trims and lowercases, but will not guess.

        Models like to answer with prose ("This is an item_not_received case").
        Accepting a substring match would inflate scores by rescuing sloppy
        output, so this only accepts an exact token after normalisation.
        """
        candidate = raw.strip().strip(".\"'`").lower().replace(" ", "_")
        try:
            return cls(candidate)
        except ValueError:
            return None


@dataclass(frozen=True, slots=True)
class Dispute:
    id: str
    text: str
    label: Label
    """Free-text note on why this case is here — usually what makes it hard."""
    note: str = ""


@dataclass(frozen=True, slots=True)
class Prediction:
    dispute_id: str
    predicted: Label | None
    """None means either an off-schema answer or a failed call — see `error`."""
    raw: str
    latency_ms: float = 0.0
    error: str | None = None
    """Set when the call itself failed (throttling, network, credentials).

    Kept distinct from an unparseable answer on purpose. A model that replies
    with nonsense is a quality signal; a request that never completed is not,
    and averaging the two together would let an infrastructure problem
    masquerade as a worse model.
    """
