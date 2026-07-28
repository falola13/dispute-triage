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
        """Takes the first line, strips formatting, then requires an exact match.

        The rule is "the answer must be the first thing you say, on its own
        line". That is deliberately narrower than a substring search, which
        would rescue genuinely bad output — "this is not item_not_received"
        contains the label and means the opposite.

        Markdown emphasis is stripped because it is formatting rather than
        content: a model that replies `**item_not_received**` has answered the
        question. It has, however, ignored the output format, which is tracked
        separately as a format violation rather than silently forgiven.
        """
        first_line = raw.strip().splitlines()[0] if raw.strip() else ""
        candidate = (
            first_line.strip()
            .strip("*_`")
            .strip()
            .strip(".\"'`")
            .lower()
            .replace(" ", "_")
        )
        try:
            return cls(candidate)
        except ValueError:
            return None

    @staticmethod
    def is_clean(raw: str) -> bool:
        """True when the response was the bare label and nothing else.

        Worth measuring on its own: in a real pipeline the label is parsed by
        machine, and a model that pads its answer is one prompt change away
        from padding it in a way the parser cannot recover.
        """
        stripped = raw.strip()
        if not stripped or "\n" in stripped:
            return False
        return stripped == stripped.strip("*_`").strip()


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
    format_violation: bool = False
    """The answer was recoverable, but the response was not the bare label.

    Separated from correctness on purpose: "right answer, wrong shape" and
    "wrong answer" are different problems with different fixes — one is a
    prompt instruction, the other is a capability gap.
    """
    error: str | None = None
    """Set when the call itself failed (throttling, network, credentials).

    Kept distinct from an unparseable answer on purpose. A model that replies
    with nonsense is a quality signal; a request that never completed is not,
    and averaging the two together would let an infrastructure problem
    masquerade as a worse model.
    """
