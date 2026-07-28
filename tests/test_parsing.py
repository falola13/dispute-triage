"""Label parsing.

These rules were written against real Bedrock output. Prompt v1 produced
`**item_not_received**\\n\\nThe customer paid for headphones, has` — the right
answer, wrapped in markdown, followed by an explanation the token cap cut off
mid-sentence.

The tension: rescue that (the model answered) without rescuing output that only
*contains* a label (where the model may have said the opposite).
"""

from __future__ import annotations

import pytest

from dispute_triage.schema import Label


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("item_not_received", Label.ITEM_NOT_RECEIVED),
        ("  unauthorised  ", Label.UNAUTHORISED),
        ("Duplicate_Charge", Label.DUPLICATE_CHARGE),
        ("duplicate charge", Label.DUPLICATE_CHARGE),
        ("other.", Label.OTHER),
        # Markdown emphasis is formatting, not content.
        ("**item_not_received**", Label.ITEM_NOT_RECEIVED),
        ("`unauthorised`", Label.UNAUTHORISED),
        # The real v1 shape: correct answer, then a truncated explanation.
        (
            "**item_not_received**\n\nThe customer paid for headphones, has",
            Label.ITEM_NOT_RECEIVED,
        ),
    ],
)
def test_recovers_the_answer(raw, expected):
    assert Label.parse(raw) is expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "banana",
        "i am not sure",
        # Must NOT parse: contains a label but asserts the opposite. A
        # substring search would get this exactly backwards.
        "this is not item_not_received",
        # Label appears, but only after prose — the answer was not the first
        # thing said, so it is not recoverable under this rule.
        "Looking at the evidence, I would say unauthorised",
        "category: other",
    ],
)
def test_refuses_to_guess(raw):
    assert Label.parse(raw) is None


@pytest.mark.parametrize(
    "raw",
    ["item_not_received", "other", "  unauthorised  "],
)
def test_clean_responses_are_not_violations(raw):
    assert Label.is_clean(raw) is True


@pytest.mark.parametrize(
    "raw",
    [
        "**item_not_received**",
        "item_not_received\n\nBecause the parcel never arrived",
        "`other`",
        "",
    ],
)
def test_off_format_responses_are_flagged(raw):
    assert Label.is_clean(raw) is False


def test_recovered_but_off_format_is_both():
    """The v1 case: usable answer, and a format violation. Both are true."""
    raw = "**duplicate_charge**\n\nThe customer was billed twice"

    assert Label.parse(raw) is Label.DUPLICATE_CHARGE
    assert Label.is_clean(raw) is False
