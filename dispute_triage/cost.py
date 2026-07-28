"""A spend guard for evaluation runs.

Evaluations are paid-API loops, and the failure mode is specific: you change a
prompt, rerun the sweep a few times, and discover the bill afterwards. Cheap
per call is not the same as cheap per afternoon.

So a run estimates its cost first and refuses to proceed past a threshold
without an explicit flag. The estimate is deliberately rough and rounded up —
it exists to catch "this is 40x what you expected", not to be an invoice.
"""

from __future__ import annotations

from dataclasses import dataclass

# USD per million tokens. Bedrock on-demand, us-east-1, at time of writing.
# Wrong prices make a misleading guard, so this is checked against the AWS
# pricing page rather than remembered.
PRICING: dict[str, tuple[float, float]] = {
    "haiku-4-5": (0.80, 4.00),
    "sonnet-4-5": (3.00, 15.00),
    "sonnet-4-6": (3.00, 15.00),
    "default": (3.00, 15.00),
}


@dataclass(frozen=True, slots=True)
class Estimate:
    calls: int
    input_tokens: int
    output_tokens: int
    usd: float

    def describe(self) -> str:
        return (
            f"{self.calls} calls, ~{self.input_tokens:,} input tokens, "
            f"~${self.usd:.2f}"
        )


def _rate(model_id: str) -> tuple[float, float]:
    for key, rate in PRICING.items():
        if key in model_id:
            return rate
    return PRICING["default"]


def estimate(model_id: str, prompt_chars: int, cases: int, max_output: int) -> Estimate:
    """Rough, and rounded up.

    Four characters per token understates slightly for English prose, which is
    the right direction for a guard — better to overestimate the bill.
    """
    input_tokens = (prompt_chars // 4 + 1) * cases
    output_tokens = max_output * cases
    input_rate, output_rate = _rate(model_id)

    usd = (input_tokens / 1_000_000) * input_rate + (
        output_tokens / 1_000_000
    ) * output_rate

    return Estimate(
        calls=cases,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usd=usd,
    )
