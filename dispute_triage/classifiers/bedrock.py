"""Bedrock-backed classifier.

Notes on choices that are easy to get wrong:

- Temperature 0. This is a classification task; sampling variety is pure
  downside and makes evaluation non-reproducible.
- `max_tokens` is tiny. The prompt asks for a bare label, so a long response
  means the model ignored the instruction — capping tokens surfaces that as a
  parse failure instead of paying for paragraphs of reasoning.
- Parse failures are returned, not raised. A model that answers off-schema is a
  real result the evaluation should record, not an exception that aborts a run
  two hundred cases in.
"""

from __future__ import annotations

import time
from pathlib import Path

from ..schema import Dispute, Label, Prediction

# Inference profile, not a bare model id. The current Claude models reject
# on-demand invocation by raw model id — Bedrock requires a cross-region profile
# (the "us." prefix), and the error it returns otherwise names the constraint
# but not the fix.
DEFAULT_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


class BedrockClassifier:
    def __init__(
        self,
        prompt_version: str = "v2",
        model_id: str = DEFAULT_MODEL,
        region: str = "us-east-1",
    ) -> None:
        # Imported lazily so the package, its tests, and CI do not require boto3
        # or credentials unless a real model is actually being called.
        import boto3
        from botocore.config import Config

        self.model_id = model_id
        self.prompt_version = prompt_version
        self.name = f"bedrock:{model_id.split(':')[0]}:{prompt_version}"
        self.template = (PROMPTS / f"{prompt_version}.txt").read_text(encoding="utf-8")

        # Adaptive mode adds client-side rate limiting on top of retries, which
        # is what this actually needs: standard mode retries a throttled call
        # but keeps the same send rate, so a burst just gets throttled again.
        # Four concurrent workers was enough to trip Bedrock's per-account
        # limit on a 90-case run.
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
        )

    def classify(self, dispute: Dispute) -> Prediction:
        prompt = self.template.replace("{{DISPUTE}}", dispute.text)

        started = time.perf_counter()
        response = self._client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 16},
        )
        elapsed_ms = (time.perf_counter() - started) * 1000

        raw = response["output"]["message"]["content"][0]["text"]

        return Prediction(
            dispute_id=dispute.id,
            predicted=Label.parse(raw),
            raw=raw,
            latency_ms=elapsed_ms,
            format_violation=not Label.is_clean(raw),
        )
