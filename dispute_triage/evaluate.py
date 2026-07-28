"""Runs a classifier over the dataset and scores it."""

from __future__ import annotations

import concurrent.futures
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from .classifiers.base import Classifier
from .dataset import truth
from .metrics import Report, evaluate
from .schema import Dispute, Prediction

RESULTS = Path(__file__).resolve().parent.parent / "results"


def run(
    classifier: Classifier,
    disputes: list[Dispute],
    workers: int = 4,
    retry_delays: tuple[float, ...] = (2.0, 5.0, 15.0),
) -> tuple[Report, list[Prediction]]:
    """Classifies every dispute, then scores the lot.

    Concurrency is modest and fixed. This calls a paid API in a loop, so the
    cap is there to keep a mistake cheap and to stay well inside Bedrock's
    per-account throttling — going wider buys seconds and risks a run that
    half-fails with throttling errors two thirds of the way through.
    """
    def attempt(dispute: Dispute) -> Prediction:
        """One failure must not discard the whole run.

        Learned the hard way: an unhandled throttling error after retries threw
        away eighty completed classifications and left nothing to inspect. A
        failed case is now recorded and excluded from scoring, so a partial run
        still produces a readable — and visibly incomplete — result.
        """
        try:
            return classifier.classify(dispute)
        except Exception as error:  # noqa: BLE001 - any failure is data here
            return Prediction(
                dispute_id=dispute.id,
                predicted=None,
                raw="",
                error=f"{type(error).__name__}: {error}",
            )

    if workers <= 1:
        predictions = [attempt(d) for d in disputes]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            predictions = list(pool.map(attempt, disputes))

    # Second pass, deliberately slow and serial.
    #
    # boto3's adaptive retries handle a burst, but a sustained sweep against a
    # low per-account limit still leaves a few casualties — even at one worker.
    # Rather than fail the run over two cases out of ninety, the stragglers get
    # another go with a pause between them. Cheap: it only ever re-runs what
    # actually failed.
    by_id = {d.id: d for d in disputes}
    for index, prediction in enumerate(predictions):
        if prediction.error is None:
            continue
        for delay in retry_delays:
            time.sleep(delay)
            retried = attempt(by_id[prediction.dispute_id])
            predictions[index] = retried
            if retried.error is None:
                break

    return evaluate(truth(disputes), predictions), predictions


def save(
    report: Report,
    predictions: list[Prediction],
    classifier_name: str,
    path: Path,
) -> None:
    """Writes the full run, not just the headline.

    The per-case predictions are kept so a regression can be diffed rather than
    guessed at — knowing macro F1 fell 4 points is far less useful than seeing
    which six cases changed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classifier": classifier_name,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_size": report.total,
        "report": report.to_dict(),
        "predictions": [
            {
                "id": p.dispute_id,
                "predicted": p.predicted.value if p.predicted else None,
                "raw": p.raw,
                **({"error": p.error} if p.error else {}),
            }
            for p in predictions
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
