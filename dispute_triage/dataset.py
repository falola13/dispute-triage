"""Dataset loading, with validation that fails loudly.

A silently malformed row is the worst kind of bug here: it doesn't crash, it
just quietly changes the number the whole project reports.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schema import Dispute, Label

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "disputes.jsonl"


def load(path: Path | None = None) -> list[Dispute]:
    source = path or DEFAULT_PATH
    disputes: list[Dispute] = []
    seen: set[str] = set()

    for number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue

        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source.name}:{number} is not valid JSON") from error

        missing = {"id", "text", "label"} - row.keys()
        if missing:
            raise ValueError(f"{source.name}:{number} missing {sorted(missing)}")

        label = Label.parse(row["label"])
        if label is None:
            raise ValueError(
                f"{source.name}:{number} has unknown label {row['label']!r}"
            )

        if row["id"] in seen:
            raise ValueError(f"{source.name}:{number} duplicate id {row['id']!r}")
        seen.add(row["id"])

        disputes.append(
            Dispute(
                id=row["id"],
                text=row["text"],
                label=label,
                note=row.get("note", ""),
            )
        )

    if not disputes:
        raise ValueError(f"{source} contained no rows")

    return disputes


def truth(disputes: list[Dispute]) -> dict[str, Label]:
    return {dispute.id: dispute.label for dispute in disputes}
