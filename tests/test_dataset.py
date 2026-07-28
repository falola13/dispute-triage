"""Dataset integrity.

The dataset is the measuring instrument. If it is wrong, every number this
project reports is wrong in a way no other test would catch.
"""

from __future__ import annotations

import json

import pytest

from dispute_triage.dataset import DEFAULT_PATH, load
from dispute_triage.schema import Label


def test_loads_and_is_not_trivially_small():
    disputes = load()
    assert len(disputes) >= 60, "too small for per-class metrics to mean much"


def test_every_label_has_enough_support():
    """Per-class precision and recall on two examples is noise, not evidence."""
    disputes = load()
    counts = {label: 0 for label in Label}
    for dispute in disputes:
        counts[dispute.label] += 1

    for label, count in counts.items():
        assert count >= 10, f"{label} has only {count} cases"


def test_ids_are_unique_and_text_is_present():
    disputes = load()
    assert len({d.id for d in disputes}) == len(disputes)
    assert all(d.text.strip() for d in disputes)


def test_contains_deliberately_hard_cases():
    """The set is worthless if every case is a keyword giveaway.

    Notes mark the cases written to be ambiguous; if they disappear, the
    dataset has drifted toward being easy and the scores stop meaning anything.
    """
    disputes = load()
    hard = [d for d in disputes if d.note.startswith("hard:")]
    assert len(hard) >= 12, "not enough ambiguous cases to be a real test"


def test_rejects_unknown_label(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"id": "x", "text": "t", "label": "not_a_real_label"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown label"):
        load(bad)


def test_rejects_duplicate_ids(tmp_path):
    bad = tmp_path / "dupe.jsonl"
    row = json.dumps({"id": "x", "text": "t", "label": "other"})
    bad.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        load(bad)


def test_rejects_malformed_json(tmp_path):
    bad = tmp_path / "broken.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load(bad)


def test_shipped_dataset_is_valid_jsonl():
    """Guards against an editor reformatting the file into pretty-printed JSON."""
    for number, line in enumerate(
        DEFAULT_PATH.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line.strip():
            json.loads(line), f"line {number}"
