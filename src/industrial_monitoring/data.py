"""Manifest validation and group-safe product splits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
import hashlib
import json


@dataclass(frozen=True)
class ProductEvent:
    event_id: str
    product_id: str
    batch_id: str
    timestamp: datetime
    rgb_path: Path
    depth_path: Path
    label: int
    mask_path: Path | None = None


def load_manifest(path: Path, data_root: Path) -> list[ProductEvent]:
    """Read JSONL with paths relative to data_root; reject unpaired or unsafe records."""
    root = data_root.resolve()
    events: list[ProductEvent] = []
    ids: set[str] = set()
    media_hashes: dict[str, str] = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            label = row["label"]
            if type(label) is not int or label not in (0, 1):
                raise ValueError("label must be integer 0 or 1")
            event_id = str(row["event_id"]).strip()
            product_id = str(row["product_id"]).strip()
            batch_id = str(row["batch_id"]).strip()
            if not all((event_id, product_id, batch_id)) or event_id in ids:
                raise ValueError("missing identifier or duplicate event_id")
            timestamp = datetime.fromisoformat(row["timestamp"])
            if timestamp.tzinfo is None:
                raise ValueError("timestamp needs timezone")
            def media(key: str) -> Path:
                candidate = (root / row[key]).resolve()
                if not candidate.is_relative_to(root) or not candidate.is_file():
                    raise ValueError(f"invalid {key} path")
                digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
                previous = media_hashes.get(digest)
                if previous is not None:
                    raise ValueError(f"duplicate media content: {key} and {previous}")
                media_hashes[digest] = key
                return candidate
            rgb = media("rgb_path")
            depth = media("depth_path")
            mask = media("mask_path") if row.get("mask_path") else None
            if label == 1 and mask is None:
                raise ValueError("defective event requires mask_path")
            if label == 0 and mask is not None:
                raise ValueError("normal event must not have defect mask")
            events.append(ProductEvent(event_id, product_id, batch_id, timestamp, rgb, depth, label, mask))
            ids.add(event_id)
        except (KeyError, TypeError, json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"manifest line {number}: {error}") from error
    if not events:
        raise ValueError("manifest is empty")
    return events


def split_by_batch(events: Iterable[ProductEvent], seed: int = 42, validation_fraction: float = .2, test_fraction: float = .2) -> dict[str, list[ProductEvent]]:
    """Assign entire batches to train/validation/test deterministically."""
    from sklearn.model_selection import train_test_split
    rows = list(events)
    groups = sorted({event.batch_id for event in rows})
    if len(groups) < 3 or not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("need at least three batches and valid split fractions")
    train, holdout = train_test_split(groups, test_size=validation_fraction + test_fraction, random_state=seed)
    relative_test = test_fraction / (validation_fraction + test_fraction)
    validation, test = train_test_split(holdout, test_size=relative_test, random_state=seed)
    assignments = {group: name for name, subset in (("train", train), ("validation", validation), ("test", test)) for group in subset}
    return {name: [row for row in rows if assignments[row.batch_id] == name] for name in ("train", "validation", "test")}
