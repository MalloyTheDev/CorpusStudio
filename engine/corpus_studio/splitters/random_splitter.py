import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

RATIO_DRIFT_WARNING_THRESHOLD = 0.05
_MISSING_ROW_SAMPLE_LIMIT = 5
_SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class SplitResult:
    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    test: list[dict[str, Any]]
    group_key: str | None = None
    group_counts: dict[str, int] | None = None
    achieved_ratios: dict[str, float] | None = None
    assignment_digest: str | None = None
    warnings: tuple[str, ...] = ()


def _validate_group_by_field(group_by: str) -> str:
    if not group_by or not group_by.strip():
        raise ValueError("group_by must be a non-empty top-level field name")
    if "." in group_by:
        raise ValueError(
            f"group_by supports top-level fields only (dotted path {group_by!r} is not allowed)"
        )
    return group_by


def _validate_ratios(train_ratio: float, validation_ratio: float) -> float:
    if train_ratio < 0 or validation_ratio < 0:
        raise ValueError("split ratios must be non-negative")
    if train_ratio + validation_ratio > 1.0 + 1e-9:
        raise ValueError(
            "train_ratio + validation_ratio must not exceed 1 "
            f"(got {train_ratio} + {validation_ratio}); the remainder is the test split"
        )
    return max(0.0, 1.0 - train_ratio - validation_ratio)


def _group_unit_hash(seed: int, key: str) -> float:
    """Deterministic mapping of (seed, key) -> [0, 1) using sha256 (never Python hash())."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _extract_group_key(row: dict[str, Any], field: str) -> str | None:
    if field not in row:
        return None
    val = row[field]
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        raise ValueError(
            f"group_by field {field!r} must contain a scalar value, got {type(val).__name__}"
        )
    if isinstance(val, str):
        stripped = val.strip()
        return stripped if stripped else None
    return str(val)


def grouped_split(
    rows: list[dict[str, Any]],
    *,
    group_by: str,
    train_ratio: float = 0.9,
    validation_ratio: float = 0.05,
    seed: int = 42,
    allow_missing_group: bool = False,
) -> SplitResult:
    """Partition rows so every row sharing a top-level group_by value lands in one split.

    Assigns each distinct group key deterministically via sha256(f"{seed}:{key}") mapped to
    [0, 1) against ratio cutoffs. Refuses missing keys by default; with allow_missing_group=True,
    each missing row becomes its own singleton group with a warning.
    """
    field = _validate_group_by_field(group_by)
    test_ratio = _validate_ratios(train_ratio, validation_ratio)
    target_ratios = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": test_ratio,
    }

    missing_indices: list[int] = []
    row_keys: list[str] = []
    for idx, row in enumerate(rows):
        key = _extract_group_key(row, field)
        if key is None:
            missing_indices.append(idx)
            row_keys.append(f"__missing_row_{idx}__")
        else:
            row_keys.append(key)

    if missing_indices and not allow_missing_group:
        preview = ", ".join(str(i) for i in missing_indices[:_MISSING_ROW_SAMPLE_LIMIT])
        extra = (
            f" (and {len(missing_indices) - _MISSING_ROW_SAMPLE_LIMIT} more)"
            if len(missing_indices) > _MISSING_ROW_SAMPLE_LIMIT
            else ""
        )
        raise ValueError(
            f"Missing group_by field {field!r} in {len(missing_indices)} row(s): "
            f"rows [{preview}]{extra}. Populate {field!r} or pass --allow-missing-group."
        )

    warnings: list[str] = []
    if missing_indices and allow_missing_group:
        preview = ", ".join(str(i) for i in missing_indices[:_MISSING_ROW_SAMPLE_LIMIT])
        warnings.append(
            f"{len(missing_indices)} row(s) lacked group_by field {field!r} "
            f"(first rows: [{preview}]) and were assigned to singleton groups."
        )

    partitions: dict[str, list[dict[str, Any]]] = {name: [] for name in _SPLIT_NAMES}
    group_assignment: dict[str, str] = {}
    group_counts: dict[str, int] = {name: 0 for name in _SPLIT_NAMES}

    for row, key in zip(rows, row_keys):
        if key not in group_assignment:
            u = _group_unit_hash(seed, key)
            if u < train_ratio:
                part = "train"
            elif u < train_ratio + validation_ratio:
                part = "validation"
            else:
                part = "test"
            group_assignment[key] = part
            group_counts[part] += 1
        partitions[group_assignment[key]].append(row)

    total = len(rows)
    achieved_ratios = {
        name: (len(partitions[name]) / total if total > 0 else 0.0) for name in _SPLIT_NAMES
    }

    empty_nonzero = [
        name for name in _SPLIT_NAMES if target_ratios[name] > 0.0 and len(partitions[name]) == 0
    ]
    if empty_nonzero:
        raise ValueError(
            f"Grouped split produced empty partition(s) for nonzero target ratio(s): "
            f"{', '.join(empty_nonzero)} (group_by={field!r}, seed={seed}, "
            f"group_counts={group_counts}, achieved_ratios={achieved_ratios})."
        )

    for name in _SPLIT_NAMES:
        drift = abs(achieved_ratios[name] - target_ratios[name])
        if drift > RATIO_DRIFT_WARNING_THRESHOLD:
            warnings.append(
                f"Partition {name!r} achieved ratio {achieved_ratios[name]:.4f} is "
                f"{drift:.4f} off target {target_ratios[name]:.4f} (> {RATIO_DRIFT_WARNING_THRESHOLD:.2f})."
            )

    canonical_assignment = json.dumps(
        sorted(group_assignment.items()),
        separators=(",", ":"),
        ensure_ascii=True,
    )
    assignment_digest = hashlib.sha256(canonical_assignment.encode("utf-8")).hexdigest()

    return SplitResult(
        train=partitions["train"],
        validation=partitions["validation"],
        test=partitions["test"],
        group_key=field,
        group_counts=group_counts,
        achieved_ratios=achieved_ratios,
        assignment_digest=assignment_digest,
        warnings=tuple(warnings),
    )


def random_split(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.9,
    validation_ratio: float = 0.05,
    seed: int = 42,
    *,
    group_by: str | None = None,
    allow_missing_group: bool = False,
) -> SplitResult:
    if group_by is not None:
        return grouped_split(
            rows,
            group_by=group_by,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            seed=seed,
            allow_missing_group=allow_missing_group,
        )

    _validate_ratios(train_ratio, validation_ratio)

    rows_copy = list(rows)
    random.Random(seed).shuffle(rows_copy)

    total = len(rows_copy)
    train_end = int(total * train_ratio)
    validation_count = int(total * validation_ratio)
    # A small dataset floors the validation fraction to zero (e.g. 15 rows * 0.05 -> 0),
    # silently producing an empty validation set. Give validation at least one row when a
    # validation fraction was requested and one can be spared without emptying train.
    if validation_ratio > 0 and validation_count == 0 and train_end >= 1 and total - train_end >= 1:
        validation_count = 1
    validation_end = train_end + validation_count

    return SplitResult(
        train=rows_copy[:train_end],
        validation=rows_copy[train_end:validation_end],
        test=rows_copy[validation_end:],
    )
