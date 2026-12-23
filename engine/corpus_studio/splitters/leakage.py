"""Detect train/validation/test leakage after splitting.

random_split partitions distinct row objects, but if the input contains exact
or near-duplicate rows, copies can land in different splits - contaminating the
test set and silently inflating evaluation scores. This module reports (but does
not mutate) such cross-split collisions using the same NFKC/Unicode-aware
normalization the quality report uses, so a whitespace/case/punctuation variant
is caught as leakage, not just byte-identical rows. When group_by is supplied,
it also reports top-level group keys that cross split boundaries, and otherwise
states plainly that group-key leakage was not checked.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from corpus_studio.quality.basic_quality import normalized_text_signature

SPLIT_LEAKAGE_SAMPLE_LIMIT = 20


class SplitLeakage(BaseModel):
    """One group of duplicate/near-duplicate rows shared across >=2 splits."""

    splits: list[str]
    row_count: int
    exact: bool
    sample: str


class GroupLeakage(BaseModel):
    """One top-level group_by key value appearing in >=2 splits."""

    group_value: str
    splits: list[str]
    # Total rows carrying this group key across all splits, including the split
    # that holds most of them. This is not the number of copies that cross a
    # boundary (see SplitLeakageReport.rows_shared_across_splits).
    group_row_count: int = Field(
        description=(
            "Total rows in this group across all splits, including the split that "
            "holds most of them; not only the rows that cross a split boundary."
        )
    )


class SplitLeakageReport(BaseModel):
    leaked_group_count: int = 0
    rows_shared_across_splits: int = 0
    leaks: list[SplitLeakage] = Field(default_factory=list)
    group_key: str | None = None
    group_check_performed: bool = False
    group_check_note: str = "Not checking group-key leakage (no group_by key specified)."
    leaked_group_keys_count: int = 0
    leaked_group_keys: list[GroupLeakage] = Field(default_factory=list)
    # Rows skipped by the group-key check because they have no usable key: the key is
    # missing, null, empty or whitespace-only after strip, or a dict or list value.
    rows_without_group_key: int = 0


def _usable_group_key(row: dict[str, Any], field: str) -> str | None:
    """Normalize a row's group key the same way the grouped splitter does, except that
    dict and list values (which the splitter refuses) return None so the caller counts
    the row as not checked instead of raising."""

    if field not in row:
        return None
    value = row[field]
    if value is None or isinstance(value, (dict, list)):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return str(value)


def _exact_signature(row: Any) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)


def _readable_sample(row: Any) -> str:
    """A readable one-line rendering of an original leaked row (compact JSON, Unicode
    preserved) so a leak report shows the real text, not its normalized signature."""

    try:
        return json.dumps(row, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(row)


def detect_split_leakage(
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    test: list[dict[str, Any]],
    *,
    group_by: str | None = None,
) -> SplitLeakageReport:
    if group_by is not None:
        if not group_by.strip() or "." in group_by:
            raise ValueError(
                f"group_by supports top-level fields only (got {group_by!r})"
            )

    named_splits = (("train", train), ("validation", validation), ("test", test))
    groups: dict[str, dict[str, Any]] = {}
    group_key_splits: dict[str, dict[str, int]] = {}
    rows_without_group_key = 0

    for split_name, rows in named_splits:
        for row in rows:
            signature = normalized_text_signature(row)
            if signature:
                # Keep a reference to the first original row for a readable sample; render it
                # only for groups that actually leak (below), not once per row.
                group = groups.setdefault(
                    signature, {"splits": {}, "exact_signatures": set(), "sample_row": row}
                )
                group["splits"][split_name] = group["splits"].get(split_name, 0) + 1
                group["exact_signatures"].add(_exact_signature(row))

            if group_by is not None:
                key_str = _usable_group_key(row, group_by)
                if key_str is None:
                    rows_without_group_key += 1
                else:
                    counts = group_key_splits.setdefault(key_str, {})
                    counts[split_name] = counts.get(split_name, 0) + 1

    leaks: list[SplitLeakage] = []
    rows_shared = 0
    for group in groups.values():
        if len(group["splits"]) < 2:
            continue
        total = sum(group["splits"].values())
        # Count only the copies that cross a split boundary - everything beyond the split
        # that holds the most copies. Summing total double-counts within-split duplicates,
        # which are not leakage (the largest split is the group's "home").
        rows_shared += total - max(group["splits"].values())
        leaks.append(
            SplitLeakage(
                splits=sorted(group["splits"].keys()),
                row_count=total,
                exact=len(group["exact_signatures"]) == 1,
                sample=_readable_sample(group["sample_row"])[:120],
            )
        )

    leaks.sort(key=lambda leak: (-leak.row_count, leak.sample))

    leaked_group_keys: list[GroupLeakage] = []
    if group_by is not None:
        for key_val, split_counts in group_key_splits.items():
            if len(split_counts) >= 2:
                leaked_group_keys.append(
                    GroupLeakage(
                        group_value=key_val,
                        splits=sorted(split_counts.keys()),
                        group_row_count=sum(split_counts.values()),
                    )
                )
        leaked_group_keys.sort(key=lambda item: (-item.group_row_count, item.group_value))
        group_check_performed = True
        if rows_without_group_key:
            group_check_note = (
                f"Checked group-key leakage on top-level field {group_by!r}, but "
                f"{rows_without_group_key} row(s) had no usable group key (missing, null, "
                "empty, or a dict or list) and were not checked for group leakage."
            )
        else:
            group_check_note = f"Checked group-key leakage on top-level field {group_by!r}."
    else:
        group_check_performed = False
        group_check_note = "Not checking group-key leakage (no group_by key specified)."

    return SplitLeakageReport(
        leaked_group_count=len(leaks),
        rows_shared_across_splits=rows_shared,
        leaks=leaks[:SPLIT_LEAKAGE_SAMPLE_LIMIT],
        group_key=group_by,
        group_check_performed=group_check_performed,
        group_check_note=group_check_note,
        leaked_group_keys_count=len(leaked_group_keys),
        leaked_group_keys=leaked_group_keys[:SPLIT_LEAKAGE_SAMPLE_LIMIT],
        rows_without_group_key=rows_without_group_key if group_by is not None else 0,
    )
