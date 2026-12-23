"""Parquet import → JSONL staging (optional ``pyarrow``, streamed by batch).

Mirrors the CSV/TSV importer: a Parquet source is supported at the **import
boundary only** by converting it to a staging JSONL, which then flows through the
exact same import-preview → quarantine → commit pipeline as any JSONL / CSV / HF
import. One validation/commit path, not a second Parquet-specific one.

Unlike CSV (where every cell is a string), Parquet is typed and columnar — an
integer column stays an integer, a ``list``/``struct`` column stays nested — so
faithful values reach the staging JSONL and validate against the schema directly.
Reading is streamed per record-batch so a large Parquet file does not have to be
materialised in memory. Requires the optional ``[parquet]`` extra; without it,
callers get a clear ``ParquetSupportError`` (see ``corpus_studio.parquet_support``).
"""

from __future__ import annotations

import json
import math
import os
import stat
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corpus_studio.parquet_support import json_default, load_pyarrow


def read_parquet(path: Path) -> Iterator[dict[str, Any]]:
    """Stream a Parquet file as one ``dict`` per row (typed values preserved).

    Streamed per record-batch so memory stays bounded. Raises ``ParquetSupportError``
    when pyarrow is not installed, and lets pyarrow's own errors surface for an
    unreadable/corrupt file."""
    _, pq = load_pyarrow()
    parquet_file = pq.ParquetFile(str(path))
    for batch in parquet_file.iter_batches():
        for row in batch.to_pylist():
            yield row


def _match_output_mode(tmp_path: Path, output_path: Path) -> None:
    """Give ``tmp_path`` the permissions ``output_path`` would normally have.

    ``tempfile.mkstemp`` always creates its file mode ``0600``; without this, the
    atomic ``os.replace`` below would silently narrow a pre-existing output's mode,
    or a new output's umask-derived default, down to owner-only.
    """
    if output_path.exists():
        mode = stat.S_IMODE(output_path.stat().st_mode)
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    os.chmod(tmp_path, mode)


def _non_finite_paths(value: Any, path: str) -> list[str]:
    """Paths (``col``, ``col[2]``, ``col.field``) of every NaN / +-Infinity float in ``value``."""
    if isinstance(value, float):
        return [] if math.isfinite(value) else [path]
    if isinstance(value, dict):
        found: list[str] = []
        for key, item in value.items():
            found.extend(_non_finite_paths(item, f"{path}.{key}"))
        return found
    if isinstance(value, (list, tuple)):
        found = []
        for index, item in enumerate(value):
            found.extend(_non_finite_paths(item, f"{path}[{index}]"))
        return found
    return []


def _row_to_json(row: dict[str, Any], row_number: int) -> str:
    """One staging JSONL line for ``row``, refusing values JSON cannot represent.

    ``json.dumps`` would otherwise emit bare ``NaN`` / ``Infinity`` tokens, which are not
    RFC 8259 JSON and which the engine's strict reader rejects later. ``row_number`` is
    1-based and is only used in the error message."""
    try:
        return json.dumps(row, ensure_ascii=False, default=json_default, allow_nan=False)
    except ValueError as exc:
        paths = [p for key, item in row.items() for p in _non_finite_paths(item, str(key))]
        if not paths:
            raise
        raise ValueError(
            f"row {row_number} has a non-finite number (NaN or Infinity) in "
            f"{', '.join(paths)}; JSON cannot represent it. Replace or drop those values "
            "in the Parquet file and convert again."
        ) from exc


@dataclass(frozen=True)
class ParquetConversion:
    """Result of converting a Parquet file to a staging JSONL."""

    output_path: str
    rows_converted: int
    columns: list[str]


def convert_parquet_to_jsonl(input_path: Path, output_path: Path) -> ParquetConversion:
    """Convert a Parquet file to a JSONL staging file (one JSON object per row).

    Columns come from the Parquet schema (so an empty file still reports its
    columns). Values are written verbatim; the few non-JSON scalars a typed column
    can hold (bytes / datetime / Decimal) are handled by ``json_default``. A NaN or
    infinite float has no JSON form, so the conversion is refused with a
    ``ValueError`` naming the row and column instead of writing invalid JSON. This only
    reshapes Parquet → JSONL — schema validation is the import-preview's job, so a
    value that violates the target schema quarantines exactly like a JSONL row.
    Written atomically (unique temp file beside ``output_path``, then
    ``os.replace``) so a mid-stream failure leaves ``output_path`` exactly as it
    was before the call, never a partial prefix of the source."""
    _, pq = load_pyarrow()
    parquet_file = pq.ParquetFile(str(input_path))
    columns = list(parquet_file.schema_arrow.names)

    rows_converted = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent), prefix=output_path.name + ".", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            for batch in parquet_file.iter_batches():
                for row in batch.to_pylist():
                    out.write(_row_to_json(row, rows_converted + 1) + "\n")
                    rows_converted += 1
        _match_output_mode(tmp_path, output_path)
        os.replace(tmp_path, output_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return ParquetConversion(
        output_path=str(output_path),
        rows_converted=rows_converted,
        columns=columns,
    )
