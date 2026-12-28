from pathlib import Path
import json
import shutil
import tempfile
from collections.abc import Iterable
from typing import Any


def export_jsonl(input_path: Path, output_path: Path) -> None:
    """Copy JSONL to an export path.

    This is intentionally simple for v0.1 skeleton work. Future exporters should
    perform schema mapping, field projection, split selection, and metadata control.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(input_path, output_path)


def write_jsonl(rows: Iterable[dict[str, Any]], output_path: Path) -> None:
    """Stream deterministic JSONL without publishing a partial file if a later row fails."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize before opening the destination. Copying through the original path preserves
    # existing permissions and follows output symlinks as before. Spill large exports to disk.
    with tempfile.SpooledTemporaryFile(
        max_size=1024 * 1024, mode="w+", encoding="utf-8", newline="\n"
    ) as staged:
        for row in rows:
            staged.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False))
            staged.write("\n")
        staged.seek(0)
        with output_path.open("w", encoding="utf-8", newline="\n") as out:
            shutil.copyfileobj(staged, out)
