"""Sanctioned single-writer for a project's ``examples.jsonl`` (v1.0).

Historically the engine **refused** to write ``examples.jsonl`` and delegated the
single-writer role to the desktop app. As the desktop is decommissioned (#545),
this module makes the engine the sanctioned single writer: it rewrites
``examples.jsonl`` **atomically** (a temp file in the same directory + ``fsync`` +
``os.replace``) under an **exclusive advisory lock**, so the *single-writer*
honesty invariant still holds - one writer at a time, and a reader never observes
a partial file.

Torch-free. Writes only ``examples.jsonl`` and its sibling ``.lock`` file. This
module owns *durability and atomicity*; schema validation is the caller's job
(rows are validated against the project schema before they reach here). Its
:func:`atomic_write_lines` primitive is also reused by the dataset version store
(``versions/``) for manifests, records, and the GC'd row store.

Lock order (#859): this writer lock is always acquired BEFORE the dataset
version-store lock (``versions.store_lock.version_store_lock``), never while that
lock is held. A compound section such as import-commit (append + version capture)
takes this lock first, then the version-store lock; version capture, publication and
row-store GC never request this lock.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from corpus_studio.importers.jsonl_importer import parse_json_value

EXAMPLES_FILENAME = "examples.jsonl"
_LOCK_SUFFIX = ".lock"


class ExamplesLockedError(RuntimeError):
    """Raised when the single-writer lock is already held by another writer."""


def examples_path(project_dir: Path | str) -> Path:
    return Path(project_dir) / EXAMPLES_FILENAME


def _lock_path(project_dir: Path | str) -> Path:
    return Path(project_dir) / (EXAMPLES_FILENAME + _LOCK_SUFFIX)


@contextmanager
def single_writer_lock(project_dir: Path | str) -> Iterator[None]:
    """Hold an exclusive advisory lock guarding ``examples.jsonl`` writes.

    Uses ``fcntl.flock`` where available (auto-released on process exit, so a
    crash leaves no stale lock). Where ``fcntl`` is unavailable (non-POSIX) it
    degrades to a no-op - the atomic replace still prevents a torn file for
    single-process CLI use. Raises :class:`ExamplesLockedError` if another holder
    currently owns the lock.
    """

    lock_file = _lock_path(project_dir)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":  # pragma: no cover - no fcntl; the atomic replace still applies
        # Explicit platform guard ahead of the ImportError fallback: equivalent at runtime, but mypy
        # narrows sys.platform and cannot narrow try/except ImportError, so without this every
        # fcntl.* use below is reported as a missing attribute under `mypy --platform win32`.
        yield
        return
    try:
        import fcntl
    except ImportError:  # pragma: no cover - a POSIX-like build without fcntl
        yield
        return
    fd = _open_lock_file(lock_file)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ExamplesLockedError(
                f"examples.jsonl is locked by another writer ({lock_file})."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _open_lock_file(lock_file: Path) -> int:
    """Open (creating if needed) the lock file without truncating it and without following a link.

    The lock file only carries the advisory lock, so it is never written. Opening it with
    truncation would empty whatever a planted symlink or hard link points at; instead a
    final-component symlink is refused by ``O_NOFOLLOW`` and anything that is not a plain,
    singly linked regular file is refused after ``fstat``. Raises :class:`ExamplesLockedError`
    for such a lock path (callers already treat that as a clean refusal)."""

    refusal = (
        f"refusing to use the examples.jsonl lock file {lock_file}: it is not a plain file "
        "(a symlink, hard link or special file); remove it and try again."
    )
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow and lock_file.is_symlink():  # pragma: no cover - every POSIX target has O_NOFOLLOW
        raise ExamplesLockedError(refusal)
    try:
        fd = os.open(lock_file, os.O_RDWR | os.O_CREAT | nofollow, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP or lock_file.is_symlink():
            raise ExamplesLockedError(refusal) from exc
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ExamplesLockedError(refusal)
    except BaseException:
        os.close(fd)
        raise
    return fd


def targets_examples_dataset(path: Path | str) -> bool:
    """True when writing ``path`` could change a project's ``examples.jsonl`` (#873).

    Commands that write an arbitrary output (staging files, deliverables) must refuse
    such a target: only the sanctioned single-writer commands may change
    ``examples.jsonl``, under :func:`single_writer_lock`, with validation and undo.

    The check covers every spelling and link that reaches the dataset:

    * the output's own name casefolds to ``examples.jsonl`` (so ``Examples.jsonl``
      cannot slip past on a case-insensitive filesystem);
    * ``path.resolve()`` follows symlinks, and the resolved name casefolds to
      ``examples.jsonl`` (a symlink with another name, dangling or not);
    * an existing output is ``os.path.samefile`` with the ``examples.jsonl`` beside
      it in its resolved directory, which catches a hard link under another name
      and a case-insensitive match.

    A hard link kept in some other directory cannot be tied back to its project by
    name; writers of arbitrary outputs must therefore replace their output with
    ``os.replace`` (never write through it) so such an alias is swapped out without
    touching the dataset inode.
    """

    candidate = Path(path)
    if candidate.name.casefold() == EXAMPLES_FILENAME:
        return True
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return False
    if resolved.name.casefold() == EXAMPLES_FILENAME:
        return True
    sibling = resolved.parent / EXAMPLES_FILENAME
    try:
        return resolved.exists() and sibling.exists() and os.path.samefile(resolved, sibling)
    except OSError:
        return False


class ExamplesDecodeError(ValueError):
    """``examples.jsonl`` has a line that is not UTF-8. Rewriters must not continue."""

    def __init__(self, line_number: int, detail: str) -> None:
        self.line_number = line_number
        super().__init__(f"line {line_number}: {detail}")


def read_existing_lines(project_dir: Path | str) -> list[str]:
    """The existing rows of ``examples.jsonl`` as verbatim JSON strings (trailing
    newline stripped, blank lines dropped). A missing file is an empty list. Row
    content is preserved exactly - append never reformats already-authored rows.

    The file is read as bytes and decoded one line at a time, the same rule as
    ``iter_jsonl``: a leading BOM is not row content, and one invalid byte raises
    :class:`ExamplesDecodeError` naming that line instead of aborting with
    ``UnicodeDecodeError`` (issue #1005). Callers that rewrite the file must treat
    that error as "write nothing"; this function never returns a partial line list
    for a file it could not decode."""

    path = examples_path(project_dir)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    lines: list[str] = []
    for line_number, raw in enumerate(data.splitlines(), start=1):
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ExamplesDecodeError(
                line_number,
                f"Invalid UTF-8: {exc.reason} at byte {exc.start} of the line",
            ) from exc
        if line.strip() == "":
            continue
        lines.append(line)
    return lines


def read_examples_page(
    project_dir: Path | str, *, offset: int = 0, limit: int | None = None
) -> tuple[int, list[dict[str, Any]]]:
    """Read a paged window of ``examples.jsonl`` for inspection/curation (read-only).

    Returns ``(total, rows)`` where ``total`` is the whole file's row count and ``rows`` is the
    ``limit`` rows starting at ``offset`` (0-based; ``limit=None`` returns all from ``offset``). Each
    entry carries its 1-based ``row_number`` (its absolute, stable address - the same address the
    mutation commands use) and the parsed ``example``. A line that is not valid JSON is surfaced (never
    silently dropped) as ``parse_error`` + a short ``raw_preview`` so a curation screen can show and
    fix it. The client must not parse ``examples.jsonl`` itself; row identity is engine logic."""

    lines = read_existing_lines(project_dir)
    total = len(lines)
    start = max(offset, 0)
    window = lines[start:] if limit is None else lines[start : start + max(limit, 0)]
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(window):
        row_number = start + index + 1
        try:
            rows.append({"row_number": row_number, "example": parse_json_value(line)})
        except ValueError as exc:
            rows.append(
                {"row_number": row_number, "parse_error": str(exc), "raw_preview": line[:200]}
            )
    return total, rows


def atomic_write_lines(path: Path, lines: list[str], *, errors: str = "strict") -> None:
    """Write each item of ``lines`` as one ``\\n``-terminated row to ``path``
    atomically: a uniquely named temp file in the same directory, ``fsync``, then
    ``os.replace``. Concurrent writers never share a temp file, and a failure before
    the replace leaves ``path`` untouched and removes the temp file. ``errors`` is the
    UTF-8 encoding error handler: ``"surrogateescape"`` writes lines that were decoded
    with it back byte for byte (row-store GC keeps undecodable lines that way)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors=errors, newline="\n") as handle:
            for line in lines:
                handle.write(line)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()  # best-effort cleanup if the replace never happened


def _rows_to_lines(rows: Iterable[Any]) -> list[str]:
    # ensure_ascii off keeps non-ASCII rows human-inspectable; dict insertion
    # order is preserved, so authored field order survives.
    return [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows]


def append_examples_locked(project_dir: Path | str, rows: list[Any]) -> int:
    """Append ``rows`` to ``examples.jsonl`` atomically **without acquiring the lock** -
    the caller MUST already hold :func:`single_writer_lock`. For a compound critical
    section (e.g. append + version capture) that must be one atomic unit so a concurrent
    writer cannot interleave. Returns the count appended; the caller validates ``rows`` first."""

    new_lines = _rows_to_lines(rows)
    existing = read_existing_lines(project_dir)
    atomic_write_lines(examples_path(project_dir), existing + new_lines)
    return len(new_lines)


def append_examples(project_dir: Path | str, rows: list[Any]) -> int:
    """Append ``rows`` to ``examples.jsonl`` atomically under the single-writer lock
    (read existing + concat + atomic replace, so a reader never sees a partial file).
    Returns the number of rows appended. The caller validates ``rows`` first."""

    with single_writer_lock(project_dir):
        return append_examples_locked(project_dir, rows)


def write_examples(project_dir: Path | str, rows: list[Any]) -> int:
    """Atomically **replace** ``examples.jsonl`` with exactly ``rows`` (serialized
    here), under the single-writer lock. Returns the row count written."""

    lines = _rows_to_lines(rows)
    with single_writer_lock(project_dir):
        atomic_write_lines(examples_path(project_dir), lines)
    return len(lines)


def write_examples_lines(project_dir: Path | str, lines: Iterable[str]) -> int:
    """Atomically **replace** ``examples.jsonl`` with pre-serialized JSONL ``lines``
    (each one JSON row, no trailing newline), under the single-writer lock. Used to
    adopt a verified version reconstruction verbatim. Returns the row count."""

    materialized = list(lines)
    with single_writer_lock(project_dir):
        atomic_write_lines(examples_path(project_dir), materialized)
    return len(materialized)


def replace_examples_lines_locked(project_dir: Path | str, lines: Iterable[str]) -> int:
    """Atomically replace ``examples.jsonl`` **without acquiring the lock** - the caller
    MUST already hold :func:`single_writer_lock`. For a compound critical section
    (snapshot -> verify -> swap) that must be one atomic unit, so a concurrent writer
    cannot interleave between the snapshot and the replace. Returns the row count."""

    materialized = list(lines)
    atomic_write_lines(examples_path(project_dir), materialized)
    return len(materialized)
