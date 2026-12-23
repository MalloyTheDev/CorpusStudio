"""The examples.jsonl single-writer lock never truncates or follows a planted link (issue #940, POSIX)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("fcntl")

from corpus_studio.storage.examples_writer import (  # noqa: E402
    ExamplesLockedError,
    single_writer_lock,
)

LOCK_NAME = "examples.jsonl.lock"


def _victim(project: Path) -> Path:
    victim = project / "notes.txt"
    victim.write_bytes(b"keep me\n")
    return victim


def test_planted_symlink_is_refused_and_target_kept(tmp_path: Path):
    victim = _victim(tmp_path)
    try:
        (tmp_path / LOCK_NAME).symlink_to(victim)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ExamplesLockedError, match="not a plain file"):
        with single_writer_lock(tmp_path):
            pass

    assert victim.read_bytes() == b"keep me\n"


def test_dangling_symlink_is_refused_and_nothing_created(tmp_path: Path):
    target = tmp_path / "elsewhere.txt"
    try:
        (tmp_path / LOCK_NAME).symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ExamplesLockedError):
        with single_writer_lock(tmp_path):
            pass

    assert not target.exists()


def test_planted_hard_link_is_refused_and_target_kept(tmp_path: Path):
    victim = _victim(tmp_path)
    try:
        os.link(victim, tmp_path / LOCK_NAME)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"hard link creation unavailable: {exc}")

    with pytest.raises(ExamplesLockedError, match="not a plain file"):
        with single_writer_lock(tmp_path):
            pass

    assert victim.read_bytes() == b"keep me\n"


def test_existing_lock_file_is_not_truncated(tmp_path: Path):
    lock = tmp_path / LOCK_NAME
    lock.write_bytes(b"left by an older version\n")

    with single_writer_lock(tmp_path):
        pass

    assert lock.read_bytes() == b"left by an older version\n"


def test_lock_is_created_and_still_exclusive(tmp_path: Path):
    with single_writer_lock(tmp_path):
        assert (tmp_path / LOCK_NAME).is_file()
        with pytest.raises(ExamplesLockedError, match="locked by another writer"):
            with single_writer_lock(tmp_path):
                pass
    # Released: it can be taken again.
    with single_writer_lock(tmp_path):
        pass


def test_directory_at_lock_path_is_not_used(tmp_path: Path):
    (tmp_path / LOCK_NAME).mkdir()

    with pytest.raises((ExamplesLockedError, OSError)):
        with single_writer_lock(tmp_path):
            pass
