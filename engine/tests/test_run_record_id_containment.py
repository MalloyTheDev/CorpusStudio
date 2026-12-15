"""A run record always lands strictly inside ``<out>/runs/`` (issue #908).

``_sanitize_id`` kept dots, so a caller-supplied run id of ``.`` or ``..`` named the runs folder
itself or its parent. ``execute_run`` then wrote ``RunManifest.json`` and ``RunEvents.jsonl`` into
the output root, and the manifest recorded ``run_id: ".."``. The contract pattern accepted it too.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from corpus_studio.platform import contracts as P
from corpus_studio.platform.subprocess_supervisor import execute_run_subprocess
from corpus_studio.platform.supervisor import (
    EchoRunner,
    _sanitize_id,
    demo_run_plan,
    execute_run,
    run_record_directory,
)

ALL_DOT_IDS = [".", "..", "...", "-..-", "/..", "../"]


def _all_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


@pytest.mark.parametrize("run_id", ALL_DOT_IDS)
def test_all_dot_ids_are_refused(run_id: str) -> None:
    with pytest.raises(ValueError, match="only of dots"):
        _sanitize_id(run_id)


@pytest.mark.parametrize("run_id", [*ALL_DOT_IDS, "..//.."])
def test_run_record_directory_never_resolves_outside_runs(run_id: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_record_directory(tmp_path, run_id)


@pytest.mark.parametrize(
    ("run_id", "expected_name"),
    [
        ("run-1", "run-1"),
        ("run.v2", "run.v2"),
        ("..hidden", "..hidden"),
        ("a/b", "a-b"),
        ("../escape", "..-escape"),
        ("", "run"),
        ("///", "run"),
    ],
)
def test_ordinary_ids_stay_one_component_below_runs(
    run_id: str, expected_name: str, tmp_path: Path
) -> None:
    record_dir = run_record_directory(tmp_path, run_id)
    assert record_dir == tmp_path / "runs" / expected_name
    assert record_dir.resolve().parent == (tmp_path / "runs").resolve()


@pytest.mark.parametrize("run_id", ["..", "."])
def test_execute_run_refuses_an_all_dot_id_and_writes_nothing(run_id: str, tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="only of dots"):
        execute_run(demo_run_plan(), EchoRunner(), run_id=run_id, out_dir=out)
    assert not out.exists() or _all_files(out) == []


@pytest.mark.parametrize("run_id", ["..", "."])
def test_execute_run_subprocess_refuses_an_all_dot_id_and_writes_nothing(
    run_id: str, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="only of dots"):
        execute_run_subprocess(demo_run_plan(), run_id=run_id, out_dir=out)
    assert not out.exists() or _all_files(out) == []


def test_execute_run_with_a_safe_id_still_writes_inside_its_record_dir(tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = execute_run(demo_run_plan(), EchoRunner(), run_id="run.ok", out_dir=out)
    assert result.manifest.state == "succeeded"
    assert result.manifest.run_id == "run.ok"
    record_dir = out / "runs" / "run.ok"
    assert {path.parent for path in _all_files(out)} == {record_dir}


@pytest.mark.parametrize("bad_id", [".", "..", "..."])
def test_run_manifest_rejects_all_dot_run_ids(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        P.RunManifest(run_id=bad_id, plan_ref=P.Ref(id="p1"), created_at="t", updated_at="t")


@pytest.mark.parametrize("bad_id", [".", "..", "..."])
def test_artifact_manifest_rejects_all_dot_artifact_ids(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        P.ArtifactManifest(
            artifact_id=bad_id, producer_run_ref=P.Ref(id="r"), path="somewhere"
        )


@pytest.mark.parametrize(
    "bad_id",
    ["CON", "nul", "com1.txt", "AUX.TXT", "lpt1", "PRN", "run.", "run..."],
)
def test_windows_unsafe_record_ids_are_refused(bad_id: str) -> None:
    with pytest.raises(ValueError):
        _sanitize_id(bad_id)
    with pytest.raises(ValidationError):
        P.RunManifest(run_id=bad_id, plan_ref=P.Ref(id="p1"), created_at="t", updated_at="t")
    with pytest.raises(ValidationError):
        P.ArtifactManifest(
            artifact_id=bad_id, producer_run_ref=P.Ref(id="r"), path="somewhere"
        )


@pytest.mark.parametrize("good_id", ["r1", "run.v2", "..hidden", "a_b-c", "0", "commit", "combo"])
def test_record_id_pattern_still_accepts_ordinary_ids(good_id: str) -> None:
    assert P.RunManifest(
        run_id=good_id, plan_ref=P.Ref(id="p1"), created_at="t", updated_at="t"
    ).run_id == good_id
    assert P.ArtifactManifest(
        artifact_id=good_id, producer_run_ref=P.Ref(id="r"), path="somewhere"
    ).artifact_id == good_id
