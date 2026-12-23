"""Output guards for the staging/deliverable writers (#873).

``import-convert`` and ``preference-export`` write an arbitrary output path. They must
never change a project's ``examples.jsonl``, whatever spelling or link the output path
uses: only the sanctioned single-writer commands may do that, under the writer lock,
with schema validation and an undo version.
"""

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.storage.examples_writer import single_writer_lock

runner = CliRunner()

COMMITTED = '{"text": "committed row one"}\n{"text": "committed row two"}\n'
PREF_COMMITTED = '{"prompt": "p", "chosen": "good answer here", "rejected": "bad"}\n'


def _project(tmp_path: Path, schema_id: str = "raw_text", rows: str = COMMITTED) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "project.json").write_text(
        json.dumps({"id": "p", "name": "P", "schema_id": schema_id}), encoding="utf-8"
    )
    (project / "examples.jsonl").write_text(rows, encoding="utf-8")
    return project


def _csv(tmp_path: Path) -> Path:
    src = tmp_path / "new.csv"
    src.write_text("text\nreplacement\n", encoding="utf-8")
    return src


def _pref(tmp_path: Path) -> Path:
    src = tmp_path / "pref.jsonl"
    src.write_text(PREF_COMMITTED, encoding="utf-8")
    return src


def _convert(src: Path, out: Path):
    return runner.invoke(app, ["import-convert", str(src), str(out)])


def _preference_export(src: Path, out: Path):
    return runner.invoke(
        app, ["preference-export", str(src), "--output-path", str(out), "--format", "kto"]
    )


def _snapshot(project: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(project.iterdir()) if p.is_file()}


# --- import-convert -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["examples.jsonl", "Examples.jsonl", "EXAMPLES.JSONL"])
def test_import_convert_refuses_examples_jsonl_any_case(tmp_path: Path, name: str):
    project = _project(tmp_path)
    target = project / name
    if name != "examples.jsonl":
        target.write_text(COMMITTED, encoding="utf-8")
    before = _snapshot(project)

    result = _convert(_csv(tmp_path), target)

    assert result.exit_code != 0, result.output
    assert "examples.jsonl" in result.output
    assert _snapshot(project) == before


def test_import_convert_refuses_while_another_writer_holds_the_lock(tmp_path: Path):
    pytest.importorskip("fcntl")
    project = _project(tmp_path)
    before = (project / "examples.jsonl").read_bytes()

    with single_writer_lock(project):
        result = _convert(_csv(tmp_path), project / "examples.jsonl")

    assert result.exit_code != 0, result.output
    assert (project / "examples.jsonl").read_bytes() == before


@pytest.mark.requires_symlinks
def test_import_convert_refuses_symlink_to_examples_jsonl(tmp_path: Path):
    project = _project(tmp_path)
    link = tmp_path / "out.jsonl"
    link.symlink_to(project / "examples.jsonl")

    result = _convert(_csv(tmp_path), link)

    assert result.exit_code != 0, result.output
    assert link.is_symlink()
    assert (project / "examples.jsonl").read_text(encoding="utf-8") == COMMITTED


@pytest.mark.requires_symlinks
def test_import_convert_refuses_dangling_symlink_to_examples_jsonl(tmp_path: Path):
    project = _project(tmp_path)
    (project / "examples.jsonl").unlink()
    link = tmp_path / "staging.jsonl"
    link.symlink_to(project / "examples.jsonl")

    result = _convert(_csv(tmp_path), link)

    assert result.exit_code != 0, result.output
    assert not (project / "examples.jsonl").exists()


def test_import_convert_hard_link_elsewhere_leaves_dataset_unchanged(tmp_path: Path):
    # An alias outside the project cannot be tied back to it by name; the atomic
    # replace swaps the alias directory entry only, so the dataset inode is untouched.
    project = _project(tmp_path)
    alias = tmp_path / "alias.jsonl"
    os.link(project / "examples.jsonl", alias)

    _convert(_csv(tmp_path), alias)

    assert (project / "examples.jsonl").read_text(encoding="utf-8") == COMMITTED


def test_import_convert_refuses_hard_link_beside_examples_jsonl(tmp_path: Path):
    project = _project(tmp_path)
    alias = project / "alias.jsonl"
    os.link(project / "examples.jsonl", alias)

    result = _convert(_csv(tmp_path), alias)

    assert result.exit_code != 0, result.output
    assert (project / "examples.jsonl").read_text(encoding="utf-8") == COMMITTED


def test_import_convert_still_writes_a_staging_file(tmp_path: Path):
    out = tmp_path / "staging.jsonl"
    result = _convert(_csv(tmp_path), out)
    assert result.exit_code == 0, result.output
    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == [
        {"text": "replacement"}
    ]


@pytest.mark.requires_symlinks
def test_import_convert_still_replaces_an_unrelated_symlink(tmp_path: Path):
    real = tmp_path / "real.jsonl"
    real.write_text('{"text": "old"}\n', encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)

    result = _convert(_csv(tmp_path), link)

    assert result.exit_code == 0, result.output
    assert not link.is_symlink()
    assert real.read_text(encoding="utf-8") == '{"text": "old"}\n'


# --- preference-export ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["examples.jsonl", "Examples.jsonl"])
def test_preference_export_refuses_examples_jsonl_any_case(tmp_path: Path, name: str):
    project = _project(tmp_path, "preference", PREF_COMMITTED)
    target = project / name
    if name != "examples.jsonl":
        target.write_text(PREF_COMMITTED, encoding="utf-8")
    before = _snapshot(project)

    result = _preference_export(_pref(tmp_path), target)

    assert result.exit_code != 0, result.output
    assert "examples.jsonl" in result.output
    assert _snapshot(project) == before


def test_preference_export_refuses_while_another_writer_holds_the_lock(tmp_path: Path):
    pytest.importorskip("fcntl")
    project = _project(tmp_path, "preference", PREF_COMMITTED)

    with single_writer_lock(project):
        result = _preference_export(_pref(tmp_path), project / "examples.jsonl")

    assert result.exit_code != 0, result.output
    assert (project / "examples.jsonl").read_text(encoding="utf-8") == PREF_COMMITTED


@pytest.mark.requires_symlinks
def test_preference_export_refuses_symlink_to_examples_jsonl(tmp_path: Path):
    project = _project(tmp_path, "preference", PREF_COMMITTED)
    link = tmp_path / "deliverable.jsonl"
    link.symlink_to(project / "examples.jsonl")

    result = _preference_export(_pref(tmp_path), link)

    assert result.exit_code != 0, result.output
    assert link.is_symlink()
    assert (project / "examples.jsonl").read_text(encoding="utf-8") == PREF_COMMITTED


def test_preference_export_hard_link_elsewhere_leaves_dataset_unchanged(tmp_path: Path):
    project = _project(tmp_path, "preference", PREF_COMMITTED)
    alias = tmp_path / "alias.jsonl"
    os.link(project / "examples.jsonl", alias)

    _preference_export(_pref(tmp_path), alias)

    assert (project / "examples.jsonl").read_text(encoding="utf-8") == PREF_COMMITTED


def test_preference_export_refuses_hard_link_beside_examples_jsonl(tmp_path: Path):
    project = _project(tmp_path, "preference", PREF_COMMITTED)
    alias = project / "alias.jsonl"
    os.link(project / "examples.jsonl", alias)

    result = _preference_export(_pref(tmp_path), alias)

    assert result.exit_code != 0, result.output
    assert (project / "examples.jsonl").read_text(encoding="utf-8") == PREF_COMMITTED


def test_preference_export_still_writes_a_deliverable(tmp_path: Path):
    out = tmp_path / "kto.jsonl"
    result = _preference_export(_pref(tmp_path), out)
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert {row["label"] for row in rows} == {True, False}


@pytest.mark.requires_symlinks
def test_preference_export_still_writes_through_an_unrelated_symlink(tmp_path: Path):
    real = tmp_path / "real.jsonl"
    real.write_text("", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)

    result = _preference_export(_pref(tmp_path), link)

    assert result.exit_code == 0, result.output
    assert link.is_symlink()
    assert len(real.read_text(encoding="utf-8").splitlines()) == 2
