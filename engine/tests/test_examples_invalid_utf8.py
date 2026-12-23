"""examples commands name the bad line instead of raising UnicodeDecodeError (issue #1005)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from typer.testing import CliRunner

from corpus_studio.cli import app

runner = CliRunner()

_BAD = b'{"instruction": "a", "input": "", "output": "b"}\n{"b": "\xff"}\n'


def _project(tmp_path: Path) -> Path:
    created = runner.invoke(
        app, ["new-project", "p", "P", "instruction", "--root", str(tmp_path)]
    )
    assert created.exit_code == 0, created.output
    project = tmp_path / "p"
    (project / "examples.jsonl").write_bytes(_BAD)
    return project


def _assert_clean_refusal(result, project: Path) -> None:
    assert result.exit_code == 1
    combined = result.output
    assert "Traceback" not in combined
    assert "line 2:" in combined
    assert "Invalid UTF-8" in combined
    assert (project / "examples.jsonl").read_bytes() == _BAD


def test_examples_list_reports_invalid_utf8(tmp_path: Path) -> None:
    project = _project(tmp_path)
    result = runner.invoke(app, ["examples-list", str(project), "--json"])
    _assert_clean_refusal(result, project)


def test_examples_clean_reports_invalid_utf8(tmp_path: Path) -> None:
    project = _project(tmp_path)
    result = runner.invoke(app, ["examples-clean", str(project), "--dedupe"])
    _assert_clean_refusal(result, project)


def test_examples_edit_reports_invalid_utf8(tmp_path: Path) -> None:
    project = _project(tmp_path)
    replacement = '{"instruction": "c", "input": "", "output": "d"}'
    result = runner.invoke(
        app, ["examples-edit", str(project), "--row", "1", "--to", replacement]
    )
    _assert_clean_refusal(result, project)


def test_examples_delete_reports_invalid_utf8(tmp_path: Path) -> None:
    project = _project(tmp_path)
    result = runner.invoke(app, ["examples-delete", str(project), "--row", "1"])
    _assert_clean_refusal(result, project)


_GOOD_ROW = {"instruction": "c", "input": "", "output": "d"}


def _project_with_bad_tail(tmp_path: Path) -> tuple[Path, bytes]:
    """A valid 4-row dataset followed by a fifth line that is not valid UTF-8."""
    created = runner.invoke(
        app, ["new-project", "p", "P", "instruction", "--root", str(tmp_path)]
    )
    assert created.exit_code == 0, created.output
    project = tmp_path / "p"
    rows = [{"instruction": f"i{n}", "input": "", "output": f"o{n}"} for n in range(4)]
    original = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8") + b'{"bad": "\xff"}\n'
    (project / "examples.jsonl").write_bytes(original)
    return project, original


@pytest.mark.parametrize("command", ["examples-append", "import-commit"])
def test_bad_existing_utf8_prevents_append(tmp_path: Path, command: str) -> None:
    # Ported from #1007 by mikeyerke.
    project, original = _project_with_bad_tail(tmp_path)
    path = project / "examples.jsonl"
    source = tmp_path / "staging.jsonl"
    source.write_text(json.dumps(_GOOD_ROW) + "\n", encoding="utf-8")

    result = runner.invoke(app, [command, str(project), "--from", str(source), "--json"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output
    assert "line 5: Invalid UTF-8" in result.stderr
    assert path.read_bytes() == original
