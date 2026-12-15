"""CLI regressions for issue #878: bad bytes and a BOM are handled the same way by every command.

The library-level coverage lives in test_jsonl_decoding.py; these pin the user-facing commands named in
the issue: import-preview and validate report an invalid-UTF-8 line instead of crashing, and
examples-list / examples-clean read a BOM-prefixed examples.jsonl like the strict readers do.
"""

from __future__ import annotations

import codecs
import json
from pathlib import Path

from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.storage.examples_writer import examples_path

runner = CliRunner()

BAD_BYTE_FILE = b'{"text": "good"}\n{"text": "bad \xff\xfe byte"}\n{"text": "good 2"}\n'
BOM_ROWS = codecs.BOM_UTF8 + b'{"text": "a b c d e f"}\n{"text": "a b c d e f"}\n'


def _bom_project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "project.json").write_text(
        json.dumps({"id": "p", "name": "P", "schema_id": "raw_text"}), encoding="utf-8"
    )
    examples_path(project).write_bytes(BOM_ROWS)
    return project


def test_import_preview_reports_an_invalid_utf8_line(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_bytes(BAD_BYTE_FILE)

    result = runner.invoke(app, ["import-preview", str(path), "raw_text"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["total_rows"] == 3
    assert report["accepted_rows"] == 2
    assert report["rejected_rows"] == 1
    assert report["failed_rows"][0]["row_number"] == 2
    assert report["failed_rows"][0]["errors"][0]["message"].startswith("Invalid UTF-8")


def test_validate_reports_an_invalid_utf8_line(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_bytes(BAD_BYTE_FILE)

    result = runner.invoke(app, ["validate", str(path), "raw_text"])

    # Invalid data is exit 1 with a report, not an uncaught traceback.
    assert result.exit_code == 1, result.output
    assert not isinstance(result.exception, UnicodeDecodeError)
    report = json.loads(result.stdout)
    assert report["checked_rows"] == 3
    assert [error["row_number"] for error in report["errors"]] == [2]


def test_examples_list_parses_row_one_of_a_bom_dataset(tmp_path: Path) -> None:
    project = _bom_project(tmp_path)

    result = runner.invoke(app, ["examples-list", str(project), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["total"] == 2
    assert [row.get("parse_error") for row in payload["rows"]] == [None, None]
    assert payload["rows"][0]["example"] == {"text": "a b c d e f"}


def test_examples_clean_accepts_a_bom_dataset_and_never_writes_a_bom(tmp_path: Path) -> None:
    project = _bom_project(tmp_path)

    preview = runner.invoke(app, ["examples-clean", str(project), "--dedupe", "--json"])
    assert preview.exit_code == 0, preview.output
    assert json.loads(preview.stdout)["removed_exact_duplicates"] == 1
    assert examples_path(project).read_bytes() == BOM_ROWS  # a preview changes nothing

    applied = runner.invoke(
        app, ["examples-clean", str(project), "--dedupe", "--in-place", "--json"]
    )
    assert applied.exit_code == 0, applied.output
    assert json.loads(applied.stdout)["kept_rows"] == 1
    assert examples_path(project).read_bytes() == b'{"text": "a b c d e f"}\n'
