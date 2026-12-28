"""Dataset edits, staging and quarantine must stay readable by the engine (#872)."""

import io
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.exporters.jsonl_exporter import write_jsonl
from corpus_studio.importers.hf_hub import fetch_rows_page
from corpus_studio.importers.jsonl_importer import read_jsonl
from corpus_studio.importers.jsonl_preview import preview_jsonl_import
from corpus_studio.schemas.base import DatasetSchema, SchemaField
from corpus_studio.storage.examples_writer import append_examples, write_examples
from corpus_studio.validators.basic_validator import validate_jsonl_row_against

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "project.json").write_text(
        '{"id":"p","name":"P","schema_id":"raw_text"}', encoding="utf-8"
    )
    (tmp_path / "examples.jsonl").write_bytes(b'{"text":"first"}\n')
    return tmp_path


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e400"])
@pytest.mark.parametrize("source", ["--to", "--from"])
def test_refuse_nonfinite_edit(project: Path, token: str, source: str):
    path = project / "examples.jsonl"
    before = path.read_bytes()
    row = '{"text":"next","extra":[' + token + "]}"
    if source == "--from":
        replacement = project / "row.json"
        replacement.write_text(row, encoding="utf-8")
        row = str(replacement)
    result = runner.invoke(app, ["examples-edit", str(project), "--row", "1", source, row])
    assert result.exit_code == 1 and "not valid JSON" in result.output
    assert path.read_bytes() == before
    assert not (project / "dataset_versions").exists()


def test_list_reports_bad_row_and_preserves_literal_text_and_large_ids(project: Path):
    (project / "examples.jsonl").write_bytes(
        b'{"text":"NaN","id":18446744073709551617}\n{"text":"bad","score":Infinity}\n'
    )
    result = runner.invoke(app, ["examples-list", str(project), "--json"])
    assert result.exit_code == 0
    good, bad = json.loads(result.stdout, parse_constant=pytest.fail)["rows"]
    assert good["example"] == {"text": "NaN", "id": 18446744073709551617}
    assert bad["row_number"] == 2 and bad["parse_error"] and "Infinity" in bad["raw_preview"]


@pytest.mark.parametrize("writer", [append_examples, write_examples])
def test_writer_refuses_nonfinite_before_replacing(project: Path, writer):
    path = project / "examples.jsonl"
    before = path.read_bytes()
    with pytest.raises(ValueError):
        writer(project, [{"text": "ok"}, {"score": [float("nan")]}])
    assert path.read_bytes() == before


def test_staging_writer_rejects_nonfinite_without_partial_output(tmp_path: Path):
    dest = tmp_path / "out.jsonl"
    dest.write_bytes(b'{"text":"old"}\n')
    with pytest.raises(ValueError):
        write_jsonl(iter([{"text": "ok"}, {"score": float("-inf")}]), dest)
    assert dest.read_bytes() == b'{"text":"old"}\n'


def test_hub_refuses_nonfinite_response_before_mapping():
    def opener(request, timeout):
        return io.BytesIO(b'{"rows":[{"row":{"nested":[1e400]}}]}')

    with pytest.raises(ValueError):
        fetch_rows_page("org/data", "default", "train", 0, 1, opener=opener)


def test_float_field_requires_finite_numbers_but_preserves_large_ints():
    schema = DatasetSchema(
        id="scores",
        name="Scores",
        version="1",
        fields=[SchemaField(name="score", type="float", minimum=0)],
    )
    for value in (float("nan"), float("inf"), float("-inf")):
        assert validate_jsonl_row_against({"score": value}, schema)
    assert not validate_jsonl_row_against({"score": 10**400}, schema)


def test_commit_quarantines_malformed_lines_with_preview_line_numbers(project: Path):
    src = project / "staging.jsonl"
    src.write_bytes(
        b'{"text":"good"}\r\n\n  {"text":"bad","score":NaN}  \n'
        b'{"text":"\xff"}\n[]\n{"text":"last"}\n'
    )
    preview = preview_jsonl_import(src, "raw_text")
    result = runner.invoke(
        app, ["import-commit", str(project), "--from", str(src), "--quarantine", "--json"]
    )
    assert result.exit_code == 0, result.output
    commit = json.loads(result.stdout)
    assert commit["committed"] == preview.accepted_rows == 2
    assert commit["rejected"] == preview.rejected_rows == 3
    assert [r["text"] for r in read_jsonl(project / "examples.jsonl")] == ["first", "good", "last"]
    bad = list(read_jsonl(Path(commit["quarantine_path"])))
    assert [r["row_number"] for r in bad] == [3, 4, 5]
    assert [r["issues"][0] for r in bad] == [f.errors[0].message for f in preview.failed_rows]
    assert bad[0]["raw"] == '  {"text":"bad","score":NaN}  '
    assert bad[1]["raw"] == '{"text":"\ufffd"}'
    assert bad[2]["row"] == []


def test_no_valid_lines_can_still_be_quarantined(project: Path):
    src = project / "bad.jsonl"
    src.write_bytes(b'{"text":1e400}')
    original = (project / "examples.jsonl").read_bytes()
    result = runner.invoke(
        app, ["import-commit", str(project), "--from", str(src), "--quarantine", "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["committed"] == 0 and payload["version_id"] is None
    assert (project / "examples.jsonl").read_bytes() == original
    assert list(read_jsonl(Path(payload["quarantine_path"])))[0]["raw"] == '{"text":1e400}'


def test_export_keeps_strings_and_deterministic_key_order(tmp_path: Path):
    dest = tmp_path / "out.jsonl"
    dest.write_bytes(b"old")
    write_jsonl([{"text": "Infinity", "score": 1.25}], dest)
    assert dest.read_bytes() == b'{"score": 1.25, "text": "Infinity"}\n'
