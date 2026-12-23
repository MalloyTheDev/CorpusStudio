"""Row validation loads the builtin schema once per call, not once per row (issue #881, two call sites)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import corpus_studio.validators.basic_validator as bv
from corpus_studio.importers.jsonl_preview import preview_jsonl_import


@pytest.fixture
def load_counter(monkeypatch):
    calls: list[str] = []
    real = bv.load_builtin_schema

    def spy(schema_id: str):
        calls.append(schema_id)
        return real(schema_id)

    monkeypatch.setattr(bv, "load_builtin_schema", spy)
    return calls


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def _valid_rows(count: int) -> list[str]:
    return [json.dumps({"instruction": f"do x {i}", "output": "y"}) for i in range(count)]


def test_validate_jsonl_file_loads_the_schema_once(tmp_path: Path, load_counter):
    path = _write(tmp_path / "r.jsonl", _valid_rows(200))

    report = bv.validate_jsonl_file(path, "instruction")

    assert report.valid and report.checked_rows == 200
    assert load_counter == ["instruction"]


def test_preview_loads_the_schema_once(tmp_path: Path, load_counter):
    path = _write(tmp_path / "r.jsonl", _valid_rows(200))

    report = preview_jsonl_import(path, "instruction")

    assert report.accepted_rows == 200
    assert load_counter == ["instruction"]


MIXED = [
    json.dumps({"instruction": "ok", "output": "fine"}),
    json.dumps({"instruction": "", "output": "empty instruction"}),
    "not json at all",
    json.dumps(["a", "list", "row"]),
    json.dumps({"output": "missing instruction"}),
    json.dumps({"instruction": 5, "output": "wrong type"}),
    json.dumps({"instruction": "ok again", "output": "fine"}),
]


def _per_row_issues(path: Path, schema_id: str) -> list[tuple]:
    from corpus_studio.importers.jsonl_importer import iter_jsonl

    expected = []
    for parsed in iter_jsonl(path):
        if parsed.error is not None:
            expected.append((parsed.line_number, parsed.error, None))
            continue
        for issue in bv.validate_jsonl_row(parsed.value, schema_id, parsed.line_number):
            expected.append((issue.row_number, issue.message, issue.field))
    return expected


def test_validate_jsonl_file_matches_per_row_results(tmp_path: Path):
    path = _write(tmp_path / "m.jsonl", MIXED)

    report = bv.validate_jsonl_file(path, "instruction")

    got = [(issue.row_number, issue.message, issue.field) for issue in report.errors]
    assert got == _per_row_issues(path, "instruction")
    assert report.checked_rows == len(MIXED)
    assert not report.valid


def test_preview_matches_per_row_results(tmp_path: Path):
    path = _write(tmp_path / "m.jsonl", MIXED)

    report = preview_jsonl_import(path, "instruction")

    got = [
        (issue.row_number, issue.message, issue.field)
        for failure in report.failed_rows
        for issue in failure.errors
    ]
    assert got == _per_row_issues(path, "instruction")
    assert report.accepted_rows == 2 and report.rejected_rows == len(MIXED) - 2


def test_unknown_schema_without_object_rows_behaves_as_before(tmp_path: Path, load_counter):
    empty = _write(tmp_path / "e.jsonl", [])
    junk = _write(tmp_path / "j.jsonl", ["not json", json.dumps([1, 2])])

    assert bv.validate_jsonl_file(empty, "no-such-schema").valid
    assert not bv.validate_jsonl_file(junk, "no-such-schema").valid
    assert preview_jsonl_import(junk, "no-such-schema").rejected_rows == 2
    assert load_counter == []


def test_unknown_schema_with_rows_still_raises(tmp_path: Path):
    path = _write(tmp_path / "r.jsonl", _valid_rows(3))

    with pytest.raises(ValueError, match="Unknown schema"):
        bv.validate_jsonl_file(path, "no-such-schema")
    with pytest.raises(ValueError, match="Unknown schema"):
        preview_jsonl_import(path, "no-such-schema")
