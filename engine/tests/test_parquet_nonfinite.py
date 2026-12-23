"""Parquet conversion refuses NaN / Infinity instead of writing invalid JSON (issue #872, Parquet part)."""

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from corpus_studio.importers.parquet_importer import convert_parquet_to_jsonl  # noqa: E402

runner = CliRunner()


def _write(path: Path, columns: dict) -> Path:
    pq.write_table(pa.table(columns), str(path))
    return path


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_float_column_is_refused_with_row_and_column(tmp_path: Path, bad: float):
    source = _write(tmp_path / "in.parquet", {"text": ["good", "bad"], "score": [0.5, bad]})
    out = tmp_path / "staging.jsonl"

    with pytest.raises(ValueError) as excinfo:
        convert_parquet_to_jsonl(source, out)

    message = str(excinfo.value)
    assert "row 2" in message
    assert "score" in message
    assert "non-finite" in message
    assert not out.exists()
    assert list(tmp_path.glob("staging.jsonl.*.tmp")) == []


def test_nan_inside_a_list_and_struct_is_named(tmp_path: Path):
    source = _write(
        tmp_path / "in.parquet",
        {
            "text": ["a"],
            "scores": [[1.0, math.nan]],
            "meta": [{"w": math.inf, "ok": 1.0}],
        },
    )

    with pytest.raises(ValueError) as excinfo:
        convert_parquet_to_jsonl(source, tmp_path / "out.jsonl")

    message = str(excinfo.value)
    assert "row 1" in message
    assert "scores[1]" in message
    assert "meta.w" in message


def test_existing_output_is_left_byte_identical(tmp_path: Path):
    source = _write(tmp_path / "in.parquet", {"score": [1.0, math.nan]})
    out = tmp_path / "staging.jsonl"
    out.write_bytes(b'{"previous": true}\n')

    with pytest.raises(ValueError):
        convert_parquet_to_jsonl(source, out)

    assert out.read_bytes() == b'{"previous": true}\n'


def test_finite_file_converts_as_before(tmp_path: Path):
    source = _write(tmp_path / "in.parquet", {"text": ["a", "b"], "score": [0.5, -2.0]})
    out = tmp_path / "out.jsonl"

    result = convert_parquet_to_jsonl(source, out)

    assert result.rows_converted == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"text": "a", "score": 0.5},
        {"text": "b", "score": -2.0},
    ]


def test_cli_import_convert_refuses_cleanly(tmp_path: Path):
    source = _write(tmp_path / "in.parquet", {"text": ["x"], "score": [math.inf]})
    out = tmp_path / "staging.jsonl"

    result = runner.invoke(app, ["import-convert", str(source), str(out)])

    assert result.exit_code == 1
    assert "Could not convert" in result.output
    assert "row 1" in result.output and "score" in result.output
    assert "Traceback" not in result.output
    assert not out.exists()
