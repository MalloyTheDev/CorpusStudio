"""Every JSONL reader applies the same decoding rules (issue #878).

1. The lenient reader ``iter_jsonl`` decoded through the text-mode file iterator, so one invalid UTF-8
   byte raised ``UnicodeDecodeError`` outside its per-line handling: import-preview and validate
   crashed instead of reporting that one line.
2. ``read_existing_lines`` opened ``examples.jsonl`` as plain ``utf-8`` and kept a leading BOM on row 1,
   which the strict readers (``utf-8-sig``) tolerate; examples-list then reported row 1 as a parse
   error and examples-clean refused the whole dataset.
"""

from __future__ import annotations

import codecs
import json
from pathlib import Path

import pytest

from corpus_studio.importers.jsonl_importer import iter_jsonl, read_jsonl, read_jsonl_bytes
from corpus_studio.importers.jsonl_preview import preview_jsonl_import
from corpus_studio.storage.examples_writer import (
    examples_path,
    read_examples_page,
    read_existing_lines,
)
from corpus_studio.validators.basic_validator import validate_jsonl_file

BAD_BYTE_FILE = b'{"text": "good"}\n{"text": "bad \xff\xfe byte"}\n{"text": "good 2"}\n'


def _write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_invalid_utf8_line_is_reported_not_raised(tmp_path: Path) -> None:
    lines = list(iter_jsonl(_write(tmp_path / "s.jsonl", BAD_BYTE_FILE)))

    assert [line.line_number for line in lines] == [1, 2, 3]
    assert [line.ok for line in lines] == [True, False, True]
    assert lines[0].value == {"text": "good"}
    assert lines[2].value == {"text": "good 2"}
    bad = lines[1]
    assert bad.value is None
    assert bad.error is not None and bad.error.startswith("Invalid UTF-8: invalid start byte")
    # The undecodable bytes are shown as U+FFFD, so a preview can still display the line.
    assert "�" in bad.raw and bad.raw.startswith('{"text": "bad ')


def test_import_preview_counts_the_bad_line_as_one_rejected_row(tmp_path: Path) -> None:
    report = preview_jsonl_import(_write(tmp_path / "s.jsonl", BAD_BYTE_FILE), "raw_text")

    assert report.total_rows == 3
    assert report.accepted_rows == 2
    assert report.rejected_rows == 1
    assert [failure.row_number for failure in report.failed_rows] == [2]
    assert report.failed_rows[0].errors[0].message.startswith("Invalid UTF-8")
    assert report.valid is False


def test_validate_reports_the_bad_line_and_checks_the_rest(tmp_path: Path) -> None:
    report = validate_jsonl_file(_write(tmp_path / "s.jsonl", BAD_BYTE_FILE), "raw_text")

    assert report.checked_rows == 3
    assert report.valid is False
    assert [(issue.row_number, issue.message.split(":")[0]) for issue in report.errors] == [
        (2, "Invalid UTF-8")
    ]


def test_strict_reader_names_the_line_of_an_invalid_byte(tmp_path: Path) -> None:
    path = _write(tmp_path / "s.jsonl", BAD_BYTE_FILE)
    with pytest.raises(ValueError, match=r"^line 2: Invalid UTF-8"):
        list(read_jsonl(path))


def test_bom_is_tolerated_on_line_one_only(tmp_path: Path) -> None:
    content = codecs.BOM_UTF8 + b'{"text": "a"}\n' + codecs.BOM_UTF8 + b'{"text": "b"}\n'
    lines = list(iter_jsonl(_write(tmp_path / "bom.jsonl", content)))

    assert lines[0].value == {"text": "a"}
    # A BOM in the middle of a file is not an encoding marker; it stays a JSON error, as before.
    assert lines[1].ok is False and lines[1].error is not None
    assert lines[1].error.startswith("Invalid JSON")


@pytest.mark.parametrize(
    "content",
    [
        b'{"text": "a"}\n\n   \n{"text": "b"}\n',
        b'{"text": "a"}\r\n{"text": "b"}\r\n',
        b'{"text": "a"}\r{"text": "b"}\r',
        b'{"text": "a"}\n{"text": "b"}',
        codecs.BOM_UTF8 + b'{"text": "a"}\r\n{"text": "b"}',
        # U+2028 / U+2029 / U+0085 are legal raw characters inside a JSON string, not line breaks.
        '{"text": "a x"}\n{"text": "b y\u0085z"}\n'.encode(),
    ],
    ids=["blank-lines", "crlf", "cr", "no-final-newline", "bom-crlf", "unicode-separators"],
)
def test_line_splitting_and_numbering_match_the_bytes_reader(tmp_path: Path, content: bytes) -> None:
    path = _write(tmp_path / "rows.jsonl", content)
    lenient = list(iter_jsonl(path))

    assert all(line.ok for line in lenient)
    assert [line.value for line in lenient] == list(read_jsonl_bytes(content))
    assert list(read_jsonl(path)) == list(read_jsonl_bytes(content))
    assert all(line.raw.endswith("\n") or line is lenient[-1] for line in lenient)


def test_a_multibyte_character_is_not_split(tmp_path: Path) -> None:
    rows = [{"text": "中文 \U0001f600 café"}, {"text": "வணக்கம்"}]
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    assert [line.value for line in iter_jsonl(_write(tmp_path / "u.jsonl", content))] == rows


def _bom_project(tmp_path: Path) -> Path:
    (tmp_path / "project.json").write_text(
        json.dumps({"id": "p", "name": "P", "schema_id": "raw_text"}), encoding="utf-8"
    )
    examples_path(tmp_path).write_bytes(
        codecs.BOM_UTF8 + b'{"text": "a b c d e f"}\n{"text": "a b c d e f"}\n'
    )
    return tmp_path


def test_read_existing_lines_drops_a_leading_bom_like_the_strict_reader(tmp_path: Path) -> None:
    project = _bom_project(tmp_path)

    lines = read_existing_lines(project)
    assert lines == ['{"text": "a b c d e f"}', '{"text": "a b c d e f"}']
    assert [json.loads(line) for line in lines] == list(read_jsonl(examples_path(project)))


def test_examples_page_parses_row_one_of_a_bom_dataset(tmp_path: Path) -> None:
    total, rows = read_examples_page(_bom_project(tmp_path))

    assert total == 2
    assert [entry.get("parse_error") for entry in rows] == [None, None]
    assert rows[0] == {"row_number": 1, "example": {"text": "a b c d e f"}}
