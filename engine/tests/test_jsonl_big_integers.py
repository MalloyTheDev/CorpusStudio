"""Integers outside orjson's exact range keep their exact value on the orjson path.

orjson returns an integer literal below -2**63 or above 2**64 - 1 as a rounded float, or rejects it
when it overflows a double. stdlib ``json`` returns the exact int. The orjson path now parses a line
holding such a literal with stdlib ``json``, so downstream code receives an int instead of a rounded
float.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from corpus_studio.importers import jsonl_importer
from corpus_studio.importers.jsonl_importer import iter_jsonl, read_jsonl, read_jsonl_bytes

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("orjson") is None, reason="orjson is not installed"
)

EXACT = [
    ('{"id": 18446744073709551616}', 18446744073709551616),
    ('{"id": -9223372036854775809}', -9223372036854775809),
    ('{"id": 123456789012345678901234567890}', 123456789012345678901234567890),
    ('{"id": ' + "9" * 400 + "}", int("9" * 400)),
]


def _rows(tmp_path: Path, line: str) -> list[Any]:
    path = tmp_path / "rows.jsonl"
    path.write_bytes((line + "\n").encode("utf-8"))
    lenient = list(iter_jsonl(path))
    assert len(lenient) == 1 and lenient[0].ok
    return [lenient[0].value, *read_jsonl(path), *read_jsonl_bytes(path.read_bytes())]


def _errors(tmp_path: Path, line: str) -> list[bool]:
    path = tmp_path / "rows.jsonl"
    path.write_bytes((line + "\n").encode("utf-8"))
    lenient = list(iter_jsonl(path))
    out = [lenient[0].error is not None]
    for reader in (lambda: list(read_jsonl(path)), lambda: list(read_jsonl_bytes(path.read_bytes()))):
        try:
            reader()
            out.append(False)
        except ValueError:
            out.append(True)
    return out


def test_orjson_path_is_active() -> None:
    assert jsonl_importer._HAVE_ORJSON


@pytest.mark.parametrize(("line", "expected"), EXACT)
def test_large_integers_are_exact_ints(tmp_path: Path, line: str, expected: int) -> None:
    for row in _rows(tmp_path, line):
        assert type(row["id"]) is int
        assert row["id"] == expected


def test_integers_inside_orjson_range_are_unchanged(tmp_path: Path) -> None:
    for line, expected in (
        ('{"id": 18446744073709551615}', 18446744073709551615),
        ('{"id": -9223372036854775808}', -9223372036854775808),
    ):
        for row in _rows(tmp_path, line):
            assert type(row["id"]) is int and row["id"] == expected


def test_large_integer_inside_a_string_stays_a_string(tmp_path: Path) -> None:
    for row in _rows(tmp_path, '{"id": "18446744073709551616"}'):
        assert row["id"] == "18446744073709551616"


def test_lines_without_a_wide_digit_run_skip_the_character_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    real_scan = jsonl_importer._has_integer_beyond_orjson_range

    def counting_scan(line: str) -> bool:
        calls.append(line)
        return real_scan(line)

    monkeypatch.setattr(jsonl_importer, "_has_integer_beyond_orjson_range", counting_scan)
    ordinary = '{"id": 922337203685477580, "x": 1.5, "t": "123456789012345678"}'
    assert jsonl_importer._loads(ordinary) == {
        "id": 922337203685477580,
        "x": 1.5,
        "t": "123456789012345678",
    }
    assert calls == []
    # A 19-digit run, even inside a string, reaches the full scan, which then keeps orjson's result.
    in_string = '{"t": "1234567890123456789012345"}'
    assert jsonl_importer._loads(in_string) == {"t": "1234567890123456789012345"}
    assert calls == [in_string]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('{"a": 1234567890123456789}', True),
        ('{"a": 123456789012345678}', False),
        ('{"a": "\\u00e9 1234567890123456789"}', True),
        ('{"a": 1.5, "b": 99999999, "c": 1e300}', False),
    ],
)
def test_wide_digit_run_prefilter(line: str, expected: bool) -> None:
    assert jsonl_importer._has_wide_digit_run(line) is expected


@pytest.mark.parametrize(
    "line",
    [
        '{"id": 18446744073709551616, "x": NaN}',
        '{"id": 18446744073709551616, "x": Infinity}',
        '{"id": 18446744073709551616, "x": -Infinity}',
        '{"id": 18446744073709551616, "x": 1e400}',
        '{"id": ' + "9" * 5000 + "}",
    ],
)
def test_fallback_lines_keep_rejecting_non_finite_and_over_limit_values(
    tmp_path: Path, line: str
) -> None:
    assert all(_errors(tmp_path, line))


SCANNER_CASES = [
    ('{"a": 1e+19}', False),
    ('{"a": -1.5e-300}', False),
    ('{"a": - }', False),
    ('{"a": -', False),
    ('{"a": "unterminated 99999999999999999999}', False),
    ('{"a": "x\\\\", "b": 18446744073709551616}', True),
    ('{"a": 18446744073709551615}', False),
    ('{"a": -9223372036854775809}', True),
    ('{"a": 1.8446744073709552e19}', False),
]


@pytest.mark.parametrize(("line", "expected"), SCANNER_CASES)
def test_large_integer_scanner(line: str, expected: bool) -> None:
    assert jsonl_importer._has_integer_beyond_orjson_range(line) is expected
