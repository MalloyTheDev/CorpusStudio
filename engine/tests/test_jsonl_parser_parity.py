"""The orjson and stdlib JSONL paths agree on non-finite numbers.

orjson is an optional accelerator (the `fast` extra). Before this, the two parsers disagreed:
orjson rejects the bare ``NaN``, ``Infinity`` and ``-Infinity`` tokens, while stdlib ``json`` accepts
them and turns an overflowing literal such as ``1e400`` into ``inf``; and orjson returns an integer
outside its exact 64-bit range as a rounded float, or rejects it, while stdlib ``json`` returns the
exact int. Each path is forced here through the module-level ``_orjson`` choice, so both are checked
whichever parser happens to be installed.

This PR makes the two paths agree on non-finite numbers. The large-integer difference is a known
difference here and is pinned below as such; a follow-up PR fixes it.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from corpus_studio.importers import jsonl_importer
from corpus_studio.importers.jsonl_importer import iter_jsonl, read_jsonl, read_jsonl_bytes

HAS_ORJSON = importlib.util.find_spec("orjson") is not None


def _force(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    if path == "orjson":
        if not HAS_ORJSON:  # pragma: no cover - only when the optional accelerator is absent
            pytest.skip("orjson is not installed")
        monkeypatch.setattr(jsonl_importer, "_orjson", importlib.import_module("orjson"))
    else:
        monkeypatch.setattr(jsonl_importer, "_orjson", None)


def _outcome(call: Any) -> tuple[str, Any]:
    try:
        return ("ok", call())
    except ValueError as exc:
        return ("error", str(exc).split(":", 2)[:2])


def _read_all(tmp_path: Path, line: str) -> dict[str, tuple[str, Any]]:
    path = tmp_path / "rows.jsonl"
    path.write_bytes((line + "\n").encode("utf-8"))
    lenient = list(iter_jsonl(path))
    assert len(lenient) == 1
    results: dict[str, tuple[str, Any]] = {}
    if lenient[0].error is None:
        results["iter_jsonl"] = ("ok", lenient[0].value)
    else:
        assert lenient[0].error.startswith("Invalid JSON: ")
        results["iter_jsonl"] = ("error", None)
    results["read_jsonl"] = _outcome(lambda: list(read_jsonl(path)))
    results["read_jsonl_bytes"] = _outcome(lambda: list(read_jsonl_bytes(path.read_bytes())))
    return results


def _both_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str
) -> Iterator[tuple[str, dict[str, tuple[str, Any]]]]:
    for path in ("orjson", "stdlib"):
        _force(monkeypatch, path)
        yield path, _read_all(tmp_path, line)


REJECTED = [
    '{"a": NaN}',
    '{"a": Infinity}',
    '{"a": -Infinity}',
    '{"a": [1, {"b": NaN}]}',
    '{"a": 1e400}',
    '{"a": -1e400}',
    '{"a": [{"b": [1e309]}]}',
]

UNCHANGED = [
    ('{"a": 18446744073709551615}', {"a": 18446744073709551615}),
    ('{"a": -9223372036854775808}', {"a": -9223372036854775808}),
    ('{"a": 9223372036854775807}', {"a": 9223372036854775807}),
    ('{"a": "NaN Infinity 18446744073709551616"}', {"a": "NaN Infinity 18446744073709551616"}),
    ('{"a": "quote \\" 99999999999999999999"}', {'a': 'quote " 99999999999999999999'}),
    ('{"a": 1.5, "b": "x", "c": [true, null, -0.0]}', {"a": 1.5, "b": "x", "c": [True, None, -0.0]}),
]


def _same(a: Any, b: Any) -> bool:
    """Equality that also compares types, so a float never passes for the int it was rounded from."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def test_forced_paths_really_use_different_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    _force(monkeypatch, "stdlib")
    assert jsonl_importer._orjson is None
    # A lone surrogate escape is accepted by stdlib json and rejected by orjson (a divergence this
    # change does not normalize), so it shows which parser ran.
    line = '{"a": "\\ud800"}'
    stdlib_result = _outcome(lambda: jsonl_importer._loads(line))
    assert stdlib_result[0] == "ok"
    if HAS_ORJSON:
        _force(monkeypatch, "orjson")
        assert jsonl_importer._orjson is not None
        assert _outcome(lambda: jsonl_importer._loads(line))[0] == "error"


@pytest.mark.parametrize("line", REJECTED)
def test_non_finite_numbers_are_rejected_on_both_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str
) -> None:
    for path, results in _both_paths(monkeypatch, tmp_path, line):
        for reader, (status, _) in results.items():
            assert status == "error", f"{path} {reader} accepted {line}"


def _row_value(reader: str, value: Any) -> Any:
    row = value if reader == "iter_jsonl" else value[0]
    return row["a"][0] if isinstance(row["a"], list) else row["a"]


# KNOWN DIFFERENCE, left as it is on main: integers outside orjson's exact range. The stdlib path
# returns the exact int. The orjson path returns a rounded float, or rejects the line when the
# integer overflows a double. A follow-up PR fixes this so the orjson path also returns the exact
# int. Until then these tests pin today's behavior on each path, so the difference stays visible.
KNOWN_BIG_INTEGER_DIFFERENCE = [
    # line, exact int from the stdlib path, rounded float from the orjson path
    ('{"a": 18446744073709551616}', 18446744073709551616, 1.8446744073709552e19),
    ('{"a": -9223372036854775809}', -9223372036854775809, -9.223372036854776e18),
    ('{"a": 123456789012345678901234567890}', 123456789012345678901234567890, 1.2345678901234568e29),
]


@pytest.mark.parametrize(("line", "exact", "rounded"), KNOWN_BIG_INTEGER_DIFFERENCE)
def test_known_difference_large_integers_exact_on_stdlib_rounded_on_orjson(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str, exact: int, rounded: float
) -> None:
    _force(monkeypatch, "stdlib")
    for reader, (status, value) in _read_all(tmp_path, line).items():
        assert status == "ok", f"stdlib {reader}"
        got = _row_value(reader, value)
        assert isinstance(got, int) and got == exact, f"stdlib {reader}: {got!r}"
    if not HAS_ORJSON:  # pragma: no cover - only when the optional accelerator is absent
        pytest.skip("orjson is not installed")
    _force(monkeypatch, "orjson")
    for reader, (status, value) in _read_all(tmp_path, line).items():
        assert status == "ok", f"orjson {reader}"
        got = _row_value(reader, value)
        assert isinstance(got, float) and got == rounded, f"orjson {reader}: {got!r}"


def test_known_difference_integer_too_large_for_a_double_rejected_only_on_orjson(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Same known difference as above, for an integer that overflows a double. A follow-up PR fixes it.
    line = '{"a": [' + "9" * 400 + ']}'
    _force(monkeypatch, "stdlib")
    for reader, (status, value) in _read_all(tmp_path, line).items():
        assert status == "ok", f"stdlib {reader}"
        assert _row_value(reader, value) == int("9" * 400)
    if not HAS_ORJSON:  # pragma: no cover - only when the optional accelerator is absent
        pytest.skip("orjson is not installed")
    _force(monkeypatch, "orjson")
    for reader, (status, _) in _read_all(tmp_path, line).items():
        assert status == "error", f"orjson {reader}"


def test_integer_beyond_the_stdlib_digit_limit_is_an_error_on_both_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    line = '{"a": ' + "9" * 5000 + "}"
    for path, results in _both_paths(monkeypatch, tmp_path, line):
        for reader, (status, _) in results.items():
            assert status == "error", f"{path} {reader}"


@pytest.mark.parametrize(("line", "expected"), UNCHANGED)
def test_ordinary_rows_parse_identically_on_both_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str, expected: dict[str, Any]
) -> None:
    for path, results in _both_paths(monkeypatch, tmp_path, line):
        for reader, (status, value) in results.items():
            assert status == "ok", f"{path} {reader}"
            row = value if reader == "iter_jsonl" else value[0]
            assert _same(row, expected), f"{path} {reader}: {row!r}"


def test_both_paths_give_the_same_result_for_every_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not HAS_ORJSON:  # pragma: no cover - only when the optional accelerator is absent
        pytest.skip("orjson is not installed")
    # Large integers are excluded here: they are a known difference, pinned by the tests above.
    lines = REJECTED + [line for line, _ in UNCHANGED]
    lines += ['{"a": ', "[1, 2]", '{"a": 01}', '{"a": 1} trailing']
    for line in lines:
        outcomes = {}
        for path in ("orjson", "stdlib"):
            _force(monkeypatch, path)
            outcomes[path] = _read_all(tmp_path, line)
        for reader in outcomes["orjson"]:
            a_status, a_value = outcomes["orjson"][reader]
            b_status, b_value = outcomes["stdlib"][reader]
            assert a_status == b_status, f"{reader} differs on {line[:60]!r}"
            if a_status == "ok":
                assert _same(a_value, b_value), f"{reader} differs on {line[:60]!r}"


def test_stdlib_path_still_reports_malformed_json_as_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _force(monkeypatch, "stdlib")
    results = _read_all(tmp_path, '{"a": ')
    assert all(status == "error" for status, _ in results.values())
    with pytest.raises(json.JSONDecodeError):
        jsonl_importer._loads('{"a": ')
