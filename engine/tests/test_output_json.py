"""Linear-time JSON-span extraction shared by the eval scorers and the arena judge (issue #899)."""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable

import pytest

from corpus_studio.arena.judge import _extract_json, parse_judgment
from corpus_studio.evaluation.scorers import _extract_json_object, parse_eval_judgment
from corpus_studio.model_backends.output_json import widest_json_span

# The pattern every call site used before #899. Kept here only as the oracle for equivalence.
_OLD_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


def _old_span(text: str) -> str | None:
    match = _OLD_PATTERN.search(text)
    return match.group(0) if match else None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", None),
        ("no braces at all", None),
        ("{", None),
        ("}", None),
        ("} {", None),
        ("{}", "{}"),
        ('{"a": 1}', '{"a": 1}'),
        ('prose {"a": 1} more prose', '{"a": 1}'),
        ('{"a": 1} then {"b": 2}', '{"a": 1} then {"b": 2}'),
        ('} leading close {"a": 1}', '{"a": 1}'),
        ('{"a": "line\nbreak"}', '{"a": "line\nbreak"}'),
        ("{{{{", None),
        ("{{{{}", "{{{{}"),
    ],
)
def test_widest_json_span_cases(text: str, expected: str | None) -> None:
    assert widest_json_span(text) == expected
    assert widest_json_span(text) == _old_span(text)


def test_widest_json_span_matches_the_old_regex_on_random_text() -> None:
    rng = random.Random(899)
    alphabet = '{}"a: ,\n1'
    for _ in range(5000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        assert widest_json_span(text) == _old_span(text), repr(text)


# A 10 MB run of "{" with no closing brace was quadratic under the old regex (hours to days at this
# size). The bound is generous so a slow CI runner cannot flake; the old code would never meet it.
_BRACE_BOMB = "{" * (10 * 1024 * 1024)
_TIME_BUDGET_SECONDS = 2.0


def _elapsed(fn: Callable[[str], object], text: str) -> float:
    started = time.perf_counter()
    fn(text)
    return time.perf_counter() - started


def test_schema_conformance_extraction_is_linear_on_a_brace_bomb() -> None:
    assert _elapsed(_extract_json_object, _BRACE_BOMB) < _TIME_BUDGET_SECONDS
    assert _extract_json_object(_BRACE_BOMB) == (None, "no_json_object")


def test_judge_parsing_is_linear_on_a_brace_bomb() -> None:
    def _parse_or_reject(text: str) -> object:
        try:
            return parse_eval_judgment(text)
        except ValueError:
            return None

    assert _elapsed(_parse_or_reject, _BRACE_BOMB) < _TIME_BUDGET_SECONDS
    with pytest.raises(ValueError, match="judge_unparseable"):
        parse_eval_judgment(_BRACE_BOMB)


def test_arena_extraction_is_linear_on_a_brace_bomb() -> None:
    assert _elapsed(_extract_json, _BRACE_BOMB) < _TIME_BUDGET_SECONDS
    assert _extract_json(_BRACE_BOMB) is None
    judgment = parse_judgment("p1", {"m1": "a", "m2": "b"}, _BRACE_BOMB)
    assert judgment.parsed is False


def test_callers_keep_widest_span_semantics() -> None:
    fenced = 'Here you go:\n```json\n{"score": 87, "rationale": "close"}\n```\nThanks.'
    assert parse_eval_judgment(fenced).score == 87.0
    assert _extract_json_object(fenced) == ({"score": 87, "rationale": "close"}, "")
    assert _extract_json('verdict: {"winner": "m1", "scores": {"m1": 90}} done') == {
        "winner": "m1",
        "scores": {"m1": 90},
    }
    # Two objects: the widest span is present but invalid, so the documented reason is
    # json_parse_error. Before #899 a span equal to the whole text was misreported as no_json_object.
    reason = _extract_json_object('{"a": 1} and {"b": 2}')[1]
    assert reason.startswith("json_parse_error")
