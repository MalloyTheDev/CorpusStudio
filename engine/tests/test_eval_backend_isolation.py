"""One bad backend response must not abort eval-run (issue #892)."""

from __future__ import annotations

import io

import pytest

from corpus_studio.ai_assist.assistant import _extract_suggested_jsonl
from corpus_studio.arena.judge import judge_arena, parse_judgment
from corpus_studio.arena.models import ArenaPrompt, ArenaResponse, build_arena_report
from corpus_studio.evaluation.evaluator import (
    EvaluationDatasetExample,
    EvaluationRunConfig,
    run_evaluation,
)
from corpus_studio.model_backends.base import (
    BackendGenerateRequest,
    BackendGenerateResponse,
    ModelBackendConfig,
    read_bounded_json,
)
from corpus_studio.model_backends.ollama import OllamaBackend
from corpus_studio.model_backends.openai_compatible import OpenAICompatibleBackend
from corpus_studio.model_backends.retry import RetryPolicy


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _opener_for(body: bytes):
    return lambda request, timeout=None: _Resp(body)


def _examples(count: int = 3) -> list[EvaluationDatasetExample]:
    return [
        EvaluationDatasetExample(example_id=f"e{i}", prompt="p", expected_output="hello world")
        for i in range(count)
    ]


def _config() -> EvaluationRunConfig:
    return EvaluationRunConfig(dataset="d", model="m", schema_id="instruction")


_MALFORMED_OPENAI_BODIES = [
    b"[]",
    b'{"choices": [null]}',
    b'{"choices": "x"}',
    b'{"choices": [{"message": null}]}',
    b'{"choices":' + b"[" * 100000 + b"]" * 100000 + b"}",
]


@pytest.mark.parametrize("body", _MALFORMED_OPENAI_BODIES)
def test_malformed_openai_body_is_a_per_row_backend_error(body):
    backend = OpenAICompatibleBackend(
        ModelBackendConfig(provider_name="openai_compatible", base_url="http://h/v1", model_name="m"),
        opener=_opener_for(body),
        retry_policy=RetryPolicy.single(),
    )
    report = run_evaluation(_config(), _examples(), backend)
    assert report.examples_tested == 3
    assert report.unavailable_examples == 3
    assert all(row.notes == "backend_error" for row in report.results)
    assert all(row.error for row in report.results)


def test_one_malformed_row_does_not_block_later_measured_rows():
    bodies = [
        b'{"choices": [null]}',
        b'{"choices": [{"message": {"content": "hello world"}}]}',
        b'{"choices": [{"message": {"content": "hello world"}}]}',
    ]

    def opener(request, timeout=None):
        return _Resp(bodies.pop(0))

    backend = OpenAICompatibleBackend(
        ModelBackendConfig(provider_name="openai_compatible", base_url="http://h/v1", model_name="m"),
        opener=opener,
        retry_policy=RetryPolicy.single(),
    )
    report = run_evaluation(_config(), _examples(), backend)
    assert report.examples_tested == 3
    assert report.unavailable_examples == 1
    assert report.results[0].notes == "backend_error"
    assert "ValueError" in (report.results[0].error or "")
    assert report.results[1].notes != "backend_error"
    assert report.results[1].score > 0
    assert report.results[2].score > 0
    assert report.average_score == report.results[1].score


def test_stub_runtime_error_is_isolated_to_its_row():
    class Mixed:
        config = ModelBackendConfig(provider_name="in-process", base_url="", model_name="a")

        def __init__(self):
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("CUDA out of memory")
            return BackendGenerateResponse(text="hello world", model_name="a")

    report = run_evaluation(_config(), _examples(), Mixed())
    assert report.examples_tested == 3
    assert report.unavailable_examples == 1
    failed = report.results[1]
    assert failed.notes == "backend_error"
    assert failed.error is not None and "RuntimeError" in failed.error
    assert report.results[0].score > 0
    assert report.results[2].score > 0


def test_deeply_nested_backend_json_becomes_value_error():
    nested = b'{"n":' + b"[" * 100000 + b"]" * 100000 + b"}"
    with pytest.raises(ValueError, match="nesting too deep"):
        read_bounded_json(_Resp(nested))


def test_ollama_null_content_maps_to_empty_string():
    backend = OllamaBackend(
        ModelBackendConfig(provider_name="ollama", base_url="http://h", model_name="m"),
        opener=_opener_for(b'{"message": {"content": null}}'),
        retry_policy=RetryPolicy.single(),
    )
    response = backend.generate(
        BackendGenerateRequest(messages=[{"role": "user", "content": "p"}])
    )
    assert response.text == ""


def test_ollama_null_message_raises_value_error():
    backend = OllamaBackend(
        ModelBackendConfig(provider_name="ollama", base_url="http://h", model_name="m"),
        opener=_opener_for(b'{"message": null}'),
        retry_policy=RetryPolicy.single(),
    )
    with pytest.raises(ValueError, match="message object"):
        backend.generate(BackendGenerateRequest(messages=[{"role": "user", "content": "p"}]))


def test_arena_judge_survives_a_deeply_nested_reply():
    nested = '{"scores":' + "[" * 100000

    class NestedJudge:
        def generate(self, request):
            return BackendGenerateResponse(text=nested, model_name="j")

    report = build_arena_report(
        [ArenaPrompt(id="p1", prompt="hi")],
        ["A", "B"],
        [
            ArenaResponse(prompt_id="p1", model="A", text="hello"),
            ArenaResponse(prompt_id="p1", model="B", text="world"),
        ],
    )
    judged = judge_arena(report, NestedJudge(), "j")
    assert len(judged.judgments) == 1
    assert judged.judgments[0].parsed is False


def test_ai_assist_survives_deeply_nested_json():
    suggested, warnings = _extract_suggested_jsonl("[" * 100000)
    assert suggested == ""
    assert warnings


def test_openai_list_content_joins_text_parts_and_ignores_non_text():
    body = (
        b'{"choices":[{"message":{"content":['
        b'{"type":"text","text":"hello "},'
        b'{"type":"image_url","image_url":{"url":"http://x"}},'
        b'{"text":"world"}'
        b"]}}]}"
    )
    backend = OpenAICompatibleBackend(
        ModelBackendConfig(provider_name="openai_compatible", base_url="http://h/v1", model_name="m"),
        opener=_opener_for(body),
        retry_policy=RetryPolicy.single(),
    )
    response = backend.generate(BackendGenerateRequest(prompt="p"))
    assert response.text == "hello world"


def test_openai_empty_string_content_falls_back_to_choice_text():
    body = b'{"choices":[{"message":{"content":""},"text":"fallback answer"}]}'
    backend = OpenAICompatibleBackend(
        ModelBackendConfig(provider_name="openai_compatible", base_url="http://h/v1", model_name="m"),
        opener=_opener_for(body),
        retry_policy=RetryPolicy.single(),
    )
    response = backend.generate(BackendGenerateRequest(prompt="p"))
    assert response.text == "fallback answer"


def test_arena_parse_judgment_rejects_nonfinite_and_clamps_out_of_range():
    clamped = parse_judgment(
        "p",
        {"A": "x", "B": "y"},
        '{"scores": {"A": 1e9, "B": -50}, "winner": "B"}',
    )
    assert clamped.scores == {"A": 100.0, "B": 0.0}

    nonfinite = parse_judgment(
        "p",
        {"A": "x", "B": "y"},
        '{"scores": {"A": NaN, "B": 10}}',
    )
    assert "A" not in nonfinite.scores
    assert nonfinite.scores["B"] == 10.0
    assert nonfinite.winner != "A" or "A" not in nonfinite.scores


def test_named_arena_winner_is_kept_when_score_is_absent_or_unusable():
    candidates = {"A": "x", "B": "y"}
    cases = [
        '{"winner":"A"}',
        '{"scores":{},"winner":"A"}',
        '{"scores":{"A":"n/a"},"winner":"A"}',
        '{"scores":{"B":10},"winner":"A"}',
        '{"scores":{"A":true},"winner":"A"}',
    ]
    for payload in cases:
        judgment = parse_judgment("p", candidates, payload)
        assert judgment.winner == "A", payload


def test_arena_nan_winner_score_is_dropped_and_cannot_win():
    judgment = parse_judgment(
        "p",
        {"A": "x", "B": "y"},
        '{"scores": {"A": NaN, "B": 10}, "winner": "A"}',
    )
    assert "A" not in judgment.scores
    assert judgment.scores == {"B": 10.0}
    assert judgment.winner == "B"
