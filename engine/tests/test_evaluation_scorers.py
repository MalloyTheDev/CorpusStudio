import pytest

from corpus_studio.evaluation.evaluator import (
    EvaluationRunConfig,
    extract_evaluation_examples,
    run_evaluation,
)
from corpus_studio.evaluation.scorers import (
    KeywordOverlapScorer,
    LlmJudgeScorer,
    ScoreResult,
    build_eval_judge_prompt,
    parse_eval_judgment,
)
from corpus_studio.evaluation.scoring import score_text_overlap
from corpus_studio.model_backends.base import BackendGenerateResponse
from corpus_studio.providers.policy import (
    ProviderPolicy,
    ProviderPolicyError,
    ProviderRole,
)


class FakeJudgeBackend:
    """Records requests and returns a canned judge response."""

    def __init__(self, text: str):
        self.text = text
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return BackendGenerateResponse(text=self.text, model_name="fake-judge")


def _evaluator_policy(can: bool) -> ProviderPolicy:
    return ProviderPolicy(
        provider_id="test",
        allowed_roles=[ProviderRole.EVALUATOR] if can else [],
    )


# ---- keyword-overlap scorer --------------------------------------------------


def test_keyword_overlap_scorer_matches_helper_and_labels_metric():
    scorer = KeywordOverlapScorer()
    assert scorer.metric == "keyword_overlap"
    result = scorer.score("prompt", "a function calls itself", "a function calls itself now")
    assert result.score == score_text_overlap("a function calls itself", "a function calls itself now")
    assert result.rationale is None


# ---- judge prompt + parsing --------------------------------------------------


def test_build_eval_judge_prompt_is_hardened_and_carries_fields():
    prompt = build_eval_judge_prompt("PROMPT_X", "REFERENCE_Y", "ANSWER_Z")
    assert "untrusted" in prompt
    assert "PROMPT_X" in prompt and "REFERENCE_Y" in prompt and "ANSWER_Z" in prompt
    assert "ONLY JSON" in prompt


@pytest.mark.parametrize(
    "text,expected_score",
    [
        ('{"score": 82, "rationale": "close paraphrase"}', 82.0),
        ("noise {\"score\": 150} noise", 100.0),   # clamped high
        ('{"score": -5}', 0.0),                      # clamped low
    ],
)
def test_parse_eval_judgment_clamps_valid_scores(text, expected_score):
    assert parse_eval_judgment(text).score == expected_score


@pytest.mark.parametrize(
    "text",
    [
        "the model did fine",           # prose, no JSON
        '{"rationale": "no score key"}',  # JSON without a numeric score
        '{"score": "high"}',              # non-numeric score
        '{"score": NaN, "rationale": "x"}',
        '{"score": Infinity, "rationale": "x"}',
        '{"score": -Infinity, "rationale": "x"}',
    ],
)
def test_parse_eval_judgment_rejects_replies_without_a_finite_score(text):
    with pytest.raises(ValueError, match="judge_unparseable"):
        parse_eval_judgment(text)


def test_parse_eval_judgment_still_clamps_finite_out_of_range_scores():
    assert parse_eval_judgment('{"score": 150}').score == 100.0
    assert parse_eval_judgment('{"score": -5}').score == 0.0


# ---- LLM judge scorer + policy ----------------------------------------------


def test_llm_judge_scorer_scores_and_keeps_rationale():
    backend = FakeJudgeBackend('{"score": 91, "rationale": "correct and complete"}')
    scorer = LlmJudgeScorer(backend, "judge-model", policy=_evaluator_policy(True))
    assert scorer.metric == "llm_judge"
    result = scorer.score("Explain X.", "X is Y.", "X means Y.")
    assert result.score == 91.0
    assert result.rationale == "correct and complete"
    assert backend.requests, "the judge backend should have been called"


def test_llm_judge_scorer_refuses_non_evaluator_provider():
    backend = FakeJudgeBackend('{"score": 91}')
    with pytest.raises(ProviderPolicyError):
        LlmJudgeScorer(backend, "judge-model", policy=_evaluator_policy(False))


def test_llm_judge_scorer_fails_closed_without_a_policy():
    # A judge with no resolved policy must be rejected, not silently allowed to run an
    # un-vetted model (previously a None policy skipped the authorization check).
    backend = FakeJudgeBackend('{"score": 91}')
    with pytest.raises(ProviderPolicyError):
        LlmJudgeScorer(backend, "judge-model", policy=None)


class _FlakyScorer:
    """A scorer that raises a backend-style error on the Nth call (1-indexed)."""

    metric = "flaky"

    def __init__(self, raise_on_call: int):
        self._raise_on_call = raise_on_call
        self._calls = 0

    def score(self, prompt: str, expected: str, actual: str):
        self._calls += 1
        if self._calls == self._raise_on_call:
            raise OSError("judge backend outage")
        return ScoreResult(score=100.0)


def test_run_evaluation_isolates_a_scorer_failure_to_one_row():
    # One failing judge call must degrade THAT row (score 0, scorer_error) and let the run
    # finish, not abort the whole evaluation.
    rows = [
        {"instruction": "A.", "input": "", "output": "a"},
        {"instruction": "B.", "input": "", "output": "b"},
        {"instruction": "C.", "input": "", "output": "c"},
    ]
    examples = extract_evaluation_examples(rows, "instruction")
    report = run_evaluation(
        EvaluationRunConfig(dataset="d", model="fake-local", schema_id="instruction", score_threshold=70.0),
        examples,
        FakeModelBackend(),
        scorer=_FlakyScorer(raise_on_call=2),
    )
    assert report.examples_tested == 3  # the run completed over all rows
    results = report.results
    assert results[0].score == 100.0 and results[0].passed
    assert results[1].score == 0.0 and not results[1].passed
    assert results[1].notes == "scorer_error"
    assert results[1].model_output == "X means Y."  # the model output is preserved
    assert results[2].score == 100.0 and results[2].passed  # the run kept going


# ---- run_evaluation wiring ---------------------------------------------------


class FakeModelBackend:
    def generate(self, request):
        return BackendGenerateResponse(text="X means Y.", model_name="fake-local")


def test_prose_judge_reply_is_unavailable_and_does_not_change_the_average():
    rows = [
        {"instruction": "A.", "input": "", "output": "a"},
        {"instruction": "B.", "input": "", "output": "b"},
    ]
    examples = extract_evaluation_examples(rows, "instruction")

    class MixedJudge:
        def __init__(self):
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                return BackendGenerateResponse(
                    text='{"score": 80, "rationale": "ok"}', model_name="judge"
                )
            return BackendGenerateResponse(text="I think it is good", model_name="judge")

    report = run_evaluation(
        EvaluationRunConfig(dataset="d", model="fake-local", schema_id="instruction"),
        examples,
        FakeModelBackend(),
        scorer=LlmJudgeScorer(MixedJudge(), "judge-model", policy=_evaluator_policy(True)),
    )
    assert report.examples_tested == 2
    assert report.unavailable_examples == 1
    assert report.average_score == 80.0
    assert report.results[0].score == 80.0 and report.results[0].passed
    assert report.results[1].notes == "scorer_error"
    assert report.results[1].error is not None
    assert "judge_unparseable" in report.results[1].error
    assert report.results[1].model_output == "X means Y."


def test_nonfinite_judge_scores_are_unavailable_not_perfect():
    rows = [{"instruction": "A.", "input": "", "output": "a"}]
    examples = extract_evaluation_examples(rows, "instruction")
    for payload in (
        '{"score": NaN, "rationale": "x"}',
        '{"score": Infinity, "rationale": "x"}',
        '{"score": -Infinity, "rationale": "x"}',
    ):
        report = run_evaluation(
            EvaluationRunConfig(dataset="d", model="fake-local", schema_id="instruction"),
            examples,
            FakeModelBackend(),
            scorer=LlmJudgeScorer(
                FakeJudgeBackend(payload), "judge-model", policy=_evaluator_policy(True)
            ),
        )
        assert report.unavailable_examples == 1
        assert report.results[0].notes == "scorer_error"
        assert report.average_score is None
        assert report.average_score_unavailable_reason == "no measured examples"


def test_run_evaluation_with_judge_scorer_sets_metric_and_rationale():
    rows = [{"instruction": "Explain X.", "input": "", "output": "X is Y."}]
    examples = extract_evaluation_examples(rows, "instruction")
    judge = LlmJudgeScorer(
        FakeJudgeBackend('{"score": 88, "rationale": "equivalent meaning"}'),
        "judge-model",
        policy=_evaluator_policy(True),
    )

    report = run_evaluation(
        EvaluationRunConfig(dataset="d", model="fake-local", schema_id="instruction", score_threshold=70.0),
        examples,
        FakeModelBackend(),
        scorer=judge,
    )

    assert report.metric == "llm_judge"
    assert report.results[0].score == 88.0
    assert report.results[0].rationale == "equivalent meaning"
    assert report.results[0].passed is True


def test_run_evaluation_defaults_to_keyword_overlap_metric():
    rows = [{"instruction": "Explain X.", "input": "", "output": "X is Y."}]
    examples = extract_evaluation_examples(rows, "instruction")
    report = run_evaluation(
        EvaluationRunConfig(dataset="d", model="fake-local", schema_id="instruction"),
        examples,
        FakeModelBackend(),
    )
    assert report.metric == "keyword_overlap"
    assert report.results[0].rationale is None


class FlakyModelBackend:
    """Fails on the second example only, then works again."""

    def __init__(self):
        self.calls = 0

    def generate(self, request):
        from urllib.error import URLError

        self.calls += 1
        if self.calls == 2:
            raise URLError("connection reset")
        return BackendGenerateResponse(text="X is Y.", model_name="fake-local")


def test_run_evaluation_isolates_a_backend_failure_per_example():
    rows = [
        {"instruction": "Explain A.", "input": "", "output": "A is 1."},
        {"instruction": "Explain B.", "input": "", "output": "B is 2."},
        {"instruction": "Explain C.", "input": "", "output": "C is 3."},
    ]
    examples = extract_evaluation_examples(rows, "instruction")
    report = run_evaluation(
        EvaluationRunConfig(dataset="d", model="fake-local", schema_id="instruction"),
        examples,
        FlakyModelBackend(),
    )

    # Every example is accounted for; the failure did not abort the run.
    assert report.examples_tested == 3
    failed = [r for r in report.results if r.notes == "backend_error"]
    assert len(failed) == 1
    assert failed[0].error and "URLError" in failed[0].error
    assert failed[0].score == 0.0 and failed[0].passed is False
    assert failed[0].model_output == ""
    # The failure surfaces as a distinct reason in the report summary.
    assert any(s.reason == "backend_error" for s in report.failure_reason_summary)
