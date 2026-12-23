"""Errored arena responses are never judged or averaged in (issue #897)."""

import json

from corpus_studio.arena.judge import judge_arena
from corpus_studio.arena.models import ArenaPrompt, ArenaResponse, build_arena_report
from corpus_studio.model_backends.base import BackendGenerateResponse


class _RecordingJudge:
    def __init__(self, scores: dict[str, float], winner: str):
        self.prompts: list[str] = []
        self._text = json.dumps({"scores": scores, "winner": winner, "rationale": "r"})

    def generate(self, request):
        self.prompts.append(request.prompt)
        return BackendGenerateResponse(text=self._text, model_name="judge")


def _summary(report, model):
    return next(s for s in report.model_summaries if s.model == model)


def _report(responses, models):
    return build_arena_report([ArenaPrompt(id="p1", prompt="hi")], models, responses)


def test_two_models_one_errored_is_not_judged():
    judge = _RecordingJudge({"A": 80, "B": 0}, "A")
    report = _report(
        [
            ArenaResponse(prompt_id="p1", model="A", text="hello"),
            ArenaResponse(prompt_id="p1", model="B", text="", error="HTTP 503 Service Unavailable"),
        ],
        ["A", "B"],
    )

    judged = judge_arena(report, judge, "judge")

    assert judge.prompts == []
    (judgment,) = judged.judgments
    assert judgment.parsed is False
    assert judgment.winner == ""
    assert judgment.scores == {}
    assert "not judged" in judgment.rationale
    b = _summary(judged, "B")
    assert b.error_count == 1
    assert b.average_judge_score is None
    assert b.win_count == 0
    assert _summary(judged, "A").win_count == 0


def test_three_models_one_errored_judges_only_the_valid_two():
    judge = _RecordingJudge({"A": 70, "B": 90, "C": 0}, "B")
    report = _report(
        [
            ArenaResponse(prompt_id="p1", model="A", text="alpha"),
            ArenaResponse(prompt_id="p1", model="B", text="beta"),
            ArenaResponse(prompt_id="p1", model="C", text="", error="timeout"),
        ],
        ["A", "B", "C"],
    )

    judged = judge_arena(report, judge, "judge")

    (prompt_text,) = judge.prompts
    assert "[A]" in prompt_text and "[B]" in prompt_text
    assert "[C]" not in prompt_text
    (judgment,) = judged.judgments
    assert judgment.scores == {"A": 70.0, "B": 90.0}
    assert judgment.winner == "B"
    c = _summary(judged, "C")
    assert c.average_judge_score is None and c.error_count == 1 and c.win_count == 0


def test_errored_model_named_winner_cannot_win():
    # Even if a judge names an excluded model, it is not a candidate, so it cannot win.
    judge = _RecordingJudge({"A": 40, "B": 60, "C": 100}, "C")
    report = _report(
        [
            ArenaResponse(prompt_id="p1", model="A", text="alpha"),
            ArenaResponse(prompt_id="p1", model="B", text="beta"),
            ArenaResponse(prompt_id="p1", model="C", text="", error="boom"),
        ],
        ["A", "B", "C"],
    )

    judged = judge_arena(report, judge, "judge")

    assert judged.judgments[0].winner == "B"
    assert "C" not in judged.judgments[0].scores


def test_all_valid_responses_are_judged_as_before():
    judge = _RecordingJudge({"A": 30, "B": 75}, "B")
    report = _report(
        [
            ArenaResponse(prompt_id="p1", model="A", text="alpha"),
            ArenaResponse(prompt_id="p1", model="B", text=""),  # empty but not errored
        ],
        ["A", "B"],
    )

    judged = judge_arena(report, judge, "judge")

    assert len(judge.prompts) == 1
    assert judged.judgments[0].parsed is True
    assert judged.judgments[0].winner == "B"
    assert _summary(judged, "A").average_judge_score == 30.0
    assert _summary(judged, "B").average_judge_score == 75.0


def test_single_model_arena_without_errors_is_still_judged():
    judge = _RecordingJudge({"A": 55}, "A")
    report = _report([ArenaResponse(prompt_id="p1", model="A", text="alpha")], ["A"])

    judged = judge_arena(report, judge, "judge")

    assert len(judge.prompts) == 1
    assert _summary(judged, "A").average_judge_score == 55.0


def test_every_response_errored_is_not_judged():
    judge = _RecordingJudge({}, "")
    report = _report(
        [
            ArenaResponse(prompt_id="p1", model="A", text="", error="x"),
            ArenaResponse(prompt_id="p1", model="B", text="", error="y"),
        ],
        ["A", "B"],
    )

    judged = judge_arena(report, judge, "judge")

    assert judge.prompts == []
    assert judged.judgments[0].parsed is False
    assert all(s.average_judge_score is None for s in judged.model_summaries)
