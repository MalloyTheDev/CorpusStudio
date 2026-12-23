"""Model and weight cards state measured coverage and refuse cross-metric deltas (issue #895)."""

import json
from pathlib import Path
from types import SimpleNamespace

from corpus_studio.evaluation.reports import EvaluationExampleResult, EvaluationReport
from corpus_studio.reporting.weight_card import build_weight_card, render_weight_card_markdown
from corpus_studio.training.model_card import build_model_card


def _row(i: int, score: float, notes: str | None = None) -> EvaluationExampleResult:
    return EvaluationExampleResult(
        example_id=f"e{i}", prompt="p", expected_output="e", model_output="o",
        score=score, passed=notes is None and score >= 70, notes=notes,
    )


def _score_lines(tmp_path: Path, report: EvaluationReport | dict) -> list[str]:
    evaluation = report if isinstance(report, dict) else json.loads(report.model_dump_json())
    card = build_model_card(tmp_path, evaluation=evaluation)
    return [line for line in card.splitlines() if "**Score:**" in line]


def test_all_unavailable_report_never_prints_a_zero_score(tmp_path: Path):
    report = EvaluationReport.from_results("d", "m", [_row(0, 0.0, "backend_error")])
    assert report.unavailable_examples == 1

    (line,) = _score_lines(tmp_path, report)

    assert "0.00" not in line
    assert "unavailable" in line
    assert "0 of 1 example(s) measured" in line


def test_partially_unavailable_report_states_measured_coverage(tmp_path: Path):
    rows = [_row(i, 0.0, "backend_error") for i in range(99)] + [_row(99, 100.0)]
    report = EvaluationReport.from_results("d", "m", rows)

    (line,) = _score_lines(tmp_path, report)

    assert line == (
        "- **Score:** 100.00 average over 1 measured of 100 example(s) (99 unavailable)."
    )


def test_measured_failures_are_counted_apart_from_unavailable(tmp_path: Path):
    rows = [_row(0, 0.0, "backend_error"), _row(1, 20.0), _row(2, 90.0)]
    report = EvaluationReport.from_results("d", "m", rows)

    (line,) = _score_lines(tmp_path, report)

    assert line == (
        "- **Score:** 55.00 average over 2 measured of 3 example(s) (1 unavailable, 1 failed)."
    )


def test_fully_measured_report_renders_as_before(tmp_path: Path):
    report = EvaluationReport.from_results("d", "m", [_row(0, 90.0), _row(1, 50.0)])

    (line,) = _score_lines(tmp_path, report)

    assert line == "- **Score:** 70.00 average over 2 example(s) (1 failed)."


def test_old_report_without_unavailable_field_renders_as_before(tmp_path: Path):
    evaluation = {"metric": "keyword_overlap", "examples_tested": 4, "failed_examples": 0,
                  "average_score": 81.5}

    (line,) = _score_lines(tmp_path, evaluation)

    assert line == "- **Score:** 81.50 average over 4 example(s)."


def test_malformed_unavailable_field_is_ignored(tmp_path: Path):
    evaluation = {"metric": "m", "examples_tested": 4, "failed_examples": 0,
                  "average_score": 81.5, "unavailable_examples": "lots"}

    (line,) = _score_lines(tmp_path, evaluation)

    assert line == "- **Score:** 81.50 average over 4 example(s)."


def _artifact() -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id="a", run_id="r", kind="adapter", status="candidate", path="/p",
        created_at="", updated_at="",
    )


def _run() -> SimpleNamespace:
    return SimpleNamespace(base_model="base", config_path="", checkpoints=[], after_eval_model="trained")


def test_weight_card_withholds_delta_across_metrics():
    before = EvaluationReport.from_results("d", "base", [_row(0, 30.0)], metric="keyword_overlap")
    after = EvaluationReport.from_results("d", "trained", [_row(0, 90.0)], metric="llm_judge")

    card = build_weight_card(_artifact(), _run(), before, after, "ok")

    assert card.delta is None
    assert card.before_metric == "keyword_overlap" and card.after_metric == "llm_judge"
    assert "Not comparable" in card.comparability_note
    md = render_weight_card_markdown(card)
    assert "Not comparable" in md
    assert "- Base: 30.0 (keyword_overlap)" in md
    assert "- Trained: 90.0 (llm_judge)" in md.splitlines()


def test_weight_card_same_metric_keeps_delta():
    before = EvaluationReport.from_results("d", "base", [_row(0, 30.0)], metric="keyword_overlap")
    after = EvaluationReport.from_results("d", "trained", [_row(0, 90.0)], metric="keyword_overlap")

    card = build_weight_card(_artifact(), _run(), before, after, "ok")

    assert card.delta == 60.0
    assert card.comparability_note == ""
    md = render_weight_card_markdown(card)
    assert "Not comparable" not in md
    assert "- Base: 30.0 (keyword_overlap)" in md
    assert "- Trained: 90.0 (keyword_overlap) (\u0394+60.0)" in md


def test_weight_card_without_metric_attribute_keeps_delta():
    before = SimpleNamespace(average_score=40.0)
    after = SimpleNamespace(average_score=55.0)

    card = build_weight_card(_artifact(), _run(), before, after, "ok")

    assert card.delta == 15.0
    assert card.before_metric is None and card.after_metric is None
    md = render_weight_card_markdown(card)
    assert "- Base: 40.0" in md.splitlines()
