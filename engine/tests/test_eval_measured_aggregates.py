"""Unavailable rows stay out of report drilldowns and benchmark ranking (#890)."""

from corpus_studio.evaluation.benchmark import build_benchmark_report
from corpus_studio.evaluation.reports import EvaluationExampleResult, EvaluationReport
from corpus_studio.gates.basic_gates import eval_score_gate, regression_gate
from corpus_studio.gates.models import GateStatus, GateThresholds
from corpus_studio.reporting.dataset_card import (
    DatasetCardEvaluation,
    build_dataset_card,
    render_dataset_card_markdown,
)
from corpus_studio.schemas.registry import load_builtin_schema


def _row(eid, score, notes=None, tags=()):
    return EvaluationExampleResult(
        example_id=eid,
        prompt="p",
        expected_output="e",
        model_output="o",
        score=score,
        passed=notes is None and score >= 70,
        notes=notes,
        tags=list(tags),
    )


def test_tag_band_and_weak_tags_use_measured_rows_only():
    report = EvaluationReport.from_results(
        "d",
        "m",
        [_row("e1", 100.0, tags=["t"]), _row("e2", 0.0, "backend_error", tags=["t"])],
    )
    assert report.average_score == 100.0
    assert report.unavailable_examples == 1
    assert report.measured_examples == 1
    tag = report.tag_summary[0]
    assert tag.tag == "t"
    assert tag.average_score == 100.0
    assert tag.unavailable_examples == 1
    assert tag.measured_examples == 1
    assert all(band.band != "0-49" for band in report.score_band_summary)
    assert report.weak_tags == []


def test_all_unavailable_average_is_null_with_reason():
    report = EvaluationReport.from_results("d", "C", [_row("e1", 0.0, "backend_error")])
    assert report.average_score is None
    assert report.average_score_unavailable_reason == "no measured examples"


def test_mostly_unavailable_model_is_not_best():
    model_a = EvaluationReport.from_results(
        "d",
        "A",
        [_row(f"e{i}", 0.0, "backend_error") for i in range(99)] + [_row("e99", 100.0)],
    )
    model_b = EvaluationReport.from_results(
        "d", "B", [_row(f"e{i}", 90.0) for i in range(100)]
    )
    bench = build_benchmark_report("d", [model_a, model_b])
    assert bench.best_model == "B"
    by_model = {summary.model: summary for summary in bench.models}
    assert by_model["A"].not_comparable is True
    assert by_model["A"].comparable is False
    assert by_model["A"].measured_examples == 1
    assert by_model["A"].unavailable_examples == 99
    assert by_model["A"].coverage == 0.01
    assert by_model["A"].rank is None
    assert by_model["B"].rank == 1
    assert by_model["B"].measured_examples == 100


def test_commonly_failed_excludes_unavailable_rows():
    rows = [_row("e1", 0.0, "backend_error"), _row("e2", 90.0)]
    bench = build_benchmark_report(
        "d",
        [
            EvaluationReport.from_results("d", "A", rows),
            EvaluationReport.from_results("d", "B", rows),
        ],
    )
    assert bench.commonly_failed_examples == []


def test_eval_score_gate_blocks_when_average_is_unavailable():
    report = EvaluationReport.from_results("d", "m", [_row("e1", 0.0, "backend_error")])
    result = eval_score_gate(report, GateThresholds())
    assert result.status == GateStatus.BLOCK
    assert "unavailable" in result.observed


def test_regression_gate_warns_when_average_is_unavailable():
    measured = EvaluationReport.from_results("d", "m", [_row("e1", 90.0)])
    missing = EvaluationReport.from_results("d", "m", [_row("e1", 0.0, "backend_error")])
    result = regression_gate(measured, missing, GateThresholds(), provenance_ok=True)
    assert result.status == GateStatus.WARN


def test_dataset_card_renders_unavailable_average():
    schema = load_builtin_schema("instruction")
    evaluation = DatasetCardEvaluation(
        model="m",
        dataset="d",
        examples_tested=1,
        average_score=None,
        failed_examples=1,
    )
    card = build_dataset_card(
        project_id="p",
        project_name="P",
        schema=schema,
        rows=[{"instruction": "i", "output": "o"}],
        evaluation=evaluation,
    )
    markdown = render_dataset_card_markdown(card)
    assert "| Average score | unavailable |" in markdown
