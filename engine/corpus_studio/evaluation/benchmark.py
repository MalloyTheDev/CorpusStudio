"""Multi-model benchmark comparison.

Runs one dataset across several models (each producing an ``EvaluationReport``)
and ranks them, exposing per-model deltas versus the best model and the set of
examples every model failed (systematically hard or mislabeled rows). The
per-model runs reuse the ordinary evaluation path; this module only compares
the resulting reports, so the comparison logic is pure and testable.

Ranking uses measured rows only. A model is comparable only when its measured
example-id set matches the model with the most measured rows. Others are marked
``not_comparable`` with their coverage and are never ``best_model``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from corpus_studio.evaluation.reports import EvaluationReport, _is_measured


class BenchmarkModelSummary(BaseModel):
    model: str
    examples_tested: int
    measured_examples: int = 0
    unavailable_examples: int = 0
    coverage: float = 0.0
    comparable: bool = True
    not_comparable: bool = False
    average_score: float | None
    pass_rate: float
    failed_examples: int
    average_manual_score: float | None = None
    rank: int | None = None
    score_delta_vs_best: float | None = None


class BenchmarkReport(BaseModel):
    dataset: str
    model_count: int = 0
    examples_tested: int = 0
    best_model: str = ""
    worst_model: str = ""
    score_spread: float | None = None
    score_spread_unavailable_reason: str | None = None
    models: list[BenchmarkModelSummary] = Field(default_factory=list)
    commonly_failed_examples: list[str] = Field(default_factory=list)


def _measured_ids(report: EvaluationReport) -> frozenset[str]:
    return frozenset(result.example_id for result in report.results if _is_measured(result))


def _measured_count(report: EvaluationReport) -> int:
    if report.measured_examples:
        return report.measured_examples
    return sum(1 for result in report.results if _is_measured(result))


def _pass_rate(report: EvaluationReport) -> float:
    measured = [result for result in report.results if _is_measured(result)]
    if not measured:
        return 0.0
    passed = sum(1 for result in measured if result.passed)
    return round(passed / len(measured) * 100, 2)


def _coverage(report: EvaluationReport) -> float:
    if report.examples_tested <= 0:
        return 0.0
    return round(_measured_count(report) / report.examples_tested, 4)


def build_benchmark_report(dataset: str, reports: list[EvaluationReport]) -> BenchmarkReport:
    if not reports:
        return BenchmarkReport(
            dataset=dataset,
            score_spread=None,
            score_spread_unavailable_reason="fewer than two comparable models",
        )

    # Reference selection: most measured rows, then highest measured coverage,
    # then lexicographically first model name. Alphabetical last-name must not
    # decide a measured-count tie.
    reference = min(
        reports,
        key=lambda report: (
            -_measured_count(report),
            -_coverage(report),
            report.model,
        ),
    )
    reference_ids = _measured_ids(reference)

    comparable = [
        report for report in reports if _measured_ids(report) == reference_ids and reference_ids
    ]
    comparable_ranked = sorted(
        comparable,
        key=lambda report: (
            report.average_score is None,
            -(report.average_score or 0.0),
            -_pass_rate(report),
            report.model,
        ),
    )
    best_average = comparable_ranked[0].average_score if comparable_ranked else None

    summaries: list[BenchmarkModelSummary] = []
    for index, report in enumerate(comparable_ranked):
        delta = None
        if report.average_score is not None and best_average is not None:
            delta = round(report.average_score - best_average, 2)
        summaries.append(
            BenchmarkModelSummary(
                model=report.model,
                examples_tested=report.examples_tested,
                measured_examples=_measured_count(report),
                unavailable_examples=report.unavailable_examples,
                coverage=_coverage(report),
                comparable=True,
                not_comparable=False,
                average_score=report.average_score,
                pass_rate=_pass_rate(report),
                failed_examples=report.failed_examples,
                average_manual_score=report.average_manual_score,
                rank=index + 1,
                score_delta_vs_best=delta,
            )
        )

    comparable_ids = {id(report) for report in comparable}
    others = [report for report in reports if id(report) not in comparable_ids]
    others_sorted = sorted(others, key=lambda report: report.model)
    for report in others_sorted:
        summaries.append(
            BenchmarkModelSummary(
                model=report.model,
                examples_tested=report.examples_tested,
                measured_examples=_measured_count(report),
                unavailable_examples=report.unavailable_examples,
                coverage=_coverage(report),
                comparable=False,
                not_comparable=True,
                average_score=report.average_score,
                pass_rate=_pass_rate(report),
                failed_examples=report.failed_examples,
                average_manual_score=report.average_manual_score,
                rank=None,
                score_delta_vs_best=None,
            )
        )

    failed_sets = [
        {
            result.example_id
            for result in report.results
            if _is_measured(result) and not result.passed
        }
        for report in reports
    ]
    commonly_failed = sorted(set.intersection(*failed_sets)) if failed_sets else []

    best_model = comparable_ranked[0].model if comparable_ranked else ""
    worst_model = comparable_ranked[-1].model if comparable_ranked else ""
    spread = None
    spread_reason = None
    if len(comparable_ranked) < 2:
        spread_reason = "fewer than two comparable models"
    elif (
        comparable_ranked[0].average_score is None
        or comparable_ranked[-1].average_score is None
    ):
        spread_reason = "comparable models have no measured average_score"
    else:
        spread = round(
            comparable_ranked[0].average_score - comparable_ranked[-1].average_score, 2
        )

    return BenchmarkReport(
        dataset=dataset,
        model_count=len(reports),
        examples_tested=max((report.examples_tested for report in reports), default=0),
        best_model=best_model,
        worst_model=worst_model,
        score_spread=spread,
        score_spread_unavailable_reason=spread_reason,
        models=summaries,
        commonly_failed_examples=commonly_failed,
    )
