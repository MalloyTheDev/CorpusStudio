"""Telemetry identity, training_success and trainable-state evidence for every execution family (#939)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from corpus_studio.platform import telemetry as T
from corpus_studio.platform.common import HashRef, Ref
from corpus_studio.platform.contracts import (
    AdapterExportStateEvidence,
    FullModelExportStateEvidence,
    GradientCoverageEvidence,
    OptimizerStepLossEvidence,
    PreferenceExecutionEvidence,
    PreferenceRewardMarginEvidence,
    PreferenceSuccessEvidence,
    PretrainingExecutionEvidence,
    PretrainingSuccessEvidence,
    RunManifest,
    RunPlan,
    TrainableStateChangeEvidence,
)

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "wbg" / "runs" / "reward-bringup-qwen05b"
_A, _B, _C, _D = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)


def _reward_record(tmp_path: Path) -> tuple[Path, RunPlan, RunManifest]:
    run_dir = tmp_path / "run"
    shutil.copytree(_EXAMPLE / "runs" / "run-reward-sealed-0001", run_dir)
    plan = RunPlan.model_validate_json(
        (_EXAMPLE / "reward-bringup.RunPlan.json").read_text(encoding="utf-8")
    )
    manifest = RunManifest.model_validate_json(
        (run_dir / "RunManifest.json").read_text(encoding="utf-8")
    )
    return run_dir, plan, manifest


def test_committed_reward_record_reports_its_family_evidence(tmp_path: Path):
    run_dir, plan, manifest = _reward_record(tmp_path)
    evidence = manifest.reward_success_evidence
    assert evidence is not None and plan.resolved_reward_execution is not None

    summary = T.summarize_run_telemetry(run_dir, plan=plan)

    assert summary.outcome.state == "succeeded"
    assert summary.outcome.training_success is True
    state = evidence.execution.trainable_state
    assert summary.step.trainable_state_after_sha256 == state.after_sha256
    assert summary.step.trainable_state_before_sha256 == state.before_sha256
    assert summary.step.changed_adapter_tensor_count == state.changed_tensor_count
    assert (
        summary.step.gradient_observed_tensor_count
        == evidence.execution.gradient_coverage.observed_tensor_count
    )
    reward = plan.resolved_reward_execution
    assert summary.identity.execution_configuration_hash == reward.configuration_hash
    assert summary.identity.sequence_view == reward.sequence.max_sequence_len


def _bare_manifest(**evidence: object) -> RunManifest:
    return RunManifest(
        run_id="run-x",
        plan_ref=Ref(id="plan-x", hash=HashRef(value="a" * 64)),
        created_at="2026-08-05T00:00:00+00:00",
        updated_at="2026-08-05T00:00:03+00:00",
        state="succeeded",
        final_fit={"classification": "NATIVE_SAFE"},
        **evidence,  # type: ignore[arg-type]
    )


def _trainable() -> TrainableStateChangeEvidence:
    return TrainableStateChangeEvidence(
        before_sha256=_A, after_sha256=_B, trainable_tensor_count=2,
        trainable_tensor_names=["p.0", "p.1"], changed_tensor_count=1, changed_tensor_names=["p.0"],
    )


def _gradients() -> GradientCoverageEvidence:
    return GradientCoverageEvidence(
        eligible_tensor_count=2, eligible_tensor_names=["p.0", "p.1"],
        observed_tensor_count=1, observed_tensor_names=["p.0"],
    )


def _full_model_success() -> PretrainingSuccessEvidence:
    execution = PretrainingExecutionEvidence(
        trainable_state=_trainable(),
        model_export_state=FullModelExportStateEvidence(
            before_sha256=_C, after_sha256=_D, tensor_count=2, tensor_names=["p.0", "p.1"],
            changed_tensor_count=1, changed_tensor_names=["p.0"], model_config_semantic_sha256=_A,
        ),
        gradient_coverage=_gradients(),
        optimizer_created=True,
        completed_optimizer_steps=2,
        step_losses=[
            OptimizerStepLossEvidence(optimizer_step=1, loss=3.0),
            OptimizerStepLossEvidence(optimizer_step=2, loss=2.5),
        ],
    )
    return PretrainingSuccessEvidence(
        execution=execution, output_path_verified=True, model_bytes_verified=True,
        artifact_integrity_verified=True, model_safetensors_sha256=_A, model_config_sha256=_B,
    )


def _preference_success() -> PreferenceSuccessEvidence:
    execution = PreferenceExecutionEvidence(
        trainable_state=_trainable(),
        adapter_export_state=AdapterExportStateEvidence(
            before_sha256=_C, after_sha256=_D, tensor_count=2, tensor_names=["p.0", "p.1"],
            changed_tensor_count=1, changed_tensor_names=["p.0"], adapter_config_semantic_sha256=_A,
        ),
        gradient_coverage=_gradients(),
        optimizer_created=True,
        completed_optimizer_steps=1,
        step_losses=[OptimizerStepLossEvidence(optimizer_step=1, loss=0.69)],
        reference_model_frozen=True,
        preference_pairs_consumed=8,
        step_reward_margins=[
            PreferenceRewardMarginEvidence(
                optimizer_step=1, chosen_reward=0.5, rejected_reward=-0.3, margin=0.8
            )
        ],
    )
    return PreferenceSuccessEvidence(
        execution=execution, output_path_verified=True, adapter_bytes_verified=True,
        artifact_integrity_verified=True, adapter_safetensors_sha256=_A, adapter_config_sha256=_B,
    )


@pytest.mark.parametrize(
    "field_name,builder",
    [
        ("pretraining_success_evidence", _full_model_success),
        ("full_finetune_success_evidence", _full_model_success),
        ("preference_success_evidence", _preference_success),
    ],
)
def test_validated_family_manifests_report_training_success(
    tmp_path: Path, field_name: str, builder
):
    manifest = _bare_manifest(**{field_name: builder()})
    (tmp_path / "RunManifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    summary = T.summarize_run_telemetry(tmp_path)

    assert summary.outcome.training_success is True
    assert summary.step.trainable_state_before_sha256 == _A
    assert summary.step.trainable_state_after_sha256 == _B
    assert summary.step.changed_adapter_tensor_count == 1
    assert summary.step.gradient_observed_tensor_count == 1


def test_rollout_family_evidence_is_read(tmp_path: Path):
    # No torch-free rollout evidence builder exists, so the committed reward evidence (same
    # trainable_state / gradient_coverage blocks) stands in under the rollout field via an
    # unvalidated copy. This exercises the family selection, not the rollout contract itself.
    _, _, manifest = _reward_record(tmp_path)
    evidence = manifest.reward_success_evidence
    moved = manifest.model_copy(
        update={"reward_success_evidence": None, "rollout_success_evidence": evidence}
    )
    assert evidence is not None

    step = T._step_summary([], moved, warmup_steps=0)

    assert step.trainable_state_after_sha256 == evidence.execution.trainable_state.after_sha256
    assert T._success_evidence(moved) is evidence


def test_manifest_without_evidence_is_not_a_training_success(tmp_path: Path):
    (tmp_path / "RunManifest.json").write_text(
        RunManifest(
            run_id="run-y", plan_ref=Ref(id="p"), created_at="t", updated_at="t", state="failed",
        ).model_dump_json(),
        encoding="utf-8",
    )

    summary = T.summarize_run_telemetry(tmp_path)

    assert summary.outcome.training_success is False
    assert summary.step.trainable_state_after_sha256 is None


def test_adapter_sft_identity_is_unchanged():
    from corpus_studio.platform.runners import demo_training_plan

    plan = demo_training_plan()
    assert plan.resolved_execution is not None
    manifest = RunManifest(
        run_id="r", plan_ref=Ref(id="p", hash=HashRef(value="a" * 64)),
        created_at="t", updated_at="t", state="succeeded",
    )

    identity = T.identity_from_plan(plan, manifest)

    assert identity.execution_configuration_hash == plan.resolved_execution.configuration_hash
    assert identity.sequence_view == plan.sequence.max_sequence_len


def test_plan_without_execution_seal_leaves_identity_unset():
    from corpus_studio.platform.supervisor import demo_run_plan

    plan = demo_run_plan()
    manifest = RunManifest(
        run_id="r", plan_ref=Ref(id="p"), created_at="t", updated_at="t", state="succeeded",
    )

    identity = T.identity_from_plan(plan, manifest)

    assert identity.execution_configuration_hash is None
    assert identity.sequence_view is None


def test_two_execution_seals_leave_identity_unset(tmp_path: Path):
    _, plan, manifest = _reward_record(tmp_path)
    from corpus_studio.platform.runners import demo_training_plan

    doubled = plan.model_copy(update={"resolved_execution": demo_training_plan().resolved_execution})

    identity = T.identity_from_plan(doubled, manifest)

    assert identity.execution_configuration_hash is None
    assert identity.sequence_view is None
