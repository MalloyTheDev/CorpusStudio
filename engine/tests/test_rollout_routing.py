"""The on-policy RL (GRPO) runner + supervisor routing (RL slice S5b-5): the torch-free admission gates of
``validate_rollout_success_evidence`` + the ``RolloutRunner`` dispatch/refusal + the lane factory. The full
routed run (execute_run -> RolloutRunner -> run_rollout -> independent re-verify -> manifest) needs torch +
the promoting wheel, so it is proven by the S5b-6 GPU run; here the dispatch is exercised with a fake
worker. On-policy RL stays gated upstream (required_runner_lane still refuses) until that run promotes it."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from corpus_studio.platform import supervisor
from corpus_studio.platform.contracts import (
    AdapterExportStateEvidence,
    GradientCoverageEvidence,
    OptimizerStepLossEvidence,
    RolloutExecutionEvidence,
    RolloutStepEvidence,
    RolloutSuccessEvidence,
    StabilityController,
    TrainableStateChangeEvidence,
)
from corpus_studio.platform.enums import FailureTaxonomy, StageMarker
from corpus_studio.platform.execution_config import local_input_binding
from corpus_studio.platform.runners import RolloutRunner, build_lane_runner
from corpus_studio.platform.supervisor import (
    ProducedArtifact,
    RunnerFailure,
    validate_rollout_success_evidence,
)

_A, _B, _C, _D = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)


def _success(
    steps: int = 3,
    *,
    baseline: float = 0.2,
    policy: float = 0.7,
    max_kl: float = 0.05,
    kl_bound: float = 0.05,
) -> RolloutSuccessEvidence:
    execution = RolloutExecutionEvidence(
        trainable_state=TrainableStateChangeEvidence(
            before_sha256=_A, after_sha256=_B, trainable_tensor_count=2,
            trainable_tensor_names=["p.0", "p.1"], changed_tensor_count=1, changed_tensor_names=["p.0"],
        ),
        adapter_export_state=AdapterExportStateEvidence(
            before_sha256=_C, after_sha256=_D, tensor_count=2, tensor_names=["p.0", "p.1"],
            changed_tensor_count=1, changed_tensor_names=["p.0"], adapter_config_semantic_sha256=_A,
        ),
        gradient_coverage=GradientCoverageEvidence(
            eligible_tensor_count=2, eligible_tensor_names=["p.0", "p.1"],
            observed_tensor_count=1, observed_tensor_names=["p.0"],
        ),
        optimizer_created=True,
        completed_optimizer_steps=steps,
        step_losses=[OptimizerStepLossEvidence(optimizer_step=i, loss=0.5) for i in range(1, steps + 1)],
        reference_model_frozen=True,
        total_rollouts_sampled=steps * 4,
        step_rollout_stats=[
            RolloutStepEvidence(
                optimizer_step=i, rollouts_sampled=4, mean_reward=0.5,
                kl_to_reference=0.02, entropy=1.5, mean_advantage=0.0,
            )
            for i in range(1, steps + 1)
        ],
    )
    return RolloutSuccessEvidence(
        execution=execution, output_path_verified=True, adapter_bytes_verified=True,
        artifact_integrity_verified=True, adapter_safetensors_sha256=_A, adapter_config_sha256=_B,
        heldout_prompts_evaluated=10, heldout_baseline_mean_reward=baseline,
        heldout_policy_mean_reward=policy, heldout_mean_reward_lift=policy - baseline,
        heldout_max_kl_to_reference=max_kl, kl_bound=kl_bound,
    )


def _plan(
    max_steps: int | None = 3,
    *,
    kl_coefficient: float = 0.05,
    max_heldout_kl: float = 0.05,
    min_heldout_reward_lift: float = 0.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        resolved_rollout_execution=SimpleNamespace(
            schedule=SimpleNamespace(max_steps=max_steps),
            stability=StabilityController(
                kl_coefficient=kl_coefficient,
                clip_range=0.2,
                max_heldout_kl=max_heldout_kl,
                min_heldout_reward_lift=min_heldout_reward_lift,
            ),
        )
    )


def _adapter_artifact() -> ProducedArtifact:
    return ProducedArtifact(artifact_id="run-x-adapter-abc", kind="adapter", path="/tmp/adapter")


# --- validate_rollout_success_evidence: the independent admission gate -------------------------------


def test_validate_refuses_missing_success_evidence() -> None:
    with pytest.raises(RunnerFailure, match="without adapter success evidence"):
        validate_rollout_success_evidence(_plan(), None, [_adapter_artifact()], None)


def test_validate_refuses_schedule_mismatch() -> None:
    with pytest.raises(RunnerFailure, match="do not match the sealed schedule"):
        validate_rollout_success_evidence(
            _plan(max_steps=5), _success(steps=3), [_adapter_artifact()], None
        )


def test_validate_refuses_epoch_scheduled_zero_steps() -> None:
    # An epoch-scheduled plan (max_steps None) can never admit zero completed steps.
    plan = SimpleNamespace(
        resolved_rollout_execution=SimpleNamespace(schedule=SimpleNamespace(max_steps=None))
    )
    proposed = _success(steps=1).model_copy(
        update={"execution": _success(steps=1).execution.model_copy(
            update={"completed_optimizer_steps": 0}
        )}
    )
    with pytest.raises(RunnerFailure, match="zero completed optimizer steps"):
        validate_rollout_success_evidence(plan, proposed, [_adapter_artifact()], None)


def test_validate_refuses_missing_adapter_artifact() -> None:
    with pytest.raises(RunnerFailure, match="no adapter artifact"):
        validate_rollout_success_evidence(_plan(), _success(), [], None)


def test_validate_refuses_failed_reverification(monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "_reload_verify_adapter", lambda *a, **k: (False, "bytes changed"))
    with pytest.raises(RunnerFailure, match="failed independent re-verification"):
        validate_rollout_success_evidence(_plan(), _success(), [_adapter_artifact()], None)


def test_validate_admits_on_independent_reverification(monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "_reload_verify_adapter", lambda *a, **k: (True, None))
    admitted = validate_rollout_success_evidence(
        _plan(), _success(), [_adapter_artifact()], measured_peak=None
    )
    assert admitted.execution.completed_optimizer_steps == 3
    assert admitted.adapter_bytes_verified is True
    # the held-out reward-LIFT + bounded-KL promotion gate rides through admission unchanged
    assert admitted.heldout_mean_reward_lift == pytest.approx(0.5)
    assert admitted.heldout_max_kl_to_reference <= admitted.kl_bound
    assert admitted.execution.reference_model_frozen is True


# --- RolloutRunner: dispatch + fail-closed refusal + the lane factory --------------------------------


def test_rollout_runner_refuses_without_resolved_execution() -> None:
    runner = RolloutRunner()
    ctx = SimpleNamespace(plan=SimpleNamespace(resolved_rollout_execution=None))
    with pytest.raises(RunnerFailure, match="requires a resolved rollout execution"):
        runner.run(ctx)  # type: ignore[arg-type]


def test_build_lane_runner_maps_the_rollout_lane() -> None:
    assert isinstance(build_lane_runner("rollout"), RolloutRunner)


class _RecordingCtx:
    """A minimal RunContext stand-in for a torch-free dispatch test."""

    def __init__(self, execution) -> None:
        self.plan = SimpleNamespace(resolved_rollout_execution=execution)
        self.run_id = "run-x"
        self.rollout_success_evidence = None
        self.measured_peak = None
        self.stages: list[str] = []
        self.payloads: list[dict] = []
        self.artifacts: list[object] = []
        self.cancelled = False

    def emit_stage(self, _marker, message: str, *, payload=None) -> None:
        self.stages.append(message)
        if payload is not None:
            self.payloads.append(payload)

    def emit_artifact(self, artifact) -> None:
        self.artifacts.append(artifact)

    def emit_metric(self, **_kwargs) -> None:
        pass


_PROMPT = {"messages": [{"role": "user", "content": "Say hi."}]}


def _rollout_execution(tmp_path) -> SimpleNamespace:
    # A real sealed dataset binding: the runner verifies these bytes before it dispatches the worker.
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text(json.dumps(_PROMPT) + "\n", encoding="utf-8")
    binding = local_input_binding(
        kind="dataset", location=str(dataset), ref_id="dataset", directory=False
    )
    return SimpleNamespace(
        output_dir="/tmp/out",
        output_layout="run_scoped_v1",
        inputs=SimpleNamespace(dataset=binding),
        schedule=SimpleNamespace(max_steps=1),
        configuration_hash="e" * 64,
    )


def _skip_loader_admission(monkeypatch) -> None:
    # These dispatch tests use a stand-in execution with only a dataset binding; the model/tokenizer
    # admission gate (#863) is exercised with real sealed configs in test_sealed_loader_admission.py.
    import corpus_studio.platform.runners as runners

    monkeypatch.setattr(runners, "_admit_sealed_loader", lambda *_a, **_k: None)


def test_rollout_runner_dispatches_and_reports_worker_evidence(monkeypatch, tmp_path) -> None:
    import corpus_studio.platform.execution_config as exec_cfg
    import corpus_studio.training.rollout_worker as rollout_worker

    _skip_loader_admission(monkeypatch)
    success = _success()

    def _fake_run_rollout(execution, *, dataset, output_dir=None, stage_callback=None, coverage_callback=None, step_callback=None, should_cancel=None):
        # the worker receives the rows parsed from the verified sealed bytes, never a path to reopen
        assert dataset.content_sha256 == execution.inputs.dataset.content_sha256
        assert dataset.rows == (_PROMPT,)
        return SimpleNamespace(output_dir=output_dir, success_evidence=success)

    monkeypatch.setattr(rollout_worker, "run_rollout", _fake_run_rollout)
    monkeypatch.setattr(exec_cfg, "run_scoped_training_output", lambda execution, run_id, leaf="adapter": "/tmp/out/runs/run-x/artifacts/adapter")
    monkeypatch.setattr(exec_cfg, "verify_run_scoped_output_path", lambda *a, **k: None)

    execution = _rollout_execution(tmp_path)
    ctx = _RecordingCtx(execution)
    runner = RolloutRunner(memory_sampler=lambda: None)
    produced = runner.run(ctx)  # type: ignore[arg-type]

    assert ctx.rollout_success_evidence is success  # runner REPORTS, execute_run re-verifies before admit
    assert len(produced) == 1 and produced[0].kind == "adapter"
    assert produced[0].artifact_id.startswith("run-x-adapter-")
    assert any("rollout policy adapter saved" in message for message in ctx.stages)
    assert [payload["content_sha256"] for payload in ctx.payloads] == [
        execution.inputs.dataset.content_sha256
    ]


def test_rollout_runner_maps_a_worker_error_to_a_classified_failure(monkeypatch, tmp_path) -> None:
    import corpus_studio.platform.execution_config as exec_cfg
    import corpus_studio.training.rollout_worker as rollout_worker

    _skip_loader_admission(monkeypatch)

    def _boom(execution, *, dataset, output_dir=None, stage_callback=None, coverage_callback=None, step_callback=None, should_cancel=None):
        raise rollout_worker.RolloutWorkerError("nf4 requires CUDA")

    monkeypatch.setattr(rollout_worker, "run_rollout", _boom)
    monkeypatch.setattr(exec_cfg, "run_scoped_training_output", lambda execution, run_id, leaf="adapter": "/tmp/out/runs/run-x/artifacts/adapter")

    ctx = _RecordingCtx(_rollout_execution(tmp_path))
    with pytest.raises(RunnerFailure, match="nf4 requires CUDA"):
        RolloutRunner(memory_sampler=lambda: None).run(ctx)  # type: ignore[arg-type]


def test_rollout_runner_refuses_a_changed_dataset_before_dispatch(monkeypatch, tmp_path) -> None:
    import corpus_studio.platform.execution_config as exec_cfg
    import corpus_studio.training.rollout_worker as rollout_worker

    _skip_loader_admission(monkeypatch)

    def _must_not_dispatch(*_a, **_k):
        pytest.fail("the rollout worker ran on a prompt set that no longer matches its seal")

    monkeypatch.setattr(rollout_worker, "run_rollout", _must_not_dispatch)
    monkeypatch.setattr(exec_cfg, "run_scoped_training_output", lambda execution, run_id, leaf="adapter": "/tmp/out/runs/run-x/artifacts/adapter")

    execution = _rollout_execution(tmp_path)
    Path(execution.inputs.dataset.location).unlink()
    ctx = _RecordingCtx(execution)
    with pytest.raises(RunnerFailure, match="does not exist") as refused:
        RolloutRunner(memory_sampler=lambda: None).run(ctx)  # type: ignore[arg-type]
    assert refused.value.taxonomy == FailureTaxonomy.UNSUPPORTED_CONFIGURATION
    assert refused.value.stage == StageMarker.dataset_verification


# --- #886: sealed rollout promotion gate + backward-compatible hashing -------------------------------


def test_stability_controller_refuses_unimplemented_kl_target() -> None:
    with pytest.raises(ValueError, match="kl_target is not supported"):
        StabilityController(kl_coefficient=0.05, clip_range=0.2, kl_target=0.1)


def test_enforce_rollout_promotion_gate_uses_sealed_bounds_not_kl_coefficient() -> None:
    from corpus_studio.training.rollout_worker import (
        RolloutWorkerError,
        enforce_rollout_promotion_gate,
    )

    # Raising kl_coefficient does NOT loosen max_heldout_kl.
    strict_stab = StabilityController(kl_coefficient=0.5, clip_range=0.2, max_heldout_kl=0.05)
    lift, bound = enforce_rollout_promotion_gate(
        policy_mean_reward=0.3, baseline_mean_reward=0.2, max_kl=0.05, stability=strict_stab
    )
    assert lift == pytest.approx(0.1)
    assert bound == pytest.approx(0.05)

    with pytest.raises(RolloutWorkerError, match="exceeded the sealed ceiling"):
        enforce_rollout_promotion_gate(
            policy_mean_reward=0.3, baseline_mean_reward=0.2, max_kl=0.06, stability=strict_stab
        )

    for bad_policy in (0.2, -0.5):
        with pytest.raises(RolloutWorkerError, match="did not exceed the sealed held-out reward lift"):
            enforce_rollout_promotion_gate(
                policy_mean_reward=bad_policy,
                baseline_mean_reward=0.2,
                max_kl=0.01,
                stability=strict_stab,
            )


def test_validate_rollout_refuses_non_positive_lift_and_unbound_kl(monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "_reload_verify_adapter", lambda *a, **k: (True, None))
    # Negative lift
    with pytest.raises(RunnerFailure, match="did not exceed the sealed minimum"):
        validate_rollout_success_evidence(
            _plan(), _success(baseline=0.9, policy=-5.0), [_adapter_artifact()], None
        )
    # Zero lift (strict > required)
    with pytest.raises(RunnerFailure, match="did not exceed the sealed minimum"):
        validate_rollout_success_evidence(
            _plan(), _success(baseline=0.5, policy=0.5), [_adapter_artifact()], None
        )
    # Non-default min_heldout_reward_lift
    with pytest.raises(RunnerFailure, match="did not exceed the sealed minimum"):
        validate_rollout_success_evidence(
            _plan(min_heldout_reward_lift=0.2),
            _success(baseline=0.5, policy=0.7),
            [_adapter_artifact()],
            None,
        )
    # Proposed kl_bound does not match sealed max_heldout_kl
    with pytest.raises(RunnerFailure, match="does not match the sealed max_heldout_kl"):
        validate_rollout_success_evidence(
            _plan(max_heldout_kl=0.05),
            _success(max_kl=0.05, kl_bound=0.1),
            [_adapter_artifact()],
            None,
        )
    # Missing sealed stability fails closed
    no_stab = SimpleNamespace(
        resolved_rollout_execution=SimpleNamespace(schedule=SimpleNamespace(max_steps=3))
    )
    with pytest.raises(RunnerFailure, match="missing its sealed stability promotion gate"):
        validate_rollout_success_evidence(no_stab, _success(), [_adapter_artifact()], None)


def test_rollout_backward_compatible_hash_for_legacy_sealed_plan(tmp_path: Path) -> None:
    from test_subprocess_variant_admission import _plan as _variant_plan

    from corpus_studio.platform.contracts import RunPlan
    from corpus_studio.platform.execution_config import (
        rollout_execution_configuration_hash_for,
        verify_rollout_execution_configuration_hash,
    )
    from corpus_studio.platform.planner import verify_run_plan_hash

    sealed = _variant_plan("rollout", tmp_path)
    raw = json.loads(sealed.model_dump_json())
    # Strip the new fields to simulate a legacy sealed plan produced before #886
    raw["resolved_rollout_execution"]["stability"].pop("max_heldout_kl", None)
    raw["resolved_rollout_execution"]["stability"].pop("min_heldout_reward_lift", None)

    legacy = RunPlan.model_validate(raw)
    assert legacy.resolved_rollout_execution is not None
    assert verify_run_plan_hash(legacy)
    assert verify_rollout_execution_configuration_hash(legacy.resolved_rollout_execution)

    # Non-default max_heldout_kl changes the configuration hash
    bumped = legacy.resolved_rollout_execution.model_copy(
        update={
            "stability": legacy.resolved_rollout_execution.stability.model_copy(
                update={"max_heldout_kl": 0.1}
            )
        }
    )
    assert rollout_execution_configuration_hash_for(bumped) != legacy.resolved_rollout_execution.configuration_hash


@pytest.mark.parametrize("negative_max_kl", [-1e-9, -0.01, -1.0])
def test_enforce_rollout_promotion_gate_refuses_negative_max_kl(negative_max_kl: float) -> None:
    from corpus_studio.training.rollout_worker import (
        RolloutWorkerError,
        enforce_rollout_promotion_gate,
    )

    stab = StabilityController(kl_coefficient=0.05, clip_range=0.2, max_heldout_kl=0.05)
    with pytest.raises(RolloutWorkerError, match="negative held-out max KL"):
        enforce_rollout_promotion_gate(
            policy_mean_reward=0.3,
            baseline_mean_reward=0.2,
            max_kl=negative_max_kl,
            stability=stab,
        )


def test_enforce_rollout_promotion_gate_still_admits_zero_max_kl() -> None:
    from corpus_studio.training.rollout_worker import enforce_rollout_promotion_gate

    stab = StabilityController(kl_coefficient=0.05, clip_range=0.2, max_heldout_kl=0.05)
    lift, bound = enforce_rollout_promotion_gate(
        policy_mean_reward=0.3, baseline_mean_reward=0.2, max_kl=0.0, stability=stab
    )
    assert lift == pytest.approx(0.1)
    assert bound == pytest.approx(0.05)


# --- #883: GRPO reward scorer matches reward-training template and trailing-EOS pooling --------------


class _CharTok:
    def __init__(self, *, eos_id: int, prefix: str, gen_tag: str) -> None:
        self.eos_token = chr(eos_id)
        self.eos_token_id = eos_id
        self.pad_token_id = eos_id
        self.chat_template = "custom"
        self._prefix = prefix
        self._gen_tag = gen_tag

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        del tokenize
        body = "".join(f"{self._prefix}<{m['role']}>{m['content']}" for m in msgs)
        return body + (self._gen_tag if add_generation_prompt else "")


def test_grpo_reward_scorer_matches_reward_training_ids_same_base() -> None:
    from corpus_studio.training.rollout_worker import build_rollout_reward_scorer
    from corpus_studio.training.trainer import (
        _encode_preference_branch,
        format_preference_pair,
        format_rollout_prompt,
    )

    tok = _CharTok(eos_id=3, prefix="", gen_tag="<gen>")
    row = {"messages": [{"role": "user", "content": "q0"}]}
    completion = "good answer"

    # Reward training / held-out eval encoding
    pair = format_preference_pair({"prompt": "q0", "chosen": completion, "rejected": "bad"}, tok)
    train_ids, _labels, train_len = _encode_preference_branch(
        tok, pair["prompt"], pair["chosen"], 128, max_prompt_length=64, score_eos=True
    )

    # GRPO serving encoding via build_rollout_reward_scorer
    policy_prompt = format_rollout_prompt(row, tok)
    seen: list[tuple[list[int], int]] = []

    def _spy(ids: list[int], content_len: int) -> float:
        seen.append((ids, content_len))
        return 1.25

    scorer = build_rollout_reward_scorer(
        [row], [policy_prompt], tok, _spy, seq_len=128, max_prompt_length=64
    )
    score = scorer(policy_prompt, completion)
    assert score == pytest.approx(1.25)
    assert len(seen) == 1
    served_ids, served_len = seen[0]
    assert served_ids == train_ids
    assert served_len == train_len
    assert served_ids[served_len - 1] == tok.eos_token_id


def test_grpo_reward_scorer_uses_reward_template_when_policy_and_reward_differ() -> None:
    from corpus_studio.training.rollout_worker import build_rollout_reward_scorer
    from corpus_studio.training.trainer import (
        _encode_preference_branch,
        format_preference_pair,
        format_rollout_prompt,
    )

    policy_tok = _CharTok(eos_id=2, prefix="[POL]", gen_tag="<pol_gen>")
    reward_tok = _CharTok(eos_id=3, prefix="[REW]", gen_tag="<rew_gen>")
    row = {"messages": [{"role": "user", "content": "explain gravity"}]}
    completion = "masses attract"

    pair = format_preference_pair(
        {"prompt": "explain gravity", "chosen": completion, "rejected": "nope"}, reward_tok
    )
    train_ids, _labels, train_len = _encode_preference_branch(
        reward_tok, pair["prompt"], pair["chosen"], 128, max_prompt_length=64, score_eos=True
    )

    policy_prompt = format_rollout_prompt(row, policy_tok)
    assert "[POL]" in policy_prompt and "[REW]" not in policy_prompt

    seen: list[tuple[list[int], int]] = []
    scorer = build_rollout_reward_scorer(
        [row],
        [policy_prompt],
        reward_tok,
        lambda ids, n: (seen.append((ids, n)), 0.75)[1],
        seq_len=128,
        max_prompt_length=64,
    )
    assert scorer(policy_prompt, completion) == pytest.approx(0.75)
    served_ids, served_len = seen[0]
    assert served_ids == train_ids
    assert served_len == train_len
    assert served_ids[served_len - 1] == reward_tok.eos_token_id


def test_grpo_reward_scorer_refuses_overflow_when_truncation_disallowed() -> None:
    from corpus_studio.training.rollout_worker import (
        RolloutWorkerError,
        build_rollout_reward_scorer,
    )
    from corpus_studio.training.trainer import format_rollout_prompt

    tok = _CharTok(eos_id=3, prefix="", gen_tag="<gen>")
    row = {"messages": [{"role": "user", "content": "hello"}]}
    policy_prompt = format_rollout_prompt(row, tok)
    scorer = build_rollout_reward_scorer(
        [row], [policy_prompt], tok, lambda ids, n: 0.0, seq_len=10, truncation_allowed=False
    )
    with pytest.raises(RolloutWorkerError, match="truncation_allowed=False"):
        scorer(policy_prompt, "a completion that exceeds ten tokens")
