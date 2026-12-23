"""Tests for pinned RewardSourceRef base/tokenizer bindings and eval quant verification (#925)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from _sealed_loader_fakes import FakeStack, StopAtKbit
from test_platform_planner import _REWARD_BASE, _REWARD_BRINGUP, _plan, _profile, _report
from test_rollout_execution_config import _rollout_fields, _served_reward_source
from test_sealed_loader import _hf, _qlora_load_kwargs, _sealed, _Stages
from test_sealed_loader_admission import _local_model, _reseal, _run_context, _sealed_plan

import corpus_studio.training.trainer as trainer_module
from corpus_studio.platform.contracts import ResolvedRolloutExecutionConfiguration
from corpus_studio.platform.execution_config import (
    ExecutionConfigurationError,
    local_input_binding,
    rollout_execution_configuration_hash_for,
    verify_execution_non_dataset_inputs,
    verify_loader_policy_supported,
)
from corpus_studio.platform.planner import PlannerError, verify_run_plan_hash
from corpus_studio.platform.runners import RolloutRunner
from corpus_studio.platform.supervisor import RunnerFailure
from corpus_studio.training.sealed_inputs import read_verified_dataset
from corpus_studio.training.sealed_loader import (
    sealed_reward_loader_view,
    verify_sealed_eval_quantized_storage,
)
from corpus_studio.training.trainer import TrainerError


def test_planner_admits_7b_policy_with_05b_reward_bringup() -> None:
    """The #925 reproduction: a 7B policy with the committed 0.5B reward bring-up is admitted."""
    plan = _plan(
        _profile(cc_major=8),
        _report(),
        task_type="grpo",
        objective_id="grpo",
        base_model="Qwen/Qwen2.5-7B-Instruct",
        chat_template_sha256="e" * 64,
        reward_source_manifest=str(_REWARD_BRINGUP / "runs/run-reward-sealed-0001/RunManifest.json"),
        reward_source_plan=str(_REWARD_BRINGUP / "reward-bringup.RunPlan.json"),
    )
    rollout = plan.resolved_rollout_execution
    assert rollout is not None
    assert rollout.inputs.model.location == "Qwen/Qwen2.5-7B-Instruct"
    rs = rollout.reward_source
    assert rs.reward_base_model == _REWARD_BASE
    assert rs.reward_base_binding is not None
    assert rs.reward_base_binding.location == _REWARD_BASE
    assert rs.reward_base_binding.resolved_revision == "1" * 40
    assert rs.reward_tokenizer_binding is not None
    assert rs.reward_tokenizer_binding.location == _REWARD_BASE
    assert rs.reward_tokenizer_binding.resolved_revision == "1" * 40
    assert rs.reward_adapter_config_sha256 is not None
    assert len(rs.reward_adapter_config_sha256) == 64
    verify_loader_policy_supported(rollout, lane="rollout")
    assert verify_run_plan_hash(plan)


def test_legacy_sealed_rollout_plan_without_new_optional_fields_still_verifies() -> None:
    """Additive optional fields must not break deserialization or hash verification of old sealed plans."""
    legacy_source = _served_reward_source()
    assert legacy_source.reward_base_binding is None
    assert legacy_source.reward_tokenizer_binding is None
    assert legacy_source.reward_adapter_config_sha256 is None

    # Serialized JSON omits the new optional fields when unset (exclude_if=None).
    dumped = legacy_source.model_dump(mode="json")
    assert "reward_base_binding" not in dumped
    assert "reward_tokenizer_binding" not in dumped
    assert "reward_adapter_config_sha256" not in dumped

    fields = _rollout_fields(reward_source=legacy_source)
    draft = ResolvedRolloutExecutionConfiguration.model_validate(fields)
    sealed_hash = rollout_execution_configuration_hash_for(draft)
    sealed_cfg = draft.model_copy(update={"configuration_hash": sealed_hash})

    # Round-trip from JSON lacking the new keys preserves exact configuration_hash.
    raw = json.loads(sealed_cfg.model_dump_json())
    assert "reward_base_binding" not in raw["reward_source"]
    reloaded = ResolvedRolloutExecutionConfiguration.model_validate(raw)
    assert reloaded.configuration_hash == rollout_execution_configuration_hash_for(reloaded)


def test_planner_refuses_source_plan_with_unpinned_reward_binding(tmp_path: Path) -> None:
    """A reward source plan whose model binding lacks a pin is refused fail-closed."""
    src_plan_path = _REWARD_BRINGUP / "reward-bringup.RunPlan.json"
    src_manifest_path = _REWARD_BRINGUP / "runs/run-reward-sealed-0001/RunManifest.json"
    plan_data = json.loads(src_plan_path.read_text(encoding="utf-8"))
    plan_data["resolved_reward_execution"]["inputs"]["model"]["resolved_revision"] = None
    tampered_plan = tmp_path / "unpinned.RunPlan.json"
    tampered_plan.write_text(json.dumps(plan_data), encoding="utf-8")

    with pytest.raises(PlannerError):
        _plan(
            _profile(cc_major=8),
            _report(),
            task_type="grpo",
            objective_id="grpo",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            chat_template_sha256="e" * 64,
            reward_source_manifest=str(src_manifest_path),
            reward_source_plan=str(tampered_plan),
        )


def test_rollout_worker_loads_distinct_reward_base_and_tokenizer_at_their_own_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spy test: rollout worker loads reward base & tokenizer with their own pinned revisions."""
    from corpus_studio.training.rollout_worker import run_rollout

    stack = FakeStack(monkeypatch, stop_at_kbit=True)
    monkeypatch.setattr(
        trainer_module, "_seqcls_backbone_and_score_head", lambda _model: ("backbone", "head")
    )
    adapter = tmp_path / "reward-adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"reward-weights")
    (adapter / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    adapter_sha = hashlib.sha256(b"reward-weights").hexdigest()
    cfg_sha = hashlib.sha256((adapter / "adapter_config.json").read_bytes()).hexdigest()

    reward_model_repo = "review/small-reward-base"
    reward_tok_repo = "review/small-reward-tokenizer"
    r_mod_rev = "c" * 40
    r_tok_rev = "d" * 40

    def _distinct_reward(payload: dict[str, Any]) -> None:
        payload["reward_source"]["reward_base_model"] = reward_model_repo
        payload["reward_source"]["reward_base_binding"] = _hf("model", reward_model_repo, r_mod_rev)
        payload["reward_source"]["reward_tokenizer_binding"] = _hf(
            "tokenizer", reward_tok_repo, r_tok_rev
        )
        payload["reward_source"]["reward_adapter_location"] = str(adapter)
        payload["reward_source"]["reward_ref"]["hash"]["value"] = adapter_sha
        payload["reward_source"]["reward_adapter_config_sha256"] = cfg_sha

    execution = _sealed(tmp_path, "rollout", _distinct_reward)
    stages = _Stages()

    with pytest.raises(StopAtKbit):
        run_rollout(
            execution,
            dataset=read_verified_dataset(execution.inputs.dataset),
            output_dir=str(tmp_path / "out"),
            stage_callback=stages,
        )

    loads = stack.loads()
    # Reward tokenizer loaded at its own repo + revision
    assert loads[1] == (
        "AutoTokenizer",
        reward_tok_repo,
        {"trust_remote_code": False, "revision": r_tok_rev},
    )
    # Reward base loaded at its own repo + revision with sealed loader policy
    expected_reward_kwargs = {
        **_qlora_load_kwargs(stack),
        "revision": r_mod_rev,
        "num_labels": 1,
    }
    assert loads[2] == ("AutoModelForSequenceClassification", reward_model_repo, expected_reward_kwargs)
    # Eval quantized storage check ran and emitted precision_verified for served reward model
    assert any(
        name == "precision_verified" and "served reward model" in msg for name, msg in stages.calls
    )


def test_mutated_local_reward_base_and_tokenizer_refused_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutating a local reward base or tokenizer directory is refused before dispatch."""
    (tmp_path / "reward-base").mkdir(exist_ok=True)
    (tmp_path / "reward-tok").mkdir(exist_ok=True)
    reward_dir = _local_model(tmp_path / "reward-base")
    reward_tok_dir = _local_model(tmp_path / "reward-tok")
    model_binding = local_input_binding(
        kind="model", location=str(reward_dir), ref_id="reward-base", directory=True
    )
    tok_binding = local_input_binding(
        kind="tokenizer", location=str(reward_tok_dir), ref_id="reward-tok", directory=True
    )
    plan = _sealed_plan(tmp_path, "rollout")

    def _attach_local_reward(payload: dict[str, Any]) -> None:
        payload["reward_source"]["reward_base_model"] = str(reward_dir)
        payload["reward_source"]["reward_base_binding"] = model_binding.model_dump(mode="json")
        payload["reward_source"]["reward_tokenizer_binding"] = tok_binding.model_dump(mode="json")

    rollout = _reseal(plan.resolved_rollout_execution, _attach_local_reward)
    verify_execution_non_dataset_inputs(rollout)  # clean before mutation

    # Mutate local reward base
    (reward_dir / "config.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ExecutionConfigurationError):
        verify_execution_non_dataset_inputs(rollout)

    # Also refused by RolloutRunner before dispatch
    with pytest.raises(RunnerFailure):
        RolloutRunner(memory_sampler=lambda: None).run(
            _run_context(plan, "resolved_rollout_execution", rollout, [])
        )


def test_tampered_reward_adapter_config_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reward adapter whose adapter_config.json diverges from reward_adapter_config_sha256 is refused."""
    from corpus_studio.training.rollout_worker import RolloutWorkerError, run_rollout

    FakeStack(monkeypatch, stop_at_kbit=True)
    adapter = tmp_path / "reward-adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"reward-weights")
    (adapter / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 99}', encoding="utf-8")
    adapter_sha = hashlib.sha256(b"reward-weights").hexdigest()

    def _cfg_mismatch(payload: dict[str, Any]) -> None:
        payload["reward_source"]["reward_adapter_location"] = str(adapter)
        payload["reward_source"]["reward_ref"]["hash"]["value"] = adapter_sha
        payload["reward_source"]["reward_adapter_config_sha256"] = "0" * 64

    execution = _sealed(tmp_path, "rollout", _cfg_mismatch)
    with pytest.raises(RolloutWorkerError, match="adapter_config.json"):
        run_rollout(
            execution,
            dataset=read_verified_dataset(execution.inputs.dataset),
            output_dir=str(tmp_path / "out"),
        )


def test_eval_quantized_storage_check_refuses_nf4_or_dequant_deviation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify_sealed_eval_quantized_storage catches nf4 storage and dequantization dtype drift."""
    stack = FakeStack(monkeypatch, stop_at_kbit=True)
    execution = _sealed(tmp_path, "rollout")
    reward_view = sealed_reward_loader_view(execution)

    class _FakeLinear4bit:
        def __init__(self, quant_type: str, compute_dtype: Any) -> None:
            self.weight = type("W", (), {"quant_type": quant_type})()
            self.compute_dtype = compute_dtype

    class _FakeFrozenModel:
        def __init__(self, lin: _FakeLinear4bit) -> None:
            self._lin = lin

        def named_parameters(self):
            return []

        def named_buffers(self):
            return []

        def modules(self):
            return [self, self._lin]

    good = _FakeFrozenModel(_FakeLinear4bit("nf4", stack.torch.bfloat16))
    stages = _Stages()
    verify_sealed_eval_quantized_storage(
        good, stack.torch, reward_view, stage=stages, linear4bit_type=_FakeLinear4bit
    )
    assert any(name == "precision_verified" for name, _ in stages.calls)

    bad_quant = _FakeFrozenModel(_FakeLinear4bit("fp4", stack.torch.bfloat16))
    with pytest.raises(TrainerError, match="quantized storage deviation"):
        verify_sealed_eval_quantized_storage(
            bad_quant, stack.torch, reward_view, stage=stages, linear4bit_type=_FakeLinear4bit
        )

    bad_dequant = _FakeFrozenModel(_FakeLinear4bit("nf4", stack.torch.float16))
    with pytest.raises(TrainerError, match="dequantization dtype deviation"):
        verify_sealed_eval_quantized_storage(
            bad_dequant, stack.torch, reward_view, stage=stages, linear4bit_type=_FakeLinear4bit
        )
