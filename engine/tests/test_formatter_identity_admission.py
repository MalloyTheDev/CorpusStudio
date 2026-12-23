"""Lane-parametrized tests for sealed formatter identity verification (#919)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from corpus_studio.platform.execution_config import (
    ExecutionConfigurationError,
    formatter_identity,
    preference_formatter_identity,
    rollout_formatter_identity,
    verify_sealed_formatter,
)
from corpus_studio.platform.runners import demo_training_plan
from corpus_studio.training.sealed_inputs import VerifiedDataset


def _sealed_config_for_lane(lane: str) -> Any:
    if lane == "training":
        cfg = demo_training_plan().resolved_execution
        assert cfg is not None
        fid, fsha = formatter_identity(cfg.data.dataset_format)
        return cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"formatter_id": fid, "formatter_sha256": fsha})}
        )
    if lane == "preference":
        from test_preference_execution_config import _dpo_config

        cfg = _dpo_config()
        fid, fsha = preference_formatter_identity()
        return cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"formatter_id": fid, "formatter_sha256": fsha})}
        )
    if lane == "reward":
        from test_reward_execution_config import _reward_config

        cfg = _reward_config()
        fid, fsha = preference_formatter_identity()
        return cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"formatter_id": fid, "formatter_sha256": fsha})}
        )
    if lane == "rollout":
        from test_rollout_execution_config import _rollout_config

        cfg = _rollout_config()
        fid, fsha = rollout_formatter_identity()
        return cfg.model_copy(
            update={
                "experience": cfg.experience.model_copy(
                    update={"formatter_id": fid, "formatter_sha256": fsha}
                )
            }
        )
    if lane == "full_finetune":
        from test_full_finetune_execution_config import _ff_config

        cfg = _ff_config()
        fid, fsha = formatter_identity(cfg.data.dataset_format)
        return cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"formatter_id": fid, "formatter_sha256": fsha})}
        )
    raise ValueError(f"unknown lane: {lane}")


def _tamper_formatter(cfg: Any, lane: str, *, field: str, value: str) -> Any:
    if lane == "rollout":
        return cfg.model_copy(update={"experience": cfg.experience.model_copy(update={field: value})})
    return cfg.model_copy(update={"data": cfg.data.model_copy(update={field: value})})


@pytest.mark.parametrize("lane", ["training", "preference", "reward", "rollout", "full_finetune"])
def test_verify_sealed_formatter_admits_and_refuses_every_lane(lane: str) -> None:
    cfg = _sealed_config_for_lane(lane)
    fid, fsha = verify_sealed_formatter(cfg)
    assert fid and len(fsha) == 64

    bad_hash = _tamper_formatter(cfg, lane, field="formatter_sha256", value="f" * 64)
    with pytest.raises(
        ExecutionConfigurationError,
        match="sealed formatter identity does not match this worker implementation",
    ):
        verify_sealed_formatter(bad_hash)

    bad_id = _tamper_formatter(cfg, lane, field="formatter_id", value="corpus-studio:tampered-v0")
    with pytest.raises(
        ExecutionConfigurationError,
        match="sealed formatter identity does not match this worker implementation",
    ):
        verify_sealed_formatter(bad_id)


@pytest.mark.parametrize("lane", ["preference", "reward", "rollout", "full_finetune"])
def test_workers_refuse_mismatched_formatter_before_torch_import(
    lane: str, tmp_path: Path
) -> None:
    from test_sealed_loader_admission import _execution, _sealed_plan

    cfg = _execution(_sealed_plan(tmp_path, lane))
    tampered = _tamper_formatter(cfg, lane, field="formatter_sha256", value="0" * 64)
    dataset = VerifiedDataset(
        location=cfg.inputs.dataset.location,
        content_sha256=cfg.inputs.dataset.content_sha256 or ("a" * 64),
        rows=({"prompt": "p", "chosen": "c", "rejected": "r"},),
        byte_count=0,
    )

    if lane == "preference":
        from corpus_studio.training.preference_worker import PreferenceWorkerError, run_preference

        with pytest.raises(PreferenceWorkerError, match="sealed formatter identity"):
            run_preference(tampered, dataset=dataset)
    elif lane == "reward":
        from corpus_studio.training.reward_worker import RewardWorkerError, run_reward

        with pytest.raises(RewardWorkerError, match="sealed formatter identity"):
            run_reward(tampered, dataset=dataset)
    elif lane == "rollout":
        from corpus_studio.training.rollout_worker import RolloutWorkerError, run_rollout

        with pytest.raises(RolloutWorkerError, match="sealed formatter identity"):
            run_rollout(tampered, dataset=dataset)
    else:
        from corpus_studio.training.full_finetune_trainer import (
            FullFinetuneError,
            run_full_finetune,
        )

        with pytest.raises(FullFinetuneError, match="sealed formatter identity"):
            run_full_finetune(tampered, dataset=dataset)
