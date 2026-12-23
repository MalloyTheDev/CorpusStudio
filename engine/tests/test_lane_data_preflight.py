"""Torch-free pre-weight data preflight tests for DPO, reward, and rollout (#937)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from _sealed_loader_fakes import FakeTorch
from test_platform_planner import _REWARD_BASE, _REWARD_BRINGUP, _plan, _profile, _report

from corpus_studio.platform.enums import FailureTaxonomy, StageMarker
from corpus_studio.platform.execution_config import (
    preference_execution_configuration_hash_for,
    reward_execution_configuration_hash_for,
    stable_file_sha256,
)
from corpus_studio.platform.planner import compute_plan_hash, run_plan_hash_payload
from corpus_studio.platform.runners import (
    PreferenceRunner,
    RewardRunner,
    RolloutRunner,
)
from corpus_studio.platform.supervisor import CancelToken, RunContext, RunnerFailure

_REWARD_SOURCE = {
    "reward_source_manifest": str(
        _REWARD_BRINGUP / "runs/run-reward-sealed-0001/RunManifest.json"
    ),
    "reward_source_plan": str(_REWARD_BRINGUP / "reward-bringup.RunPlan.json"),
}


class _StopBeforeModel(Exception):
    """Sentinel raised if a fake model loader or kernel probe is reached."""


class _WordTok:
    eos_token = "<eos>"
    eos_token_id = 1
    pad_token = "<eos>"
    pad_token_id = 1
    chat_template = "chat"

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        words = [w for w in text.split() if w]
        return {"input_ids": [10 + i for i in range(len(words))]}

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        del tokenize
        body = " ".join(m["content"] for m in msgs)
        return body + (" gen" if add_generation_prompt else "")


def _install_spies(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    fake_torch = FakeTorch()

    def _module(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    class _TokLoader:
        @staticmethod
        def from_pretrained(*_a: Any, **_k: Any) -> _WordTok:
            calls.append("tokenizer_load")
            return _WordTok()

    class _FailModelLoader:
        @staticmethod
        def from_pretrained(*_a: Any, **_k: Any) -> Any:
            calls.append("model_load")
            raise _StopBeforeModel("model_load reached")

    transformers = _module(
        "transformers",
        AutoTokenizer=_TokLoader,
        AutoModelForCausalLM=_FailModelLoader,
        AutoModelForSequenceClassification=_FailModelLoader,
        BitsAndBytesConfig=lambda **_k: None,
    )
    peft = _module(
        "peft",
        LoraConfig=object,
        PeftModel=_FailModelLoader,
        get_peft_model=object,
        get_peft_model_state_dict=object,
        prepare_model_for_kbit_training=object,
    )
    for name, mod in (
        ("torch", fake_torch),
        ("torch.nn", fake_torch.nn),
        ("torch.nn.functional", fake_torch.nn.functional),
        ("torch.nn.attention", fake_torch.nn.attention),
        ("transformers", transformers),
        ("peft", peft),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    import corpus_studio.training.sealed_loader as sl

    def _spy_prepare(*_a: Any, **_k: Any) -> None:
        calls.append("prepare_sealed_attention")
        raise _StopBeforeModel("prepare_sealed_attention reached")

    monkeypatch.setattr(sl, "prepare_sealed_attention", _spy_prepare)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return stable_file_sha256(path)


def _build_plan(
    tmp_path: Path,
    lane: str,
    rows: list[dict[str, Any]],
    *,
    sequence_len: int = 16,
    truncation_allowed: bool = False,
) -> Any:
    data = tmp_path / f"{lane}.jsonl"
    sha = _write_jsonl(data, rows)
    extra: dict[str, Any]
    if lane == "preference":
        extra = {"task_type": "preference", "objective_id": "dpo_qlora"}
    elif lane == "reward":
        extra = {"task_type": "reward", "objective_id": "reward_model"}
    else:
        extra = {
            "task_type": "grpo",
            "objective_id": "grpo",
            "base_model": _REWARD_BASE,
            **_REWARD_SOURCE,
        }
    return _plan(
        _profile(cc_major=8),
        _report(),
        dataset_path=str(data),
        dataset_content_sha256=sha,
        sequence_len=sequence_len,
        truncation_allowed=truncation_allowed,
        **extra,
    )


def _run_through_runner(plan: Any, lane: str) -> tuple[list[Any], RunnerFailure | None]:
    events: list[Any] = []
    ctx = RunContext(
        plan=plan,
        run_id=f"run-{lane}-937",
        sink=events.append,
        cancel=CancelToken(),
    )
    runner: Any = (
        PreferenceRunner()
        if lane == "preference"
        else RewardRunner()
        if lane == "reward"
        else RolloutRunner()
    )
    try:
        runner.run(ctx)
    except RunnerFailure as exc:
        return events, exc
    except _StopBeforeModel:
        return events, None
    return events, None


@pytest.mark.parametrize("lane", ["preference", "reward", "rollout"])
def test_overlength_data_refused_before_kernel_probe_or_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    calls: list[str] = []
    _install_spies(monkeypatch, calls)
    long_text = " ".join(f"w{i}" for i in range(40))
    if lane in {"preference", "reward"}:
        rows = [
            {"prompt": f"short q {i}", "chosen": "ok", "rejected": "no"} for i in range(5)
        ] + [{"prompt": "short q last", "chosen": long_text, "rejected": "no"}]
    else:
        rows = [
            {"messages": [{"role": "user", "content": f"short q {i}"}]} for i in range(5)
        ] + [{"messages": [{"role": "user", "content": long_text}]}]

    plan = _build_plan(tmp_path, lane, rows, sequence_len=16, truncation_allowed=False)
    _events, err = _run_through_runner(plan, lane)

    assert err is not None
    assert err.taxonomy == FailureTaxonomy.UNSUPPORTED_CONFIGURATION
    assert err.stage == StageMarker.truncation_analysis
    assert "prepare_sealed_attention" not in calls
    assert "model_load" not in calls
    assert calls == ["tokenizer_load"]


@pytest.mark.parametrize("lane", ["preference", "reward"])
def test_pair_exceeding_sealed_data_max_length_below_max_sequence_len_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    calls: list[str] = []
    _install_spies(monkeypatch, calls)
    medium_resp = " ".join(f"t{i}" for i in range(12))
    rows = [{"prompt": f"q {i}", "chosen": medium_resp, "rejected": "no"} for i in range(6)]
    plan = _build_plan(tmp_path, lane, rows, sequence_len=64, truncation_allowed=False)

    if lane == "preference":
        cfg = plan.resolved_preference_execution
        assert cfg is not None
        tight = cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"max_length": 8, "max_prompt_length": 4})}
        )
        tight = tight.model_copy(
            update={"configuration_hash": preference_execution_configuration_hash_for(tight)}
        )
        draft = plan.model_copy(update={"resolved_preference_execution": tight})
    else:
        cfg = plan.resolved_reward_execution
        assert cfg is not None
        tight = cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"max_length": 8, "max_prompt_length": 4})}
        )
        tight = tight.model_copy(
            update={"configuration_hash": reward_execution_configuration_hash_for(tight)}
        )
        draft = plan.model_copy(update={"resolved_reward_execution": tight})
    plan = draft.model_copy(update={"plan_hash": compute_plan_hash(run_plan_hash_payload(draft))})

    _events, err = _run_through_runner(plan, lane)
    assert err is not None
    assert err.taxonomy == FailureTaxonomy.UNSUPPORTED_CONFIGURATION
    assert err.stage == StageMarker.truncation_analysis
    assert "prepare_sealed_attention" not in calls
    assert "model_load" not in calls


@pytest.mark.parametrize("lane", ["preference", "reward", "rollout"])
def test_allow_truncation_emits_structured_truncation_analysis_payload_before_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    calls: list[str] = []
    _install_spies(monkeypatch, calls)
    long_text = " ".join(f"w{i}" for i in range(40))
    if lane in {"preference", "reward"}:
        rows = [{"prompt": f"short q {i}", "chosen": long_text, "rejected": "no"} for i in range(6)]
    else:
        rows = [{"messages": [{"role": "user", "content": long_text}]} for _ in range(6)]

    plan = _build_plan(tmp_path, lane, rows, sequence_len=16, truncation_allowed=True)
    events, err = _run_through_runner(plan, lane)
    assert err is None
    assert "prepare_sealed_attention" in calls

    trunc_events = [
        e
        for e in events
        if getattr(e, "stage", None) == StageMarker.truncation_analysis
        and isinstance(getattr(e, "payload", None), dict)
        and "ledger_sha256" in e.payload
    ]
    assert len(trunc_events) == 1
    payload = trunc_events[0].payload
    assert payload["truncation_policy"] == "allow"
    assert payload["sealed_rows"] == 6
    assert payload["ledger"]["dropped_tokens"] > 0
    assert len(payload["ledger_sha256"]) == 64
    assert payload["execution_configuration_hash"]
