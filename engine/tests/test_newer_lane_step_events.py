"""Tests for newer-lane step events, preflight supervision, event-bound admission, and cancel (#942)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_subprocess_variant_admission import (
    EXECUTABLE_LANES,
    VARIANT_LANES,
    _executable_plan,
    _admit,
    _binding,
    _event_messages,
    _genuine_terminal,
    _hello_body,
    _plan,
    _step_events_for,
)

from corpus_studio.platform.contracts import EventMetrics, RunEvent
from corpus_studio.platform.enums import FailureTaxonomy, StageMarker
from corpus_studio.platform.runners import (
    FullFinetuneRunner,
    PreferenceRunner,
    PretrainingRunner,
    RewardRunner,
    RolloutRunner,
)
from corpus_studio.platform.subprocess_supervisor import execute_run_subprocess
from corpus_studio.platform.supervisor import (
    CancelToken,
    RunnerFailure,
    execute_run,
    validate_step_event_binding,
)


def _timed_worker_argv(script: str, hello_body: dict[str, Any]) -> list[str]:
    return [sys.executable, "-c", script, json.dumps(hello_body)]


_PREFLIGHT_STALL_SCRIPT = """
import json, sys, time
hello_body = json.loads(sys.argv[1])
def send(msg_type, body, mid, cid=None):
    msg = {"protocol_version": "2.0.0", "direction": "worker_to_core", "type": msg_type, "message_id": mid, "body": body}
    if cid is not None:
        msg["correlation_id"] = cid
    print(json.dumps(msg), flush=True)
send("hello", hello_body, "h1")
raw = json.loads(sys.stdin.readline())
rid = raw["body"]["run_id"]
cid = raw.get("correlation_id") or raw.get("message_id")
ehash = None
plan = raw["body"]["plan"]
for k in ("resolved_execution", "resolved_preference_execution", "resolved_reward_execution", "resolved_rollout_execution", "resolved_full_finetune_execution", "resolved_pretraining_execution"):
    if plan.get(k) is not None:
        ehash = plan[k]["configuration_hash"]
        break
send("run_accepted", {"run_id": rid, "pid": 1, "execution_configuration_hash": ehash}, "a1", cid)
send("event", {"contract_version": "1.0.0", "run_id": rid, "seq": 1, "emitted_at": "2026-01-01T00:00:00+00:00", "event_type": "stage", "stage": "model_load", "message": "loading weights"}, "e1", cid)
time.sleep(5.0)
"""

_SILENCE_STALL_SCRIPT = """
import json, sys, time
hello_body = json.loads(sys.argv[1])
def send(msg_type, body, mid, cid=None):
    msg = {"protocol_version": "2.0.0", "direction": "worker_to_core", "type": msg_type, "message_id": mid, "body": body}
    if cid is not None:
        msg["correlation_id"] = cid
    print(json.dumps(msg), flush=True)
send("hello", hello_body, "h1")
raw = json.loads(sys.stdin.readline())
rid = raw["body"]["run_id"]
cid = raw.get("correlation_id") or raw.get("message_id")
ehash = None
plan = raw["body"]["plan"]
for k in ("resolved_execution", "resolved_preference_execution", "resolved_reward_execution", "resolved_rollout_execution", "resolved_full_finetune_execution", "resolved_pretraining_execution"):
    if plan.get(k) is not None:
        ehash = plan[k]["configuration_hash"]
        break
send("run_accepted", {"run_id": rid, "pid": 1, "execution_configuration_hash": ehash}, "a1", cid)
send("event", {"contract_version": "1.0.0", "run_id": rid, "seq": 1, "emitted_at": "2026-01-01T00:00:00+00:00", "event_type": "stage", "stage": "optimizer_created", "message": "optimizer ready"}, "e1", cid)
time.sleep(5.0)
"""

_HEALTHY_STEPS_SCRIPT = """
import json, sys, time
payload = json.loads(sys.argv[1])
hello_body = payload["hello"]
events = payload["events"]
terminal = payload["terminal"]
delay = payload["delay"]
def send(msg_type, body, mid, cid=None):
    msg = {"protocol_version": "2.0.0", "direction": "worker_to_core", "type": msg_type, "message_id": mid, "body": body}
    if cid is not None:
        msg["correlation_id"] = cid
    print(json.dumps(msg), flush=True)
send("hello", hello_body, "h1")
raw = json.loads(sys.stdin.readline())
rid = raw["body"]["run_id"]
cid = raw.get("correlation_id") or raw.get("message_id")
send("run_accepted", {"run_id": rid, "pid": 1, "execution_configuration_hash": payload["ehash"]}, "a1", cid)
for idx, (mtype, mbody) in enumerate(events, start=1):
    time.sleep(delay)
    send(mtype, mbody, f"e{idx}", cid)
send(terminal[0], terminal[1], "t1", cid)
"""


@pytest.mark.parametrize("lane", sorted(EXECUTABLE_LANES))
def test_non_sft_preflight_overrun_is_timeout_not_kernel_stall(tmp_path: Path, lane: str) -> None:
    plan = _plan(lane, tmp_path / "out")
    result = execute_run_subprocess(
        plan,
        run_id=f"run-pf-{lane}",
        worker_argv=_timed_worker_argv(_PREFLIGHT_STALL_SCRIPT, _hello_body(plan)),
        silence_timeout_s=0.15,
        preflight_timeout_s=0.4,
        capture_stderr=False,
    )
    assert result.manifest.failure is not None
    assert result.manifest.failure.taxonomy == FailureTaxonomy.TIMEOUT
    assert result.manifest.failure.stage == StageMarker.model_load


@pytest.mark.parametrize("lane", sorted(EXECUTABLE_LANES))
def test_non_sft_silence_after_optimizer_created_is_kernel_stall(tmp_path: Path, lane: str) -> None:
    plan = _plan(lane, tmp_path / "out")
    result = execute_run_subprocess(
        plan,
        run_id=f"run-stall-{lane}",
        worker_argv=_timed_worker_argv(_SILENCE_STALL_SCRIPT, _hello_body(plan)),
        silence_timeout_s=0.2,
        preflight_timeout_s=5.0,
        capture_stderr=False,
    )
    assert result.manifest.failure is not None
    assert result.manifest.failure.taxonomy == FailureTaxonomy.KERNEL_STALL


@pytest.mark.parametrize("lane", ["preference", "reward", "full_finetune", "pretraining"])
def test_non_sft_healthy_step_stream_survives_beyond_both_timeouts(tmp_path: Path, lane: str) -> None:
    plan, rid, manifest, artifacts = _genuine_terminal(lane, tmp_path)
    ev_msgs = _event_messages(_step_events_for(plan, rid, manifest))
    term_msg = (
        "terminal_result",
        {
            "run_id": rid,
            "outcome": "PASS",
            "run_manifest": manifest.model_dump(mode="json"),
            "artifacts": [a.model_dump(mode="json") for a in artifacts],
            "failure": None,
        },
    )
    # 4 events * 0.12s = 0.48s > both silence_timeout_s (0.3s) and preflight_timeout_s (0.3s),
    # while each inter-step gap (0.12s) stays below silence_timeout_s.
    payload = {
        "hello": _hello_body(plan),
        "ehash": _binding(plan).configuration_hash,
        "events": ev_msgs,
        "terminal": term_msg,
        "delay": 0.12,
    }
    result = execute_run_subprocess(
        plan,
        run_id=rid,
        worker_argv=[sys.executable, "-c", _HEALTHY_STEPS_SCRIPT, json.dumps(payload)],
        silence_timeout_s=0.35,
        preflight_timeout_s=0.35,
        capture_stderr=False,
    )
    assert result.manifest.state == "succeeded", result.manifest.failure


@pytest.mark.parametrize("lane", VARIANT_LANES)
def test_parent_rejects_variant_terminal_without_optimizer_or_step_events(
    tmp_path: Path, lane: str
) -> None:
    plan, rid, manifest, artifacts = _genuine_terminal(lane, tmp_path)

    # Missing optimizer_created event
    with pytest.raises(RunnerFailure, match="exactly one real optimizer-created event") as exc_opt:
        _admit(plan, rid, manifest, artifacts, events=[])
    assert exc_opt.value.taxonomy == FailureTaxonomy.OPTIMIZER_FAILURE

    # optimizer_created present, but wrong step loss in metric event
    good_events = _step_events_for(plan, rid, manifest)
    tampered_events = [good_events[0]] + [
        ev.model_copy(update={"metrics": EventMetrics(loss=99.0)})
        if ev.event_type == "metric"
        else ev
        for ev in good_events[1:]
    ]
    with pytest.raises(RunnerFailure, match="RunEvent losses do not provide") as exc_loss:
        _admit(plan, rid, manifest, artifacts, events=tampered_events)
    assert exc_loss.value.taxonomy == FailureTaxonomy.LOSS_EVIDENCE_FAILURE


@pytest.mark.parametrize("lane", ["preference", "reward", "full_finetune", "pretraining", "rollout"])
def test_in_process_cancel_aborts_newer_lane_within_one_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str
) -> None:
    plan = _executable_plan(lane, tmp_path / "out", tmp_path / "data") if lane == "pretraining" else _plan(lane, tmp_path / "out")
    cancel = CancelToken()
    steps_seen: list[int] = []

    def _fake_worker(*_args: Any, **kwargs: Any) -> Any:
        stage_cb = kwargs.get("stage_callback")
        step_cb = kwargs.get("step_callback")
        should_cancel = kwargs.get("should_cancel")
        if stage_cb is not None:
            stage_cb("optimizer_created", "optimizer initialized")
        for step in (1, 2, 3):
            steps_seen.append(step)
            if step_cb is not None:
                step_cb(step, 0.5)
            cancel.cancel()
            if should_cancel is not None and should_cancel():
                from corpus_studio.training.trainer import WorkerCancelledError

                raise WorkerCancelledError("cancelled")
        raise AssertionError("worker did not abort after cancel")

    import corpus_studio.platform.runners as runners_mod

    monkeypatch.setattr(runners_mod, "_admit_sealed_loader", lambda *_a, **_k: None)
    monkeypatch.setattr(runners_mod, "_verify_sealed_dataset", lambda *_a, **_k: None)

    if lane == "preference":
        monkeypatch.setattr("corpus_studio.training.preference_worker.run_preference", _fake_worker)
        runner: Any = PreferenceRunner()
    elif lane == "reward":
        monkeypatch.setattr("corpus_studio.training.reward_worker.run_reward", _fake_worker)
        runner = RewardRunner()
    elif lane == "rollout":
        monkeypatch.setattr("corpus_studio.training.rollout_worker.run_rollout", _fake_worker)
        runner = RolloutRunner()
    elif lane == "full_finetune":
        monkeypatch.setattr(
            "corpus_studio.training.full_finetune_trainer.run_full_finetune", _fake_worker
        )
        runner = FullFinetuneRunner()
    else:
        monkeypatch.setattr(
            "corpus_studio.training.pretraining_trainer.run_pretraining", _fake_worker
        )
        runner = PretrainingRunner(cpu_toy=True, corpus_root=tmp_path / "data")

    if lane == "rollout":
        # Rollout is still gated at verify_runner_lane; drive runner.run with RunContext directly.
        from corpus_studio.platform.supervisor import RunCancelled, RunContext

        events: list[RunEvent] = []
        ctx = RunContext(plan=plan, run_id="run-cancel-rollout", sink=events.append, cancel=cancel)
        with pytest.raises(RunCancelled):
            runner.run(ctx)
        assert steps_seen == [1]
    else:
        result = execute_run(plan, runner, run_id=f"run-cancel-{lane}", cancel=cancel)
        assert result.manifest.state == "cancelled"
        assert steps_seen == [1]


def test_validate_step_event_binding_rejects_metric_before_optimizer() -> None:
    from types import SimpleNamespace

    from corpus_studio.platform.contracts import OptimizerStepLossEvidence

    ev_metric_early = RunEvent(
        run_id="r1",
        seq=1,
        emitted_at="2026-01-01T00:00:00+00:00",
        event_type="metric",
        optimizer_step=1,
        metrics=EventMetrics(loss=0.5),
        message="[1] step",
    )
    ev_opt_late = RunEvent(
        run_id="r1",
        seq=2,
        emitted_at="2026-01-01T00:00:00+00:00",
        event_type="stage",
        stage=StageMarker.optimizer_created,
        message="optimizer",
    )
    fake_exec = SimpleNamespace(
        optimizer_created=True,
        step_losses=[OptimizerStepLossEvidence(optimizer_step=1, loss=0.5)],
    )
    with pytest.raises(RunnerFailure, match="must follow optimizer creation"):
        validate_step_event_binding([ev_metric_early, ev_opt_late], fake_exec)
