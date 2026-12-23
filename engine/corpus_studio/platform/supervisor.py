"""The headless run supervisor — platform slice 3.

Consumes an immutable :class:`RunPlan`, executes it through a pluggable in-process
:class:`Runner`, streams :class:`RunEvent` envelopes (monotonic per-run ``seq``) to an injectable
sink, classifies the terminal outcome into the :class:`FailureTaxonomy`, and produces a crash-safe
:class:`RunManifest` (written with the atomic temp-then-replace convention proven in
``training.run_registry``, and its terminal state machine — ``succeeded / failed / cancelled``).

This is the first vertical that actually CONSUMES a ``RunPlan`` and EMITS the ``RunEvent`` stream the
whole platform boundary was designed around — dismantling the "the UI owns the trainer process"
gap that slices 1 (contracts) and 2 (env probes) only described.

Dependency-light: this module imports only the platform contracts + the standard library — there is
**no torch import at module load**. The :class:`EchoRunner` is a no-op that proves the harness (seq
ordering, terminal classification, manifest write, cancellation) on a core-only install with no GPU
and no ``[train]`` extra. Real runners (the cpu-toy / GPU trainer, which lazy-import the heavy stack)
plug into the same :class:`Runner` seam in a later slice.
"""

from __future__ import annotations

import math

import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

from corpus_studio.platform.artifacts import build_artifact_manifest, write_artifact_manifest
from corpus_studio.platform.common import HashRef, MemoryMetrics, Ref, new_uuid7_id
from corpus_studio.platform.contracts import (
    CheckpointResumeRequest,
    ArtifactManifest,
    EventMetrics,
    FailureRecord,
    FitClassification,
    OptimizerStepLossEvidence,
    PreferenceSuccessEvidence,
    PretrainingSuccessEvidence,
    RewardSuccessEvidence,
    RolloutSuccessEvidence,
    RunEvent,
    RunManifest,
    RunPlan,
    record_id_portability_error,
    TrainingExecutionEvidence,
    TrainingSuccessEvidence,
)
from corpus_studio.platform.enums import FailureTaxonomy, StageMarker

EventType = Literal[
    "stage",
    "metric",
    "log",
    "warning",
    "checkpoint_written",
    "eval_result",
    "artifact_produced",
    "heartbeat",
    "terminal",
]

RunState = Literal["prepared", "running", "succeeded", "failed", "cancelled", "interrupted"]

_ID_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _now_iso() -> str:
    """UTC ISO-8601 timestamp — mirrors ``platform.profiler._now_iso`` (which is private there)."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_id(value: str) -> str:
    """Coerce an arbitrary string into a value matching ``RunManifest.run_id`` (``_RECORD_ID``).

    Unsafe characters become ``-``; an id that cleans to nothing becomes ``run``. An id that cleans to
    dots only (``.``, ``..``, ...) is REFUSED with ``ValueError``: as a path component it names the
    runs folder itself or its parent, so the run record would land outside ``<out>/runs/<id>/`` and
    overwrite the output root's own ``RunManifest.json`` / ``RunEvents.jsonl`` (issue #908). A trailing
    dot or a Windows reserved device name (``CON``, ``nul.txt``, ``com1``) is refused the same way:
    Windows strips the dot or reserves the name, so the id cannot name a distinct directory. There is
    no faithful safe spelling of such an id, so it is refused rather than silently renamed."""
    cleaned = _ID_UNSAFE.sub("-", value).strip("-")
    if cleaned and not cleaned.strip("."):
        raise ValueError(
            f"run id {value!r} consists only of dots and cannot name a run record directory"
        )
    if cleaned:
        reason = record_id_portability_error(cleaned)
        if reason is not None:
            raise ValueError(reason)
    return cleaned or "run"


def run_record_directory(root: str | Path, run_id: str) -> Path:
    """Return the collision-free platform record directory for one immutable run instance.

    The result is always exactly one path component below ``<root>/runs``; an id that would resolve
    anywhere else raises ``ValueError`` (see :func:`_sanitize_id`)."""

    runs_root = Path(root) / "runs"
    record_dir = runs_root / _sanitize_id(run_id)
    # Defense in depth: the sanitized id has no separators and is not all dots, so this cannot fail
    # today. It keeps the containment guarantee explicit if the id rules ever change.
    if record_dir.parent != runs_root or record_dir.name in {"", ".", ".."}:
        raise ValueError(f"run id {run_id!r} does not resolve to a directory inside {runs_root}")
    return record_dir


# --------------------------------------------------------------------------------------------------
# Cancellation + runner-failure signalling
# --------------------------------------------------------------------------------------------------
class CancelToken:
    """A cooperative cancellation token (a ``threading.Event`` under the hood) that a runner polls
    between units of work. Cancelling is idempotent; a runner that observes :attr:`cancelled` must
    stop promptly and raise :class:`RunCancelled`."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class RunCancelled(Exception):
    """Raised by a cooperative runner when it observes cancellation — the supervisor maps it to the
    ``cancelled`` terminal state (no :class:`FailureRecord`, since a cancel is not a failure)."""


class RunnerFailure(Exception):
    """A classified runner failure. Carries the taxonomy/stage the supervisor records in the
    manifest's :class:`FailureRecord` — so "it died" becomes an actionable category."""

    def __init__(
        self,
        message: str,
        *,
        taxonomy: FailureTaxonomy = FailureTaxonomy.FAIL,
        stage: StageMarker | None = None,
        remediation: str | None = None,
        exit_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.taxonomy = taxonomy
        self.stage = stage
        self.remediation = remediation
        self.exit_code = exit_code


# --------------------------------------------------------------------------------------------------
# Produced artifacts + the event sink/context handed to a runner
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ProducedArtifact:
    """A weight artifact a runner produced. The supervisor records the id on the manifest; the
    platform NEVER moves/copies/deletes the underlying bytes (a full ``ArtifactManifest`` write is a
    later slice)."""

    artifact_id: str
    kind: str = "adapter"
    path: str = ""
    # Whether the producing backend reloaded these exported weights from disk and asserted equivalence
    # to the trained export state (feeds ArtifactManifest.reload_verified). Set by the runner; stays
    # False when the artifact cannot be independently reloaded to the same canonical state.
    reload_verified: bool = False


RunEventSink = Callable[[RunEvent], None]


class TelemetryControl(Protocol):
    """The narrow control surface the supervisor drives on an attached measurement sampler: it marks
    the warm-up/measured boundary from the authoritative event stream. The supervisor never samples;
    it only tells the sampler which phase/step the run is in. Kept as a Protocol so the supervisor
    imports nothing from :mod:`corpus_studio.platform.telemetry` (both stay dependency-light)."""

    def set_phase(self, phase: str) -> None: ...

    def mark_step(self, optimizer_step: int | None, phase: str | None = None) -> None: ...


RUN_EVENTS_FILENAME = "RunEvents.jsonl"


def _append_event_line(handle: Any, event: RunEvent) -> None:
    """Append one RunEvent as a JSON line and flush, so the durable raw event stream is crash-safe to
    at most a lost trailing line, never a torn record.

    ``handle`` MUST have been opened with ``newline=""`` so this LF terminator reaches disk verbatim
    on every platform; the raw event log is digested as its on-disk bytes."""

    handle.write(event.model_dump_json() + "\n")
    handle.flush()


class RunContext:
    """Handed to a :class:`Runner`. The runner emits telemetry with the ``emit_*`` helpers (the
    ``seq`` + timestamp are assembled here, never by the runner) and polls :attr:`cancelled`."""

    def __init__(
        self,
        plan: RunPlan,
        run_id: str,
        sink: RunEventSink,
        cancel: CancelToken,
        clock: Callable[[], str] = _now_iso,
        resume: CheckpointResumeRequest | None = None,
        worker_wheel_sha256: str | None = None,
    ) -> None:
        self.plan = plan
        self.run_id = run_id
        self._sink = sink
        self._cancel = cancel
        self._clock = clock
        self._seq = 0
        # A checkpoint RESUME request (exact-lineage) the runner threads to the trainer, or None for a
        # fresh run. The trainer verifies it (integrity + request pin) before restoring anything.
        self.resume = resume
        # The executing worker's sealed wheel sha256 (managed tier), threaded from the environment lock
        # so an intermediate checkpoint binds the exact worker BYTES; None for an unmanaged run.
        self.worker_wheel_sha256 = worker_wheel_sha256
        # The intermediate checkpoints the run produced (recorded on the RunManifest for discovery/resume).
        self.checkpoints: list[str] = []
        # A runner may set the MEASURED fit (from the watchdog's observed peak) — the post-run
        # reconciliation of the calibrator's *predicted* fit. The supervisor records it on the manifest.
        self.final_fit: FitClassification | None = None
        # The training runner may report an observed peak and trainer-side execution evidence, but it
        # cannot promote either to success. ``execute_run`` owns the output/artifact gates and is the
        # only layer that may create TrainingSuccessEvidence or a proven native fit.
        self.measured_peak: MemoryMetrics | None = None
        self.training_execution_evidence: TrainingExecutionEvidence | None = None
        # A pretraining runner reports the worker-proposed full-model success evidence; execute_run
        # RE-VERIFIES it (reload the saved model.safetensors, re-hash, compare to the sealed trained
        # state) before it may reach the manifest - the runner cannot self-admit a success.
        self.pretraining_success_evidence: PretrainingSuccessEvidence | None = None
        # A preference (DPO) runner reports the worker-proposed adapter success evidence; execute_run
        # RE-VERIFIES it (reload the saved adapter, re-hash, compare to the sealed trained state) before
        # it may reach the manifest - the runner cannot self-admit a success.
        self.preference_success_evidence: PreferenceSuccessEvidence | None = None
        # A full-parameter SFT runner reports the worker-proposed full-model success evidence (reused
        # full-model shape); execute_run RE-VERIFIES it (reload model.safetensors, re-hash, compare) before
        # it may reach the manifest.
        self.full_finetune_success_evidence: PretrainingSuccessEvidence | None = None
        # A reward-model runner reports the worker-proposed SEQ_CLS adapter (+ scalar score head) success
        # evidence; execute_run RE-VERIFIES it (reload the saved adapter, re-hash, compare to the sealed
        # trained state) before it may reach the manifest - the runner cannot self-admit a success.
        self.reward_success_evidence: RewardSuccessEvidence | None = None
        # An on-policy RL (GRPO) runner reports the worker-proposed CAUSAL_LM policy-adapter success
        # evidence; execute_run RE-VERIFIES it (reload the saved adapter, re-hash, compare to the sealed
        # trained state) before it may reach the manifest - the runner cannot self-admit a success.
        self.rollout_success_evidence: RolloutSuccessEvidence | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancel.cancelled

    def _event(self, event_type: EventType, **fields: Any) -> RunEvent:
        event = RunEvent(
            event_type=event_type,
            run_id=self.run_id,
            seq=self._seq,
            emitted_at=self._clock(),
            **fields,
        )
        self._seq += 1
        self._sink(event)
        return event

    def emit_stage(
        self,
        marker: StageMarker,
        message: str | None = None,
        *,
        payload: dict[str, Any] | None = None,
    ) -> RunEvent:
        """Emit a stage event. ``payload`` carries structured evidence for that stage (for example the
        digest of the dataset bytes a worker verified and consumed) on the durable event stream."""
        return self._event("stage", stage=marker, message=message, payload=payload)

    def emit_metric(
        self,
        *,
        optimizer_step: int | None = None,
        loss: float | None = None,
        metrics: EventMetrics | None = None,
        message: str | None = None,
    ) -> RunEvent:
        if metrics is None and loss is not None:
            metrics = EventMetrics(loss=loss)
        return self._event(
            "metric", optimizer_step=optimizer_step, metrics=metrics, message=message
        )

    def emit_log(self, message: str) -> RunEvent:
        return self._event("log", message=message)

    def emit_warning(self, message: str) -> RunEvent:
        return self._event("warning", message=message)

    def emit_artifact(self, artifact: ProducedArtifact) -> RunEvent:
        return self._event(
            "artifact_produced",
            message=f"{artifact.kind}:{artifact.path}",
            payload={
                "artifact_id": artifact.artifact_id,
                "kind": artifact.kind,
                "path": artifact.path,
            },
        )

    def emit_terminal(self, state: RunState, message: str | None = None) -> RunEvent:
        return self._event("terminal", message=message or state, payload={"state": state})


# --------------------------------------------------------------------------------------------------
# The Runner protocol + the dependency-light EchoRunner
# --------------------------------------------------------------------------------------------------
class Runner(Protocol):
    """The pluggable unit of work. A runner performs the run, emitting telemetry through ``ctx`` and
    returning the artifacts it produced; it raises :class:`RunCancelled` on cooperative cancel or
    :class:`RunnerFailure` (or any exception) on failure."""

    name: str

    def run(self, ctx: RunContext) -> Sequence[ProducedArtifact]: ...


class EchoRunner:
    """A no-op runner that emits a canned ``process_start`` → ``metric``×N → ``export`` script so the
    supervisor is provable end-to-end on a core-only install (no GPU, no ``[train]`` extra). It does
    no real work; it exists to prove the harness, not to train."""

    name = "echo"

    def __init__(self, steps: int = 3) -> None:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        self.steps = steps

    def run(self, ctx: RunContext) -> Sequence[ProducedArtifact]:
        ctx.emit_stage(StageMarker.process_start, "echo run started")
        for step in range(1, self.steps + 1):
            if ctx.cancelled:
                raise RunCancelled
            ctx.emit_metric(
                optimizer_step=step,
                loss=round(1.0 / step, 4),
                message=f"[{step}/{self.steps}] step",
            )
        ctx.emit_stage(StageMarker.export, "echo run complete")
        return []


# --------------------------------------------------------------------------------------------------
# The supervisor
# --------------------------------------------------------------------------------------------------
@dataclass
class SupervisedRun:
    """The outcome of one supervised execution: the terminal :class:`RunManifest`, the full ordered
    :class:`RunEvent` stream that produced it, and an :class:`ArtifactManifest` (integrity-checked)
    for each weight artifact the run produced."""

    manifest: RunManifest
    events: list[RunEvent]
    artifacts: list[ArtifactManifest]


def validate_step_event_binding(
    events: Sequence[RunEvent],
    execution_evidence: Any,
) -> None:
    """Bind completed-step losses to the observed RunEvent stream for any resolved lane.

    Requires exactly one real optimizer_created stage event followed by one finite-loss metric
    event per completed optimizer step, matching execution_evidence.step_losses verbatim.
    """
    optimizer_events = [
        event
        for event in events
        if event.event_type == "stage" and event.stage == StageMarker.optimizer_created
    ]
    if len(optimizer_events) != 1 or not execution_evidence.optimizer_created:
        raise RunnerFailure(
            "resolved training requires exactly one real optimizer-created event",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_created,
        )
    optimizer_event = optimizer_events[0]
    step_metrics = [
        event
        for event in events
        if event.event_type == "metric"
        and event.optimizer_step is not None
        and event.optimizer_step > 0
    ]
    if any(
        event.seq <= optimizer_event.seq
        or event.metrics is None
        or event.metrics.loss is None
        for event in step_metrics
    ):
        raise RunnerFailure(
            "every completed-step metric must follow optimizer creation and carry one finite loss",
            taxonomy=FailureTaxonomy.LOSS_EVIDENCE_FAILURE,
            stage=StageMarker.loss,
        )
    event_losses: list[OptimizerStepLossEvidence] = []
    for event in step_metrics:
        assert event.optimizer_step is not None
        assert event.metrics is not None and event.metrics.loss is not None
        event_losses.append(
            OptimizerStepLossEvidence(
                optimizer_step=event.optimizer_step,
                loss=event.metrics.loss,
            )
        )
    if event_losses != execution_evidence.step_losses:
        raise RunnerFailure(
            "RunEvent losses do not provide exactly one finite record for every completed step",
            taxonomy=FailureTaxonomy.LOSS_EVIDENCE_FAILURE,
            stage=StageMarker.loss,
        )


def validate_training_success_evidence(
    plan: RunPlan,
    run_id: str,
    events: Sequence[RunEvent],
    produced: Sequence[ProducedArtifact],
    artifacts: Sequence[ArtifactManifest],
    execution_evidence: TrainingExecutionEvidence | None,
    measured_peak: MemoryMetrics | None,
) -> TrainingSuccessEvidence:
    """Reconcile every resolved-training success gate before terminal PASS or proven fit."""

    execution = plan.resolved_execution
    if execution is None:  # pragma: no cover - caller restricts this helper to resolved training.
        raise RunnerFailure(
            "training success evidence requires a resolved execution",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.process_start,
        )
    if execution_evidence is None:
        raise RunnerFailure(
            "resolved training returned without trainer execution evidence",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    if (
        execution.schedule.max_steps is not None
        and execution_evidence.completed_optimizer_steps != execution.schedule.max_steps
    ):
        raise RunnerFailure(
            "completed optimizer steps do not match the sealed schedule",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    validate_step_event_binding(events, execution_evidence)

    from corpus_studio.platform.execution_config import (  # noqa: PLC0415
        ExecutionConfigurationError,
        verify_run_scoped_output_path,
    )

    try:
        expected_output = verify_run_scoped_output_path(
            execution,
            run_id,
            require_exists=True,
        )
    except ExecutionConfigurationError as exc:
        raise RunnerFailure(
            str(exc),
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        ) from exc
    adapters = [artifact for artifact in produced if artifact.kind == "adapter"]
    if (
        len(produced) != 1
        or len(adapters) != 1
        or Path(adapters[0].path).absolute() != expected_output
    ):
        raise RunnerFailure(
            "resolved training must return only one adapter at the sealed output path",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    adapter_manifests = [artifact for artifact in artifacts if artifact.kind == "adapter"]
    if (
        len(artifacts) != 1
        or len(adapter_manifests) != 1
        or adapter_manifests[0].artifact_id != adapters[0].artifact_id
    ):
        raise RunnerFailure(
            "adapter artifact manifest does not match the produced adapter",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    manifest = adapter_manifests[0]
    if Path(manifest.path).absolute() != expected_output:
        raise RunnerFailure(
            "adapter artifact manifest escaped the sealed output path",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    integrity = manifest.integrity
    if (
        integrity is None
        or integrity.current_integrity != "ok"
        or integrity.content_hash is None
        or integrity.metadata_hash is None
        or integrity.cheap_fingerprint is None
    ):
        raise RunnerFailure(
            "adapter artifact lacks complete byte and integrity evidence",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    from corpus_studio.platform.artifacts import (  # noqa: PLC0415
        validate_sealed_adapter_artifact,
    )
    from corpus_studio.training.artifact_registry import (  # noqa: PLC0415
        compute_weight_content_hash,
    )

    try:
        adapter_evidence = validate_sealed_adapter_artifact(
            manifest.path,
            execution,
            execution_evidence.adapter_export_state,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise RunnerFailure(
            f"adapter Safetensors/config validation failed: {exc}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        ) from exc
    if compute_weight_content_hash(manifest.path) != integrity.content_hash:
        raise RunnerFailure(
            "adapter weight bytes changed before terminal admission",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    if adapter_evidence.adapter_config_sha256 != integrity.metadata_hash:
        raise RunnerFailure(
            "adapter config bytes changed before terminal admission",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    return TrainingSuccessEvidence(
        execution=execution_evidence,
        output_path_verified=True,
        adapter_bytes_verified=True,
        artifact_integrity_verified=True,
        adapter_safetensors_sha256=adapter_evidence.safetensors_sha256,
        adapter_config_sha256=adapter_evidence.adapter_config_sha256,
        measured_peak=measured_peak,
    )


def _reload_verify_full_model(  # pragma: no cover - torch reload; proven by a routed run
    model_dir: str,
    *,
    expected_after_sha256: str,
    expected_model_sha256: str,
    expected_config_sha256: str,
) -> tuple[bool, str | None]:
    """Independently reload the saved model.safetensors and assert it reproduces the sealed trained
    export state, and that the saved model + config bytes match the worker's proposal exactly. Returns
    ``(verified, reason)`` - never a crash of success admission, never a false claim."""
    import hashlib  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    model_st = Path(model_dir) / "model.safetensors"
    config_json = Path(model_dir) / "config.json"
    if not model_st.is_file():
        return False, "saved model.safetensors not found"
    if not config_json.is_file():
        return False, "saved config.json not found"
    if hashlib.sha256(model_st.read_bytes()).hexdigest() != expected_model_sha256:
        return False, "saved model.safetensors bytes do not match the proposed digest"
    if hashlib.sha256(config_json.read_bytes()).hexdigest() != expected_config_sha256:
        return False, "saved config.json bytes do not match the proposed digest"
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM  # noqa: PLC0415

        from corpus_studio.training.trainer import capture_adapter_export_state  # noqa: PLC0415

        reloaded = AutoModelForCausalLM.from_pretrained(model_dir)
        trainable = {n: p for n, p in reloaded.named_parameters() if p.requires_grad}
        snapshot = capture_adapter_export_state(trainable, torch, stage=StageMarker.export)
    except Exception as exc:  # noqa: BLE001 - any reload/parse failure is NOT verified, never a crash
        return False, f"could not reload the saved model: {type(exc).__name__}: {exc}"
    if snapshot.state_sha256 != expected_after_sha256:
        return False, "the reloaded model does not reproduce the trained export state"
    return True, None


def _reload_verify_adapter(  # pragma: no cover - torch reload; proven by a routed run
    adapter_dir: str,
    *,
    expected_after_sha256: str,
    expected_adapter_sha256: str,
    expected_config_sha256: str,
) -> tuple[bool, str | None]:
    """Independently reload the saved PEFT adapter and assert it reproduces the sealed trained export
    state, and that the saved adapter + config bytes match the worker's proposal exactly - the adapter
    sibling of :func:`_reload_verify_full_model`. Loads the adapter weights alone (no base model needed).
    Returns ``(verified, reason)`` - never a crash of success admission, never a false claim."""
    import hashlib  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    adapter_st = Path(adapter_dir) / "adapter_model.safetensors"
    adapter_cfg = Path(adapter_dir) / "adapter_config.json"
    if not adapter_st.is_file():
        return False, "saved adapter_model.safetensors not found"
    if not adapter_cfg.is_file():
        return False, "saved adapter_config.json not found"
    if hashlib.sha256(adapter_st.read_bytes()).hexdigest() != expected_adapter_sha256:
        return False, "saved adapter_model.safetensors bytes do not match the proposed digest"
    if hashlib.sha256(adapter_cfg.read_bytes()).hexdigest() != expected_config_sha256:
        return False, "saved adapter_config.json bytes do not match the proposed digest"
    try:
        import torch  # noqa: PLC0415
        from safetensors.torch import load_file  # noqa: PLC0415

        from corpus_studio.training.trainer import capture_adapter_export_state  # noqa: PLC0415

        snapshot = capture_adapter_export_state(
            load_file(str(adapter_st)), torch, stage=StageMarker.export
        )
    except Exception as exc:  # noqa: BLE001 - any reload/parse failure is NOT verified, never a crash
        return False, f"could not reload the saved adapter: {type(exc).__name__}: {exc}"
    if snapshot.state_sha256 != expected_after_sha256:
        return False, "the reloaded adapter does not reproduce the trained export state"
    return True, None


def validate_preference_success_evidence(
    plan: RunPlan,
    proposed: PreferenceSuccessEvidence | None,
    produced: Sequence[ProducedArtifact],
    measured_peak: MemoryMetrics | None,
    *,
    events: Sequence[RunEvent] | None = None,
) -> PreferenceSuccessEvidence:
    """Independently re-verify a preference (DPO) runner's PROPOSED adapter success before terminal PASS.

    The worker proposes the success evidence, but execute_run is the only layer that may admit it: it
    confirms the completed steps match the sealed schedule, then reloads the saved adapter and asserts it
    reproduces the sealed trained export state (and that the saved bytes match the proposal). Any mismatch
    is fail-closed. Returns the admitted evidence carrying the supervisor-measured peak."""
    execution = plan.resolved_preference_execution
    if execution is None:  # pragma: no cover - caller restricts this to a resolved preference plan.
        raise RunnerFailure(
            "preference success evidence requires a resolved preference execution",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.process_start,
        )
    if proposed is None:
        raise RunnerFailure(
            "resolved preference returned without adapter success evidence",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    if execution.schedule.max_steps is not None:
        if proposed.execution.completed_optimizer_steps != execution.schedule.max_steps:
            raise RunnerFailure(
                "completed optimizer steps do not match the sealed schedule",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
    elif proposed.execution.completed_optimizer_steps < 1:
        raise RunnerFailure(
            "epoch-scheduled preference admitted zero completed optimizer steps",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    adapter_artifact = next((item for item in produced if item.kind == "adapter"), None)
    if adapter_artifact is None:
        raise RunnerFailure(
            "resolved preference produced no adapter artifact to admit",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    verified, reason = _reload_verify_adapter(
        adapter_artifact.path,
        expected_after_sha256=proposed.execution.adapter_export_state.after_sha256,
        expected_adapter_sha256=proposed.adapter_safetensors_sha256,
        expected_config_sha256=proposed.adapter_config_sha256,
    )
    if not verified:
        raise RunnerFailure(
            f"the preference adapter artifact failed independent re-verification: {reason}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    if events is not None:
        validate_step_event_binding(events, proposed.execution)
    return proposed.model_copy(update={"measured_peak": measured_peak})


def validate_reward_success_evidence(
    plan: RunPlan,
    proposed: RewardSuccessEvidence | None,
    produced: Sequence[ProducedArtifact],
    measured_peak: MemoryMetrics | None,
    *,
    events: Sequence[RunEvent] | None = None,
) -> RewardSuccessEvidence:
    """Independently re-verify a reward-model runner's PROPOSED adapter success before terminal PASS - the
    SEQ_CLS sibling of :func:`validate_preference_success_evidence`. A reward model exports the same PEFT
    artifact shape (a LoRA adapter, here carrying the trained scalar score head), so it reuses the same
    reload-verify: confirm the completed steps match the sealed schedule, then reload the saved adapter and
    assert it reproduces the sealed trained export state (and that the saved bytes match the proposal). Any
    mismatch is fail-closed. The held-out pairwise accuracy gate is enforced here against the sealed
    plan's reward execution config (``reward.min_heldout_pairs`` and ``reward.min_heldout_accuracy``):
    the proposed evidence must report a held-out pair count at or above the sealed minimum and a finite
    held-out pairwise accuracy strictly above the sealed minimum. This function does not re-run the
    held-out eval; it re-applies the sealed thresholds to the proposed measurements and then
    re-verifies the saved adapter bytes. Returns the admitted evidence carrying the supervisor-measured peak."""
    execution = plan.resolved_reward_execution
    if execution is None:  # pragma: no cover - caller restricts this to a resolved reward plan.
        raise RunnerFailure(
            "reward success evidence requires a resolved reward execution",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.process_start,
        )
    if proposed is None:
        raise RunnerFailure(
            "resolved reward returned without adapter success evidence",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    if execution.schedule.max_steps is not None:
        if proposed.execution.completed_optimizer_steps != execution.schedule.max_steps:
            raise RunnerFailure(
                "completed optimizer steps do not match the sealed schedule",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
    elif proposed.execution.completed_optimizer_steps < 1:
        raise RunnerFailure(
            "epoch-scheduled reward admitted zero completed optimizer steps",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    reward_spec = getattr(execution, "reward", None)
    if reward_spec is None:
        raise RunnerFailure(
            "resolved reward execution is missing its sealed promotion gate",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.evaluation,
        )
    if (
        proposed.heldout_pairs_evaluated is None
        or proposed.heldout_pairs_evaluated < reward_spec.min_heldout_pairs
    ):
        raise RunnerFailure(
            f"held-out reward pair count ({proposed.heldout_pairs_evaluated}) is below the sealed "
            f"minimum ({reward_spec.min_heldout_pairs})",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.evaluation,
        )
    if (
        proposed.heldout_pairwise_accuracy is None
        or not math.isfinite(proposed.heldout_pairwise_accuracy)
        or proposed.heldout_pairwise_accuracy <= reward_spec.min_heldout_accuracy
    ):
        raise RunnerFailure(
            f"held-out reward pairwise accuracy ({proposed.heldout_pairwise_accuracy}) did not "
            f"exceed the sealed minimum ({reward_spec.min_heldout_accuracy})",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.evaluation,
        )
    adapter_artifact = next((item for item in produced if item.kind == "adapter"), None)
    if adapter_artifact is None:
        raise RunnerFailure(
            "resolved reward produced no adapter artifact to admit",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    verified, reason = _reload_verify_adapter(
        adapter_artifact.path,
        expected_after_sha256=proposed.execution.adapter_export_state.after_sha256,
        expected_adapter_sha256=proposed.adapter_safetensors_sha256,
        expected_config_sha256=proposed.adapter_config_sha256,
    )
    if not verified:
        raise RunnerFailure(
            f"the reward adapter artifact failed independent re-verification: {reason}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    if events is not None:
        validate_step_event_binding(events, proposed.execution)
    return proposed.model_copy(update={"measured_peak": measured_peak})


def validate_rollout_success_evidence(
    plan: RunPlan,
    proposed: RolloutSuccessEvidence | None,
    produced: Sequence[ProducedArtifact],
    measured_peak: MemoryMetrics | None,
    *,
    events: Sequence[RunEvent] | None = None,
) -> RolloutSuccessEvidence:
    """Independently re-verify an on-policy RL runner's PROPOSED policy-adapter success before terminal PASS
    - the GRPO sibling of :func:`validate_reward_success_evidence`. On-policy RL exports a CAUSAL_LM policy
    PEFT adapter, so it reuses the same reload-verify: confirm the completed steps match the sealed schedule,
    then reload the saved adapter and assert it reproduces the sealed trained export state (and that the
    saved bytes match the proposal). Any mismatch is fail-closed. The held-out reward-LIFT + bounded-KL
    promotion gate is enforced here against the sealed plan's rollout execution config (the stability
    controller's ``min_heldout_reward_lift`` and ``max_heldout_kl``): the proposed held-out reward lift
    must be finite and strictly above the sealed minimum, the proposed ``kl_bound`` must equal the sealed
    ``max_heldout_kl``, and the proposed held-out max KL to the reference must be finite and at or below
    the sealed ``max_heldout_kl``. This function does not re-run the held-out eval; it re-applies the
    sealed thresholds to the proposed measurements and then re-verifies the saved adapter bytes. Returns the admitted evidence
    carrying the supervisor-measured peak."""
    execution = plan.resolved_rollout_execution
    if execution is None:  # pragma: no cover - caller restricts this to a resolved rollout plan.
        raise RunnerFailure(
            "rollout success evidence requires a resolved rollout execution",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.process_start,
        )
    if proposed is None:
        raise RunnerFailure(
            "resolved rollout returned without adapter success evidence",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    if execution.schedule.max_steps is not None:
        if proposed.execution.completed_optimizer_steps != execution.schedule.max_steps:
            raise RunnerFailure(
                "completed optimizer steps do not match the sealed schedule",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
    elif proposed.execution.completed_optimizer_steps < 1:
        raise RunnerFailure(
            "epoch-scheduled rollout admitted zero completed optimizer steps",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    stability = getattr(execution, "stability", None)
    if stability is None or getattr(stability, "max_heldout_kl", None) is None:
        raise RunnerFailure(
            "resolved rollout execution is missing its sealed stability promotion gate",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.evaluation,
        )
    if (
        not math.isfinite(proposed.heldout_mean_reward_lift)
        or proposed.heldout_mean_reward_lift <= stability.min_heldout_reward_lift
    ):
        raise RunnerFailure(
            f"held-out rollout reward lift ({proposed.heldout_mean_reward_lift}) did not exceed "
            f"the sealed minimum ({stability.min_heldout_reward_lift})",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.evaluation,
        )
    if not math.isfinite(proposed.kl_bound) or not math.isclose(
        proposed.kl_bound, stability.max_heldout_kl, rel_tol=0.0, abs_tol=1e-12
    ):
        raise RunnerFailure(
            f"proposed rollout kl_bound ({proposed.kl_bound}) does not match the sealed "
            f"max_heldout_kl ({stability.max_heldout_kl})",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.evaluation,
        )
    if (
        not math.isfinite(proposed.heldout_max_kl_to_reference)
        or proposed.heldout_max_kl_to_reference > stability.max_heldout_kl
    ):
        raise RunnerFailure(
            f"held-out rollout max KL ({proposed.heldout_max_kl_to_reference}) exceeds the sealed "
            f"max_heldout_kl ({stability.max_heldout_kl})",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.evaluation,
        )
    adapter_artifact = next((item for item in produced if item.kind == "adapter"), None)
    if adapter_artifact is None:
        raise RunnerFailure(
            "resolved rollout produced no adapter artifact to admit",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    verified, reason = _reload_verify_adapter(
        adapter_artifact.path,
        expected_after_sha256=proposed.execution.adapter_export_state.after_sha256,
        expected_adapter_sha256=proposed.adapter_safetensors_sha256,
        expected_config_sha256=proposed.adapter_config_sha256,
    )
    if not verified:
        raise RunnerFailure(
            f"the rollout adapter artifact failed independent re-verification: {reason}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    if events is not None:
        validate_step_event_binding(events, proposed.execution)
    return proposed.model_copy(update={"measured_peak": measured_peak})


def validate_pretraining_success_evidence(
    plan: RunPlan,
    proposed: PretrainingSuccessEvidence | None,
    produced: Sequence[ProducedArtifact],
    measured_peak: MemoryMetrics | None,
    *,
    events: Sequence[RunEvent] | None = None,
) -> PretrainingSuccessEvidence:
    """Independently re-verify a pretraining runner's PROPOSED full-model success before terminal PASS.

    The worker proposes the success evidence, but execute_run is the only layer that may admit it: it
    confirms the completed steps match the sealed schedule, then reloads the saved model.safetensors and
    asserts it reproduces the sealed trained export state (and that the saved bytes match the proposal).
    Any mismatch is fail-closed. Returns the admitted evidence carrying the supervisor-measured peak."""
    execution = plan.resolved_pretraining_execution
    if execution is None:  # pragma: no cover - caller restricts this to a resolved pretraining plan.
        raise RunnerFailure(
            "pretraining success evidence requires a resolved pretraining execution",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.process_start,
        )
    if proposed is None:
        raise RunnerFailure(
            "resolved pretraining returned without full-model success evidence",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    if execution.schedule.max_steps is not None:
        if proposed.execution.completed_optimizer_steps != execution.schedule.max_steps:
            raise RunnerFailure(
                "completed optimizer steps do not match the sealed schedule",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
    elif proposed.execution.completed_optimizer_steps < 1:
        # Epoch-scheduled: the exact optimizer-step total is the worker's data-derived plan over the
        # sealed corpus, which the supervisor cannot recompute without loading the dataset. But a
        # zero-step "success" is never admissible - the worker's evidence enforces the true per-epoch
        # ceiling, and the independent reload-verify below proves a real trained model was produced.
        raise RunnerFailure(
            "epoch-scheduled pretraining admitted zero completed optimizer steps",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    model_artifact = next((item for item in produced if item.kind == "model"), None)
    if model_artifact is None:
        raise RunnerFailure(
            "resolved pretraining produced no model artifact to admit",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    verified, reason = _reload_verify_full_model(
        model_artifact.path,
        expected_after_sha256=proposed.execution.model_export_state.after_sha256,
        expected_model_sha256=proposed.model_safetensors_sha256,
        expected_config_sha256=proposed.model_config_sha256,
    )
    if not verified:
        raise RunnerFailure(
            f"the pretraining model artifact failed independent re-verification: {reason}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    if events is not None:
        validate_step_event_binding(events, proposed.execution)
    return proposed.model_copy(update={"measured_peak": measured_peak})


def validate_full_finetune_success_evidence(
    plan: RunPlan,
    proposed: PretrainingSuccessEvidence | None,
    produced: Sequence[ProducedArtifact],
    measured_peak: MemoryMetrics | None,
    *,
    events: Sequence[RunEvent] | None = None,
) -> PretrainingSuccessEvidence:
    """Independently re-verify a full-parameter SFT runner's PROPOSED full-model success before terminal
    PASS - the full-model sibling of :func:`validate_pretraining_success_evidence`. Full-parameter SFT emits
    a full model, so it reuses the full-model evidence shape + reload-verify: execute_run confirms the
    completed steps match the sealed schedule, then reloads the saved model.safetensors and asserts it
    reproduces the sealed trained export state (and that the saved bytes match the proposal). Fail-closed."""
    execution = plan.resolved_full_finetune_execution
    if execution is None:  # pragma: no cover - caller restricts this to a resolved full-finetune plan.
        raise RunnerFailure(
            "full-finetune success evidence requires a resolved full-finetune execution",
            taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
            stage=StageMarker.process_start,
        )
    if proposed is None:
        raise RunnerFailure(
            "resolved full-finetune returned without full-model success evidence",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    if execution.schedule.max_steps is not None:
        if proposed.execution.completed_optimizer_steps != execution.schedule.max_steps:
            raise RunnerFailure(
                "completed optimizer steps do not match the sealed schedule",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
    elif proposed.execution.completed_optimizer_steps < 1:
        raise RunnerFailure(
            "epoch-scheduled full-finetune admitted zero completed optimizer steps",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    model_artifact = next((item for item in produced if item.kind == "model"), None)
    if model_artifact is None:
        raise RunnerFailure(
            "resolved full-finetune produced no model artifact to admit",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    verified, reason = _reload_verify_full_model(
        model_artifact.path,
        expected_after_sha256=proposed.execution.model_export_state.after_sha256,
        expected_model_sha256=proposed.model_safetensors_sha256,
        expected_config_sha256=proposed.model_config_sha256,
    )
    if not verified:
        raise RunnerFailure(
            f"the full-finetune model artifact failed independent re-verification: {reason}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    if events is not None:
        validate_step_event_binding(events, proposed.execution)
    return proposed.model_copy(update={"measured_peak": measured_peak})


def execute_run(
    plan: RunPlan,
    runner: Runner,
    *,
    run_id: str | None = None,
    sink: RunEventSink | None = None,
    cancel: CancelToken | None = None,
    out_dir: str | Path | None = None,
    clock: Callable[[], str] = _now_iso,
    telemetry: TelemetryControl | None = None,
    warmup_steps: int = 2,
    resume: CheckpointResumeRequest | None = None,
    worker_wheel_sha256: str | None = None,
) -> SupervisedRun:
    """Execute ``plan`` through ``runner``, collecting the ``RunEvent`` stream and returning the
    terminal :class:`RunManifest`. Terminal classification is total: :class:`RunCancelled` →
    ``cancelled``; :class:`RunnerFailure` → ``failed`` with its taxonomy; any other exception →
    ``failed`` / ``FAIL`` (the supervisor never leaks a runner crash). Every invocation mints a fresh
    UUIDv7 run identity unless a test/integration caller supplies one. With ``out_dir`` the manifest
    is written atomically to ``<out_dir>/runs/<run_id>/RunManifest.json``. Events are appended to the
    returned list and, if ``sink`` is given, forwarded to it live. Raises :class:`ValueError` before
    anything is written when ``run_id`` consists only of dots, since it could not name a run record
    directory inside ``<out_dir>/runs/``."""
    rid = _sanitize_id(run_id or new_uuid7_id("run"))
    cancel = cancel or CancelToken()
    events: list[RunEvent] = []
    sink_errors: list[str] = []
    # A "resolved" run has a real execution - an SFT adapter OR a full-parameter pretraining plan - as
    # opposed to an echo plan. Used consistently for promotion, target, and output-dir selection below.
    resolved_run = (
        plan.resolved_execution is not None
        or plan.resolved_pretraining_execution is not None
        or plan.resolved_preference_execution is not None
        or plan.resolved_full_finetune_execution is not None
        or plan.resolved_reward_execution is not None
        or plan.resolved_rollout_execution is not None
    )
    record_dir = run_record_directory(out_dir, rid) if out_dir is not None else None
    events_handle: Any = None
    if record_dir is not None:
        record_dir.mkdir(parents=True, exist_ok=True)
        # newline="" so _append_event_line's LF terminator is written verbatim, never CRLF.
        events_handle = (record_dir / RUN_EVENTS_FILENAME).open(  # noqa: SIM115
            "w", encoding="utf-8", newline=""
        )

    def _drive_telemetry(event: RunEvent) -> None:
        # Bind the sampler's warm-up/measured phase to the authoritative event stream, never to a
        # wall-clock guess. A telemetry-marking failure must never rewrite run truth.
        if telemetry is None:
            return
        try:
            if event.event_type == "stage" and event.stage == StageMarker.process_start:
                telemetry.set_phase("setup")
            elif (
                event.event_type == "metric"
                and event.optimizer_step is not None
                and event.optimizer_step > 0
            ):
                phase = "warmup" if event.optimizer_step <= warmup_steps else "measured"
                telemetry.mark_step(event.optimizer_step, phase=phase)
            elif event.event_type == "terminal":
                telemetry.set_phase("teardown")
        except Exception:  # noqa: BLE001 - an observer cannot rewrite run truth.
            pass

    def _collect(event: RunEvent) -> None:
        events.append(event)
        if events_handle is not None:
            try:
                _append_event_line(events_handle, event)
            except Exception as exc:  # noqa: BLE001 - a durable-log write cannot rewrite run truth.
                label = f"event_log:{type(exc).__name__}"
                if label not in sink_errors:
                    sink_errors.append(label)
        _drive_telemetry(event)
        if sink is not None:
            try:
                sink(event)
            except Exception as exc:  # noqa: BLE001 - an observer cannot rewrite run truth.
                label = type(exc).__name__
                if label not in sink_errors:
                    sink_errors.append(label)

    ctx = RunContext(
        plan, rid, _collect, cancel, clock, resume=resume, worker_wheel_sha256=worker_wheel_sha256
    )
    started = clock()
    plan_ref = Ref(id=plan.plan_id, hash=HashRef(value=plan.plan_hash))

    state: RunState = "running"
    failure: FailureRecord | None = None
    artifact_ids: list[str] = []
    produced: Sequence[ProducedArtifact] = []
    artifact_manifests: list[ArtifactManifest] = []
    training_success_evidence: TrainingSuccessEvidence | None = None
    pretraining_success_evidence: PretrainingSuccessEvidence | None = None
    preference_success_evidence: PreferenceSuccessEvidence | None = None
    full_finetune_success_evidence: PretrainingSuccessEvidence | None = None
    reward_success_evidence: RewardSuccessEvidence | None = None
    rollout_success_evidence: RolloutSuccessEvidence | None = None

    try:
        # Defense in depth: callers can reach this public library boundary without going through the
        # CLI or protocol worker. Never let a mutated plan reach a runner under its old seal.
        from corpus_studio.platform.planner import verify_run_plan_hash  # noqa: PLC0415

        if not verify_run_plan_hash(plan):
            raise RunnerFailure(
                "RunPlan hash verification failed; regenerate the plan before execution",
                taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                stage=StageMarker.env_loaded,
                remediation="regenerate the RunPlan from immutable inputs; do not mutate it after sealing",
            )
        from corpus_studio.platform.execution_config import (  # noqa: PLC0415
            ExecutionConfigurationError,
            resolved_execution_binding,
            verify_runner_lane,
        )

        # Re-verify the seal of whichever variant this plan carries, not only adapter SFT. RunPlan
        # validation already refuses a mismatched hash, so this covers the case that validation cannot
        # see: an in-memory plan handed straight to the library (a model_copy), which is the same
        # threat model the subprocess parent checks before it spawns. This is the DEFAULT CLI path.
        try:
            binding = resolved_execution_binding(plan)
        except ExecutionConfigurationError as exc:
            raise RunnerFailure(
                str(exc),
                taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                stage=StageMarker.env_loaded,
                remediation="regenerate the RunPlan; do not mutate resolved execution fields",
            ) from exc
        if binding is not None and not binding.verify_configuration_hash():
            raise RunnerFailure(
                "resolved execution configuration hash verification failed"
                if binding.label == "training"
                else f"resolved {binding.label} execution configuration hash verification failed",
                taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                stage=StageMarker.env_loaded,
                remediation="regenerate the RunPlan; do not mutate resolved execution fields",
            )

        try:
            verify_runner_lane(plan, runner.name)
        except ExecutionConfigurationError as exc:
            raise RunnerFailure(
                str(exc),
                taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                stage=StageMarker.env_loaded,
                remediation="dispatch the plan through its sealed runner lane",
            ) from exc
        if plan.resolved_execution is not None:
            from corpus_studio.platform.runners import TrainingRunner  # noqa: PLC0415

            if type(runner) is not TrainingRunner:
                raise RunnerFailure(
                    "resolved training plans require the first-party TrainingRunner adapter",
                    taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                    stage=StageMarker.env_loaded,
                )
        elif plan.resolved_pretraining_execution is not None:
            from corpus_studio.platform.runners import PretrainingRunner  # noqa: PLC0415

            if type(runner) is not PretrainingRunner:
                raise RunnerFailure(
                    "resolved pretraining plans require the first-party PretrainingRunner adapter",
                    taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                    stage=StageMarker.env_loaded,
                )
        elif plan.resolved_preference_execution is not None:
            from corpus_studio.platform.runners import PreferenceRunner  # noqa: PLC0415

            if type(runner) is not PreferenceRunner:
                raise RunnerFailure(
                    "resolved preference (DPO) plans require the first-party PreferenceRunner adapter",
                    taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                    stage=StageMarker.env_loaded,
                )
        elif plan.resolved_full_finetune_execution is not None:
            from corpus_studio.platform.runners import FullFinetuneRunner  # noqa: PLC0415

            if type(runner) is not FullFinetuneRunner:
                raise RunnerFailure(
                    "resolved full-finetune plans require the first-party FullFinetuneRunner adapter",
                    taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                    stage=StageMarker.env_loaded,
                )
        elif plan.resolved_reward_execution is not None:
            from corpus_studio.platform.runners import RewardRunner  # noqa: PLC0415

            if type(runner) is not RewardRunner:
                raise RunnerFailure(
                    "resolved reward plans require the first-party RewardRunner adapter",
                    taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                    stage=StageMarker.env_loaded,
                )
        elif plan.resolved_rollout_execution is not None:
            from corpus_studio.platform.runners import RolloutRunner  # noqa: PLC0415

            if type(runner) is not RolloutRunner:
                raise RunnerFailure(
                    "resolved rollout plans require the first-party RolloutRunner adapter",
                    taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                    stage=StageMarker.env_loaded,
                )
        elif not isinstance(runner, EchoRunner):
            raise RunnerFailure(
                "echo plans require the built-in EchoRunner adapter",
                taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
                stage=StageMarker.env_loaded,
            )
        produced = runner.run(ctx)
        artifact_ids = [artifact.artifact_id for artifact in produced]
        try:
            artifact_manifests = [
                build_artifact_manifest(
                    artifact_id=artifact.artifact_id,
                    path=artifact.path,
                    kind=artifact.kind,
                    run_id=rid,
                    base_model=plan.base_model,
                    reload_verified=artifact.reload_verified,
                    now=clock(),
                )
                for artifact in produced
            ]
        except Exception as exc:  # noqa: BLE001 - artifact admission is a classified gate.
            raise RunnerFailure(
                f"artifact manifest creation failed: {exc}",
                taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
                stage=StageMarker.export,
            ) from exc
        if plan.resolved_execution is not None:
            training_success_evidence = validate_training_success_evidence(
                plan,
                rid,
                events,
                produced,
                artifact_manifests,
                ctx.training_execution_evidence,
                ctx.measured_peak,
            )
        if plan.resolved_pretraining_execution is not None:
            pretraining_success_evidence = validate_pretraining_success_evidence(
                plan,
                ctx.pretraining_success_evidence,
                produced,
                ctx.measured_peak,
                events=events,
            )
        if plan.resolved_preference_execution is not None:
            preference_success_evidence = validate_preference_success_evidence(
                plan,
                ctx.preference_success_evidence,
                produced,
                ctx.measured_peak,
                events=events,
            )
        if plan.resolved_full_finetune_execution is not None:
            full_finetune_success_evidence = validate_full_finetune_success_evidence(
                plan,
                ctx.full_finetune_success_evidence,
                produced,
                ctx.measured_peak,
                events=events,
            )
        if plan.resolved_reward_execution is not None:
            reward_success_evidence = validate_reward_success_evidence(
                plan,
                ctx.reward_success_evidence,
                produced,
                ctx.measured_peak,
                events=events,
            )
        if plan.resolved_rollout_execution is not None:
            rollout_success_evidence = validate_rollout_success_evidence(
                plan,
                ctx.rollout_success_evidence,
                produced,
                ctx.measured_peak,
                events=events,
            )
        if record_dir is not None:
            try:
                for artifact_manifest in artifact_manifests:
                    write_artifact_manifest(artifact_manifest, record_dir)
            except Exception as exc:  # noqa: BLE001 - durable artifact evidence is a success gate.
                artifact_ids = []
                raise RunnerFailure(
                    f"artifact manifest persistence failed: {exc}",
                    taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
                    stage=StageMarker.export,
                    remediation="preserve the run directory and repair durable artifact storage",
                ) from exc
        if resolved_run and ctx.measured_peak is not None:
            # Promotion follows every semantic, byte-integrity, and durable-artifact gate.
            from corpus_studio.platform.watchdog import (  # noqa: PLC0415
                reconcile_measured_fit,
            )

            ctx.final_fit = reconcile_measured_fit(ctx.measured_peak, proven=True)
        state = "succeeded"
    except RunCancelled:
        state = "cancelled"
    except RunnerFailure as exc:
        state = "failed"
        failure = FailureRecord(
            run_id=rid,
            taxonomy=exc.taxonomy,
            stage=exc.stage,
            exit_code=exc.exit_code,
            message=str(exc),
            exception_type="RunnerFailure",
            detected_at=clock(),
            remediation=exc.remediation,
        )
    except Exception as exc:  # noqa: BLE001 — the supervisor must classify, not propagate, a crash
        state = "failed"
        failure = FailureRecord(
            run_id=rid,
            taxonomy=FailureTaxonomy.FAIL,
            message=str(exc) or type(exc).__name__,
            exception_type=type(exc).__name__,
            detected_at=clock(),
        )

    if state != "succeeded" and ctx.measured_peak is not None:
        from corpus_studio.platform.watchdog import reconcile_measured_fit  # noqa: PLC0415

        ctx.final_fit = reconcile_measured_fit(ctx.measured_peak, proven=False)
    finished = clock()
    # A resumed run records the exact parent run + checkpoint it continued from (fresh identity, explicit
    # provenance - never a silent reuse of the parent). Derived from the verified checkpoint the resume
    # request named, so the terminal record itself can establish what it resumed.
    resume_lineage = None
    if ctx.resume is not None:
        from corpus_studio.platform.checkpoint import (  # noqa: PLC0415
            CheckpointError,
            verify_checkpoint_integrity,
        )
        from corpus_studio.platform.contracts import ResumeLineage  # noqa: PLC0415

        # Re-verify the parent checkpoint's integrity (recompute its content + manifest hash) before
        # recording lineage, so a checkpoint that disappeared, was corrupted, or was CONTENT-swapped
        # after admission yields NO lineage rather than crashing the terminal record or attaching lineage
        # for a checkpoint this run did not restore. The id + hash must additionally still match the
        # verified resume request. (Re-verification is cheap relative to the run and only touches the
        # named parent checkpoint.)
        try:
            parent_checkpoint = verify_checkpoint_integrity(ctx.resume.checkpoint_dir)
        except CheckpointError:
            parent_checkpoint = None
        if (
            parent_checkpoint is not None
            and parent_checkpoint.checkpoint_id == ctx.resume.checkpoint_id
            and parent_checkpoint.checkpoint_manifest_hash == ctx.resume.checkpoint_manifest_hash
        ):
            resume_lineage = ResumeLineage(
                parent_run_id=parent_checkpoint.source_run_id,
                parent_checkpoint_id=ctx.resume.checkpoint_id,
                parent_checkpoint_hash=ctx.resume.checkpoint_manifest_hash,
                resumed_from_global_step=parent_checkpoint.state.global_optimizer_step,
            )
    manifest = RunManifest(
        run_id=rid,
        plan_ref=plan_ref,
        environment_ref=plan.environment_ref,
        dataset_ref=plan.dataset_ref,
        created_at=started,
        updated_at=finished,
        started_at=started,
        finished_at=finished,
        state=state,
        base_model=plan.base_model,
        target=(
            plan.backend_ref.id
            if resolved_run
            else runner.name
        ),
        output_dir=(
            next(
                (artifact.path for artifact in produced if artifact.kind in ("adapter", "model")),
                plan.export.output_dir,
            )
            if resolved_run
            else plan.export.output_dir
        ),
        artifact_ids=artifact_ids,
        checkpoints=ctx.checkpoints,  # the exact-lineage intermediate checkpoints this run sealed
        resume_lineage=resume_lineage,  # the parent run + checkpoint a resumed run continued from
        failure=failure,
        final_fit=ctx.final_fit,  # the MEASURED fit, when a runner captured one (via the watchdog)
        training_success_evidence=(
            training_success_evidence if state == "succeeded" else None
        ),
        pretraining_success_evidence=(
            pretraining_success_evidence if state == "succeeded" else None
        ),
        preference_success_evidence=(
            preference_success_evidence if state == "succeeded" else None
        ),
        full_finetune_success_evidence=(
            full_finetune_success_evidence if state == "succeeded" else None
        ),
        reward_success_evidence=(
            reward_success_evidence if state == "succeeded" else None
        ),
        rollout_success_evidence=(
            rollout_success_evidence if state == "succeeded" else None
        ),
        notes=(
            "event sink failures were isolated: " + ", ".join(sink_errors)
            if sink_errors
            else ""
        ),
    )
    if record_dir is not None:
        try:
            write_run_manifest(manifest, record_dir)
        except Exception as exc:  # noqa: BLE001 - terminal truth follows durable admission.
            if manifest.state == "succeeded":
                from corpus_studio.platform.watchdog import (  # noqa: PLC0415
                    reconcile_measured_fit,
                )

                failed_fit = (
                    reconcile_measured_fit(ctx.measured_peak, proven=False)
                    if ctx.measured_peak is not None
                    else None
                )
                payload = manifest.model_dump(mode="json")
                payload.update(
                    {
                        "state": "failed",
                        "updated_at": clock(),
                        "finished_at": clock(),
                        "failure": FailureRecord(
                            run_id=rid,
                            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
                            stage=StageMarker.export,
                            message=f"run manifest persistence failed: {exc}",
                            exception_type=type(exc).__name__,
                            detected_at=clock(),
                            remediation=(
                                "preserve the run directory and repair durable run-record storage"
                            ),
                        ).model_dump(mode="json"),
                        "final_fit": (
                            failed_fit.model_dump(mode="json")
                            if failed_fit is not None
                            else None
                        ),
                        # A failed manifest may carry NO success evidence (RunManifest's terminal-only
                        # validator). Clear EVERY family, not just SFT - a succeeded pretraining / DPO /
                        # full-finetune / reward / rollout run whose manifest persistence fails would
                        # otherwise rebuild a "failed" payload still carrying its evidence, and
                        # model_validate below would reject it, escaping this classified storage failure
                        # as an unhandled ValidationError.
                        "training_success_evidence": None,
                        "pretraining_success_evidence": None,
                        "preference_success_evidence": None,
                        "full_finetune_success_evidence": None,
                        "reward_success_evidence": None,
                        "rollout_success_evidence": None,
                    }
                )
                manifest = RunManifest.model_validate(payload)
                try:
                    write_run_manifest(manifest, record_dir)
                except Exception as retry_exc:  # noqa: BLE001 - no durable channel remains.
                    manifest = manifest.model_copy(
                        update={
                            "notes": (
                                manifest.notes
                                + ("; " if manifest.notes else "")
                                + "failed terminal manifest could not be persisted: "
                                + type(retry_exc).__name__
                            )
                        }
                    )
            else:
                manifest = manifest.model_copy(
                    update={
                        "notes": (
                            manifest.notes
                            + ("; " if manifest.notes else "")
                            + "terminal manifest could not be persisted: "
                            + type(exc).__name__
                        )
                    }
                )

    terminal_message = (
        manifest.failure.message
        if manifest.failure is not None and manifest.failure.message
        else manifest.state
    )
    ctx.emit_terminal(manifest.state, terminal_message)
    if sink_errors:
        note = "event sink failures were isolated: " + ", ".join(sink_errors)
        if note not in manifest.notes:
            manifest = manifest.model_copy(
                update={"notes": manifest.notes + ("; " if manifest.notes else "") + note}
            )
            if record_dir is not None:
                try:
                    write_run_manifest(manifest, record_dir)
                except Exception:  # noqa: BLE001 - observer notes are not execution truth.
                    pass
    if events_handle is not None:
        try:
            events_handle.close()
        except Exception:  # noqa: BLE001 - the durable stream is already flushed per line.
            pass
    return SupervisedRun(manifest=manifest, events=events, artifacts=artifact_manifests)


def write_run_manifest(manifest: RunManifest, out_dir: str | Path) -> Path:
    """Crash-safe write: serialize to a temp file then ``os.replace`` onto the final path (atomic on
    the same filesystem) — the ``run_registry`` durability convention, so a torn write can never
    leave a half-written manifest."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / "RunManifest.json"
    tmp = directory / f".RunManifest.{os.getpid()}.tmp"
    tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, final)
    return final


def demo_run_plan(plan_id: str = "demo-echo") -> RunPlan:
    """A minimal, valid :class:`RunPlan` for exercising the supervisor with the :class:`EchoRunner` —
    no dataset, backend, or GPU required. This is NOT a real training plan (the planner that resolves
    those is a later slice); it exists so ``platform-run --demo`` and the tests can prove the harness
    end-to-end. Attention defaults to ``math`` (the Blackwell-safe path). Built via
    ``model_validate`` so the plan body reads as the language-neutral JSON a real planner emits."""
    from corpus_studio.platform.backends import (  # noqa: PLC0415
        backend_manifest_ref,
        get_worker_backend,
    )

    echo_backend = get_worker_backend("echo")
    assert echo_backend is not None  # built-in protocol fixture
    draft = RunPlan.model_validate(
        {
            "plan_id": plan_id,
            "plan_hash": "0" * 64,
            "backend_ref": backend_manifest_ref(echo_backend).model_dump(mode="json"),
            "environment_ref": {"id": "a" * 64},
            "dataset_ref": {"id": "none"},
            "task_type": "evaluation",
            "base_model": "none",
            "precision": "bf16",
            "quantization": "none",
            "adapter": {"method": "none"},
            "optimizer": {"impl": "adamw_torch", "learning_rate": 2e-4},
            "loss_impl": "cross_entropy",
            "attention_backend": "math",
            "sequence": {"max_sequence_len": 512},
            "batching": {"micro_batch_size": 1, "supervised_token_accumulation_target": 1024},
            "checkpoint_policy": {"impl": "adapter_only"},
            "export": {"format": "adapter_peft"},
        }
    )
    from corpus_studio.platform.planner import compute_plan_hash, run_plan_hash_payload  # noqa: PLC0415

    return draft.model_copy(update={"plan_hash": compute_plan_hash(run_plan_hash_payload(draft))})
