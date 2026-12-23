"""The CorpusStudio platform contracts — the language-neutral boundary between the (Python → Rust)
platform core, the Python AI worker(s), and the UI shell.

Each root contract is a pydantic model carrying a ``contract_version`` and grounded in an existing
engine model (see each class docstring). These models are the canonical source of truth; the
language-neutral JSON Schemas the Rust core / Avalonia / Tauri consume are generated FROM them by
:mod:`corpus_studio.platform.schema_export`. Pure — importing this pulls no torch.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, field_validator, model_validator

from .common import (
    CONTRACT_VERSION_LITERAL,
    SHA256_PATTERN,
    ContractModel,
    HashRef,
    JsonObject,
    License,
    MemoryMetrics,
    PackageLock,
    PackageSource,
    Ref,
    TokenStats,
)
from .enums import (
    AccessScope,
    AdapterMethod,
    AllocatorPolicy,
    AssuranceTier,
    AttentionImpl,
    AttentionKernel,
    BackendCandidateClass,
    CheckpointImpl,
    CommunicationBackend,
    CompatibilityStatus,
    CompileMode,
    CountHandling,
    DependencyLayer,
    DescriptorFileRole,
    DeviceKind,
    EvidenceKind,
    ExecutionVariantKind,
    ExecutionVariantSupport,
    ExecutionVerificationRequirement,
    EnvironmentState,
    ExportFormat,
    FailureTaxonomy,
    FitClass,
    LossImpl,
    MemoryTier,
    MemoryResidencyModel,
    ModelAttentionType,
    ModelAttentionApi,
    ModelExecutionKind,
    ModelFormat,
    ModelSourceKind,
    ModelTaskClass,
    OffloadMechanism,
    OffloadStrategy,
    OffloadTrigger,
    OperatingSystem,
    Optimizer,
    ObjectiveArtifactKind,
    ObjectiveCompatibilityStatus,
    ObjectiveDatasetAvailability,
    ObjectiveExecutionKind,
    ObjectiveExposureTracking,
    ObjectiveKind,
    ObjectiveLabelKind,
    ObjectiveLossComponentKind,
    ObjectiveLossMaskKind,
    ObjectiveOptimizerClock,
    ObjectiveResumeMode,
    ObjectiveSelectionMode,
    ObjectiveUpdateScope,
    ObjectiveVerificationStatus,
    ParameterAccountingProfile,
    ParameterAccountingStatus,
    ParameterCountKind,
    ParameterEvidenceSourceKind,
    ParameterGapReason,
    ParameterIdentityBasis,
    ParameterObservationCoverage,
    ParameterScopeKind,
    ParameterValueRelation,
    ParameterWindowKind,
    ParallelismKind,
    PhysicalStateKind,
    PlacementMode,
    PlacementRole,
    PositionalEncoding,
    PrecisionMode,
    QuantizationMode,
    RecipeVerification,
    RouteMissAction,
    StageMarker,
    StorageInterface,
    StorageRole,
    StorageSuitability,
    SupportLevel,
    TaskType,
    TokenizerFormat,
    TrainerTarget,
    VerificationOutcome,
)

_ID = r"^[A-Za-z0-9._-]+$"
# Ids that also name an on-disk record (a run's ``<out>/runs/<run_id>/`` directory, an artifact's
# record). The last character must not be a dot: ``.`` and ``..`` name a parent folder, and a
# trailing dot is stripped by Windows, so ``run.`` and ``run`` would share one directory. Written
# without lookaround so every JSON Schema / regex engine that reads the exported contracts accepts
# it. Reserved Windows device names (CON, NUL, COM1, ...) are refused by
# :func:`ensure_portable_record_id`, not by this pattern: a negative name list needs lookaround,
# which this pattern does not use.
_RECORD_ID = r"^[A-Za-z0-9._-]*[A-Za-z0-9_-]$"
_WINDOWS_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)), *(f"LPT{n}" for n in range(1, 10))}
)


def record_id_portability_error(value: str) -> str | None:
    """Why ``value`` cannot name a distinct directory on every supported platform, or None.

    Windows reserves device names with or without an extension (``CON``, ``nul.txt``, ``com1.txt``)
    and strips a trailing dot. Those ids are refused rather than renamed, because a renamed id would
    no longer be the id the caller asked to record."""
    if value.endswith("."):
        return (
            f"record id {value!r} ends with a dot, which Windows strips, so it cannot name a "
            "distinct directory"
        )
    stem = value.split(".", 1)[0]
    if stem.upper() in _WINDOWS_DEVICE_NAMES:
        return (
            f"record id {value!r} is a reserved Windows device name and cannot name a directory"
        )
    return None


def ensure_portable_record_id(value: str) -> str:
    """Return ``value`` when it can name a directory on Linux and Windows."""
    reason = record_id_portability_error(value)
    if reason is not None:
        raise ValueError(reason)
    return value


_RecordId = Annotated[str, Field(pattern=_RECORD_ID), AfterValidator(ensure_portable_record_id)]
# Exact full lowercase-hex git object name (the research required_git_ancestor floor). Kept local to
# avoid importing build_provenance (which imports contracts) - same canonical form both modules enforce.
GIT_SHA1_PATTERN = r"^[0-9a-f]{40}$"
_RELATIVE_DESCRIPTOR_PATH = (
    r"^(?:[^/\\:.][^/\\:]*|\.[^./\\:][^/\\:]*)"
    r"(?:/(?:[^/\\:.][^/\\:]*|\.[^./\\:][^/\\:]*))*$"
)
ObjectiveCapability = Annotated[str, Field(pattern=_ID)]
ParameterId = Annotated[str, Field(pattern=_ID)]


def _is_digest_value(value: str | None) -> bool:
    return bool(
        value
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_pinned_ref(ref: Ref) -> bool:
    return bool(
        ref.hash is not None
        and ref.hash.algo != "none"
        and _is_digest_value(ref.hash.value)
    )


def _canonical_contract_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_descriptor_path(value: str) -> str:
    """Require a portable relative POSIX path with no traversal or drive prefix."""

    if "\\" in value:
        raise ValueError("descriptor paths must use POSIX separators")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or value != path.as_posix()
        or any(part in {".", ".."} or ":" in part for part in path.parts)
    ):
        raise ValueError("descriptor paths must be safe relative paths")
    return value


# --------------------------------------------------------------------------------------------------
# FitClassification / FailureRecord — the machine-actionable spill-vs-OOM vocabulary (both NEW).
# --------------------------------------------------------------------------------------------------
class FitClassification(ContractModel):
    """The planner/calibrator verdict on whether a resolved RunPlan fits the target environment, and
    HOW: a native fit, a deliberately-offloaded fit, or an ACCIDENTAL spill (the silent WDDM/unified
    paging that looks frozen but crawls at 10-25x). NEW — the engine emits only a coarse warn/pass
    VRAM band (preflight.gpu_memory, _VRAM_SAFETY_MARGIN_GB)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    classification: FitClass
    estimated_peak_bytes: int | None = Field(default=None, ge=0)
    device_capacity_bytes: int | None = Field(default=None, ge=0)
    # capacity - estimated_peak. Negative predicts a spill/OOM (engine keeps a 1.5 GB margin).
    headroom_bytes: int | None = None
    attention_path: AttentionImpl | None = None
    rationale: str = ""


class FailureRecord(ContractModel):
    """A structured, classified terminal outcome for a run, capability probe, or export. The
    taxonomy turns 'it died' into an actionable category — a real OOM vs a KERNEL_STALL (the sm_120
    fused-attention deadlock) vs an ACCIDENTAL_SPILL vs a CONTROLLED_OFFLOAD. NEW."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    run_id: str | None = None
    taxonomy: FailureTaxonomy
    stage: StageMarker | None = None
    exit_code: int | None = None
    signal: str | None = None
    message: str
    detail: str | None = None
    exception_type: str | None = None
    detected_at: str | None = None
    fit_at_failure: FitClassification | None = None
    # Non-zero shared_gpu_bytes here is the ACCIDENTAL_SPILL fingerprint.
    memory_at_failure: MemoryMetrics | None = None
    remediation: str | None = None
    # True when set by crash reconciliation (a 'running' record whose pid was dead → INTERRUPTED).
    reconciled: bool = False


# --------------------------------------------------------------------------------------------------
# ProjectManifest — formalizes storage/project.DatasetProject.
# --------------------------------------------------------------------------------------------------
class SplitSettings(ContractModel):
    """Verbatim from storage/project.SplitSettings. Seed pins deterministic splitting."""

    train_ratio: float = Field(default=0.9, ge=0, le=1)
    validation_ratio: float = Field(default=0.05, ge=0, le=1)
    seed: int = Field(default=42, ge=0)


class ProjectRegistries(ContractModel):
    """Project-relative directories the engine already uses for durable records. Pointers only;
    contents are resolved live."""

    dataset_versions_dir: str = "dataset_versions"
    training_runs_dir: str = "training_runs"
    model_artifacts_dir: str = "model_artifacts"
    gate_reports_dir: str = "gate_reports"
    gate_thresholds_file: str = "gate_thresholds.json"


class ProjectManifest(ContractModel):
    """The top-level descriptor of a project/workspace. Formalizes storage/project.DatasetProject
    (project.json) + SplitSettings, promoting it to the workspace-primary manifest a UI shell opens;
    everything else resolves live from the referenced registries."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str = Field(min_length=1)
    schema_id: str = Field(pattern=r"^[a-z0-9_]+$")
    created_at: str | None = None
    updated_at: str | None = None
    split_settings: SplitSettings = Field(default_factory=SplitSettings)
    dataset_path: str = "examples.jsonl"
    registries: ProjectRegistries = Field(default_factory=ProjectRegistries)
    labels: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------------
# DatasetManifest — identity + lineage. Formalizes versions/version_registry + adds lineage.
# --------------------------------------------------------------------------------------------------
class DatasetSourceArtifact(ContractModel):
    kind: Literal["dataset_version", "imported_file", "hf_dataset", "generated", "external"] = (
        "imported_file"
    )
    ref: str
    hash: HashRef | None = None
    license: License | None = None


class DatasetTransformStep(ContractModel):
    """One ordered transform (import → clean → redact → split → collate). Grounded in the engine's
    cleaning/redaction sidecar manifests (cli.py)."""

    step: str
    tool: str
    tool_version: str | None = None
    params: JsonObject = Field(default_factory=dict)
    manifest_ref: str | None = None
    input_hash: HashRef | None = None
    output_hash: HashRef | None = None


class DatasetGeneration(ContractModel):
    """Set when rows were synthesized/distilled from a teacher model — the reproducible recipe."""

    teacher_model: str
    teacher_model_version: str | None = None
    prompt_version: str | None = None
    prompt_hash: HashRef | None = None
    random_seed: int | None = None
    decoding: JsonObject = Field(default_factory=dict)


class DatasetLineage(ContractModel):
    source_artifacts: list[DatasetSourceArtifact] = Field(default_factory=list)
    transformation_pipeline: list[DatasetTransformStep] = Field(default_factory=list)
    tool_versions: dict[str, str | None] = Field(default_factory=dict)
    generation: DatasetGeneration | None = None
    random_seed: int | None = None


class DatasetRowHashes(ContractModel):
    """Per-row content addressing. Reuses capture_dataset's sha256(exact_row_signature) row ids."""

    algo: str = "sha256-exact-row-signature-v1"
    rows_stored: bool = False
    stored_row_count: int = Field(default=0, ge=0)
    row_manifest_ref: str | None = None
    ids: list[str] | None = None


class DatasetLinks(ContractModel):
    """Live cross-references resolved by the version card. Presence/integrity resolved live."""

    source_run_ids: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    eval_report_ref: str | None = None
    gate_report_ref: str | None = None


class DatasetManifest(ContractModel):
    """Full identity + LINEAGE of a dataset version. Content identity is verbatim from
    versions/version_registry.DatasetVersionRecord; row hashes reuse the per-row sha256 of
    exact_row_signature; token stats extend estimators; the transformation-pipeline lineage is NEW.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    version_id: str = Field(pattern=_ID)
    project_id: str = ""
    schema_id: str = ""
    label: str = ""
    trigger: str = ""
    created_at: str | None = None
    updated_at: str | None = None
    row_count: int = Field(ge=0)
    # Order-sensitive sha256 over the ordered per-row signatures; null when absent at capture.
    content_fingerprint: str | None = Field(default=..., pattern=SHA256_PATTERN)
    fingerprint_algo: str = "sha256-ordered-exact-v1"
    row_signature_kind: str = "exact"
    output_artifact_hash: HashRef | None = None
    token_stats: TokenStats | None = None
    row_hashes: DatasetRowHashes = Field(default_factory=DatasetRowHashes)
    lineage: DatasetLineage = Field(default_factory=DatasetLineage)
    license: License | None = None
    links: DatasetLinks = Field(default_factory=DatasetLinks)
    notes: str = ""


# --------------------------------------------------------------------------------------------------
# TraceRecord - versioned reasoning/tool/process evidence. Structured records never use <think>
# markup internally; that syntax is confined to legacy import and training rendering boundaries.
# --------------------------------------------------------------------------------------------------
class TraceSource(ContractModel):
    """Pinned identity of the exact source row used to create a trace.

    A source is either a hash-pinned DatasetManifest reference or a hash-pinned imported artifact.
    ``source_row_id`` reuses the engine's sha256(exact_row_signature) row identity so trace lineage
    and dataset-version lineage agree rather than inventing a second row fingerprint.
    """

    dataset_ref: Ref | None = None
    artifact_ref: str | None = Field(default=None, min_length=1)
    artifact_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    source_row_id: str = Field(pattern=SHA256_PATTERN)
    source_row_index: int | None = Field(default=None, ge=1)
    row_id_algo: Literal["sha256-exact-row-signature-v1"] = "sha256-exact-row-signature-v1"

    @model_validator(mode="after")
    def _validate_source(self) -> TraceSource:
        has_dataset = self.dataset_ref is not None
        has_artifact = self.artifact_ref is not None or self.artifact_sha256 is not None
        if has_dataset == has_artifact:
            raise ValueError("trace source requires exactly one pinned dataset or imported artifact")
        if self.dataset_ref is not None and not _is_pinned_ref(self.dataset_ref):
            raise ValueError("trace dataset_ref must be hash-pinned")
        if (self.artifact_ref is None) != (self.artifact_sha256 is None):
            raise ValueError("trace artifact_ref and artifact_sha256 must be set together")
        return self


class TraceMessage(ContractModel):
    message_id: str = Field(pattern=_ID)
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1)
    name: str | None = Field(default=None, min_length=1)
    tool_call_id: str | None = Field(default=None, pattern=_ID)

    @model_validator(mode="after")
    def _validate_message(self) -> TraceMessage:
        if not self.content.strip():
            raise ValueError("trace context content cannot be blank")
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("tool context messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("tool_call_id is only valid on tool context messages")
        return self


class TraceToolCall(ContractModel):
    call_id: str = Field(pattern=_ID)
    tool_name: str = Field(min_length=1)
    tool_version: str | None = None
    arguments: JsonObject = Field(default_factory=dict)
    argument_schema_ref: Ref | None = None


class TraceToolResult(ContractModel):
    call_id: str = Field(pattern=_ID)
    status: Literal["success", "error", "denied"]
    content: str | None = None
    content_ref: Ref | None = None
    content_sha256: str = Field(pattern=SHA256_PATTERN)
    truncated: bool = False
    error: str | None = None

    @model_validator(mode="after")
    def _validate_result(self) -> TraceToolResult:
        if self.content is None and self.content_ref is None:
            raise ValueError("tool results require inline content or a content_ref")
        if self.status in {"error", "denied"} and not self.error:
            raise ValueError("error/denied tool results require an error explanation")
        if self.status == "success" and self.error is not None:
            raise ValueError("successful tool results cannot carry an error")
        return self


class TraceTrainingSignal(ContractModel):
    """Optional per-segment supervision without implying the content is factual ground truth."""

    target: bool = False
    label: str | float | bool | None = None
    reward: float | None = None
    weight: float = Field(default=1.0, ge=0)
    verifier_ref: Ref | None = None


class TraceSegment(ContractModel):
    segment_id: str = Field(pattern=_ID)
    sequence: int = Field(ge=0)
    kind: Literal[
        "reasoning",
        "action",
        "tool_call",
        "tool_result",
        "observation",
        "verifier",
        "final_answer",
    ]
    actor: Literal["system", "user", "assistant", "tool", "verifier", "human"]
    origin: Literal["model", "tool", "human", "imported", "derived"]
    verification: Literal[
        "unverified", "human_verified", "tool_verified", "verifier_accepted", "rejected"
    ] = "unverified"
    content: str | None = None
    content_ref: Ref | None = None
    tool_call: TraceToolCall | None = None
    tool_result: TraceToolResult | None = None
    training_signal: TraceTrainingSignal | None = None
    evidence_refs: list[Ref] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_segment(self) -> TraceSegment:
        if self.kind == "tool_call":
            if self.tool_call is None or self.tool_result is not None:
                raise ValueError("tool_call segments require only tool_call payload")
            if self.actor != "assistant" or self.origin not in {"model", "human", "imported"}:
                raise ValueError("tool_call segments must be authored by assistant/model, human, or import")
        elif self.kind == "tool_result":
            if self.tool_result is None or self.tool_call is not None:
                raise ValueError("tool_result segments require only tool_result payload")
            if self.actor != "tool" or self.origin != "tool":
                raise ValueError("tool_result segments must preserve the tool boundary")
        else:
            if self.tool_call is not None or self.tool_result is not None:
                raise ValueError("tool payloads are only valid on tool_call/tool_result segments")
            if self.content is None and self.content_ref is None:
                raise ValueError(f"{self.kind} segments require content or content_ref")
        if self.content is not None:
            if not self.content.strip():
                raise ValueError("inline trace segment content cannot be blank")
            if "<think>" in self.content or "</think>" in self.content:
                raise ValueError("structured trace segments cannot contain <think> markup")
        evidence_keys = [
            (item.id, item.hash.value if item.hash and item.hash.value else "")
            for item in self.evidence_refs
        ]
        if evidence_keys != sorted(set(evidence_keys)):
            raise ValueError("trace segment evidence_refs must be sorted and unique")
        return self


class TracePolicyDecision(ContractModel):
    action: Literal["generate-trace"] = "generate-trace"
    allowed: bool
    policy_source: str = Field(min_length=1)
    policy_sha256: str = Field(pattern=SHA256_PATTERN)
    human_review_required: bool = True
    captured_at: str = Field(min_length=1)


class TraceProducer(ContractModel):
    """Who produced the trace and the reproducibility/policy evidence available at capture time."""

    kind: Literal["human", "model", "imported", "observed"]
    tool: str = Field(min_length=1)
    tool_version: str | None = Field(default=None, min_length=1)
    backend: str | None = Field(default=None, min_length=1)
    provider_id: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    provider_kind: str | None = Field(default=None, min_length=1)
    requested_model_id: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    route_id: str | None = Field(default=None, min_length=1)
    model_ref: Ref | None = None
    prompt_template_version: str | None = Field(default=None, min_length=1)
    prompt_template_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    request_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    response_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    response_metadata: JsonObject = Field(default_factory=dict)
    decoding: JsonObject = Field(default_factory=dict)
    seed: int | None = None
    policy_decision: TracePolicyDecision | None = None
    policy_snapshot: JsonObject | None = None

    @model_validator(mode="after")
    def _validate_producer(self) -> TraceProducer:
        if self.kind == "model":
            required = {
                "backend": self.backend,
                "provider_id": self.provider_id,
                "requested_model_id": self.requested_model_id,
                "model_id": self.model_id,
                "prompt_template_sha256": self.prompt_template_sha256,
                "request_sha256": self.request_sha256,
                "response_sha256": self.response_sha256,
                "policy_decision": self.policy_decision,
                "policy_snapshot": self.policy_snapshot,
            }
            missing = sorted(
                name
                for name, value in required.items()
                if value is None or (isinstance(value, str) and not value.strip())
            )
            if missing:
                raise ValueError(f"model trace producers require: {', '.join(missing)}")
            assert self.policy_decision is not None
            if not self.policy_decision.allowed:
                raise ValueError("model-produced trace records require an allowed generation policy")
            if not self.policy_decision.human_review_required:
                raise ValueError("model-produced trace records must require human review")
        elif self.policy_decision is not None or self.policy_snapshot is not None:
            raise ValueError("provider policy evidence is only valid for model trace producers")
        return self


class TraceValidationFinding(ContractModel):
    code: str = Field(pattern=r"^[a-z0-9_]+$")
    severity: Literal["warning", "block"]
    location: str = Field(min_length=1)
    message: str = Field(min_length=1)


class TraceValidationEvidence(ContractModel):
    validator: str = Field(min_length=1)
    validator_version: str = Field(min_length=1)
    config_sha256: str = Field(pattern=SHA256_PATTERN)
    checked_at: str = Field(min_length=1)
    status: Literal["pass", "warn", "block"]
    findings: list[TraceValidationFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_findings(self) -> TraceValidationEvidence:
        keys = [(item.code, item.location, item.message) for item in self.findings]
        if keys != sorted(set(keys)):
            raise ValueError("trace validation findings must be sorted and unique")
        severities = {item.severity for item in self.findings}
        expected = "block" if "block" in severities else "warn" if "warning" in severities else "pass"
        if self.status != expected:
            raise ValueError("trace validation status must match the strongest finding")
        return self


class TraceReview(ContractModel):
    status: Literal["pending", "approved", "rejected"] = "pending"
    reviewer: str | None = None
    reviewed_at: str | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_review(self) -> TraceReview:
        if self.notes != sorted(set(self.notes)):
            raise ValueError("trace review notes must be sorted and unique")
        if self.status == "pending":
            if self.reviewer is not None or self.reviewed_at is not None:
                raise ValueError("pending trace reviews cannot identify a reviewer or review time")
        elif not self.reviewer or not self.reviewer.strip() or not self.reviewed_at:
            raise ValueError("approved/rejected trace reviews require reviewer and reviewed_at")
        return self


class TraceRecord(ContractModel):
    """A hash-sealed reasoning/tool/process record whose review gate is separate from validation.

    Heuristic validation and human approval do not promote generated reasoning to ground truth.
    Model/imported reasoning segments must remain explicitly ``unverified``.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    trace_id: str = Field(pattern=_ID)
    trace_hash: str = Field(pattern=SHA256_PATTERN)
    created_at: str = Field(min_length=1)
    trace_kind: Literal[
        "reasoning", "tool_use", "agent", "process_supervision", "verifier", "mixed"
    ] = "reasoning"
    source: TraceSource
    context: list[TraceMessage] = Field(min_length=1)
    segments: list[TraceSegment] = Field(min_length=1)
    producer: TraceProducer
    validation: TraceValidationEvidence
    review: TraceReview = Field(default_factory=TraceReview)
    parent_trace_refs: list[Ref] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_trace_record(self) -> TraceRecord:
        context_ids = [item.message_id for item in self.context]
        if len(context_ids) != len(set(context_ids)):
            raise ValueError("trace context message_ids must be unique")

        sequences = [item.sequence for item in self.segments]
        if sequences != list(range(len(self.segments))):
            raise ValueError("trace segment sequence must be contiguous and ordered from zero")
        segment_ids = [item.segment_id for item in self.segments]
        if len(segment_ids) != len(set(segment_ids)):
            raise ValueError("trace segment_ids must be unique")
        answers = [item for item in self.segments if item.kind == "final_answer"]
        if len(answers) != 1 or self.segments[-1].kind != "final_answer":
            raise ValueError("trace records require exactly one final_answer as the last segment")

        calls: dict[str, int] = {}
        resolved: set[str] = set()
        for segment in self.segments:
            if segment.tool_call is not None:
                call_id = segment.tool_call.call_id
                if call_id in calls:
                    raise ValueError("trace tool call_ids must be unique")
                calls[call_id] = segment.sequence
            if segment.tool_result is not None:
                call_id = segment.tool_result.call_id
                if call_id not in calls or calls[call_id] >= segment.sequence:
                    raise ValueError("every tool result must follow its matching tool call")
                if call_id in resolved:
                    raise ValueError("each tool call can have at most one result")
                resolved.add(call_id)
        if set(calls) != resolved:
            raise ValueError("every trace tool call requires exactly one later result")
        if self.trace_kind == "tool_use" and not calls:
            raise ValueError("tool_use traces require at least one tool call/result pair")

        for segment in self.segments:
            if (
                segment.kind == "reasoning"
                and segment.origin in {"model", "imported"}
                and segment.verification != "unverified"
            ):
                raise ValueError("generated/imported reasoning must remain explicitly unverified")

        parent_keys: list[tuple[str, str]] = []
        for parent in self.parent_trace_refs:
            if not _is_pinned_ref(parent):
                raise ValueError("parent_trace_refs must be hash-pinned")
            assert parent.hash is not None and parent.hash.value is not None
            parent_keys.append((parent.id, parent.hash.value))
        if parent_keys != sorted(set(parent_keys)):
            raise ValueError("parent_trace_refs must be sorted and unique")
        if self.tags != sorted(set(self.tags)):
            raise ValueError("trace tags must be sorted and unique")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("trace notes must be sorted and unique")
        return self


# --------------------------------------------------------------------------------------------------
# ModelDescriptor / TokenizerDescriptor - static, dependency-light model identity and compatibility.
# The inspector never imports model code or a heavy ML framework. MoE execution remains future work,
# but these contracts avoid dense-only assumptions from their first version.
# --------------------------------------------------------------------------------------------------
class DescriptorSource(ContractModel):
    """Identity of the requested source and the immutable revision actually inspected.

    requested_revision is user intent. resolved_revision/resolved_commit are evidence. They are
    intentionally separate so a mutable branch name is never misreported as a pinned snapshot.
    """

    kind: ModelSourceKind
    repository: str | None = None
    requested_revision: str | None = None
    resolved_revision: str | None = None
    resolved_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{7,64}$")
    revision_pinned: bool = False
    local_path: str | None = None
    artifact_ref: Ref | None = None
    snapshot_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    evidence_source: str = "user_input"

    @model_validator(mode="after")
    def _validate_identity(self) -> DescriptorSource:
        if self.kind == ModelSourceKind.huggingface and not self.repository:
            raise ValueError("huggingface sources require repository identity")
        if self.kind == ModelSourceKind.local and not self.local_path:
            raise ValueError("local sources require local_path")
        if self.kind == ModelSourceKind.artifact and self.artifact_ref is None:
            raise ValueError("artifact sources require artifact_ref")
        if self.revision_pinned != (self.resolved_commit is not None):
            raise ValueError("revision_pinned is true only with an immutable resolved_commit")
        return self


class DescriptorFile(ContractModel):
    """One safe, portable inventory entry. sha256 is separate from hash_status so skipped hashing
    and unreadable content are never confused with a verified empty digest."""

    path: str = Field(min_length=1, pattern=_RELATIVE_DESCRIPTOR_PATH)
    role: DescriptorFileRole = DescriptorFileRole.other
    size_bytes: int = Field(ge=0)
    format: ModelFormat | None = None
    hash_status: Literal["verified", "not_requested", "unreadable", "skipped_unsafe"] = (
        "not_requested"
    )
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    serialization_risk: Literal[
        "safe", "pickle", "executable_code", "archive", "unknown"
    ] = "unknown"
    is_link: bool = False

    @field_validator("path")
    @classmethod
    def _portable_path(cls, value: str) -> str:
        return _validate_descriptor_path(value)

    @model_validator(mode="after")
    def _validate_hash_evidence(self) -> DescriptorFile:
        if self.hash_status == "verified" and self.sha256 is None:
            raise ValueError("verified files require sha256")
        if self.hash_status != "verified" and self.sha256 is not None:
            raise ValueError("sha256 may only be set when hash_status is verified")
        if self.is_link and self.hash_status != "skipped_unsafe":
            raise ValueError("links must be recorded as skipped_unsafe and never followed")
        return self


class ParameterCountHandling(ContractModel):
    tied: CountHandling = CountHandling.unknown
    shared: CountHandling = CountHandling.unknown
    replicated: CountHandling = CountHandling.unknown
    generated: CountHandling = CountHandling.unknown
    quantized: CountHandling = CountHandling.unknown
    optimizer_shadows: CountHandling = CountHandling.not_applicable
    decompressed_caches: CountHandling = CountHandling.not_applicable


class ParameterCount(ContractModel):
    """One explicitly scoped count. There is deliberately no scalar parameter_count field."""

    kind: ParameterCountKind
    value: int = Field(ge=0)
    unit: Literal["coordinates", "elements", "parameters"] = "coordinates"
    scope: str = Field(min_length=1)
    measurement_window: str = Field(min_length=1)
    source: str = Field(min_length=1)
    evidence: EvidenceKind
    handling: ParameterCountHandling = Field(default_factory=ParameterCountHandling)
    notes: str = ""


class ParameterComponent(ContractModel):
    """A representation component such as shared weights, router, experts, or an adapter.

    Stored dtype is a raw representation string, not PrecisionMode (which describes run compute and
    includes values such as tf32/mixed_bf16 that are not on-disk dtypes).
    """

    component_id: str = Field(pattern=_ID)
    scope: Literal[
        "all", "embedding", "shared", "router", "expert_group", "output_head", "adapter", "other"
    ] = "all"
    format: ModelFormat
    storage_dtype: str | None = None
    quantization: QuantizationMode | None = None
    quantization_details: JsonObject = Field(default_factory=dict)
    file_refs: list[str] = Field(default_factory=list)

    @field_validator("file_refs")
    @classmethod
    def _portable_file_refs(cls, values: list[str]) -> list[str]:
        normalized = [_validate_descriptor_path(value) for value in values]
        if normalized != sorted(set(normalized)):
            raise ValueError("parameter component file_refs must be sorted and unique")
        return normalized


class ParameterRepresentation(ContractModel):
    kind: ModelExecutionKind = ModelExecutionKind.unknown
    components: list[ParameterComponent] = Field(default_factory=list)
    counts: list[ParameterCount] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_parameter_axes(self) -> ParameterRepresentation:
        component_ids = [item.component_id for item in self.components]
        if component_ids != sorted(component_ids) or len(component_ids) != len(set(component_ids)):
            raise ValueError("parameter components must be sorted by unique component_id")
        count_keys = [
            (item.kind.value, item.scope, item.measurement_window) for item in self.counts
        ]
        if count_keys != sorted(count_keys) or len(count_keys) != len(set(count_keys)):
            raise ValueError("parameter counts must be sorted and unique by kind/scope/window")
        return self


class ParameterScope(ContractModel):
    """Stable coordinate universe for an authoritative parameter observation.

    Runtime addresses are never identities. Sparse scopes carry stable expert IDs, and every scope
    is tied to one exact model reference plus a named coordinate universe.
    """

    scope_id: ParameterId
    kind: ParameterScopeKind
    model_ref: Ref
    coordinate_universe_id: ParameterId
    coordinate_universe_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    component_ids: list[ParameterId] = Field(default_factory=list)
    expert_ids: list[ParameterId] = Field(default_factory=list)
    device_id: str | None = None
    memory_tier: MemoryTier | None = None
    definition: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_scope(self) -> ParameterScope:
        if self.component_ids != sorted(set(self.component_ids)):
            raise ValueError("parameter scope component_ids must be sorted and unique")
        if self.expert_ids != sorted(set(self.expert_ids)):
            raise ValueError("parameter scope expert_ids must be sorted and unique")
        if self.kind in {ParameterScopeKind.expert_group, ParameterScopeKind.expert_set}:
            if not self.expert_ids or self.coordinate_universe_sha256 is None:
                raise ValueError(
                    "expert parameter scopes require stable expert IDs and a coordinate-universe hash"
                )
        if self.kind == ParameterScopeKind.device_residency and (
            not self.device_id or self.memory_tier is None
        ):
            raise ValueError("device-residency scopes require device_id and memory_tier")
        return self


class ParameterWindow(ContractModel):
    """The exact computation or scheduling window a count describes."""

    window_id: ParameterId
    kind: ParameterWindowKind
    definition: str = Field(min_length=1)
    plan_ref: Ref | None = None
    run_ref: Ref | None = None
    sequence_id: ParameterId | None = None
    token_index: int | None = Field(default=None, ge=0)
    event_seq_start: int | None = Field(default=None, ge=0)
    event_seq_end: int | None = Field(default=None, ge=0)
    microstep_start: int | None = Field(default=None, ge=0)
    microstep_end: int | None = Field(default=None, ge=0)
    optimizer_step_start: int | None = Field(default=None, ge=0)
    optimizer_step_end: int | None = Field(default=None, ge=0)
    captured_at: str | None = None

    @model_validator(mode="after")
    def _validate_window(self) -> ParameterWindow:
        anchor_present = self.plan_ref is not None or self.run_ref is not None
        if self.kind != ParameterWindowKind.static_snapshot and not anchor_present:
            raise ValueError("dynamic parameter windows require a plan_ref or run_ref")
        if self.kind == ParameterWindowKind.token and (
            self.sequence_id is None or self.token_index is None
        ):
            raise ValueError("token windows require sequence_id and token_index")
        if self.kind == ParameterWindowKind.sequence and self.sequence_id is None:
            raise ValueError("sequence windows require sequence_id")
        if self.kind == ParameterWindowKind.microbatch and self.microstep_start is None:
            raise ValueError("microbatch windows require microstep_start")
        if self.kind == ParameterWindowKind.optimizer_window and (
            self.optimizer_step_start is None or self.optimizer_step_end is None
        ):
            raise ValueError("optimizer windows require optimizer step bounds")
        if self.kind == ParameterWindowKind.run and self.run_ref is None:
            raise ValueError("run windows require run_ref")
        for start, end, label in (
            (self.event_seq_start, self.event_seq_end, "event sequence"),
            (self.microstep_start, self.microstep_end, "microstep"),
            (self.optimizer_step_start, self.optimizer_step_end, "optimizer step"),
        ):
            if end is not None and start is None:
                raise ValueError(f"{label} end requires a start")
            if start is not None and end is not None and end < start:
                raise ValueError(f"{label} end cannot precede its start")
        return self


class ParameterEvidenceSource(ContractModel):
    kind: ParameterEvidenceSourceKind
    producer: ParameterId
    producer_version: str = Field(min_length=1)
    method: str = Field(min_length=1)
    captured_at: str | None = None
    source_ref: Ref
    environment_ref: Ref | None = None
    backend_ref: Ref | None = None


class ParameterObservation(ContractModel):
    """One evidence-bearing parameter count. Unknown evidence is represented as a gap, never zero."""

    observation_id: ParameterId
    kind: ParameterCountKind
    value: int = Field(ge=0)
    unit: Literal["coordinates", "elements", "parameters"] = "coordinates"
    scope: ParameterScope
    window: ParameterWindow
    evidence: Literal[
        EvidenceKind.measured,
        EvidenceKind.estimated,
        EvidenceKind.declared,
    ]
    source: ParameterEvidenceSource
    coverage: ParameterObservationCoverage
    value_relation: ParameterValueRelation
    identity_basis: ParameterIdentityBasis
    handling: ParameterCountHandling
    definition: str = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("evidence", mode="before")
    @classmethod
    def _known_evidence(cls, value: object) -> object:
        if value == EvidenceKind.unknown or value == EvidenceKind.unknown.value:
            raise ValueError("unknown parameter evidence must be represented as a gap")
        return value

    @model_validator(mode="after")
    def _validate_observation(self) -> ParameterObservation:
        if self.kind != ParameterCountKind.effective and self.unit != "coordinates":
            raise ValueError("authoritative parameter axes use coordinate units")
        if (
            self.kind == ParameterCountKind.resident
            and self.scope.kind != ParameterScopeKind.device_residency
        ):
            raise ValueError("resident observations require a device-residency scope")
        if self.coverage != ParameterObservationCoverage.complete and (
            self.value_relation == ParameterValueRelation.exact
        ):
            raise ValueError("partial or sampled observations cannot claim an exact value")
        if (
            self.evidence == EvidenceKind.estimated
            and self.value_relation == ParameterValueRelation.exact
        ):
            raise ValueError("estimated parameter evidence cannot claim an exact value")
        if self.assumptions != sorted(set(self.assumptions)):
            raise ValueError("parameter observation assumptions must be sorted and unique")
        if self.evidence == EvidenceKind.measured:
            if self.source.captured_at is None or not _is_pinned_ref(
                self.source.source_ref
            ):
                raise ValueError(
                    "measured parameter evidence requires capture time and a hash-pinned source"
                )
        required_windows: dict[ParameterCountKind, set[ParameterWindowKind]] = {
            ParameterCountKind.logical: {ParameterWindowKind.static_snapshot},
            ParameterCountKind.active_token: {ParameterWindowKind.token},
            ParameterCountKind.active_sequence: {ParameterWindowKind.sequence},
            ParameterCountKind.touched_window: {
                ParameterWindowKind.token,
                ParameterWindowKind.sequence,
                ParameterWindowKind.microbatch,
                ParameterWindowKind.optimizer_window,
                ParameterWindowKind.run,
            },
            ParameterCountKind.resident: {ParameterWindowKind.instant},
            ParameterCountKind.updated_window: {
                ParameterWindowKind.optimizer_window,
                ParameterWindowKind.run,
            },
            ParameterCountKind.exposed_window: {
                ParameterWindowKind.token,
                ParameterWindowKind.sequence,
                ParameterWindowKind.microbatch,
                ParameterWindowKind.optimizer_window,
                ParameterWindowKind.run,
            },
        }
        accepted = required_windows.get(self.kind)
        if accepted is not None and self.window.kind not in accepted:
            raise ValueError(
                f"{self.kind.value} observations require one of "
                f"{sorted(item.value for item in accepted)} windows"
            )
        if (
            self.evidence == EvidenceKind.measured
            and self.window.kind == ParameterWindowKind.instant
            and self.window.captured_at is None
        ):
            raise ValueError("measured instant observations require window captured_at")
        return self


class ParameterEvidenceGap(ContractModel):
    gap_id: ParameterId
    kind: ParameterCountKind
    scope: ParameterScope
    window: ParameterWindow
    reason: ParameterGapReason
    explanation: str = Field(min_length=1)
    resolution: str = Field(min_length=1)


class ParameterConflict(ContractModel):
    conflict_id: ParameterId
    observation_ids: list[ParameterId] = Field(min_length=2)
    reason_code: ParameterId
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_conflict(self) -> ParameterConflict:
        if self.observation_ids != sorted(set(self.observation_ids)):
            raise ValueError("parameter conflict observation_ids must be sorted and unique")
        return self


_PARAMETER_REQUIRED_KINDS: dict[ParameterAccountingProfile, set[ParameterCountKind]] = {
    ParameterAccountingProfile.model_static: {ParameterCountKind.logical},
    ParameterAccountingProfile.training_plan: {
        ParameterCountKind.logical,
        ParameterCountKind.active_token,
        ParameterCountKind.touched_window,
        ParameterCountKind.resident,
        ParameterCountKind.updated_window,
        ParameterCountKind.exposed_window,
    },
    ParameterAccountingProfile.training_runtime: {
        ParameterCountKind.logical,
        ParameterCountKind.active_token,
        ParameterCountKind.touched_window,
        ParameterCountKind.resident,
        ParameterCountKind.updated_window,
        ParameterCountKind.exposed_window,
    },
    ParameterAccountingProfile.inference_runtime: {
        ParameterCountKind.logical,
        ParameterCountKind.active_token,
        ParameterCountKind.touched_window,
        ParameterCountKind.resident,
    },
    ParameterAccountingProfile.checkpoint: {
        ParameterCountKind.logical,
        ParameterCountKind.updated_window,
    },
    ParameterAccountingProfile.evaluation: {
        ParameterCountKind.logical,
        ParameterCountKind.active_sequence,
        ParameterCountKind.touched_window,
        ParameterCountKind.resident,
    },
}


def required_parameter_kinds(
    profile: ParameterAccountingProfile,
) -> set[ParameterCountKind]:
    """Return a copy of the minimum evidence axes for one accounting profile."""

    return set(_PARAMETER_REQUIRED_KINDS[profile])


class ParameterAccountingReport(ContractModel):
    """Hash-sealed, auditable reconciliation of parameter evidence for one exact model context."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    report_id: ParameterId
    report_hash: str = Field(pattern=SHA256_PATTERN)
    generated_at: str
    profile: ParameterAccountingProfile
    status: ParameterAccountingStatus
    model_ref: Ref
    plan_ref: Ref | None = None
    run_ref: Ref | None = None
    artifact_refs: list[Ref] = Field(default_factory=list)
    evaluation_refs: list[Ref] = Field(default_factory=list)
    parent_report_refs: list[Ref] = Field(default_factory=list)
    observations: list[ParameterObservation] = Field(default_factory=list)
    gaps: list[ParameterEvidenceGap] = Field(default_factory=list)
    conflicts: list[ParameterConflict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @staticmethod
    def _ref_key(ref: Ref) -> tuple[str, str, str]:
        return (
            ref.id,
            ref.hash.algo if ref.hash is not None else "",
            (ref.hash.value or "") if ref.hash is not None else "",
        )

    @staticmethod
    def _scope_key(observation: ParameterObservation) -> tuple[str, str, str, str]:
        scope = observation.scope
        return (
            scope.model_ref.id,
            scope.coordinate_universe_id,
            scope.coordinate_universe_sha256 or "",
            scope.scope_id,
        )

    @staticmethod
    def _handling_complete(observation: ParameterObservation) -> bool:
        return CountHandling.unknown not in {
            observation.handling.tied,
            observation.handling.shared,
            observation.handling.replicated,
            observation.handling.generated,
            observation.handling.quantized,
            observation.handling.optimizer_shadows,
            observation.handling.decompressed_caches,
        }

    def _qualifies(self, observation: ParameterObservation) -> bool:
        if not self._handling_complete(observation):
            return False
        if observation.identity_basis in {
            ParameterIdentityBasis.unknown,
            ParameterIdentityBasis.stored_tensor_elements,
        }:
            return False
        runtime_profiles = {
            ParameterAccountingProfile.training_runtime,
            ParameterAccountingProfile.inference_runtime,
            ParameterAccountingProfile.checkpoint,
            ParameterAccountingProfile.evaluation,
        }
        if self.profile in runtime_profiles and observation.kind != ParameterCountKind.logical:
            return (
                observation.evidence == EvidenceKind.measured
                and observation.coverage == ParameterObservationCoverage.complete
                and observation.value_relation == ParameterValueRelation.exact
            )
        if self.profile == ParameterAccountingProfile.training_plan:
            return (
                observation.coverage == ParameterObservationCoverage.complete
                and observation.value_relation
                in {ParameterValueRelation.exact, ParameterValueRelation.estimate}
            )
        if self.profile == ParameterAccountingProfile.model_static:
            return (
                observation.evidence == EvidenceKind.measured
                and observation.coverage == ParameterObservationCoverage.complete
                and observation.value_relation == ParameterValueRelation.exact
            )
        return (
            observation.coverage == ParameterObservationCoverage.complete
            and observation.value_relation == ParameterValueRelation.exact
        )

    @model_validator(mode="after")
    def _validate_accounting_report(self) -> ParameterAccountingReport:
        for refs, label in (
            (self.artifact_refs, "artifact_refs"),
            (self.evaluation_refs, "evaluation_refs"),
            (self.parent_report_refs, "parent_report_refs"),
        ):
            keys = [self._ref_key(ref) for ref in refs]
            if keys != sorted(set(keys)):
                raise ValueError(f"{label} must be sorted and unique")
        observation_ids = [item.observation_id for item in self.observations]
        if observation_ids != sorted(observation_ids) or len(observation_ids) != len(
            set(observation_ids)
        ):
            raise ValueError("parameter observations must be sorted by unique observation_id")
        gap_ids = [item.gap_id for item in self.gaps]
        if gap_ids != sorted(gap_ids) or len(gap_ids) != len(set(gap_ids)):
            raise ValueError("parameter gaps must be sorted by unique gap_id")
        conflict_ids = [item.conflict_id for item in self.conflicts]
        if conflict_ids != sorted(conflict_ids) or len(conflict_ids) != len(set(conflict_ids)):
            raise ValueError("parameter conflicts must be sorted by unique conflict_id")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("parameter accounting notes must be sorted and unique")
        scopes_by_id: dict[str, ParameterScope] = {}
        windows_by_id: dict[str, ParameterWindow] = {}

        def register_evidence_shape(scope: ParameterScope, window: ParameterWindow) -> None:
            if scope.model_ref != self.model_ref:
                raise ValueError("every parameter scope must reference the report model")
            previous_scope = scopes_by_id.get(scope.scope_id)
            if previous_scope is not None and previous_scope.model_dump(
                exclude={"definition"}
            ) != scope.model_dump(exclude={"definition"}):
                raise ValueError("a parameter scope_id must have one definition per report")
            scopes_by_id[scope.scope_id] = scope
            previous_window = windows_by_id.get(window.window_id)
            if previous_window is not None and previous_window.model_dump(
                exclude={"definition"}
            ) != window.model_dump(exclude={"definition"}):
                raise ValueError("a parameter window_id must have one definition per report")
            windows_by_id[window.window_id] = window

        for observation in self.observations:
            register_evidence_shape(observation.scope, observation.window)
        for gap in self.gaps:
            register_evidence_shape(gap.scope, gap.window)
        if self.profile == ParameterAccountingProfile.training_plan and self.plan_ref is None:
            raise ValueError("training-plan accounting requires plan_ref")
        if self.profile in {
            ParameterAccountingProfile.training_runtime,
            ParameterAccountingProfile.inference_runtime,
        } and self.run_ref is None:
            raise ValueError("runtime accounting requires run_ref")
        if self.profile == ParameterAccountingProfile.checkpoint and (
            not self.artifact_refs or not all(_is_pinned_ref(ref) for ref in self.artifact_refs)
        ):
            raise ValueError("checkpoint accounting requires hash-pinned artifact_refs")
        if self.profile == ParameterAccountingProfile.evaluation and (
            not self.evaluation_refs or not all(_is_pinned_ref(ref) for ref in self.evaluation_refs)
        ):
            raise ValueError("evaluation accounting requires hash-pinned evaluation_refs")
        if not all(_is_pinned_ref(ref) for ref in self.parent_report_refs):
            raise ValueError("parent_report_refs must be hash-pinned")

        runtime_profiles = {
            ParameterAccountingProfile.training_runtime,
            ParameterAccountingProfile.inference_runtime,
            ParameterAccountingProfile.checkpoint,
            ParameterAccountingProfile.evaluation,
        }
        def validate_window_anchor(window: ParameterWindow) -> None:
            if window.kind == ParameterWindowKind.static_snapshot:
                return
            if self.profile in runtime_profiles and window.run_ref != self.run_ref:
                raise ValueError(
                    "dynamic runtime evidence must reference the report run_ref"
                )
            if (
                self.profile == ParameterAccountingProfile.training_plan
                and window.plan_ref != self.plan_ref
            ):
                raise ValueError(
                    "dynamic training-plan evidence must reference the report plan_ref"
                )

        for observation in self.observations:
            validate_window_anchor(observation.window)
        for gap in self.gaps:
            if gap.window.kind == ParameterWindowKind.static_snapshot:
                continue
            validate_window_anchor(gap.window)

        known_observations = set(observation_ids)
        for conflict in self.conflicts:
            if not set(conflict.observation_ids).issubset(known_observations):
                raise ValueError("parameter conflicts must reference observations in the report")

        gaps_by_kind = {item.kind for item in self.gaps}
        for kind in required_parameter_kinds(self.profile):
            candidates = [item for item in self.observations if item.kind == kind]
            if not any(self._qualifies(item) for item in candidates) and kind not in gaps_by_kind:
                raise ValueError(f"unproven required parameter axis '{kind.value}' needs a gap")

        conflict_sets = [set(item.observation_ids) for item in self.conflicts]
        exact_groups: dict[tuple[object, ...], list[ParameterObservation]] = {}
        for observation in self.observations:
            if (
                observation.coverage == ParameterObservationCoverage.complete
                and observation.value_relation == ParameterValueRelation.exact
            ):
                key = (
                    observation.kind.value,
                    *self._scope_key(observation),
                    observation.window.window_id,
                    observation.unit,
                )
                exact_groups.setdefault(key, []).append(observation)
        required_pairs: set[frozenset[str]] = set()
        for group in exact_groups.values():
            if len({item.value for item in group}) > 1:
                for left in group:
                    for right in group:
                        if left.value != right.value:
                            required_pairs.add(frozenset({left.observation_id, right.observation_id}))

        logical_by_scope: dict[tuple[str, str, str, str], list[ParameterObservation]] = {}
        for observation in self.observations:
            if (
                observation.kind == ParameterCountKind.logical
                and observation.coverage == ParameterObservationCoverage.complete
                and observation.value_relation == ParameterValueRelation.exact
                and observation.unit == "coordinates"
            ):
                logical_by_scope.setdefault(self._scope_key(observation), []).append(observation)
        for observation in self.observations:
            if (
                observation.kind in {
                    ParameterCountKind.active_token,
                    ParameterCountKind.active_sequence,
                    ParameterCountKind.touched_window,
                    ParameterCountKind.resident,
                    ParameterCountKind.updated_window,
                    ParameterCountKind.exposed_window,
                }
                and observation.coverage == ParameterObservationCoverage.complete
                and observation.value_relation == ParameterValueRelation.exact
                and observation.unit == "coordinates"
            ):
                for logical in logical_by_scope.get(self._scope_key(observation), []):
                    if observation.value > logical.value:
                        required_pairs.add(
                            frozenset({observation.observation_id, logical.observation_id})
                        )

        for left in self.observations:
            for right in self.observations:
                if not all(
                    item.coverage == ParameterObservationCoverage.complete
                    and item.value_relation == ParameterValueRelation.exact
                    and item.unit == "coordinates"
                    for item in (left, right)
                ):
                    continue
                if self._scope_key(left) != self._scope_key(right):
                    continue
                if left.window.window_id != right.window.window_id:
                    continue
                if (
                    left.kind == ParameterCountKind.updated_window
                    and right.kind == ParameterCountKind.touched_window
                    and left.value > right.value
                ):
                    required_pairs.add(frozenset({left.observation_id, right.observation_id}))
        token_observations = [
            item
            for item in self.observations
            if item.kind == ParameterCountKind.active_token
            and item.coverage == ParameterObservationCoverage.complete
            and item.value_relation == ParameterValueRelation.exact
            and item.unit == "coordinates"
        ]
        sequence_observations = [
            item
            for item in self.observations
            if item.kind == ParameterCountKind.active_sequence
            and item.coverage == ParameterObservationCoverage.complete
            and item.value_relation == ParameterValueRelation.exact
            and item.unit == "coordinates"
        ]
        for token in token_observations:
            for sequence in sequence_observations:
                if (
                    self._scope_key(token) == self._scope_key(sequence)
                    and token.window.sequence_id == sequence.window.sequence_id
                    and token.value > sequence.value
                ):
                    required_pairs.add(frozenset({token.observation_id, sequence.observation_id}))
        for pair in required_pairs:
            if not any(pair.issubset(conflict_set) for conflict_set in conflict_sets):
                raise ValueError(
                    "conflicting or algebraically impossible observations require a conflict record"
                )

        expected_status = (
            ParameterAccountingStatus.conflicting
            if self.conflicts
            else ParameterAccountingStatus.incomplete
            if self.gaps
            else ParameterAccountingStatus.complete
        )
        if self.status != expected_status:
            raise ValueError(f"parameter accounting status must be {expected_status.value}")
        return self


class SemanticRouting(ContractModel):
    """The learned semantic selection policy. Physical placement is not represented here."""

    router_type: str = Field(min_length=1)
    routing_unit: Literal["token", "sequence", "layer", "request", "custom"] = "token"
    selection_policy: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1)
    capacity_factor: float | None = Field(default=None, gt=0)
    routing_noise: str | None = None
    metadata_source: str = Field(min_length=1)
    details: JsonObject = Field(default_factory=dict)


class TopologyInspection(ContractModel):
    """Evidence for a bounded static topology classification.

    This is config metadata evidence only. It cannot authorize model code, prove that a backend can
    load the snapshot, or claim inference/training/hardware support.
    """

    status: Literal[
        "not_checked",
        "no_recognized_moe_evidence",
        "detected",
        "incomplete",
        "unsupported_family",
    ] = "not_checked"
    method: Literal["not_checked", "static_config_v1"] = "not_checked"
    family: str | None = None
    config_file: str | None = None
    config_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    evidence_paths: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evidence_level: Literal["not_checked", "static_metadata_only"] = "not_checked"
    runtime_capability: Literal["unverified"] = "unverified"

    @field_validator("config_file")
    @classmethod
    def _portable_config_file(cls, value: str | None) -> str | None:
        return _validate_descriptor_path(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_inspection(self) -> TopologyInspection:
        if self.evidence_paths != sorted(set(self.evidence_paths)):
            raise ValueError("topology evidence_paths must be sorted and unique")
        if self.warnings != sorted(set(self.warnings)):
            raise ValueError("topology warnings must be sorted and unique")
        if self.method == "not_checked":
            if (
                self.status != "not_checked"
                or any(
                    (
                        self.family,
                        self.config_file,
                        self.config_sha256,
                        self.evidence_paths,
                        self.warnings,
                    )
                )
                or self.evidence_level != "not_checked"
            ):
                raise ValueError("not-checked topology inspection cannot carry static evidence")
            return self
        if self.status == "not_checked":
            raise ValueError("static topology inspection requires an explicit result status")
        if self.evidence_level != "static_metadata_only":
            raise ValueError("static topology inspection must be labeled static_metadata_only")
        if self.config_file is None or self.config_sha256 is None:
            raise ValueError("static topology inspection requires a hash-pinned config file")
        if self.status in {"detected", "incomplete", "unsupported_family"} and not self.family:
            raise ValueError(f"{self.status} topology inspection requires a model family")
        if self.status == "detected" and not self.evidence_paths:
            raise ValueError("detected topology requires config evidence paths")
        return self


class ExpertGroup(ContractModel):
    """One routed-expert layout repeated at each listed layer.

    expert_count is the total logical expert identities per listed layer. routed_expert_count and
    always-active shared_expert_count partition that total. experts_per_token counts only routed
    experts selected per token; neither it nor any other field here is a parameter count.
    """

    group_id: str = Field(pattern=_ID)
    layer_namespace: str = Field(default="decoder", pattern=_ID)
    component_path: str | None = Field(default=None, min_length=1)
    layer_indices: list[int] = Field(default_factory=list)
    expert_count: int = Field(ge=1)
    routed_expert_count: int | None = Field(default=None, ge=1)
    experts_per_token: int | None = Field(default=None, ge=1)
    shared_expert_count: int | None = Field(default=None, ge=0)
    heterogeneous: bool = False
    expert_identity_scheme: str | None = None
    expert_registry_ref: Ref | None = None
    metadata_sources: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_expert_counts(cls, value: Any) -> Any:
        """Accept pre-Phase-8 expert groups and normalize their implicit routed partition."""

        if not isinstance(value, Mapping):
            return value
        migrated = dict(value)
        shared = migrated.get("shared_expert_count")
        if shared is None:
            shared = 0
            migrated["shared_expert_count"] = shared
        if migrated.get("routed_expert_count") is None:
            total = migrated.get("expert_count")
            if (
                isinstance(total, int)
                and not isinstance(total, bool)
                and isinstance(shared, int)
                and not isinstance(shared, bool)
            ):
                migrated["routed_expert_count"] = total - shared
        return migrated

    @model_validator(mode="after")
    def _validate_expert_counts(self) -> ExpertGroup:
        if self.routed_expert_count is None or self.shared_expert_count is None:
            raise ValueError("expert groups require a routed/shared expert partition")
        if self.expert_count != self.routed_expert_count + self.shared_expert_count:
            raise ValueError("expert_count must equal routed plus shared expert counts")
        if self.experts_per_token is not None and self.experts_per_token > self.routed_expert_count:
            raise ValueError("experts_per_token cannot exceed routed_expert_count")
        if self.layer_indices != sorted(set(self.layer_indices)):
            raise ValueError("layer_indices must be sorted and unique")
        if self.metadata_sources != sorted(set(self.metadata_sources)):
            raise ValueError("expert metadata_sources must be sorted and unique")
        return self


class ExpertTopologyCounts(ContractModel):
    """Derived structural counts across one full model pass for one token.

    The unit is expert instances, not parameter coordinates. These values therefore never substitute
    for N_logical/N_active in ParameterAccountingReport.
    """

    unit: Literal["expert_instances"] = "expert_instances"
    moe_layer_count: int = Field(ge=1)
    routed_expert_instances: int = Field(ge=1)
    shared_expert_instances: int = Field(ge=0)
    logical_expert_instances: int = Field(ge=1)
    active_routed_expert_instances_per_token: int = Field(ge=1)
    active_shared_expert_instances_per_token: int = Field(ge=0)
    active_expert_instances_per_token: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_totals(self) -> ExpertTopologyCounts:
        if self.logical_expert_instances != (
            self.routed_expert_instances + self.shared_expert_instances
        ):
            raise ValueError("logical expert instances must equal routed plus shared instances")
        if self.active_expert_instances_per_token != (
            self.active_routed_expert_instances_per_token
            + self.active_shared_expert_instances_per_token
        ):
            raise ValueError(
                "active expert instances must equal active routed plus shared instances"
            )
        if self.active_routed_expert_instances_per_token > self.routed_expert_instances:
            raise ValueError(
                "active routed expert instances cannot exceed logical routed instances"
            )
        if self.active_shared_expert_instances_per_token > self.shared_expert_instances:
            raise ValueError(
                "active shared expert instances cannot exceed logical shared instances"
            )
        return self


class ModelTopology(ContractModel):
    execution_kind: ModelExecutionKind = ModelExecutionKind.unknown
    semantic_routing: SemanticRouting | None = None
    expert_groups: list[ExpertGroup] = Field(default_factory=list)
    expert_counts: ExpertTopologyCounts | None = None
    inspection: TopologyInspection = Field(default_factory=TopologyInspection)
    # Placement/prefetch/residency decisions belong to the RunPlan physical-execution layer.
    physical_scheduler_owner: Literal["run_plan"] = "run_plan"

    @model_validator(mode="after")
    def _validate_topology(self) -> ModelTopology:
        group_ids = [item.group_id for item in self.expert_groups]
        if group_ids != sorted(group_ids) or len(group_ids) != len(set(group_ids)):
            raise ValueError("expert_groups must be sorted by unique group_id")
        if self.execution_kind in {ModelExecutionKind.dense, ModelExecutionKind.unknown} and (
            self.semantic_routing is not None
            or self.expert_groups
            or self.expert_counts is not None
        ):
            raise ValueError("dense/unknown topology cannot declare expert routing or counts")
        if self.semantic_routing is not None and self.semantic_routing.top_k is not None:
            if any(
                group.experts_per_token != self.semantic_routing.top_k
                for group in self.expert_groups
            ):
                raise ValueError("global router top_k must match every expert group")
        if self.inspection.status == "detected":
            if self.execution_kind not in {
                ModelExecutionKind.sparse,
                ModelExecutionKind.mixture_of_experts,
                ModelExecutionKind.conditional,
                ModelExecutionKind.hybrid,
            }:
                raise ValueError("detected expert topology requires an expert-bearing execution kind")
            if (
                self.semantic_routing is None
                or not self.expert_groups
                or self.expert_counts is None
                or any(group.component_path is None for group in self.expert_groups)
            ):
                raise ValueError(
                    "detected MoE topology requires routing, component-scoped groups, and counts"
                )
        elif (
            self.inspection.method == "static_config_v1"
            and self.execution_kind != ModelExecutionKind.unknown
        ):
            raise ValueError("non-detected static inspection must leave execution_kind unknown")
        if self.expert_counts is not None:
            if not self.expert_groups or any(
                not group.layer_indices or group.experts_per_token is None
                for group in self.expert_groups
            ):
                raise ValueError("expert counts require complete layer and top-k group structure")
            layers = {
                (group.layer_namespace, layer)
                for group in self.expert_groups
                for layer in group.layer_indices
            }
            routed = sum(
                len(group.layer_indices) * int(group.routed_expert_count or 0)
                for group in self.expert_groups
            )
            shared = sum(
                len(group.layer_indices) * int(group.shared_expert_count or 0)
                for group in self.expert_groups
            )
            logical = sum(
                len(group.layer_indices) * group.expert_count for group in self.expert_groups
            )
            active_routed = sum(
                len(group.layer_indices) * int(group.experts_per_token or 0)
                for group in self.expert_groups
            )
            active_shared = shared
            expected = (
                len(layers),
                routed,
                shared,
                logical,
                active_routed,
                active_shared,
                active_routed + active_shared,
            )
            actual = (
                self.expert_counts.moe_layer_count,
                self.expert_counts.routed_expert_instances,
                self.expert_counts.shared_expert_instances,
                self.expert_counts.logical_expert_instances,
                self.expert_counts.active_routed_expert_instances_per_token,
                self.expert_counts.active_shared_expert_instances_per_token,
                self.expert_counts.active_expert_instances_per_token,
            )
            if actual != expected:
                raise ValueError("expert topology counts do not match the declared expert groups")
        return self


class TrustRequirement(ContractModel):
    """Static trust findings only. This descriptor can never authorize custom-code execution."""

    trust_remote_code: Literal[False] = False
    custom_code_required: bool = False
    approval_required: bool = False
    isolated_execution_required: bool = False
    custom_code_files: list[str] = Field(default_factory=list)
    detected_auto_map: JsonObject = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @field_validator("custom_code_files")
    @classmethod
    def _portable_code_files(cls, values: list[str]) -> list[str]:
        normalized = [_validate_descriptor_path(value) for value in values]
        if normalized != sorted(set(normalized)):
            raise ValueError("custom_code_files must be sorted and unique")
        return normalized

    @model_validator(mode="after")
    def _fail_closed_custom_code(self) -> TrustRequirement:
        if self.custom_code_required and not (
            self.approval_required and self.isolated_execution_required
        ):
            raise ValueError("custom code requires approval and isolated execution")
        if not self.custom_code_required and (
            self.approval_required or self.isolated_execution_required or self.custom_code_files
        ):
            raise ValueError("custom-code controls require custom_code_required")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("trust notes must be sorted and unique")
        return self


class DescriptorVerification(ContractModel):
    """Independent evidence axes. Integrity never implies compatibility or hardware support."""

    metadata: VerificationOutcome = VerificationOutcome.not_checked
    integrity: VerificationOutcome = VerificationOutcome.not_checked
    license: VerificationOutcome = VerificationOutcome.not_checked
    custom_code_policy: VerificationOutcome = VerificationOutcome.not_checked
    inspected_at: str | None = None
    inspector: str | None = None
    evidence_refs: list[Ref] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_evidence_lists(self) -> DescriptorVerification:
        evidence_ids = [item.id for item in self.evidence_refs]
        if evidence_ids != sorted(set(evidence_ids)):
            raise ValueError("verification evidence_refs must be sorted and unique")
        if self.warnings != sorted(set(self.warnings)):
            raise ValueError("verification warnings must be sorted and unique")
        return self


class DimensionEvidence(ContractModel):
    value: int = Field(ge=0)
    source: str = Field(min_length=1)
    evidence: EvidenceKind


class EmbeddingVocabulary(ContractModel):
    declared_vocab_size: DimensionEvidence | None = None
    input_embedding_rows: DimensionEvidence | None = None
    output_head_rows: DimensionEvidence | None = None
    tied_embeddings: bool | None = None

    @model_validator(mode="after")
    def _validate_tied_rows(self) -> EmbeddingVocabulary:
        if (
            self.tied_embeddings is True
            and self.input_embedding_rows is not None
            and self.output_head_rows is not None
            and self.input_embedding_rows.value != self.output_head_rows.value
        ):
            raise ValueError("tied embeddings require matching input and output row counts")
        return self


class BackendCompatibilityEntry(ContractModel):
    backend_ref: Ref
    environment_ref: Ref | None = None
    status: Literal["compatible", "incompatible", "unverified"] = "unverified"
    capability_report_ref: Ref | None = None
    reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_support_evidence(self) -> BackendCompatibilityEntry:
        if self.reasons != sorted(set(self.reasons)):
            raise ValueError("backend compatibility reasons must be sorted and unique")
        if self.status == "compatible" and (
            self.environment_ref is None or self.capability_report_ref is None
        ):
            raise ValueError("compatible backend entries require environment and capability evidence")
        if self.status == "incompatible" and not self.reasons:
            raise ValueError("incompatible backend entries require reasons")
        return self


class CompatibilityCheck(ContractModel):
    check: str = Field(pattern=_ID)
    outcome: VerificationOutcome
    evidence: str | None = None
    message: str = ""
    remediation: str | None = None


class ModelTokenizerCompatibility(ContractModel):
    model_ref: Ref
    tokenizer_ref: Ref
    status: CompatibilityStatus
    checks: list[CompatibilityCheck] = Field(default_factory=list)
    required_embedding_rows: int | None = Field(default=None, ge=0)
    resize_input_embeddings: bool = False
    resize_output_head: bool = False
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_compatibility_evidence(self) -> ModelTokenizerCompatibility:
        check_ids = [item.check for item in self.checks]
        if len(check_ids) != len(set(check_ids)):
            raise ValueError("compatibility checks must have unique ids")
        if self.warnings != sorted(set(self.warnings)):
            raise ValueError("compatibility warnings must be sorted and unique")
        outcomes = {item.outcome for item in self.checks}
        if self.status == CompatibilityStatus.compatible and (
            not self.checks or outcomes != {VerificationOutcome.passed}
        ):
            raise ValueError("compatible status requires one or more passed checks and no gaps")
        if self.status == CompatibilityStatus.resize_required and not (
            self.required_embedding_rows is not None
            and (self.resize_input_embeddings or self.resize_output_head)
            and VerificationOutcome.failed in outcomes
        ):
            raise ValueError("resize_required needs failed size evidence and an explicit resize")
        if self.status == CompatibilityStatus.incompatible and VerificationOutcome.failed not in outcomes:
            raise ValueError("incompatible status requires a failed check")
        if self.status == CompatibilityStatus.unverified and VerificationOutcome.not_checked not in outcomes:
            raise ValueError("unverified status requires a not_checked evidence gap")
        return self


class ModelDescriptor(ContractModel):
    """Static identity, representation, integrity, and compatibility surface for one model snapshot.

    The descriptor is safe to build in the torch-free control plane. It does not claim that the model
    can load, train, fit a device, or execute custom code.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    model_id: str = Field(pattern=_ID)
    source: DescriptorSource
    artifact_role: Literal[
        "base", "adapter", "merged", "checkpoint", "quantized", "converted", "other", "unknown"
    ] = "unknown"
    architectures: list[str] = Field(default_factory=list)
    model_family: str | None = None
    task_classes: list[ModelTaskClass] = Field(
        default_factory=lambda: [ModelTaskClass.unknown], min_length=1
    )
    formats: list[ModelFormat] = Field(
        default_factory=lambda: [ModelFormat.unknown], min_length=1
    )
    parameters: ParameterRepresentation = Field(default_factory=ParameterRepresentation)
    topology: ModelTopology = Field(default_factory=ModelTopology)
    vocabulary: EmbeddingVocabulary = Field(default_factory=EmbeddingVocabulary)
    context_window: DimensionEvidence | None = None
    tokenizer_ref: Ref | None = None
    attention_type: ModelAttentionType = ModelAttentionType.unknown
    positional_encoding: PositionalEncoding = PositionalEncoding.unknown
    license: License | None = None
    trust: TrustRequirement = Field(default_factory=TrustRequirement)
    files: list[DescriptorFile] = Field(default_factory=list)
    inventory_complete: bool = False
    storage_size_bytes: int = Field(default=0, ge=0)
    inventory_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    backend_compatibility: list[BackendCompatibilityEntry] = Field(default_factory=list)
    verification: DescriptorVerification = Field(default_factory=DescriptorVerification)
    captured_at: str | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_model_inventory(self) -> ModelDescriptor:
        if self.architectures != sorted(set(self.architectures)):
            raise ValueError("architectures must be sorted and unique")
        task_values = [item.value for item in self.task_classes]
        if task_values != sorted(set(task_values)):
            raise ValueError("task_classes must be sorted and unique")
        format_values = [item.value for item in self.formats]
        if format_values != sorted(set(format_values)):
            raise ValueError("formats must be sorted and unique")
        paths = [item.path for item in self.files]
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise ValueError("model file inventory must be sorted by unique path")
        if self.storage_size_bytes != sum(item.size_bytes for item in self.files):
            raise ValueError("storage_size_bytes must equal the recorded file sizes")
        if self.source.snapshot_sha256 is not None and (
            not self.inventory_complete
            or not self.files
            or any(item.hash_status != "verified" for item in self.files)
        ):
            raise ValueError("snapshot_sha256 requires a complete, fully hashed inventory")
        component_formats = {item.format for item in self.parameters.components}
        if not component_formats.issubset(set(self.formats)):
            raise ValueError("formats must include every parameter component format")
        backend_keys = [
            (item.backend_ref.id, item.environment_ref.id if item.environment_ref else "")
            for item in self.backend_compatibility
        ]
        if backend_keys != sorted(set(backend_keys)):
            raise ValueError("backend_compatibility must be sorted and unique")
        inventory_paths = set(paths)
        component_refs = {
            file_ref
            for component in self.parameters.components
            for file_ref in component.file_refs
        }
        if not component_refs.issubset(inventory_paths):
            raise ValueError("parameter component file_refs must exist in the model inventory")
        if not set(self.trust.custom_code_files).issubset(inventory_paths):
            raise ValueError("custom_code_files must exist in the model inventory")
        if (
            self.parameters.kind != ModelExecutionKind.unknown
            and self.topology.execution_kind != ModelExecutionKind.unknown
            and self.parameters.kind != self.topology.execution_kind
        ) or (
            self.topology.inspection.status == "detected"
            and self.parameters.kind != self.topology.execution_kind
        ):
            raise ValueError("parameter representation kind must match topology execution_kind")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("model notes must be sorted and unique")
        return self


class SpecialToken(ContractModel):
    role: str = Field(min_length=1)
    content: str
    token_id: int | None = Field(default=None, ge=0)
    added: bool = False


class TokenizerDescriptor(ContractModel):
    """Static tokenizer identity and structure. Exact encode/decode behavior needs a later functional
    probe in an isolated capability environment; inspection alone does not claim it."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    tokenizer_id: str = Field(pattern=_ID)
    source: DescriptorSource
    format: TokenizerFormat = TokenizerFormat.unknown
    implementation_class: str | None = None
    base_vocabulary_size: int | None = Field(default=None, ge=0)
    added_token_count: int | None = Field(default=None, ge=0)
    effective_vocabulary_size: int | None = Field(default=None, ge=0)
    max_token_id: int | None = Field(default=None, ge=0)
    model_max_length: DimensionEvidence | None = None
    special_tokens: list[SpecialToken] = Field(default_factory=list)
    chat_template: str | list[JsonObject] | None = None
    chat_template_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    normalization: JsonObject | None = None
    pre_tokenization: JsonObject | None = None
    model_compatibility: list[ModelTokenizerCompatibility] = Field(default_factory=list)
    trust: TrustRequirement = Field(default_factory=TrustRequirement)
    files: list[DescriptorFile] = Field(default_factory=list)
    inventory_complete: bool = False
    storage_size_bytes: int = Field(default=0, ge=0)
    inventory_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    verification: DescriptorVerification = Field(default_factory=DescriptorVerification)
    captured_at: str | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_tokenizer_inventory(self) -> TokenizerDescriptor:
        paths = [item.path for item in self.files]
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise ValueError("tokenizer file inventory must be sorted by unique path")
        if self.storage_size_bytes != sum(item.size_bytes for item in self.files):
            raise ValueError("storage_size_bytes must equal the recorded file sizes")
        if self.source.snapshot_sha256 is not None and (
            not self.inventory_complete
            or not self.files
            or any(item.hash_status != "verified" for item in self.files)
        ):
            raise ValueError("snapshot_sha256 requires a complete, fully hashed inventory")
        token_keys = [(item.role, item.content, item.token_id) for item in self.special_tokens]
        if len(token_keys) != len(set(token_keys)) or token_keys != sorted(
            token_keys,
            key=lambda item: (item[0], item[1], item[2] if item[2] is not None else -1),
        ):
            raise ValueError("special_tokens must be deterministically sorted")
        compatibility_keys = [
            (item.model_ref.id, item.tokenizer_ref.id) for item in self.model_compatibility
        ]
        if compatibility_keys != sorted(set(compatibility_keys)):
            raise ValueError("model_compatibility must be sorted and unique")
        if not set(self.trust.custom_code_files).issubset(set(paths)):
            raise ValueError("custom_code_files must exist in the tokenizer inventory")
        if (
            self.base_vocabulary_size is not None
            and self.effective_vocabulary_size is not None
            and self.effective_vocabulary_size < self.base_vocabulary_size
        ):
            raise ValueError("effective_vocabulary_size cannot be below base_vocabulary_size")
        if self.effective_vocabulary_size is not None and self.max_token_id is not None:
            if self.max_token_id >= self.effective_vocabulary_size:
                raise ValueError("max_token_id must be below effective_vocabulary_size")
        if (self.chat_template is None) != (self.chat_template_sha256 is None):
            raise ValueError("chat_template and chat_template_sha256 must be set together")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("tokenizer notes must be sorted and unique")
        return self


# --------------------------------------------------------------------------------------------------
# TrainingObjective / ObjectiveCompatibilityReport - objective semantics, independent of a backend.
# --------------------------------------------------------------------------------------------------
class ObjectiveDatasetField(ContractModel):
    name: str = Field(pattern=_ID)
    field_type: str | None = None
    semantic_role: str = Field(min_length=1)


class ObjectiveDatasetVariant(ContractModel):
    """One accepted dataset shape. ``planned`` means the shape is specified but CorpusStudio does
    not yet ship a matching built-in schema; registry presence never turns that into support."""

    schema_id: str = Field(pattern=_ID)
    availability: ObjectiveDatasetAvailability
    schema_version: str | None = None
    dataset_format: str | None = None
    required_fields: list[ObjectiveDatasetField] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_fields(self) -> ObjectiveDatasetVariant:
        names = [item.name for item in self.required_fields]
        if names != sorted(names) or len(names) != len(set(names)):
            raise ValueError("objective dataset fields must be sorted by unique name")
        return self


class ObjectiveDatasetInput(ContractModel):
    role: Literal["train", "validation", "teacher", "preference", "evaluation"]
    variants: list[ObjectiveDatasetVariant] = Field(min_length=1)
    row_validation_required: bool = True
    split_isolation_required: bool = True
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_variants(self) -> ObjectiveDatasetInput:
        keys = [(item.schema_id, item.schema_version or "") for item in self.variants]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise ValueError("objective dataset variants must be sorted and unique")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("objective dataset notes must be sorted and unique")
        return self


class ObjectiveLabelConstruction(ContractModel):
    label_id: str = Field(pattern=_ID)
    kind: ObjectiveLabelKind
    source_fields: list[str] = Field(default_factory=list)
    construction: str = Field(min_length=1)
    ignore_index: int | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_label(self) -> ObjectiveLabelConstruction:
        if self.source_fields != sorted(set(self.source_fields)):
            raise ValueError("label source_fields must be sorted and unique")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("label notes must be sorted and unique")
        return self


class ObjectiveLossMask(ContractModel):
    mask_id: str = Field(pattern=_ID)
    kind: ObjectiveLossMaskKind
    source_fields: list[str] = Field(default_factory=list)
    include_padding: bool = False
    include_special_tokens: bool = False
    empty_mask_action: Literal["reject", "skip", "zero_loss", "not_applicable"] = "reject"
    construction: str = Field(min_length=1)

    @field_validator("source_fields")
    @classmethod
    def _sorted_mask_fields(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("loss-mask source_fields must be sorted and unique")
        return values


class ObjectiveLossComponent(ContractModel):
    component_id: str = Field(pattern=_ID)
    kind: ObjectiveLossComponentKind
    construction: str = Field(min_length=1)
    label_ref: str | None = Field(default=None, pattern=_ID)
    mask_ref: str | None = Field(default=None, pattern=_ID)
    default_weight: float | None = Field(default=None, ge=0)
    reduction: Literal["mean", "sum", "token_mean", "pair_mean", "none"] = "mean"


class ObjectiveModelRequirement(ContractModel):
    task_classes: list[ModelTaskClass] = Field(min_length=1)
    execution_kinds: list[ModelExecutionKind] = Field(min_length=1)
    requires_tokenizer: bool = True
    requires_output_head: bool = True
    requires_reference_model: bool = False
    requires_reward_head: bool = False
    requires_multimodal_projector: bool = False
    custom_code_policy: Literal["forbid", "isolated_approval", "backend_defined"] = (
        "isolated_approval"
    )

    @model_validator(mode="after")
    def _validate_model_requirements(self) -> ObjectiveModelRequirement:
        task_values = [item.value for item in self.task_classes]
        if task_values != sorted(set(task_values)):
            raise ValueError("objective model task_classes must be sorted and unique")
        execution_values = [item.value for item in self.execution_kinds]
        if execution_values != sorted(set(execution_values)):
            raise ValueError("objective model execution_kinds must be sorted and unique")
        if ModelExecutionKind.unknown in self.execution_kinds:
            raise ValueError("unknown is an evidence gap, not an accepted execution kind")
        return self


class ObjectiveUpdatePolicy(ContractModel):
    """What may change, separate from where those components are physically resident.

    This is the MoE-safe semantic update policy. Placement, prefetch, and device scheduling remain
    separate RunPlan physical-execution responsibilities.
    """

    scopes: list[ObjectiveUpdateScope] = Field(min_length=1)
    selection_mode: ObjectiveSelectionMode
    stable_expert_identity: Literal["not_required", "when_expert_scoped", "required"]
    exposure_tracking: ObjectiveExposureTracking
    optimizer_clock: ObjectiveOptimizerClock
    update_window_definition: str = Field(min_length=1)
    starvation_gate_required_when_expert_scoped: bool = False
    routing_collapse_gate_required_when_routed: bool = False
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_sparse_update_policy(self) -> ObjectiveUpdatePolicy:
        values = [item.value for item in self.scopes]
        if values != sorted(set(values)):
            raise ValueError("objective update scopes must be sorted and unique")
        scopes = set(self.scopes)
        expert_scopes = {ObjectiveUpdateScope.selected_experts, ObjectiveUpdateScope.all_experts}
        if self.selection_mode == ObjectiveSelectionMode.none:
            if scopes != {ObjectiveUpdateScope.none}:
                raise ValueError("selection_mode none requires the none update scope")
        else:
            if ObjectiveUpdateScope.none in scopes:
                raise ValueError("none cannot be combined with trainable update scopes")
            if self.selection_mode == ObjectiveSelectionMode.adapter_only and scopes != {
                ObjectiveUpdateScope.adapters
            }:
                raise ValueError("adapter_only requires exactly the adapters scope")
            if self.selection_mode == ObjectiveSelectionMode.router_only and scopes != {
                ObjectiveUpdateScope.router
            }:
                raise ValueError("router_only requires exactly the router scope")
            if self.selection_mode in {
                ObjectiveSelectionMode.selected_experts,
                ObjectiveSelectionMode.routed_experts,
            } and scopes != {ObjectiveUpdateScope.selected_experts}:
                raise ValueError("expert selection requires exactly the selected_experts scope")
            if self.selection_mode == ObjectiveSelectionMode.task_head_only and (
                ObjectiveUpdateScope.task_head not in scopes
                or not scopes.issubset(
                    {ObjectiveUpdateScope.task_head, ObjectiveUpdateScope.projector}
                )
            ):
                raise ValueError("task_head_only allows only task_head and optional projector scopes")
            if (
                self.selection_mode == ObjectiveSelectionMode.all
                and ObjectiveUpdateScope.all_parameters in scopes
                and scopes != {ObjectiveUpdateScope.all_parameters}
            ):
                raise ValueError("all_parameters cannot be combined with narrower update scopes")
        if scopes.intersection(expert_scopes):
            if self.stable_expert_identity == "not_required":
                raise ValueError("expert-scoped updates require stable expert identity")
            if self.exposure_tracking not in {
                ObjectiveExposureTracking.per_expert,
                ObjectiveExposureTracking.router_and_expert,
            }:
                raise ValueError("expert-scoped updates require per-expert exposure tracking")
            if self.optimizer_clock != ObjectiveOptimizerClock.per_expert:
                raise ValueError("expert-scoped updates require per-expert optimizer clocks")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("objective update notes must be sorted and unique")
        return self


class ObjectiveBackendRequirement(ContractModel):
    """Semantic backend requirements. Backend IDs never belong in an objective definition.

    A backend may match any listed loss, adaptation, and quantization mode; every listed objective
    capability token is required. Static matches remain declarations until a capability report proves
    the same objective tokens on the selected environment.
    """

    task_type: TaskType | None = None
    loss_impls: list[LossImpl] = Field(default_factory=list)
    adaptation_methods: list[AdapterMethod] = Field(default_factory=list)
    quantization_modes: list[QuantizationMode] = Field(default_factory=list)
    objective_capabilities: list[ObjectiveCapability] = Field(default_factory=list)
    functional_probe_required: bool = True
    hardware_verification_required: bool = True

    @model_validator(mode="after")
    def _validate_backend_requirements(self) -> ObjectiveBackendRequirement:
        for field_name in ("loss_impls", "adaptation_methods", "quantization_modes"):
            items = getattr(self, field_name)
            values = [item.value for item in items]
            if values != sorted(set(values)):
                raise ValueError(f"{field_name} must be sorted and unique")
        if self.objective_capabilities != sorted(set(self.objective_capabilities)):
            raise ValueError("objective_capabilities must be sorted and unique")
        return self


class ObjectiveArtifactExpectation(ContractModel):
    kind: ObjectiveArtifactKind
    required: bool = True
    component_scoped: bool = False
    condition: str | None = None
    description: str = Field(min_length=1)


class ObjectiveResumeSemantics(ContractModel):
    mode: ObjectiveResumeMode
    required_state: list[str] = Field(default_factory=list)
    component_scoped_resume: bool = False
    non_exact_resume_creates_lineage: bool = True
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_resume(self) -> ObjectiveResumeSemantics:
        if self.required_state != sorted(set(self.required_state)):
            raise ValueError("resume required_state must be sorted and unique")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("resume notes must be sorted and unique")
        if self.mode == ObjectiveResumeMode.not_applicable and self.required_state:
            raise ValueError("not-applicable resume cannot require state")
        return self


class ObjectiveEvaluationRequirements(ContractModel):
    before_run: bool = False
    during_run: bool = False
    after_run: bool = True
    holdout_required: bool = True
    gate_required: bool = True
    metrics: list[str] = Field(default_factory=list)
    expert_system_metrics: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_evaluation(self) -> ObjectiveEvaluationRequirements:
        if self.metrics != sorted(set(self.metrics)):
            raise ValueError("evaluation metrics must be sorted and unique")
        if self.expert_system_metrics != sorted(set(self.expert_system_metrics)):
            raise ValueError("expert-system metrics must be sorted and unique")
        return self


class ObjectiveHardwareImplications(ContractModel):
    compute: Literal["none", "low", "medium", "high", "unknown"] = "unknown"
    device_memory: Literal["none", "low", "medium", "high", "unknown"] = "unknown"
    host_memory: Literal["none", "low", "medium", "high", "unknown"] = "unknown"
    storage_io: Literal["none", "low", "medium", "high", "unknown"] = "unknown"
    communication: Literal["none", "low", "medium", "high", "unknown"] = "unknown"
    # Only a measured run may prove fit; an objective definition never makes that claim.
    fit_claim: Literal["none"] = "none"
    implications: list[str] = Field(default_factory=list)

    @field_validator("implications")
    @classmethod
    def _sorted_implications(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("hardware implications must be sorted and unique")
        return values


class ObjectiveVerification(ContractModel):
    definition: ObjectiveVerificationStatus = ObjectiveVerificationStatus.declared
    implementation: ObjectiveVerificationStatus = ObjectiveVerificationStatus.not_verified
    hardware: ObjectiveVerificationStatus = ObjectiveVerificationStatus.not_verified
    evidence_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_verification(self) -> ObjectiveVerification:
        if self.evidence_refs != sorted(set(self.evidence_refs)):
            raise ValueError("objective verification evidence_refs must be sorted and unique")
        proven = {
            ObjectiveVerificationStatus.functional_verified,
            ObjectiveVerificationStatus.hardware_verified,
        }
        if (self.implementation in proven or self.hardware in proven) and not self.evidence_refs:
            raise ValueError("verified objective claims require evidence_refs")
        definition_proven = {
            ObjectiveVerificationStatus.contract_validated,
            ObjectiveVerificationStatus.functional_verified,
            ObjectiveVerificationStatus.hardware_verified,
        }
        implementation_proven = {
            ObjectiveVerificationStatus.functional_verified,
            ObjectiveVerificationStatus.hardware_verified,
        }
        if self.implementation in implementation_proven and self.definition not in definition_proven:
            raise ValueError("functional implementation proof requires a validated definition")
        if (
            self.hardware == ObjectiveVerificationStatus.hardware_verified
            and self.implementation not in implementation_proven
        ):
            raise ValueError("hardware proof requires functionally verified implementation")
        return self


class TrainingObjective(ContractModel):
    """A versioned semantic objective, deliberately independent from trainer implementation.

    The objective hash seals the canonical definition. Registry helpers verify it; deserializing an
    arbitrary contract alone does not imply that its hash or execution claims are trusted.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    objective_id: str = Field(pattern=_ID)
    objective_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    objective_hash: str = Field(pattern=SHA256_PATTERN)
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    kind: ObjectiveKind
    execution_kind: ObjectiveExecutionKind
    coarse_task_type: TaskType | None = None
    dataset_inputs: list[ObjectiveDatasetInput] = Field(default_factory=list)
    labels: list[ObjectiveLabelConstruction] = Field(default_factory=list)
    loss_masks: list[ObjectiveLossMask] = Field(default_factory=list)
    loss_components: list[ObjectiveLossComponent] = Field(default_factory=list)
    model_requirement: ObjectiveModelRequirement
    adaptation_methods: list[AdapterMethod] = Field(default_factory=list)
    update_policy: ObjectiveUpdatePolicy
    backend_requirement: ObjectiveBackendRequirement
    expected_artifacts: list[ObjectiveArtifactExpectation] = Field(default_factory=list)
    resume: ObjectiveResumeSemantics
    evaluation: ObjectiveEvaluationRequirements
    hardware: ObjectiveHardwareImplications
    limitations: list[str] = Field(default_factory=list)
    verification: ObjectiveVerification = Field(default_factory=ObjectiveVerification)

    @model_validator(mode="after")
    def _validate_objective(self) -> TrainingObjective:
        input_roles = [item.role for item in self.dataset_inputs]
        if input_roles != sorted(input_roles) or len(input_roles) != len(set(input_roles)):
            raise ValueError("dataset_inputs must be sorted by unique role")
        for field_name, id_attr in (
            ("labels", "label_id"),
            ("loss_masks", "mask_id"),
            ("loss_components", "component_id"),
        ):
            items = getattr(self, field_name)
            ids = [getattr(item, id_attr) for item in items]
            if ids != sorted(ids) or len(ids) != len(set(ids)):
                raise ValueError(f"{field_name} must be sorted by unique id")
        label_ids = {item.label_id for item in self.labels}
        mask_ids = {item.mask_id for item in self.loss_masks}
        for component in self.loss_components:
            if component.label_ref is not None and component.label_ref not in label_ids:
                raise ValueError("loss component references an unknown label")
            if component.mask_ref is not None and component.mask_ref not in mask_ids:
                raise ValueError("loss component references an unknown mask")
        adaptation_values = [item.value for item in self.adaptation_methods]
        if adaptation_values != sorted(set(adaptation_values)):
            raise ValueError("adaptation_methods must be sorted and unique")
        artifact_values = [item.kind.value for item in self.expected_artifacts]
        if artifact_values != sorted(set(artifact_values)):
            raise ValueError("expected_artifacts must be sorted by unique kind")
        if self.limitations != sorted(set(self.limitations)):
            raise ValueError("objective limitations must be sorted and unique")
        if self.execution_kind == ObjectiveExecutionKind.training:
            if not self.loss_components or not self.labels:
                raise ValueError("training objectives require label and loss construction")
            if self.update_policy.selection_mode == ObjectiveSelectionMode.none:
                raise ValueError("training objectives require a trainable update policy")
        elif self.update_policy.selection_mode != ObjectiveSelectionMode.none:
            raise ValueError("non-training objectives cannot declare trainable updates")
        return self


class ObjectiveCompatibilityAxis(ContractModel):
    status: ObjectiveCompatibilityStatus
    reasons: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_axis(self) -> ObjectiveCompatibilityAxis:
        if self.reasons != sorted(set(self.reasons)):
            raise ValueError("compatibility reasons must be sorted and unique")
        if self.evidence != sorted(set(self.evidence)):
            raise ValueError("compatibility evidence must be sorted and unique")
        if self.status == ObjectiveCompatibilityStatus.incompatible and not self.reasons:
            raise ValueError("incompatible axes require reasons")
        if self.status in {
            ObjectiveCompatibilityStatus.declared_compatible,
            ObjectiveCompatibilityStatus.verified_compatible,
        } and not self.evidence:
            raise ValueError("compatible axes require evidence")
        return self


class ObjectiveCompatibilityReport(ContractModel):
    """Independent compatibility axes. A static backend declaration can earn only
    ``declared_compatible``; a matching functional capability report is required for verified
    compatibility."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    objective_ref: Ref
    objective_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    dataset_schema_id: str | None = None
    dataset_schema_version: str | None = None
    model_id: str | None = None
    backend_id: str | None = None
    capability_environment_ref: Ref | None = None
    dataset: ObjectiveCompatibilityAxis
    model: ObjectiveCompatibilityAxis
    backend: ObjectiveCompatibilityAxis
    overall_status: ObjectiveCompatibilityStatus
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_overall(self) -> ObjectiveCompatibilityReport:
        statuses = {self.dataset.status, self.model.status, self.backend.status}
        if statuses == {ObjectiveCompatibilityStatus.not_applicable}:
            expected = ObjectiveCompatibilityStatus.not_applicable
        elif ObjectiveCompatibilityStatus.incompatible in statuses:
            expected = ObjectiveCompatibilityStatus.incompatible
        elif ObjectiveCompatibilityStatus.unverified in statuses:
            expected = ObjectiveCompatibilityStatus.unverified
        elif ObjectiveCompatibilityStatus.declared_compatible in statuses:
            expected = ObjectiveCompatibilityStatus.declared_compatible
        else:
            expected = ObjectiveCompatibilityStatus.verified_compatible
        if self.overall_status != expected:
            raise ValueError(f"overall_status must be {expected.value} for the axis statuses")
        if self.notes != sorted(set(self.notes)):
            raise ValueError("compatibility report notes must be sorted and unique")
        return self


# --------------------------------------------------------------------------------------------------
# EnvironmentProfile — the hashable host + software signature. Formalizes + extends environment.py.
# --------------------------------------------------------------------------------------------------
class EnvHost(ContractModel):
    os: OperatingSystem
    os_detail: str = ""
    # wddm / linux_dedicated / unified_memory — the most decisive field for spill-vs-OOM.
    memory_residency_model: MemoryResidencyModel = MemoryResidencyModel.unknown
    python_version: str = ""
    hostname_hash: str | None = None


class EnvCpu(ContractModel):
    model: str = ""
    physical_cores: int | None = Field(default=None, ge=0)
    logical_cores: int | None = Field(default=None, ge=0)
    instruction_sets: list[str] = Field(default_factory=list)


class EnvRam(ContractModel):
    total_bytes: int | None = Field(default=None, ge=0)
    available_bytes: int | None = Field(default=None, ge=0)


class GpuPcie(ContractModel):
    gen: int | None = Field(default=None, ge=1)
    width: int | None = None


class GpuDevice(ContractModel):
    """One accelerator. Grounded in environment.GpuInfo + gpu_probe.GpuMemory."""

    index: int = Field(ge=0)
    kind: DeviceKind
    name: str
    vram_total_bytes: int | None = Field(default=None, ge=0)
    vram_free_bytes: int | None = Field(default=None, ge=0)
    compute_capability: str | None = None
    # >=12 means Blackwell. Native-Windows/WDDM forces math; other platforms remain probe-gated.
    compute_capability_major: int | None = None
    supported_dtypes: list[PrecisionMode] = Field(default_factory=list)
    pcie: GpuPcie | None = None


class AcceleratorRuntime(ContractModel):
    kind: DeviceKind | None = None
    driver_version: str | None = None
    cuda_runtime_version: str | None = None
    cuda_driver_version: str | None = None
    rocm_version: str | None = None
    mps_available: bool | None = None
    nvidia_smi_available: bool = False


class EnvStorage(ContractModel):
    scratch_path: str | None = None
    free_bytes: int | None = Field(default=None, ge=0)
    kind: Literal["nvme", "ssd", "hdd", "network", "unknown"] = "unknown"


class EnvironmentProfile(ContractModel):
    """The full, hashable SIGNATURE of a host + software environment. Formalizes + greatly extends
    environment.probe_training_runtime (package versions + GpuInfo), gpu_probe.probe_gpu_memory, and
    provenance.RunProvenance. A RunManifest/RunPlan references a profile by ``environment_signature``
    so a result is always tied to the exact environment that produced it."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    environment_signature: str = Field(pattern=SHA256_PATTERN)
    captured_at: str | None = None
    engine_version: str = ""
    host: EnvHost
    cpu: EnvCpu | None = None
    ram: EnvRam | None = None
    gpus: list[GpuDevice] = Field(default_factory=list)
    accelerator_runtime: AcceleratorRuntime | None = None
    storage: EnvStorage | None = None
    packages: list[PackageLock] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------------
# StorageProfile — the storage topology + per-role path suitability. NEW (EnvStorage was a stub).
# --------------------------------------------------------------------------------------------------
class StorageDevice(ContractModel):
    """One characterized storage location, from a dependency-light, NON-destructive probe (mount +
    capacity + cheaply-discoverable device attributes). The heavy metrics the spec envisions —
    measured sequential/random throughput, SMART/NVMe endurance, temperature — are deliberately absent
    here: they require a bounded benchmark or a privileged SMART read (a later, consent-gated slice).
    Unknown fields stay ``None``/``unknown`` — an honest gap, never a guessed value."""

    mount_point: str = Field(min_length=1)
    filesystem: str = ""
    interface: StorageInterface = StorageInterface.unknown
    total_bytes: int | None = Field(default=None, ge=0)
    free_bytes: int | None = Field(default=None, ge=0)
    # Cheaply-discoverable flags (removable/rotational from GetDriveType / /sys/block); None = unknown.
    removable: bool | None = None
    rotational: bool | None = None
    # True when the mount point is inside a known cloud-sync client's folder (a sync client will
    # re-upload every checkpoint/offload write and thrash the disk).
    cloud_synced: bool | None = None
    # True when this is a Windows host drive seen from WSL through /mnt (drvfs/9p). Access crosses the
    # NTFS translation layer — slow for small-file-heavy roles (venv/repo) and for high I/O.
    wsl_host_drive: bool | None = None
    device_name: str | None = None
    notes: list[str] = Field(default_factory=list)


class StorageRoleAssessment(ContractModel):
    """The PER-ROLE verdict for a candidate path: can it play this role, and if not, WHY. The reasons
    are the safe-spill guardrail's human-readable justification (USB bridge / synced folder / free-space
    margin / inside the source repo / rotational disk)."""

    role: StorageRole
    path: str
    suitability: StorageSuitability
    device_mount_point: str | None = None
    interface: StorageInterface = StorageInterface.unknown
    free_bytes: int | None = Field(default=None, ge=0)
    required_free_bytes: int | None = Field(default=None, ge=0)
    reasons: list[str] = Field(default_factory=list)


class StorageProfile(ContractModel):
    """The host's storage topology + optional per-role path assessments — the input the run planner
    needs to assign offload/checkpoint/scratch paths SAFELY (§11/§20). Standalone (not folded into
    EnvironmentProfile) so it never perturbs the ``environment_signature``. NEW: the engine has no
    storage detection today (EnvStorage was a scratch_path/free_bytes/kind stub)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    captured_at: str | None = None
    devices: list[StorageDevice] = Field(default_factory=list)
    assessments: list[StorageRoleAssessment] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------------
# BackendManifest / CapabilityReport — static declaration vs measured host verdict.
# --------------------------------------------------------------------------------------------------
class DependencyRequirement(ContractModel):
    name: str
    specifier: str | None = None
    optional: bool = False
    reason: str | None = None


class DependencyConflict(ContractModel):
    packages: list[str] = Field(min_length=1)
    condition: str
    severity: Literal["block", "warn"] = "block"


class CheckpointSemantics(ContractModel):
    contains: list[
        Literal[
            "adapter_weights",
            "base_weights",
            "optimizer_state",
            "lr_scheduler",
            "rng_state",
            "trainer_state",
        ]
    ] = Field(default_factory=list)
    resumable: bool = False
    reload_verifiable: bool = False


class ExportCompatibilityEntry(ContractModel):
    format: ExportFormat
    serves_in: list[str] = Field(default_factory=list)


class KnownFailureMode(ContractModel):
    """Pre-declared hazards tagged with a taxonomy so the core can warn/refuse up front. The
    canonical example: fused attention deadlocks on sm_120."""

    taxonomy: FailureTaxonomy
    condition: str
    description: str = ""
    mitigation: str | None = None


class TelemetryHook(ContractModel):
    stage: StageMarker
    metrics: list[str] = Field(default_factory=list)


class BackendManifest(ContractModel):
    """A backend worker's STATIC self-declaration of everything it can do — the core reads this to
    decide which backend can even attempt a RunPlan, BEFORE dispatch. Mostly NEW; generalizes the
    inference model_backends.base.ModelBackend Protocol + training/compatibility into a declarable
    manifest for a TRAINING backend."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    backend_id: str = Field(min_length=1)
    display_name: str = ""
    backend_version: str
    trainer_target: TrainerTarget | None = None
    supported_os: list[OperatingSystem] = Field(min_length=1)
    supported_devices: list[DeviceKind] = Field(min_length=1)
    required_compute_capability: str | None = None
    model_families: list[str] = Field(default_factory=list)
    task_types: list[TaskType] = Field(min_length=1)
    precision_modes: list[PrecisionMode] = Field(default_factory=list)
    quantization_modes: list[QuantizationMode] = Field(default_factory=list)
    adapter_methods: list[AdapterMethod] = Field(default_factory=list)
    attention_impls: list[AttentionImpl] = Field(default_factory=list)
    attention_kernels: list[AttentionKernel] = Field(default_factory=list)
    loss_impls: list[LossImpl] = Field(default_factory=list)
    # Semantic objective capabilities (for example causal_lm_sft or adapter_qlora). This is still a
    # STATIC declaration; only the matching field in EffectiveCapabilities can prove it on a host.
    objective_capabilities: list[ObjectiveCapability] = Field(default_factory=list)
    checkpoint_impls: list[CheckpointImpl] = Field(default_factory=list)
    optimizers: list[Optimizer] = Field(default_factory=list)
    execution_contract_versions: list[str] = Field(default_factory=list)
    trainer_fields: list[str] = Field(default_factory=list)
    trainer_init_fields: list[str] = Field(default_factory=list)
    offload_strategies: list[OffloadStrategy] = Field(default_factory=list)
    placement_tiers: list[MemoryTier] = Field(default_factory=list)
    placement_modes: list[PlacementMode] = Field(default_factory=list)
    parallelism_kinds: list[ParallelismKind] = Field(default_factory=list)
    communication_backends: list[CommunicationBackend] = Field(default_factory=list)
    compile_modes: list[CompileMode] = Field(default_factory=list)
    export_formats: list[ExportFormat] = Field(default_factory=list)
    dependency_requirements: list[DependencyRequirement] = Field(default_factory=list)
    dependency_conflicts: list[DependencyConflict] = Field(default_factory=list)
    environment_lock_ref: Ref | None = None
    checkpoint_semantics: CheckpointSemantics | None = None
    export_compatibility: list[ExportCompatibilityEntry] = Field(default_factory=list)
    known_failure_modes: list[KnownFailureMode] = Field(default_factory=list)
    capability_probes: list[str] = Field(default_factory=list)
    telemetry_hooks: list[TelemetryHook] = Field(default_factory=list)

    @field_validator("objective_capabilities")
    @classmethod
    def _sorted_objective_capabilities(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("objective_capabilities must be sorted and unique")
        return values

    @field_validator(
        "attention_kernels",
        "offload_strategies",
        "placement_tiers",
        "placement_modes",
        "parallelism_kinds",
        "communication_backends",
    )
    @classmethod
    def _sorted_physical_capabilities(cls, values: list[Any]) -> list[Any]:
        if values != sorted(set(values), key=lambda item: item.value):
            raise ValueError("physical capability lists must be sorted and unique")
        return values

    @field_validator(
        "execution_contract_versions",
        "trainer_fields",
        "trainer_init_fields",
    )
    @classmethod
    def _sorted_backend_tokens(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("backend token lists must be sorted and unique")
        return values


class ExecutionCapabilityCombination(ContractModel):
    """One execution tuple demonstrated together by a bounded functional probe.

    Independent successes on precision, quantization, adapter, optimizer, loss, attention, and
    checkpoint axes are diagnostic only. The planner may seal a run only from one of these complete
    tuples, preventing a union of unrelated probes from becoming a fictional capability.
    """

    runtime_mode: Literal["training", "cpu_toy"]
    device: DeviceKind
    precision: PrecisionMode
    quantization: QuantizationMode
    adapter_method: AdapterMethod
    attention_impl: AttentionImpl
    attention_kernel: AttentionKernel
    optimizer: Optimizer
    loss_impl: LossImpl
    checkpoint_impl: CheckpointImpl
    export_format: ExportFormat
    execution_contract_version: str = Field(pattern=_ID)
    probe: str = Field(pattern=_ID)

    def canonical_key(self) -> tuple[str, ...]:
        return (
            self.runtime_mode,
            self.device.value,
            self.precision.value,
            self.quantization.value,
            self.adapter_method.value,
            self.attention_impl.value,
            self.attention_kernel.value,
            self.optimizer.value,
            self.loss_impl.value,
            self.checkpoint_impl.value,
            self.export_format.value,
            self.execution_contract_version,
            self.probe,
        )


class ProbeResult(ContractModel):
    probe: str
    outcome: FailureTaxonomy
    detail: str | None = None
    measured: JsonObject = Field(default_factory=dict)
    proves: dict[str, list[str]] = Field(default_factory=dict)
    execution_combinations: list[ExecutionCapabilityCombination] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_evidence(self) -> ProbeResult:
        for axis, values in self.proves.items():
            if values != sorted(set(values)):
                raise ValueError(f"probe proof axis {axis!r} must be sorted and unique")
        keys = [item.canonical_key() for item in self.execution_combinations]
        if keys != sorted(set(keys)):
            raise ValueError("probe execution combinations must be sorted and unique")
        if any(item.probe != self.probe for item in self.execution_combinations):
            raise ValueError("an execution combination must name the probe that emitted it")
        if self.outcome != FailureTaxonomy.PASS and (
            self.proves or self.execution_combinations
        ):
            raise ValueError("only a passing probe may carry capability evidence")
        return self


class EffectiveCapabilities(ContractModel):
    """The intersection of what a backend DECLARES and what PROVED to work on this host. The planner
    resolves a RunPlan against this, not the raw BackendManifest."""

    precision_modes: list[PrecisionMode] = Field(default_factory=list)
    quantization_modes: list[QuantizationMode] = Field(default_factory=list)
    attention_impls: list[AttentionImpl] = Field(default_factory=list)
    attention_kernels: list[AttentionKernel] = Field(default_factory=list)
    adapter_methods: list[AdapterMethod] = Field(default_factory=list)
    loss_impls: list[LossImpl] = Field(default_factory=list)
    optimizers: list[Optimizer] = Field(default_factory=list)
    checkpoint_impls: list[CheckpointImpl] = Field(default_factory=list)
    execution_contract_versions: list[str] = Field(default_factory=list)
    execution_combinations: list[ExecutionCapabilityCombination] = Field(default_factory=list)
    trainer_fields: list[str] = Field(default_factory=list)
    trainer_init_fields: list[str] = Field(default_factory=list)
    objective_capabilities: list[ObjectiveCapability] = Field(default_factory=list)
    offload_strategies: list[OffloadStrategy] = Field(default_factory=list)
    placement_tiers: list[MemoryTier] = Field(default_factory=list)
    placement_modes: list[PlacementMode] = Field(default_factory=list)
    parallelism_kinds: list[ParallelismKind] = Field(default_factory=list)
    communication_backends: list[CommunicationBackend] = Field(default_factory=list)

    @field_validator("objective_capabilities")
    @classmethod
    def _sorted_effective_objective_capabilities(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("effective objective_capabilities must be sorted and unique")
        return values

    @field_validator(
        "attention_kernels",
        "offload_strategies",
        "placement_tiers",
        "placement_modes",
        "parallelism_kinds",
        "communication_backends",
    )
    @classmethod
    def _sorted_effective_physical_capabilities(cls, values: list[Any]) -> list[Any]:
        if values != sorted(set(values), key=lambda item: item.value):
            raise ValueError("effective physical capability lists must be sorted and unique")
        return values

    @field_validator(
        "execution_contract_versions",
        "trainer_fields",
        "trainer_init_fields",
    )
    @classmethod
    def _sorted_effective_tokens(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("effective token lists must be sorted and unique")
        return values

    @field_validator("execution_combinations")
    @classmethod
    def _sorted_execution_combinations(
        cls, values: list[ExecutionCapabilityCombination]
    ) -> list[ExecutionCapabilityCombination]:
        keys = [item.canonical_key() for item in values]
        if keys != sorted(set(keys)):
            raise ValueError("execution combinations must be sorted and unique")
        return values


class CapabilityReport(ContractModel):
    """The DYNAMIC, measured counterpart of a BackendManifest: probe results against a specific
    EnvironmentProfile. Formalizes environment.probe_training_runtime (ready/cpu_toy_ready/
    bitsandbytes_ok/notes) and generalizes it to per-probe outcomes tagged with FailureTaxonomy."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    backend_id: str
    backend_version: str | None = None
    environment_ref: Ref
    generated_at: str | None = None
    readiness: Literal["ready", "cpu_toy_only", "not_ready"]
    bitsandbytes_ok: bool = False
    installed_packages: list[PackageLock] = Field(default_factory=list)
    missing_packages: list[str] = Field(default_factory=list)
    probe_results: list[ProbeResult] = Field(default_factory=list)
    effective_capabilities: EffectiveCapabilities | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_effective_evidence(self) -> CapabilityReport:
        effective = self.effective_capabilities
        # Legacy/imported reports may predate embedded proof payloads. They remain readable for
        # inspection and objective compatibility, but the execution planner separately requires a
        # matching passing ProbeResult for every exact execution combination it consumes.
        if effective is None or not self.probe_results:
            return self
        passing = [item for item in self.probe_results if item.outcome == FailureTaxonomy.PASS]
        proven: dict[str, set[str]] = {}
        combinations: list[ExecutionCapabilityCombination] = []
        for result in passing:
            for axis, values in result.proves.items():
                proven.setdefault(axis, set()).update(values)
            combinations.extend(result.execution_combinations)
        axis_fields = {
            "precision": "precision_modes",
            "quantization": "quantization_modes",
            "attention": "attention_impls",
            "attention_kernel": "attention_kernels",
            "adapter": "adapter_methods",
            "loss": "loss_impls",
            "optimizer": "optimizers",
            "checkpoint": "checkpoint_impls",
            "trainer_field": "trainer_fields",
            "trainer_init_field": "trainer_init_fields",
            "objective": "objective_capabilities",
            "offload": "offload_strategies",
            "placement_tier": "placement_tiers",
            "placement_mode": "placement_modes",
            "parallelism": "parallelism_kinds",
            "communication_backend": "communication_backends",
        }
        for axis, field_name in axis_fields.items():
            actual = [
                value.value if hasattr(value, "value") else value
                for value in getattr(effective, field_name)
            ]
            expected = sorted(proven.get(axis, set()))
            if actual != expected:
                raise ValueError(
                    f"effective {field_name} does not equal passing probe evidence"
                )
        actual_combinations = [item.canonical_key() for item in effective.execution_combinations]
        expected_combinations = sorted(item.canonical_key() for item in combinations)
        if actual_combinations != expected_combinations:
            raise ValueError("effective execution combinations do not equal passing probe evidence")
        trainer_surface_passed = any(item.probe == "trainer_contract" for item in passing)
        expected_contracts = ["1.0.0"] if trainer_surface_passed and combinations else []
        if effective.execution_contract_versions != expected_contracts:
            raise ValueError("execution contract support lacks its conjunctive probe evidence")
        expected_readiness = (
            "ready"
            if any(item.runtime_mode == "training" for item in combinations)
            else "cpu_toy_only"
            if any(item.runtime_mode == "cpu_toy" for item in combinations)
            else "not_ready"
        )
        if self.readiness != expected_readiness:
            raise ValueError("readiness does not match complete execution-combination evidence")
        bnb_passed = any(item.probe == "bnb_4bit_load" for item in passing)
        if self.bitsandbytes_ok != bnb_passed:
            raise ValueError("bitsandbytes_ok does not match the NF4 probe outcome")
        return self


# --------------------------------------------------------------------------------------------------
# Environment Manager — recipes, resolution preview, locks, descriptors, health. NEW (Phase 2).
# The 3-layer dependency model: a lightweight always-installable control plane, opt-in capability
# profiles, and ISOLATED per-backend worker environments (heavy frameworks pin conflicting builds).
# --------------------------------------------------------------------------------------------------
class PythonRuntime(ContractModel):
    """A discovered Python executable that can potentially create an isolated worker environment.

    Discovery never assumes the control-plane interpreter is the only installation. Compatibility is
    an explicit verdict against the selected recipe, while ``venv_available`` proves the stdlib venv
    module can be located without creating anything.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    runtime_id: str = Field(pattern=_ID)
    executable: str = Field(min_length=1)
    version: str = ""
    implementation: str = ""
    architecture: str = ""
    platform: str = ""
    os: OperatingSystem = OperatingSystem.unknown
    is_virtual_environment: bool = False
    venv_available: bool = False
    compatible: bool = False
    incompatibility_reasons: list[str] = Field(default_factory=list)


class WorkerArtifactIdentity(ContractModel):
    """Immutable identity of the exact wheel executed by a managed backend worker.

    A mutable checkout is not a worker identity. The plan binds a concrete wheel before mutation;
    the post-install lock binds the same wheel and the installed distribution evidence.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    distribution_name: str = Field(min_length=1)
    normalized_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    path: str = Field(min_length=1)
    size_bytes: int = Field(ge=1)
    content_hash: HashRef
    metadata_hash: HashRef | None = None


class QloraExecutionProbeSpec(ContractModel):
    """The exact complete QLoRA tuple a readiness environment must prove as one operation.

    Math and flash tuples are independent identities. A math-only seal is never a flash claim, and
    independent flash/bitsandbytes/optimizer probes cannot be unioned into a complete capability.
    """

    probe: Literal[
        "cuda_qlora_math_execution",
        "cuda_qlora_sdpa_flash_execution",
        "cuda_qlora_liger_execution",
        "cuda_qlora_flash_liger_execution",
        "cuda_qlora_flash_liger_paged_execution",
    ] = "cuda_qlora_math_execution"
    execution_combination: ExecutionCapabilityCombination
    device: Literal["cuda:0"] = "cuda:0"
    compute_dtype: Literal["bf16"] = Field(
        default="bf16",
        description=(
            "Seals both 4-bit dequantization compute and forward activation autocast; complete "
            "probe evidence must observe this value for compute_dtype and forward_autocast."
        ),
    )
    quantization: Literal["nf4"] = "nf4"
    double_quantization: Literal[True] = True
    attention_api: Literal["sdpa"] = "sdpa"
    flash_sdp_enabled: bool = False
    memory_efficient_sdp_enabled: Literal[False] = False
    math_sdp_enabled: bool = True
    target_modules: Literal["all-linear"] = "all-linear"
    gradient_checkpointing: Literal[True] = True
    optimizer: Literal["adamw_torch", "paged_adamw_8bit"] = "adamw_torch"
    require_adapter_round_trip: Literal[True] = True
    required_distributions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_complete_tuple(self) -> QloraExecutionProbeSpec:
        # Liger changes only the loss axis (fused-linear-cross-entropy); the flash probes change only
        # attention. They compose freely, so the four tuples are (math|flash) x (cross_entropy|liger).
        liger_probes = {
            "cuda_qlora_liger_execution",
            "cuda_qlora_flash_liger_execution",
            "cuda_qlora_flash_liger_paged_execution",
        }
        flash_probes = {
            "cuda_qlora_sdpa_flash_execution",
            "cuda_qlora_flash_liger_execution",
            "cuda_qlora_flash_liger_paged_execution",
        }
        loss_impl = "liger_fused_ce" if self.probe in liger_probes else "cross_entropy"
        if self.probe in flash_probes:
            attention_impl = "sdpa"
            attention_kernel = "torch_sdpa_flash"
            if self.flash_sdp_enabled is not True or self.math_sdp_enabled is not False:
                raise ValueError(
                    "flash QLoRA readiness requires flash_sdp_enabled=true and math_sdp_enabled=false"
                )
        else:
            attention_impl = "math"
            attention_kernel = "torch_sdpa_math"
            if self.flash_sdp_enabled is not False or self.math_sdp_enabled is not True:
                raise ValueError(
                    "math QLoRA readiness requires flash_sdp_enabled=false and math_sdp_enabled=true"
                )
        expected = (
            "training",
            "cuda",
            "bf16",
            "nf4",
            "qlora",
            attention_impl,
            attention_kernel,
            self.optimizer,
            loss_impl,
            "adapter_only",
            "adapter_peft",
            "1.0.0",
            self.probe,
        )
        if self.execution_combination.canonical_key() != expected:
            raise ValueError("QLoRA readiness probe spec does not describe the required complete tuple")
        if self.memory_efficient_sdp_enabled is not False:
            raise ValueError("QLoRA readiness probes must disable memory-efficient SDPA")
        normalized = sorted(set(self.required_distributions))
        if self.required_distributions != normalized:
            raise ValueError("required_distributions must be sorted and unique")
        return self


class ProbeMemoryEvidence(ContractModel):
    """Measured resource evidence for one bounded probe, with scopes kept explicit."""

    gpu_allocator_scope: Literal["pytorch_cuda_allocator_process"] = (
        "pytorch_cuda_allocator_process"
    )
    gpu_device_scope: Literal["nvidia_smi_current_process", "unavailable"] = "unavailable"
    host_memory_scope: Literal["current_process_rss"] = "current_process_rss"
    baseline_gpu_allocated_bytes: int = Field(ge=0)
    baseline_gpu_reserved_bytes: int = Field(ge=0)
    peak_gpu_allocated_bytes: int = Field(ge=0)
    peak_gpu_reserved_bytes: int = Field(ge=0)
    baseline_nvidia_smi_process_bytes: int | None = Field(default=None, ge=0)
    peak_nvidia_smi_process_bytes: int | None = Field(default=None, ge=0)
    baseline_host_rss_bytes: int = Field(ge=0)
    peak_host_rss_bytes: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    # Optional phase timing / thermal fields (flash readiness records them; math may omit).
    forward_duration_seconds: float | None = Field(default=None, ge=0)
    backward_duration_seconds: float | None = Field(default=None, ge=0)
    optimizer_step_duration_seconds: float | None = Field(default=None, ge=0)
    gpu_temperature_celsius: float | None = None
    gpu_power_watts: float | None = None


class EnvironmentProbeEvidence(ContractModel):
    """Hash-sealed evidence that a required complete execution tuple passed as a unit."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    evidence_id: str = Field(pattern=_ID)
    required_spec: QloraExecutionProbeSpec
    profile_signature: str = Field(pattern=SHA256_PATTERN)
    capability_report_hash: HashRef
    tuple_result: ProbeResult
    memory: ProbeMemoryEvidence
    evidence_hash: str = Field(pattern=SHA256_PATTERN)


class PackageInstallEvidence(ContractModel):
    """Sanitized pip-install provenance retained separately from installed-file inspection."""

    normalized_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    source: PackageSource = "unknown"
    source_index_url: str | None = None
    direct_url: str | None = None
    artifact_filename: str | None = None
    artifact_hash: HashRef | None = None
    requested: bool | None = None
    direct: bool | None = None
    editable: bool | None = None
    vcs_repository: str | None = None
    vcs_commit: str | None = None
    installer_command_id: str | None = None
    configured_index_urls: list[str] = Field(default_factory=list)
    source_evidence_reason: str | None = None


class InstalledEnvironmentEvidence(ContractModel):
    """A pre- or post-probe installed-state inventory; explicitly not a final environment lock."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    evidence_id: str = Field(pattern=_ID)
    recipe_ref: Ref
    captured_at: str | None = None
    runtime: PythonRuntime | None = None
    python_version: str = ""
    platform_tag: str = ""
    architecture: str = ""
    implementation: str = ""
    torch_version: str | None = None
    torch_build: str | None = None
    cuda_runtime_version: str | None = None
    compute_capability: str | None = None
    index_urls: list[str] = Field(default_factory=list)
    packages: list[PackageLock] = Field(default_factory=list)
    package_install_evidence: list[PackageInstallEvidence] = Field(default_factory=list)
    worker_artifact: WorkerArtifactIdentity | None = None
    evidence_hash: str = Field(pattern=SHA256_PATTERN)


class EnvironmentRecipe(ContractModel):
    """A declarative, platform/CUDA-aware recipe for building one isolated environment — the WHAT to
    install, not the act of installing. A recipe is only a declaration: ``verification`` says whether
    it has ever produced a working environment (declared → hardware_verified). Grounded in the engine's
    real optional extras (pyproject ``[train]`` / ``[parquet]`` / ``[tokenizer]``)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    recipe_id: str = Field(pattern=_ID)
    display_name: str = ""
    layer: DependencyLayer
    description: str = ""
    # The backend_id (backend_worker layer) or capability-profile name this recipe provisions.
    target: str = ""
    python_requires: str = ">=3.10"
    dependency_requirements: list[DependencyRequirement] = Field(default_factory=list)
    # PyPI index by default; a CUDA/ROCm build overrides it per accelerator tag (see cuda_index_urls).
    default_index_url: str | None = None
    extra_index_urls: list[str] = Field(default_factory=list)
    # Accelerator tag → wheel index (e.g. "cu128" → the PyTorch cu128 index). The resolver picks one by
    # the host's detected CUDA, so a Blackwell host gets cu128 wheels, a CPU host the cpu index.
    cuda_index_urls: dict[str, str] = Field(default_factory=dict)
    requires_cuda: bool = False
    # A dependency that builds a native extension needs a compiler toolchain present (e.g. DeepSpeed).
    requires_native_build: bool = False
    # The recipe's minimum GPU compute-capability floor (e.g. "12.0" for a Blackwell-only recipe whose
    # execution evidence was proven there). Enforced at resolve time on the MAJOR digit against a KNOWN
    # host capability (a sub-floor host is not resolvable), and again by the execution probe at create.
    min_compute_capability: str | None = None
    supported_os: list[OperatingSystem] = Field(default_factory=list)
    known_conflicts: list[DependencyConflict] = Field(default_factory=list)
    capability_probes: list[str] = Field(default_factory=list)
    required_execution_probe: QloraExecutionProbeSpec | None = None
    # The assurance tier this recipe operates under - the EXPLICIT selector for how strictly its worker
    # and provenance are governed, chosen directly rather than inferred from ``requires_worker_wheel``:
    #   - ``standard``: loose local product install (no pinned worker wheel, no provenance floor);
    #   - ``verified``: a pinned, hash-verified worker wheel + generic build provenance, but NO reviewed
    #     git floor / reserved identity / amendment / matrix cell;
    #   - ``sealed_research``: all of VERIFIED plus a reviewed per-lineage ``required_git_ancestor`` floor
    #     (the paper program additionally binds identities, amendments, and matrix cells in ``research/``).
    # The reviewed git floor is required at plan time iff the tier is ``sealed_research`` (see
    # resolve_environment); it is NOT implied merely by carrying a worker wheel.
    assurance_tier: AssuranceTier = AssuranceTier.standard
    # A worker-wheel recipe pins + hash-verifies an exact worker package and runs the build-provenance
    # admission (used by VERIFIED and SEALED_RESEARCH). It deliberately does NOT carry the per-lineage
    # floor VALUE; the changing floor is supplied through env-plan's ``--required-git-ancestor`` and
    # sealed into the DependencyResolution, so one field never conflates "a floor applies here" with
    # "this exact commit is the floor". See DependencyResolution.
    requires_worker_wheel: bool = False
    bootstrap_pip_version: str | None = None
    verification: RecipeVerification = RecipeVerification.declared
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_assurance_tier(self) -> EnvironmentRecipe:
        # The tier is the ENFORCED control, not a doc convention, keeping the explicit tier and the
        # pinned-wheel mechanism from drifting apart: STANDARD is a loose install that must NOT pin a
        # worker wheel, while VERIFIED and SEALED_RESEARCH are DEFINED by a pinned, hash-verified worker,
        # so they require one.
        if self.assurance_tier is AssuranceTier.standard:
            if self.requires_worker_wheel:
                raise ValueError(
                    "assurance_tier 'standard' is inconsistent with requires_worker_wheel=True: a "
                    "STANDARD recipe is a loose install and must not pin a worker wheel"
                )
        elif not self.requires_worker_wheel:
            raise ValueError(
                f"assurance_tier '{self.assurance_tier.value}' is inconsistent with "
                "requires_worker_wheel=False: VERIFIED / SEALED_RESEARCH are defined by a pinned, "
                "hash-verified worker, so they require one"
            )
        return self


class InstallStep(ContractModel):
    """One bounded, argv-structured install command — NEVER a shell string, so an untrusted package or
    index name can't inject a command (mirrors the no-shell trainer-launch invariant). ``argv[0]`` is
    the executable; the rest are literal arguments."""

    phase: Literal["create_venv", "upgrade_pip", "install", "verify"]
    description: str = ""
    argv: list[str] = Field(min_length=1)
    working_directory: str | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=1800, ge=1)
    expected_outputs: list[str] = Field(default_factory=list)
    network_required: bool = False
    native_build_expected: bool = False
    # Pip writes its raw report here during installation. The manager immediately sanitizes and
    # converts it into PackageInstallEvidence; credentials and signed query strings are never kept.
    evidence_path: str | None = None
    configured_index_urls: list[str] = Field(default_factory=list)


class DependencyResolution(ContractModel):
    """The resolved PREVIEW of provisioning a recipe on a specific host — the exact argv steps, the
    chosen wheel index, and the disk/network cost — for explicit user confirmation BEFORE anything is
    installed. Pure/derivable; no environment is created to produce it. NEW."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    recipe_ref: Ref
    environment_ref: Ref | None = None
    runtime: PythonRuntime | None = None
    environment_root: str | None = None
    manager_version: str = ""
    python_version: str = ""
    os: OperatingSystem = OperatingSystem.unknown
    # The accelerator tag the resolver selected (e.g. "cu128", "cpu") + the index it maps to.
    accelerator_tag: str = "cpu"
    resolved_index_urls: list[str] = Field(default_factory=list)
    install_steps: list[InstallStep] = Field(default_factory=list)
    worker_artifact: WorkerArtifactIdentity | None = None
    required_execution_probe: QloraExecutionProbeSpec | None = None
    # The exact reviewed per-lineage source floor for THIS environment, supplied at plan time via
    # env-plan's ``--required-git-ancestor`` (never copied from the recipe or any global constant) and
    # sealed into the resolution/confirmation hash, so env-create admits the worker wheel by comparing
    # its EMBEDDED floor against this exact value. Set for worker-wheel plans only; None otherwise.
    required_git_ancestor: str | None = Field(default=None, pattern=GIT_SHA1_PATTERN)
    # Optional exact reviewed worker source commit for a worker-wheel plan, sealed into the
    # resolution/confirmation hash. When set, env-create admits the worker wheel only if its EMBEDDED
    # source_commit equals this value (the same value-match discipline as required_git_ancestor). None
    # (and popped from the digest) for non-worker plans or when not reviewed.
    worker_source_commit: str | None = Field(default=None, pattern=GIT_SHA1_PATTERN)
    # Rough, explicitly-heuristic size estimates (download + on-disk installed footprint).
    estimated_download_bytes: int | None = Field(default=None, ge=0)
    estimated_disk_bytes: int | None = Field(default=None, ge=0)
    # A recipe the host cannot satisfy (unmet python_requires / unsupported OS / cuda required, absent)
    # resolves with resolvable=False and the blocking reasons; warnings are non-blocking caveats.
    resolvable: bool = True
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Hash over the canonical resolution body, including concrete argv/runtime/root. Creation requires
    # the caller to echo this exact hash, proving the executed plan is the reviewed plan.
    resolution_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)


class EnvironmentCommandRecord(ContractModel):
    """Durable evidence for one bounded, argv-only creation/install/probe command."""

    command_id: str = Field(pattern=_ID)
    phase: Literal[
        "create_venv", "upgrade_pip", "install", "lock", "import_probe",
        "verify", "inventory", "dependency_probe", "functional_probe", "hardware_probe",
        "capability_probe", "health_probe",
    ]
    argv: list[str] = Field(min_length=1)
    working_directory: str
    environment: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(ge=1)
    expected_outputs: list[str] = Field(default_factory=list)
    started_at: str
    finished_at: str
    exit_code: int | None = None
    timed_out: bool = False
    cancelled: bool = False
    stdout_path: str | None = None
    stderr_path: str | None = None
    native_build_occurred: bool = False
    failure: FailureRecord | None = None


class EnvironmentInstallation(ContractModel):
    """Recoverable journal for one environment creation attempt."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    installation_id: str = Field(pattern=_ID)
    environment_ref: Ref
    recipe_ref: Ref
    resolution_ref: Ref
    state: EnvironmentState = EnvironmentState.installing
    started_at: str
    finished_at: str | None = None
    commands: list[EnvironmentCommandRecord] = Field(default_factory=list)
    package_install_evidence: list[PackageInstallEvidence] = Field(default_factory=list)
    worker_artifact: WorkerArtifactIdentity | None = None
    pre_probe_inventory: InstalledEnvironmentEvidence | None = None
    post_probe_inventory: InstalledEnvironmentEvidence | None = None
    probe_results: list[ProbeResult] = Field(default_factory=list)
    probe_evidence: EnvironmentProbeEvidence | None = None
    failure: FailureRecord | None = None
    retry_requires_recreate: bool = False


class EnvironmentLock(ContractModel):
    """The exact, reproducible record of what an environment actually contains — the post-install
    counterpart of a recipe (which is only intent). ``packages`` are the resolved installs with
    versions + hashes; ``lock_hash`` seals the set for drift detection. NEW."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    lock_id: str = Field(pattern=_ID)
    recipe_ref: Ref
    resolution_ref: Ref | None = None
    created_at: str | None = None
    manager_version: str = ""
    runtime: PythonRuntime | None = None
    python_version: str = ""
    platform_tag: str = ""
    architecture: str = ""
    implementation: str = ""
    torch_version: str | None = None
    torch_build: str | None = None
    cuda_runtime_version: str | None = None
    compute_capability: str | None = None
    index_urls: list[str] = Field(default_factory=list)
    packages: list[PackageLock] = Field(default_factory=list)
    package_install_evidence: list[PackageInstallEvidence] = Field(default_factory=list)
    worker_artifact: WorkerArtifactIdentity | None = None
    # The reviewed research floor admitted for this environment, recorded so it is recoverable from the
    # lock/evidence (worker environments only; else None).
    required_git_ancestor: str | None = Field(default=None, pattern=GIT_SHA1_PATTERN)
    # The reviewed worker source commit admitted for this environment, recorded so it is recoverable
    # from the lock/evidence (worker environments that reviewed one; else None).
    worker_source_commit: str | None = Field(default=None, pattern=GIT_SHA1_PATTERN)
    probe_evidence: EnvironmentProbeEvidence | None = None
    # sha256 over the canonical lock body (runtime, recipe, sources, metadata hashes, and packages).
    lock_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)


class EnvironmentDescriptor(ContractModel):
    """A managed, ISOLATED environment instance. Its ``root_path`` is the isolation boundary — the
    Environment Manager only ever installs into this env's own interpreter, never another's, so one
    backend can't corrupt another's runtime. NEW."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    env_id: str = Field(pattern=_ID)
    recipe_ref: Ref
    layer: DependencyLayer
    root_path: str = ""
    python_executable: str = ""
    state: EnvironmentState = EnvironmentState.not_installed
    lock_ref: Ref | None = None
    resolution_ref: Ref | None = None
    installation_ref: Ref | None = None
    managed_by: str = "CorpusStudio"
    manager_version: str = ""
    created_at: str | None = None
    updated_at: str | None = None
    notes: list[str] = Field(default_factory=list)


class EnvironmentHealthReport(ContractModel):
    """The live health of a managed environment: its state, drift vs the recorded lock, and probe
    outcomes. ``drift_detected`` means the installed set no longer matches the lock (a package changed
    under the env). NEW."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    environment_ref: Ref
    recipe_ref: Ref | None = None
    lock_ref: Ref | None = None
    state: EnvironmentState
    python_version: str = ""
    checked_at: str | None = None
    installed_packages: list[PackageLock] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    drifted_packages: list[str] = Field(default_factory=list)
    changed_package_sources: list[str] = Field(default_factory=list)
    drift_detected: bool = False
    recipe_drift_detected: bool = False
    lock_mismatch: bool = False
    interpreter_missing: bool = False
    environment_missing: bool = False
    hardware_mismatch: bool = False
    cuda_mismatch: bool = False
    probe_results: list[ProbeResult] = Field(default_factory=list)
    probe_evidence: EnvironmentProbeEvidence | None = None
    failure: FailureRecord | None = None
    remediation: str | None = None


# --------------------------------------------------------------------------------------------------
# RunPlan — the immutable, fully-resolved execution plan.
# --------------------------------------------------------------------------------------------------
class AdapterSpec(ContractModel):
    method: AdapterMethod
    lora_r: int | None = Field(default=None, ge=1)
    lora_alpha: int | None = Field(default=None, ge=1)
    lora_dropout: float | None = Field(default=None, ge=0, le=1)
    target_modules: list[str] | None = None
    bias: Literal["none", "all", "lora_only"] | None = None


class OptimizerSpec(ContractModel):
    impl: Optimizer
    learning_rate: float = Field(gt=0)
    weight_decay: float | None = Field(default=None, ge=0)
    adam_beta1: float = Field(default=0.9, ge=0, lt=1)
    adam_beta2: float = Field(default=0.999, ge=0, lt=1)
    adam_epsilon: float = Field(default=1e-8, gt=0)
    max_grad_norm: float = Field(default=1.0, ge=0)
    lr_scheduler: str | None = None
    warmup_ratio: float | None = Field(default=None, ge=0, le=1)


class SequenceSpec(ContractModel):
    """Sequence handling. Buckets let variable-length rows batch efficiently; the max bucket ==
    the trainer's sequence_len (config_templates.sequence_len, default 4096)."""

    max_sequence_len: int = Field(default=4096, ge=1)
    buckets: list[int] = Field(default_factory=list)
    packing: bool = False
    # Mirrors the plan's truncation intent, but is NOT itself validated at plan time. The ENFORCED
    # no-silent-truncation gate is the worker preflight token-coverage ledger, keyed off the honored
    # TrainingDataPolicy.truncation_policy; the planner writes both fields from the same constraint.
    truncation_allowed: bool = True


class BatchingSpec(ContractModel):
    """The accumulation TARGET is expressed in SUPERVISED TOKENS, not microbatch count. A
    token-target-CAPABLE backend accumulates until summed supervised tokens >= target and normalizes
    the loss by supervised tokens across the window, so the effective batch is invariant to sequence
    length + padding. The first-party ``corpus_studio`` reference trainer is NOT token-target-capable
    today — it honors ``fallback_grad_accumulation_steps`` (a fixed microbatch count); the token
    target is the contract a future token-aware backend would satisfy."""

    micro_batch_size: int = Field(default=1, ge=1)
    supervised_token_accumulation_target: int = Field(ge=1)
    # Legacy count for backends that cannot honor a token target; advisory when the target is set.
    fallback_grad_accumulation_steps: int | None = Field(default=None, ge=1)


class CheckpointPolicy(ContractModel):
    impl: CheckpointImpl
    cadence_optimizer_steps: int | None = Field(default=None, ge=1)
    cadence_seconds: int | None = Field(default=None, ge=1)
    keep_last: int | None = Field(default=None, ge=1)
    # Reload each checkpoint and assert integrity (feeds ArtifactManifest.reload_verified).
    reload_verify: bool = False


class ExecutionInputBinding(ContractModel):
    """One immutable input consumed by the worker.

    Local inputs pin the exact bytes (a stable file or directory digest). Hugging Face inputs pin an
    immutable repository commit; a branch or tag is never sufficient execution identity.
    """

    kind: Literal["dataset", "model", "tokenizer"]
    ref: Ref
    source: Literal["local_file", "local_directory", "huggingface"]
    location: str = Field(min_length=1)
    resolved_revision: str | None = Field(
        default=None,
        pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$",
    )
    content_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _validate_immutable_input(self) -> ExecutionInputBinding:
        if not _is_pinned_ref(self.ref):
            raise ValueError("execution input refs must be hash-pinned")
        if self.source == "huggingface":
            if self.kind == "dataset" or self.resolved_revision is None:
                raise ValueError("Hugging Face model/tokenizer inputs require an immutable commit")
        elif self.content_sha256 is None:
            raise ValueError("local execution inputs require a stable content digest")
        if self.kind == "dataset" and self.source != "local_file":
            raise ValueError("the current dense trainer consumes a pinned local dataset file")
        return self


class ExecutionInputs(ContractModel):
    dataset: ExecutionInputBinding
    model: ExecutionInputBinding
    tokenizer: ExecutionInputBinding

    @model_validator(mode="after")
    def _validate_kinds(self) -> ExecutionInputs:
        if (
            self.dataset.kind != "dataset"
            or self.model.kind != "model"
            or self.tokenizer.kind != "tokenizer"
        ):
            raise ValueError("execution input slots must carry their matching input kind")
        return self


class PrecisionExecutionPolicy(ContractModel):
    """The numerical representation of each material training state.

    ``weight_storage_dtype`` describes an unquantized frozen base; quantized bases use
    ``quantized_storage_format`` instead. ``master_weight_dtype`` describes the trainable adapter
    parameters. An 8-bit optimizer may use quantized primary state plus FP32 auxiliary tensors.
    """

    weight_storage_dtype: PrecisionMode | None = None
    quantized_storage_format: QuantizationMode = QuantizationMode.none
    dequantization_dtype: PrecisionMode
    forward_compute_dtype: PrecisionMode
    gradient_dtype: PrecisionMode
    optimizer_state_dtype: PrecisionMode | QuantizationMode
    optimizer_auxiliary_dtype: PrecisionMode = PrecisionMode.fp32
    master_weight_dtype: PrecisionMode | None = None

    @model_validator(mode="after")
    def _validate_storage_precision(self) -> PrecisionExecutionPolicy:
        quantized = self.quantized_storage_format != QuantizationMode.none
        if quantized == (self.weight_storage_dtype is not None):
            raise ValueError(
                "quantized weights omit weight_storage_dtype; unquantized weights require it"
            )
        return self


class AttentionExecutionPolicy(ContractModel):
    """Exact model attention API plus the one runtime kernel that is permitted."""

    model_attention_api: ModelAttentionApi
    effective_backend_required: AttentionKernel
    flash_sdp_enabled: bool
    mem_efficient_sdp_enabled: bool
    math_sdp_enabled: bool
    flash_attention_package: PackageLock | None = None
    kernel_probe_ref: Ref
    evidence_kind: Literal["functional_probe", "cpu_reference"]
    safety_mandate: str | None = None
    verification_requirement: ExecutionVerificationRequirement = (
        ExecutionVerificationRequirement.require_verified
    )
    fallback_policy: Literal["refuse"] = "refuse"

    @model_validator(mode="after")
    def _validate_attention_policy(self) -> AttentionExecutionPolicy:
        if not _is_pinned_ref(self.kernel_probe_ref):
            raise ValueError("attention kernel_probe_ref must be hash-pinned")
        toggles = (
            self.flash_sdp_enabled,
            self.mem_efficient_sdp_enabled,
            self.math_sdp_enabled,
        )
        required = self.effective_backend_required
        expected: tuple[bool, bool, bool]
        if required == AttentionKernel.torch_sdpa_flash:
            expected = (True, False, False)
        elif required == AttentionKernel.torch_sdpa_mem_efficient:
            expected = (False, True, False)
        elif required == AttentionKernel.torch_sdpa_math:
            expected = (False, False, True)
        else:
            # Eager/external implementations do not dispatch through PyTorch SDPA. Keep only the
            # safe math fallback globally enabled for unrelated framework operations.
            expected = (False, False, True)
        if toggles != expected:
            raise ValueError("SDPA toggles must permit exactly the required attention backend")
        if self.model_attention_api == ModelAttentionApi.sdpa and required not in {
            AttentionKernel.torch_sdpa_flash,
            AttentionKernel.torch_sdpa_mem_efficient,
            AttentionKernel.torch_sdpa_math,
        }:
            raise ValueError("the sdpa model API requires one exact PyTorch SDPA kernel")
        if self.model_attention_api == ModelAttentionApi.eager and required != AttentionKernel.eager:
            raise ValueError("the eager model API requires the eager backend")
        if (
            self.model_attention_api == ModelAttentionApi.xformers
            and required != AttentionKernel.xformers
        ):
            raise ValueError("the xformers model API requires the xformers backend")
        external = {
            ModelAttentionApi.flash_attention_2: AttentionKernel.flash_attention_2,
            ModelAttentionApi.flash_attention_3: AttentionKernel.flash_attention_3,
        }
        if self.model_attention_api in external:
            if (
                required != external[self.model_attention_api]
                or self.flash_attention_package is None
                or self.flash_attention_package.version is None
            ):
                raise ValueError("external FlashAttention requires its exact package and kernel")
        elif self.flash_attention_package is not None:
            raise ValueError("flash_attention_package is only valid for an external FlashAttention API")
        return self


class DeviceMapEntry(ContractModel):
    module: str
    device: str = Field(min_length=1)

    @field_validator("device")
    @classmethod
    def _explicit_device(cls, value: str) -> str:
        if value == "auto":
            raise ValueError("device placement must be explicit; 'auto' is forbidden")
        return value


class TrainingSchedule(ContractModel):
    max_steps: int | None = Field(default=None, ge=1)
    num_train_epochs: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_stop_condition(self) -> TrainingSchedule:
        if (self.max_steps is None) == (self.num_train_epochs is None):
            raise ValueError("exactly one of max_steps or num_train_epochs must be sealed")
        return self


class TrainingDataPolicy(ContractModel):
    dataset_format: Literal["instruction", "chat", "trace"]
    formatter_id: str = Field(min_length=1)
    formatter_sha256: str = Field(pattern=SHA256_PATTERN)
    chat_template_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    truncation_policy: Literal["refuse", "allow"] = "refuse"
    truncation_analysis: Literal["full_pinned_dataset"] = "full_pinned_dataset"
    packing: bool = False
    dataset_text_field: str = "text"

    @model_validator(mode="after")
    def _chat_template_required(self) -> TrainingDataPolicy:
        if (self.dataset_format == "chat") != (self.chat_template_sha256 is not None):
            raise ValueError("chat datasets require one exact chat-template digest")
        return self


class PretrainingShard(ContractModel):
    """One content-hashed corpus shard in a :class:`PretrainingDataPolicy`: a stable id + location, its
    row and token counts, its sha256, and the mixture source it belongs to. The token count feeds the
    token budget; the sha256 pins the exact bytes so a resumed stream reads the same shard."""

    shard_id: str = Field(min_length=1)
    location: str = Field(min_length=1)
    source: str = ""
    row_count: int = Field(ge=0)
    token_count: int = Field(ge=0)
    content_sha256: str = Field(pattern=SHA256_PATTERN)


class PretrainingDataPolicy(ContractModel):
    """Additive, dense/MoE-safe pretraining data policy (#487), PARALLEL to the SFT-only
    ``TrainingDataPolicy`` - never reuse the SFT contract for a sharded / streamed / mixture-weighted
    corpus. It declares a content-hashed shard set, streaming, per-source mixture weights, document
    boundaries, pretraining packing, a seeded deterministic global order, and a stop condition (token
    budget and/or epochs) so a run stops at the budget and never silently truncates. The runtime
    per-rank data cursor + streaming resume is a separate (worker) slice."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    shards: tuple[PretrainingShard, ...]
    streaming: bool = True
    mixture_weights: dict[str, float] = Field(default_factory=dict)
    document_boundaries: bool = True
    packing: Literal["none", "concat_and_split", "best_fit"] = "concat_and_split"
    data_seed: int = Field(ge=0)
    global_batch_size: int = Field(ge=1)
    token_budget: int | None = Field(default=None, ge=1)
    epochs: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_policy(self) -> PretrainingDataPolicy:
        if not self.shards:
            raise ValueError("a pretraining data policy needs at least one shard")
        ids = [s.shard_id for s in self.shards]
        if len(ids) != len(set(ids)):
            raise ValueError("shard ids must be unique")
        if self.token_budget is None and self.epochs is None:
            raise ValueError(
                "a pretraining run needs a stop condition: set token_budget and/or epochs "
                "(a run must never stream without a bound)"
            )
        if self.mixture_weights:
            if any(weight <= 0 for weight in self.mixture_weights.values()):
                raise ValueError("mixture weights must be positive")
            unknown = set(self.mixture_weights) - {s.source for s in self.shards}
            if unknown:
                raise ValueError(f"mixture weights name sources with no shard: {sorted(unknown)}")
        return self


class PreferenceDataPolicy(ContractModel):
    """Additive, dense/MoE-safe preference-pair data policy (S2 / DPO), PARALLEL to the SFT-only
    ``TrainingDataPolicy`` - never reuse the SFT contract for preference pairs. It seals the RESOLVED
    dataset schema identity - ``schema_id`` + ``schema_version`` + ``schema_sha256`` (the content digest
    of the resolved schema) - so a consumer fails closed on a row-layout change even when a project-local
    schema shadows the builtin and edits fields without bumping the version; plus the pair render layout,
    formatter + chat template, and the DPO prompt/response length budget - so a preference run formats
    every pair identically and refuses (never silently truncates) an over-length prompt or response. The
    reference model + DPO loss hyperparameters live on the DPO execution seal (a separate worker slice),
    not here - this is only the data contract."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    # The sealed resolved-schema identity: id + version + the content DIGEST of the resolved schema. A
    # project-local schema can shadow the builtin and edit fields WITHOUT bumping the version, so only
    # the digest actually fails closed on a row-layout change. All three are required - no convenience
    # default that could silently seal a version the producer never selected.
    schema_id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    schema_sha256: str = Field(pattern=SHA256_PATTERN)
    # The pair render layout (a loss-mask/label kind), distinct from the dataset schema identity.
    pair_schema: Literal["chosen_rejected", "preference_pair"] = "chosen_rejected"
    formatter_id: str = Field(min_length=1)
    formatter_sha256: str = Field(pattern=SHA256_PATTERN)
    chat_template_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    max_prompt_length: int = Field(ge=1)
    max_length: int = Field(ge=1)
    truncation_policy: Literal["refuse", "allow"] = "refuse"
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_policy(self) -> PreferenceDataPolicy:
        if self.max_prompt_length >= self.max_length:
            raise ValueError(
                "max_prompt_length must be below max_length so the chosen/rejected response has room"
            )
        return self


class TrainerInterfacePolicy(ContractModel):
    """Version- and field-exact adapter to the installed TRL/Transformers surface."""

    package_versions: list[PackageLock] = Field(min_length=1)
    required_sft_config_fields: list[str] = Field(min_length=1)
    sequence_length_field: Literal["max_seq_length", "max_length"]
    tokenizer_parameter: Literal["tokenizer", "processing_class"]
    # Null/missing is retained only so preserved pre-success-evidence plans remain hash-verifiable
    # for inspection. Every new planner-produced policy sets both additive fields explicitly, and
    # execution refuses the legacy form.
    logging_strategy: Literal["steps"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    logging_steps: Literal[1] = 1
    logging_nan_inf_filter: Literal[False] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    report_to: list[str] = Field(default_factory=list)
    disable_tqdm: bool = True

    @model_validator(mode="after")
    def _deterministic_interface(self) -> TrainerInterfacePolicy:
        names = [item.name for item in self.package_versions]
        if names != sorted(set(names)):
            raise ValueError("trainer package versions must be sorted by unique name")
        if any(item.version is None for item in self.package_versions):
            raise ValueError("trainer package versions must be exact")
        if self.required_sft_config_fields != sorted(set(self.required_sft_config_fields)):
            raise ValueError("required trainer fields must be sorted and unique")
        if self.sequence_length_field not in self.required_sft_config_fields:
            raise ValueError("the exact sequence-length field must be required")
        logging_fields = {"logging_strategy", "logging_steps", "logging_nan_inf_filter"}
        if (self.logging_strategy is None) != (self.logging_nan_inf_filter is None):
            raise ValueError("the additive exact loss-logging policy must be complete")
        if self.logging_strategy is not None and not logging_fields.issubset(
            self.required_sft_config_fields
        ):
            raise ValueError("the exact per-step loss logging fields must be required")
        if self.report_to != sorted(set(self.report_to)):
            raise ValueError("report destinations must be sorted and unique")
        return self


class ResolvedExecutionConfiguration(ContractModel):
    """The hash-sealed configuration consumed directly by an isolated training worker.

    It contains every execution-affecting default. Workers may refuse it, but may not fill in,
    filter, reinterpret, or override semantic fields after this configuration is sealed.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    configuration_id: str = Field(pattern=_ID)
    configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_ref: Ref
    environment_binding: Literal["profile_snapshot", "managed_lock"]
    capability_report_ref: Ref
    inputs: ExecutionInputs
    objective_ref: Ref
    runtime_mode: Literal["training", "cpu_toy"]
    precision: PrecisionExecutionPolicy
    attention: AttentionExecutionPolicy
    device_map: list[DeviceMapEntry] = Field(min_length=1)
    adapter: AdapterSpec
    optimizer: OptimizerSpec
    loss_impl: LossImpl
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    schedule: TrainingSchedule
    data: TrainingDataPolicy
    trainer_interface: TrainerInterfacePolicy
    export_format: ExportFormat
    trust_remote_code: Literal[False] = False
    use_safetensors: Literal[True] = True
    bnb_4bit_use_double_quant: bool
    adapter_task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"
    save_strategy: Literal["no", "steps"] = "steps"
    gradient_checkpointing: bool = True
    output_dir: str = Field(min_length=1)
    # The sealed path is a ROOT, not the final trainer directory. Every execution derives its own
    # collision-free adapter/checkpoint directory from the fresh run_id under this layout.
    output_layout: Literal["run_scoped_v1"] = "run_scoped_v1"
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_resolved_configuration(self) -> ResolvedExecutionConfiguration:
        for label, ref in (
            ("backend_ref", self.backend_ref),
            ("environment_ref", self.environment_ref),
            ("capability_report_ref", self.capability_report_ref),
            ("objective_ref", self.objective_ref),
        ):
            if not _is_pinned_ref(ref):
                raise ValueError(f"resolved execution {label} must be hash-pinned")
        environment_hash = self.environment_ref.hash
        assert environment_hash is not None and environment_hash.value is not None
        if (
            self.environment_binding == "profile_snapshot"
            and self.environment_ref.id != environment_hash.value
        ):
            raise ValueError("profile-snapshot environment identity must be its content hash")
        if (
            self.environment_binding == "managed_lock"
            and self.environment_ref.id == environment_hash.value
        ):
            raise ValueError("managed-lock environment identity must name the managed environment")
        keys = [item.module for item in self.device_map]
        if keys != sorted(set(keys)) or "" not in keys:
            raise ValueError("device_map must be sorted, unique, and bind the root module")
        if self.runtime_mode == "cpu_toy" and self.device_map != [
            DeviceMapEntry(module="", device="cpu")
        ]:
            raise ValueError("cpu_toy execution must bind the entire model to CPU")
        if self.adapter.method in {
            AdapterMethod.lora,
            AdapterMethod.qlora,
            AdapterMethod.dora,
        } and any(
            value is None
            for value in (
                self.adapter.lora_r,
                self.adapter.lora_alpha,
                self.adapter.lora_dropout,
                self.adapter.target_modules,
                self.adapter.bias,
            )
        ):
            raise ValueError("LoRA-family execution must seal every adapter default")
        if self.adapter.method in {
            AdapterMethod.lora,
            AdapterMethod.qlora,
            AdapterMethod.dora,
        } and self.precision.master_weight_dtype is None:
            raise ValueError("LoRA-family execution must seal the trainable master-weight dtype")
        if (
            self.precision.quantized_storage_format == QuantizationMode.none
            and self.precision.weight_storage_dtype
            != self.precision.forward_compute_dtype
        ):
            raise ValueError(
                "the first-party unquantized trainer requires weight and forward dtypes to match"
            )
        if (
            self.precision.quantized_storage_format != QuantizationMode.none
            and self.precision.dequantization_dtype
            != self.precision.forward_compute_dtype
        ):
            raise ValueError(
                "the first-party quantized trainer requires dequantization and forward dtypes to match"
            )
        if self.batching.fallback_grad_accumulation_steps is None:
            raise ValueError("the first-party trainer requires exact gradient accumulation")
        expected_token_target = (
            self.sequence.max_sequence_len
            * self.batching.micro_batch_size
            * self.batching.fallback_grad_accumulation_steps
        )
        if self.batching.supervised_token_accumulation_target != expected_token_target:
            raise ValueError(
                "the fixed-microbatch trainer requires its advisory token target to be derived exactly"
            )
        if self.sequence.buckets:
            raise ValueError("the first-party trainer does not implement sequence buckets")
        if self.sequence.packing != self.data.packing:
            raise ValueError("sequence and data packing policies must match")
        # No-silent-truncation cross-check: the worker honors data.truncation_policy. Refuse the one
        # dangerous contradiction - sequence.truncation_allowed=False (the plan declares over-length
        # examples make it invalid) while data.truncation_policy='allow' (the runtime would silently
        # truncate). The safe default (truncation_allowed=True + policy='refuse') is stricter at
        # runtime, not a contradiction, so it is left alone.
        if not self.sequence.truncation_allowed and self.data.truncation_policy == "allow":
            raise ValueError(
                "sequence.truncation_allowed is False but data.truncation_policy is 'allow' - a config "
                "that declares no truncation yet permits it at runtime would silently truncate"
            )
        if any(
            value is None
            for value in (
                self.optimizer.weight_decay,
                self.optimizer.lr_scheduler,
                self.optimizer.warmup_ratio,
            )
        ):
            raise ValueError("the first-party trainer requires all optimizer defaults")
        if self.checkpoint_policy.cadence_seconds is not None:
            raise ValueError("the first-party trainer does not implement time-based checkpoints")
        if self.checkpoint_policy.reload_verify:
            raise ValueError("the first-party trainer does not implement checkpoint reload verification")
        if self.checkpoint_policy.impl != CheckpointImpl.adapter_only:
            raise ValueError("the first-party trainer implements adapter-only checkpoints")
        if self.save_strategy == "steps":
            if self.checkpoint_policy.cadence_optimizer_steps is None:
                raise ValueError("step checkpointing requires an optimizer-step cadence")
        elif (
            self.checkpoint_policy.cadence_optimizer_steps is not None
            or self.checkpoint_policy.keep_last is not None
        ):
            raise ValueError("disabled checkpointing cannot carry cadence or retention settings")
        quantized = self.precision.quantized_storage_format != QuantizationMode.none
        if not quantized and self.bnb_4bit_use_double_quant:
            raise ValueError("double quantization is invalid for unquantized execution")
        if self.export_format != ExportFormat.adapter_peft:
            raise ValueError("the first-party resolved executor emits PEFT adapters only")
        external_package = self.attention.flash_attention_package
        if external_package is not None:
            exact_packages = {
                (item.name.lower(), item.version)
                for item in self.trainer_interface.package_versions
            }
            if (external_package.name.lower(), external_package.version) not in exact_packages:
                raise ValueError(
                    "external FlashAttention must be included in exact trainer package versions"
                )
        return self


class ResolvedFullFinetuneExecutionConfiguration(ContractModel):
    """The hash-sealed configuration for a FULL-PARAMETER supervised fine-tune - the full-model sibling of
    the adapter-only :class:`ResolvedExecutionConfiguration`. Same SFT data + objective path, but ALL model
    parameters are trainable and the artifact is a full model (merged safetensors + full-state checkpoints),
    so it is its OWN sealed config: the SFT config's validator hard-requires a PEFT adapter + adapter-only
    export, which a full fine-tune cannot satisfy. Consumed directly by the first-party full-parameter
    worker; refused at execution until dense_full_finetune is workload_verified.
    """

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    configuration_id: str = Field(pattern=_ID)
    configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_ref: Ref
    environment_binding: Literal["profile_snapshot", "managed_lock"]
    capability_report_ref: Ref
    inputs: ExecutionInputs
    objective_ref: Ref
    runtime_mode: Literal["training", "cpu_toy"]
    precision: PrecisionExecutionPolicy
    attention: AttentionExecutionPolicy
    device_map: list[DeviceMapEntry] = Field(min_length=1)
    adapter: AdapterSpec
    optimizer: OptimizerSpec
    loss_impl: LossImpl
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    schedule: TrainingSchedule
    data: TrainingDataPolicy
    trainer_interface: TrainerInterfacePolicy
    export_format: ExportFormat
    trust_remote_code: Literal[False] = False
    use_safetensors: Literal[True] = True
    bnb_4bit_use_double_quant: bool
    adapter_task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"
    save_strategy: Literal["no", "steps"] = "steps"
    gradient_checkpointing: bool = True
    output_dir: str = Field(min_length=1)
    output_layout: Literal["run_scoped_v1"] = "run_scoped_v1"
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_full_finetune_configuration(self) -> ResolvedFullFinetuneExecutionConfiguration:
        for label, ref in (
            ("backend_ref", self.backend_ref),
            ("environment_ref", self.environment_ref),
            ("capability_report_ref", self.capability_report_ref),
            ("objective_ref", self.objective_ref),
        ):
            if not _is_pinned_ref(ref):
                raise ValueError(f"resolved full-finetune {label} must be hash-pinned")
        environment_hash = self.environment_ref.hash
        assert environment_hash is not None and environment_hash.value is not None
        if (
            self.environment_binding == "profile_snapshot"
            and self.environment_ref.id != environment_hash.value
        ):
            raise ValueError("profile-snapshot environment identity must be its content hash")
        if (
            self.environment_binding == "managed_lock"
            and self.environment_ref.id == environment_hash.value
        ):
            raise ValueError("managed-lock environment identity must name the managed environment")
        keys = [item.module for item in self.device_map]
        if keys != sorted(set(keys)) or "" not in keys:
            raise ValueError("device_map must be sorted, unique, and bind the root module")
        if self.runtime_mode == "cpu_toy" and self.device_map != [
            DeviceMapEntry(module="", device="cpu")
        ]:
            raise ValueError("cpu_toy execution must bind the entire model to CPU")
        # Full-parameter: ALL weights train, so it is NOT an adapter run and carries no LoRA fields.
        if self.adapter.method != AdapterMethod.full_finetune:
            raise ValueError("full-parameter fine-tuning requires adapter.method='full_finetune'")
        if any(
            value is not None
            for value in (
                self.adapter.lora_r,
                self.adapter.lora_alpha,
                self.adapter.lora_dropout,
                self.adapter.target_modules,
                self.adapter.bias,
            )
        ):
            raise ValueError("a full-parameter fine-tune carries no LoRA adapter fields")
        # Trains real weights, so it must be UNQUANTIZED (no 4-bit frozen base) with matching dtypes.
        if self.precision.quantized_storage_format != QuantizationMode.none:
            raise ValueError("full-parameter fine-tuning must be unquantized (no 4-bit storage)")
        if self.bnb_4bit_use_double_quant:
            raise ValueError("double quantization is invalid for unquantized full-parameter execution")
        if self.precision.weight_storage_dtype != self.precision.forward_compute_dtype:
            raise ValueError(
                "the first-party unquantized trainer requires weight and forward dtypes to match"
            )
        if self.batching.fallback_grad_accumulation_steps is None:
            raise ValueError("the first-party trainer requires exact gradient accumulation")
        expected_token_target = (
            self.sequence.max_sequence_len
            * self.batching.micro_batch_size
            * self.batching.fallback_grad_accumulation_steps
        )
        if self.batching.supervised_token_accumulation_target != expected_token_target:
            raise ValueError(
                "the fixed-microbatch trainer requires its advisory token target to be derived exactly"
            )
        if self.sequence.buckets:
            raise ValueError("the first-party trainer does not implement sequence buckets")
        if self.sequence.packing != self.data.packing:
            raise ValueError("sequence and data packing policies must match")
        if not self.sequence.truncation_allowed and self.data.truncation_policy == "allow":
            raise ValueError(
                "sequence.truncation_allowed is False but data.truncation_policy is 'allow' - a config "
                "that declares no truncation yet permits it at runtime would silently truncate"
            )
        if any(
            value is None
            for value in (
                self.optimizer.weight_decay,
                self.optimizer.lr_scheduler,
                self.optimizer.warmup_ratio,
            )
        ):
            raise ValueError("the first-party trainer requires all optimizer defaults")
        if self.checkpoint_policy.cadence_seconds is not None:
            raise ValueError("the first-party trainer does not implement time-based checkpoints")
        # Full-parameter checkpoints the FULL model state (not an adapter delta).
        if self.checkpoint_policy.impl != CheckpointImpl.full_state:
            raise ValueError("full-parameter fine-tuning checkpoints the full model state")
        if self.save_strategy == "steps":
            if self.checkpoint_policy.cadence_optimizer_steps is None:
                raise ValueError("step checkpointing requires an optimizer-step cadence")
        elif (
            self.checkpoint_policy.cadence_optimizer_steps is not None
            or self.checkpoint_policy.keep_last is not None
        ):
            raise ValueError("disabled checkpointing cannot carry cadence or retention settings")
        # Full-parameter emits a FULL model, never a PEFT adapter.
        if self.export_format != ExportFormat.merged_safetensors:
            raise ValueError("full-parameter fine-tuning emits a merged full model, not a PEFT adapter")
        external_package = self.attention.flash_attention_package
        if external_package is not None:
            exact_packages = {
                (item.name.lower(), item.version)
                for item in self.trainer_interface.package_versions
            }
            if (external_package.name.lower(), external_package.version) not in exact_packages:
                raise ValueError(
                    "the sealed flash-attention package must appear in the trainer package versions"
                )
        return self


class ReferenceModelBinding(ContractModel):
    """The frozen reference policy an offline DPO run scores its trainable policy against.

    Only ``frozen_base`` is sealed in this slice: the reference IS the same quantized base with the
    trainable PEFT adapter disabled, so TRL computes reference log-probs by turning the adapter off and
    no second model is loaded - nothing beyond the already-sealed base/adapter needs an execution-input
    binding. Chaining a previously-trained adapter as the reference (a future ``prior_adapter`` mode) is
    deferred to the worker slice, where it must carry its OWN immutable ``ExecutionInputBinding``
    (location + content digest) so its bytes are covered by the execution-input verification path - a
    bare hash ref would not be loadable or verifiable. ``precompute_ref_log_probs`` caches the reference
    log-probs once (a memory/throughput trade the worker honors verbatim)."""

    mode: Literal["frozen_base"] = "frozen_base"
    precompute_ref_log_probs: bool = False


class PreferenceOptimizationSpec(ContractModel):
    """The offline preference-optimization loss (TRL ``DPOConfig``): the KL strength ``beta``, the
    ``loss_type`` variant, conservative ``label_smoothing`` for noisy preferences, and the frozen
    reference binding. Kept off :class:`PreferenceDataPolicy` (which is only the data contract) so the
    data policy stays reusable by a non-DPO preference method later."""

    objective: Literal["dpo"] = "dpo"
    beta: float = Field(default=0.1, gt=0)
    # Only the canonical DPO sigmoid loss is sealed here. Other preference losses (e.g. hinge, IPO) are
    # DISTINCT objectives in the catalog - adding one means adding its objective + provenance, not just
    # a loss string under an ``objective="dpo"`` seal - so they are deferred, not silently mislabeled.
    loss_type: Literal["sigmoid"] = "sigmoid"
    label_smoothing: float = Field(default=0.0, ge=0, lt=0.5)
    reference_model: ReferenceModelBinding
    # The seq-4096 memory lever: the worker sums each response's log-probs in SEQUENCE sub-chunks of this
    # size, each gradient-checkpointed, so only [chunk x vocab] logits are ever materialized - never the
    # full [seq x vocab]. This is what lets 4B DPO reach seq 4096 on a 12GB card (measured 9.99 GiB);
    # trl and off-the-shelf liger (batch-only chunking) cap at ~seq 1024. A per-card tuning knob.
    sequence_chunk_size: int = Field(default=512, ge=1)
    # Length-normalize the per-response log-prob (mean) so the implicit reward margin does not scale with
    # response length; the production default. False sums (unnormalized), which saturates fast on long
    # responses.
    average_log_prob: bool = True


_DEFAULT_REWARD_MIN_HELDOUT_ACCURACY = 0.5
_DEFAULT_REWARD_MIN_HELDOUT_PAIRS = 2


def normalize_reward_spec_hash_payload(reward_payload: dict[str, Any]) -> None:
    """Omit default reward promotion-gate fields from hash payloads so already-sealed plans keep
    their historical hashes while non-default thresholds remain hash-sealed."""
    if reward_payload.get("min_heldout_accuracy") == _DEFAULT_REWARD_MIN_HELDOUT_ACCURACY:
        reward_payload.pop("min_heldout_accuracy", None)
    if reward_payload.get("min_heldout_pairs") == _DEFAULT_REWARD_MIN_HELDOUT_PAIRS:
        reward_payload.pop("min_heldout_pairs", None)


class RewardModelingSpec(ContractModel):
    """The reward-model training shape for a PAIRWISE (Bradley-Terry) reward model - the sibling of
    :class:`PreferenceOptimizationSpec` for the ``reward_model`` execution variant. Kept off
    :class:`PreferenceDataPolicy` (reused verbatim as the chosen/rejected data contract) so the data
    policy stays method-agnostic. A reward model's output is a NEW artifact family: a scalar SCORE HEAD
    over the base (a SEQ_CLS ``num_labels=1`` projection), NOT a policy adapter and NOT causal-LM
    generation.

    Only the pairwise Bradley-Terry family is admitted here; scalar-pointwise / process / outcome /
    generative-verifier reward families are DISTINCT (different output artifacts + eval semantics) and are
    added as their own specs + objectives, never silently under this seal (each gates independently)."""

    family: Literal["pairwise"] = "pairwise"
    # Bradley-Terry pairwise ranking loss: -log sigmoid(score(chosen) - score(rejected) - margin).
    loss_type: Literal["bradley_terry"] = "bradley_terry"
    # Pool the base's final hidden state at the last non-pad token into the scalar score (the standard
    # sequence-reward pooling); the head is a single linear projection to one logit.
    score_pooling: Literal["last_token"] = "last_token"
    # Sealed so downstream RL stages (S5c) read the reward direction instead of assuming it: a higher
    # score means a better response.
    output_direction: Literal["higher_is_better"] = "higher_is_better"
    # The Bradley-Terry margin (0 = the plain chosen>rejected objective); a positive value demands a
    # minimum score gap between chosen and rejected.
    margin: float = Field(default=0.0, ge=0)
    # Sealed promotion gate thresholds: held-out pairwise ranking accuracy must strictly exceed
    # min_heldout_accuracy (0.5 is chance-level ranking and fails), and at least min_heldout_pairs
    # held-out pairs must be evaluated.
    min_heldout_accuracy: float = Field(default=0.5, ge=0.0, le=1.0)
    min_heldout_pairs: int = Field(default=2, ge=1)


class ResolvedRewardExecutionConfiguration(ContractModel):
    """The hash-sealed configuration for a pairwise reward-model run - the sibling of
    :class:`ResolvedExecutionConfiguration` for the ``reward_model`` execution variant (RL slice S5a-1).

    Like the DPO seal, it reuses every shared execution sub-spec (placement / precision / attention /
    adapter / optimizer / sequence / batching / checkpoint / schedule / trainer interface) and reuses the
    :class:`PreferenceDataPolicy` (a reward model trains on the SAME chosen/rejected pairs), adding only
    a :class:`RewardModelingSpec`. It binds the declared ``reward_model`` objective. Two things differ
    from every policy config: the adapter task type is ``SEQ_CLS`` (a scalar score head, not
    ``CAUSAL_LM``), and the export format is ``reward_model`` (a new artifact family, not an adapter).

    Carried on ``RunPlan.resolved_reward_execution`` (a plan holds EXACTLY ONE execution config). The
    contract + resolver are the control plane; EXECUTION (the reward-head trainer branch + a
    workload-verified run + the promoting wheel) remains gated - ``reward_model`` stays
    ``contract_validated`` until a measured run promotes it."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    configuration_id: str = Field(pattern=_ID)
    configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_ref: Ref
    environment_binding: Literal["profile_snapshot", "managed_lock"]
    capability_report_ref: Ref
    inputs: ExecutionInputs
    objective_ref: Ref
    runtime_mode: Literal["training", "cpu_toy"]
    precision: PrecisionExecutionPolicy
    attention: AttentionExecutionPolicy
    device_map: list[DeviceMapEntry] = Field(min_length=1)
    adapter: AdapterSpec
    optimizer: OptimizerSpec
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    schedule: TrainingSchedule
    data: PreferenceDataPolicy
    reward: RewardModelingSpec
    trainer_interface: TrainerInterfacePolicy
    export_format: ExportFormat
    trust_remote_code: Literal[False] = False
    use_safetensors: Literal[True] = True
    bnb_4bit_use_double_quant: bool
    # A reward model is a scalar SCORE HEAD over the base - a SEQ_CLS (num_labels=1) task, never the
    # CAUSAL_LM policy task every other config locks.
    adapter_task_type: Literal["SEQ_CLS"] = "SEQ_CLS"
    save_strategy: Literal["no", "steps"] = "steps"
    gradient_checkpointing: bool = True
    output_dir: str = Field(min_length=1)
    output_layout: Literal["run_scoped_v1"] = "run_scoped_v1"
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_reward_configuration(self) -> ResolvedRewardExecutionConfiguration:
        # Enforced independently of the byte-locked SFT/DPO validators so the seals stay decoupled.
        for label, ref in (
            ("backend_ref", self.backend_ref),
            ("environment_ref", self.environment_ref),
            ("capability_report_ref", self.capability_report_ref),
            ("objective_ref", self.objective_ref),
        ):
            if not _is_pinned_ref(ref):
                raise ValueError(f"resolved reward execution {label} must be hash-pinned")
        if self.backend_ref.id != "corpus_studio":
            raise ValueError(
                "resolved reward execution requires the first-party corpus_studio worker backend"
            )
        # The only admitted reward shape is the pairwise Bradley-Terry reward model, so the seal binds
        # the 'reward_model' objective; a config whose loss lineage disagrees is refused. Verifying
        # objective_ref.hash against the sealed catalog is the resolver/runner's job.
        if self.objective_ref.id != "reward_model":
            raise ValueError(
                "reward execution must bind the 'reward_model' objective (the only admitted reward shape)"
            )
        if self.export_format != ExportFormat.reward_model:
            raise ValueError("reward execution must export the 'reward_model' artifact family")
        # Restrict the seal to exactly the declared shape - a QLoRA (SEQ_CLS scalar head) over a 4-bit
        # base - so a non-QLoRA / non-4-bit reward config is refused rather than left
        # contract-valid-but-unadmittable (mirrors the DPO shape enforcement; the variant envelope
        # declares requires_peft_adapter=True and no full-parameter shape).
        if self.adapter.method != AdapterMethod.qlora:
            raise ValueError("the reward model requires the qlora adapter method")
        if self.precision.quantized_storage_format not in {
            QuantizationMode.int4,
            QuantizationMode.nf4,
        }:
            raise ValueError("the reward model requires a 4-bit quantized base (int4 or nf4)")
        # A reward model scores discrete prompt+response pairs; it never packs sequences.
        if self.sequence.packing:
            raise ValueError("reward modeling does not pack sequences")
        # The sealed reward length budget must fit the sealed sequence window (PreferenceDataPolicy
        # already guarantees max_prompt_length < max_length).
        if self.data.max_length > self.sequence.max_sequence_len:
            raise ValueError("data.max_length must fit within the sealed sequence length")
        # No-silent-truncation cross-check (same contradiction the SFT / DPO siblings refuse).
        if not self.sequence.truncation_allowed and self.data.truncation_policy == "allow":
            raise ValueError(
                "sequence.truncation_allowed is False but data.truncation_policy is 'allow' - a config "
                "that declares no truncation yet permits it at runtime would silently truncate"
            )
        # One reproducible sample order: the reward data policy's seed and the top-level execution data
        # seed must agree, so a worker cannot honor two different orderings.
        if self.data.data_seed != self.data_seed:
            raise ValueError(
                "the reward data_seed and the top-level data_seed must match for one reproducible "
                "sample order"
            )
        environment_hash = self.environment_ref.hash
        assert environment_hash is not None and environment_hash.value is not None
        if (
            self.environment_binding == "profile_snapshot"
            and self.environment_ref.id != environment_hash.value
        ):
            raise ValueError(
                "a profile_snapshot reward execution must name the environment by its own hash"
            )
        return self


class RolloutSpec(ContractModel):
    """The GENERATION phase of an on-policy RL run (S5b): how completions are sampled from the current
    policy to form the experience the update is computed over. Sampling MUST be stochastic (temperature > 0)
    - a greedy rollout collapses the group and yields a zero-variance GRPO advantage. ``rollouts_per_prompt``
    is the GRPO group size (>= 2 so the group-relative advantage is defined). Generation runs on the
    sanctioned worker decode path, never an unsanctioned generation path."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    sampling_temperature: float = Field(gt=0)
    sampling_top_p: float = Field(gt=0, le=1)
    max_new_tokens: int = Field(ge=1)
    rollouts_per_prompt: int = Field(ge=2)
    decode_policy: Literal["sanctioned_worker_decode"] = "sanctioned_worker_decode"


class ExperienceSource(ContractModel):
    """The on-policy experience buffer + the PROMPT dataset identity it draws from (S5b). ``mode`` is
    ``on_policy``: completions are generated FRESH from the current policy each iteration (a streaming
    source distinct from a static dataset - it ties to the G2 data-cursor gap), never replayed
    (off-policy replay is a later variant). It seals the resolved PROMPT-dataset schema identity
    (``schema_id`` + ``schema_version`` + ``schema_sha256``, the content digest) + the prompt formatter +
    the prompt length budget, so an over-length prompt is refused (never silently truncated), exactly like
    the preference / SFT data policies. Prompts only - NOT chosen/rejected pairs."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    mode: Literal["on_policy"] = "on_policy"
    schema_id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    schema_sha256: str = Field(pattern=SHA256_PATTERN)
    formatter_id: str = Field(min_length=1)
    formatter_sha256: str = Field(pattern=SHA256_PATTERN)
    chat_template_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    max_prompt_length: int = Field(ge=1)
    truncation_policy: Literal["refuse", "allow"] = "refuse"
    data_seed: int = Field(default=42, ge=0)


class RewardSourceRef(ContractModel):
    """The hash-pinned reference to what scores each rollout (S5b). A reward model produced by the S5a
    reward vertical is the primary source, served for inference-only scoring; rule / verifier rewards and
    an RLAIF judge (Evaluation Studio's judge under the provider policy) are the declared alternatives.
    ``reward_ref`` hash-pins the reward ADAPTER (its safetensors digest) so a run cannot silently swap the
    reward function.

    A ``served_reward_model`` additionally seals (a) the LOADABLE identity the worker reconstructs the
    scorer from - ``reward_base_model`` (the base the SEQ_CLS reward adapter sits on) + ``reward_adapter_location``
    (the reward adapter directory) - and (b) ``provenance_manifest_ref``, the reward run's ``RunManifest``
    whose supervisor-admitted ``reward_success_evidence`` PROVES the source came from a workload_verified
    reward run. The resolver / runner verify that provenance; this contract only requires it be present +
    pinned. Non-served kinds leave the served-model fields unset."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    kind: Literal["served_reward_model", "verifier", "process_reward", "rlaif_judge"]
    reward_ref: Ref
    higher_is_better: bool = True
    reward_base_model: str | None = Field(default=None, exclude_if=lambda value: value is None)
    reward_base_binding: ExecutionInputBinding | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reward_tokenizer_binding: ExecutionInputBinding | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reward_adapter_location: str | None = Field(default=None, exclude_if=lambda value: value is None)
    reward_adapter_config_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    provenance_manifest_ref: Ref | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _validate_reward_source(self) -> RewardSourceRef:
        if not _is_pinned_ref(self.reward_ref):
            raise ValueError("reward source reference must be hash-pinned")
        if (self.reward_base_binding is None) != (self.reward_tokenizer_binding is None):
            raise ValueError(
                "reward_base_binding and reward_tokenizer_binding must be sealed together"
            )
        if self.reward_base_binding is not None:
            if self.reward_base_binding.kind != "model":
                raise ValueError("reward_base_binding must have kind='model'")
            if self.reward_base_model and self.reward_base_model != self.reward_base_binding.location:
                raise ValueError(
                    "reward_base_model must match reward_base_binding.location when both are set"
                )
        if self.reward_tokenizer_binding is not None:
            if self.reward_tokenizer_binding.kind != "tokenizer":
                raise ValueError("reward_tokenizer_binding must have kind='tokenizer'")
        if self.reward_adapter_config_sha256 is not None:
            digest = self.reward_adapter_config_sha256
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("reward_adapter_config_sha256 must be a 64-char lowercase hex sha256")
        if self.kind == "served_reward_model":
            # A served reward model must carry enough to be RECONSTRUCTED + must prove its provenance.
            if not self.reward_base_model and self.reward_base_binding is None:
                raise ValueError(
                    "a served reward model must seal reward_base_model (to reconstruct the scorer)"
                )
            if not self.reward_adapter_location:
                raise ValueError("a served reward model must seal reward_adapter_location")
            if self.provenance_manifest_ref is None or not _is_pinned_ref(self.provenance_manifest_ref):
                raise ValueError(
                    "a served reward model must bind a hash-pinned provenance RunManifest (proving it "
                    "came from an admitted reward run)"
                )
        return self


_DEFAULT_ROLLOUT_MAX_HELDOUT_KL = 0.05
_DEFAULT_ROLLOUT_MIN_HELDOUT_REWARD_LIFT = 0.0


def normalize_stability_controller_hash_payload(stability_payload: dict[str, Any]) -> None:
    """Omit default rollout promotion-gate fields from hash payloads so already-sealed plans keep
    their historical hashes while non-default thresholds remain hash-sealed."""
    if stability_payload.get("max_heldout_kl") == _DEFAULT_ROLLOUT_MAX_HELDOUT_KL:
        stability_payload.pop("max_heldout_kl", None)
    if (
        stability_payload.get("min_heldout_reward_lift")
        == _DEFAULT_ROLLOUT_MIN_HELDOUT_REWARD_LIFT
    ):
        stability_payload.pop("min_heldout_reward_lift", None)


class StabilityController(ContractModel):
    """The sealed on-policy stability controls (S5b) - the guardrails that keep an on-policy update from
    reward-hacking or collapsing. The KL-to-reference penalty anchors the policy to the frozen base; the
    entropy bonus preserves exploration; advantage normalization stabilizes the group-relative signal; the
    clip range bounds the per-step policy change. Sealed like any execution field - no silent defaults."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    kl_coefficient: float = Field(ge=0)
    kl_target: float | None = Field(default=None, gt=0)
    entropy_bonus: float = Field(default=0.0, ge=0)
    advantage_normalization: bool = True
    clip_range: float = Field(gt=0)
    # Explicit held-out promotion-gate bounds (never derived from kl_coefficient).
    max_heldout_kl: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)
    min_heldout_reward_lift: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _refuse_unimplemented_kl_target(self) -> StabilityController:
        if self.kl_target is not None:
            raise ValueError(
                "kl_target is not supported until an adaptive KL controller consumes it; "
                "set max_heldout_kl to configure the held-out KL ceiling"
            )
        return self


class PolicyOptimizationSpec(ContractModel):
    """The on-policy optimization algorithm (S5b). GRPO (group-relative advantage) needs NO critic - it is
    the cheaper shape that fits the 12 GB envelope like DPO/reward did; PPO (a clipped surrogate with a
    value head) is the S5c follow-up. The reference model is the frozen base reached via
    ``disable_adapter`` (the DPO pattern), so no separate reference weights are stored."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    algorithm: Literal["grpo", "ppo"] = "grpo"
    use_critic: bool = False

    @model_validator(mode="after")
    def _validate_policy_optimization(self) -> PolicyOptimizationSpec:
        # GRPO's group-relative advantage replaces the value function, so it must NOT carry a critic; PPO
        # requires one. Keeps the two shapes from being silently mixed.
        if self.algorithm == "grpo" and self.use_critic:
            raise ValueError("GRPO uses a group-relative advantage and must not carry a critic")
        if self.algorithm == "ppo" and not self.use_critic:
            raise ValueError("PPO requires a critic (value head)")
        return self


# The LR schedules the GRPO loop can construct via transformers.get_scheduler with ONLY
# (num_warmup_steps, num_training_steps) - for ANY positive learning rate - AND drive with a metric-free
# scheduler.step() each optimizer step. An ALLOWLIST (not a reduce_lr_on_plateau blacklist): a typo or any
# other unsupported value must fail closed at planning, not raise inside get_scheduler at runtime.
# Deliberately EXCLUDED: reduce_lr_on_plateau (step() needs a metric); schedules that need
# scheduler_specific_kwargs the loop does not pass (cosine_with_min_lr needs min_lr; warmup_stable_decay
# needs num_stable_steps/num_decay_steps); and polynomial (its lr_end defaults to 1e-7 and raises unless the
# initial LR exceeds it - a floor the loop does not seal/pass). Kept as literal strings so the dependency-light
# contract needs no transformers import; extend it (with the plumbing) when the loop seals a schedule's args.
_ROLLOUT_LR_SCHEDULERS = frozenset({
    "constant",
    "constant_with_warmup",
    "linear",
    "cosine",
    "cosine_with_restarts",
    "inverse_sqrt",
})


class ResolvedRolloutExecutionConfiguration(ContractModel):
    """The hash-sealed configuration for an on-policy RL run - the sibling of
    :class:`ResolvedExecutionConfiguration` for the ``on_policy_rl`` execution variant (RL slice S5b,
    gated L1 design #839).

    Like the reward seal, it reuses every shared execution sub-spec (placement / precision / attention /
    adapter / optimizer / sequence / batching / checkpoint / schedule / trainer interface) and adds the
    on-policy specs: a :class:`RolloutSpec` (generation), an :class:`ExperienceSource` (on-policy prompt
    stream), a :class:`RewardSourceRef` (what scores rollouts), a :class:`StabilityController`
    (KL/entropy/clip), and a :class:`PolicyOptimizationSpec` (GRPO now, PPO in S5c). Unlike reward it
    trains a CAUSAL_LM POLICY adapter (``adapter_task_type='CAUSAL_LM'``) and exports an ``adapter_peft``
    artifact - a policy, not a score head.

    Carried on ``RunPlan.resolved_rollout_execution`` (a plan holds EXACTLY ONE execution config). The
    contract is the control plane; EXECUTION (the rollout+reward+GRPO worker + a workload-verified run)
    stays gated - ``on_policy_rl`` remains ``contract_validated`` until a measured run promotes it."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    configuration_id: str = Field(pattern=_ID)
    configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_ref: Ref
    environment_binding: Literal["profile_snapshot", "managed_lock"]
    capability_report_ref: Ref
    inputs: ExecutionInputs
    objective_ref: Ref
    runtime_mode: Literal["training", "cpu_toy"]
    precision: PrecisionExecutionPolicy
    attention: AttentionExecutionPolicy
    device_map: list[DeviceMapEntry] = Field(min_length=1)
    adapter: AdapterSpec
    optimizer: OptimizerSpec
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    schedule: TrainingSchedule
    experience: ExperienceSource
    rollout: RolloutSpec
    reward_source: RewardSourceRef
    stability: StabilityController
    policy_optimization: PolicyOptimizationSpec
    trainer_interface: TrainerInterfacePolicy
    export_format: ExportFormat
    trust_remote_code: Literal[False] = False
    use_safetensors: Literal[True] = True
    bnb_4bit_use_double_quant: bool
    # On-policy RL trains a POLICY (a causal-LM PEFT adapter), never the reward model's SEQ_CLS score head.
    adapter_task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"
    save_strategy: Literal["no", "steps"] = "steps"
    gradient_checkpointing: bool = True
    output_dir: str = Field(min_length=1)
    output_layout: Literal["run_scoped_v1"] = "run_scoped_v1"
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_rollout_configuration(self) -> ResolvedRolloutExecutionConfiguration:
        # Enforced independently of the byte-locked SFT/DPO/reward validators so the seals stay decoupled.
        for label, ref in (
            ("backend_ref", self.backend_ref),
            ("environment_ref", self.environment_ref),
            ("capability_report_ref", self.capability_report_ref),
            ("objective_ref", self.objective_ref),
        ):
            if not _is_pinned_ref(ref):
                raise ValueError(f"resolved rollout execution {label} must be hash-pinned")
        if self.backend_ref.id != "corpus_studio":
            raise ValueError(
                "resolved rollout execution requires the first-party corpus_studio worker backend"
            )
        # The only admitted on-policy shape in S5b is GRPO bound to the 'grpo' objective; PPO + the other
        # reward-source kinds are the S5c/later slices, refused here rather than left contract-valid-but-
        # unadmittable.
        if self.objective_ref.id != "grpo":
            raise ValueError(
                "on-policy RL execution must bind the 'grpo' objective (the only admitted shape in S5b)"
            )
        if self.policy_optimization.algorithm != "grpo":
            raise ValueError("on-policy RL currently admits only the GRPO shape (PPO is the S5c slice)")
        if self.reward_source.kind != "served_reward_model":
            raise ValueError(
                "on-policy RL currently admits only a served reward-model source (verifier / RLAIF later)"
            )
        # The policy is a QLoRA CAUSAL_LM adapter over a 4-bit base (mirrors the DPO/reward shape locks).
        if self.export_format != ExportFormat.adapter_peft:
            raise ValueError("on-policy RL exports a PEFT policy adapter ('adapter_peft')")
        if self.adapter.method != AdapterMethod.qlora:
            raise ValueError("on-policy RL requires the qlora adapter method")
        if self.precision.quantized_storage_format not in {
            QuantizationMode.int4,
            QuantizationMode.nf4,
        }:
            raise ValueError("on-policy RL requires a 4-bit quantized base (int4 or nf4)")
        # The GRPO loop constructs the LR scheduler via get_scheduler and steps it with NO metric each
        # optimizer step. Enforce an ALLOWLIST in the CONTRACT (not only the resolver) so a hand-built /
        # imported plan validated straight from JSON cannot seal a metric-driven schedule (reduce_lr_on_plateau)
        # OR a typo/unsupported value that would raise inside get_scheduler at runtime.
        if (
            self.optimizer.lr_scheduler is not None
            and self.optimizer.lr_scheduler not in _ROLLOUT_LR_SCHEDULERS
        ):
            raise ValueError(
                f"on-policy RL lr_scheduler {self.optimizer.lr_scheduler!r} is not a supported schedule-only "
                f"scheduler (the GRPO loop steps with no metric); use one of "
                f"{sorted(_ROLLOUT_LR_SCHEDULERS)}"
            )
        # On-policy RL scores discrete prompt+completion sequences; it never packs.
        if self.sequence.packing:
            raise ValueError("on-policy RL does not pack sequences")
        # The prompt budget + the generation budget must fit the sealed sequence window.
        if self.experience.max_prompt_length + self.rollout.max_new_tokens > self.sequence.max_sequence_len:
            raise ValueError(
                "experience.max_prompt_length + rollout.max_new_tokens must fit the sealed sequence length"
            )
        # No-silent-truncation cross-check (same contradiction the SFT / DPO / reward siblings refuse).
        if not self.sequence.truncation_allowed and self.experience.truncation_policy == "allow":
            raise ValueError(
                "sequence.truncation_allowed is False but experience.truncation_policy is 'allow' - a "
                "config that declares no truncation yet permits it at runtime would silently truncate"
            )
        # One reproducible sample order: the experience seed and the top-level execution data seed agree.
        if self.experience.data_seed != self.data_seed:
            raise ValueError(
                "the experience data_seed and the top-level data_seed must match for one reproducible "
                "sample order"
            )
        # Fail-closed rather than assert (asserts strip under python -O): the earlier hash-pin loop already
        # guarantees environment_ref is pinned, so this only guards the profile_snapshot value comparison.
        environment_hash = self.environment_ref.hash
        if self.environment_binding == "profile_snapshot":
            if environment_hash is None or environment_hash.value is None:
                raise ValueError(
                    "a profile_snapshot rollout execution requires a hash-pinned environment_ref"
                )
            if self.environment_ref.id != environment_hash.value:
                raise ValueError(
                    "a profile_snapshot rollout execution must name the environment by its own hash"
                )
        return self


class ResolvedPreferenceExecutionConfiguration(ContractModel):
    """The hash-sealed configuration for an offline preference-optimization (DPO) run - the sibling of
    :class:`ResolvedExecutionConfiguration` for the ``preference_dpo`` execution variant.

    The dense-QLoRA-SFT seal is byte-locked two ways (its own ``configuration_hash`` AND a committed
    semantic golden over its full field set), so DPO's execution semantics live on THIS separate
    contract, never as new fields on the SFT config. It reuses every shared execution sub-spec
    (placement / precision / attention / adapter / optimizer / sequence / batching / checkpoint /
    schedule / trainer interface) and adds only what DPO needs: a :class:`PreferenceDataPolicy` (never
    the SFT ``TrainingDataPolicy``) and a :class:`PreferenceOptimizationSpec` (beta / loss / reference).

    Carried on ``RunPlan.resolved_preference_execution`` (a plan holds EITHER the SFT config OR this
    one, never both). The matching adapter-based ``dpo_qlora`` objective exists and the admission gate
    binds the ``preference_dpo`` variant to it; the resolver (a later control-plane step) populates
    ``objective_ref`` with that objective's sealed identity - the pure contract cannot dereference the
    registry itself. What remains gated is EXECUTION: the ``DPOTrainer`` branch, a workload-verified 4B
    run, and the milestone wheel that promotes ``preference_dpo`` to ``workload_verified``.
    ``trainer_interface`` is reused as an execution-shaped placeholder; the exact ``DPOConfig`` trainer
    surface (distinct from ``SFTConfig``) is sealed with the ``DPOTrainer`` branch, since the contract is
    not yet executable."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    configuration_id: str = Field(pattern=_ID)
    configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_ref: Ref
    environment_binding: Literal["profile_snapshot", "managed_lock"]
    capability_report_ref: Ref
    inputs: ExecutionInputs
    objective_ref: Ref
    runtime_mode: Literal["training", "cpu_toy"]
    precision: PrecisionExecutionPolicy
    attention: AttentionExecutionPolicy
    device_map: list[DeviceMapEntry] = Field(min_length=1)
    adapter: AdapterSpec
    optimizer: OptimizerSpec
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    schedule: TrainingSchedule
    data: PreferenceDataPolicy
    preference: PreferenceOptimizationSpec
    trainer_interface: TrainerInterfacePolicy
    export_format: ExportFormat
    trust_remote_code: Literal[False] = False
    use_safetensors: Literal[True] = True
    bnb_4bit_use_double_quant: bool
    adapter_task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"
    save_strategy: Literal["no", "steps"] = "steps"
    gradient_checkpointing: bool = True
    output_dir: str = Field(min_length=1)
    output_layout: Literal["run_scoped_v1"] = "run_scoped_v1"
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_preference_configuration(self) -> ResolvedPreferenceExecutionConfiguration:
        # Shared safety invariants are enforced independently here rather than by refactoring the
        # byte-locked SFT validator - the two seals stay decoupled so a change to one can never perturb
        # the other's hash.
        for label, ref in (
            ("backend_ref", self.backend_ref),
            ("environment_ref", self.environment_ref),
            ("capability_report_ref", self.capability_report_ref),
            ("objective_ref", self.objective_ref),
        ):
            if not _is_pinned_ref(ref):
                raise ValueError(f"resolved preference execution {label} must be hash-pinned")
        # This config seals first-party trainer behavior; a RunPlan that carries it additionally enforces
        # the runner lane, but the seal itself refuses a non-corpus_studio backend so a standalone config
        # can never name a wrong (e.g. echo) backend.
        if self.backend_ref.id != "corpus_studio":
            raise ValueError(
                "resolved preference execution requires the first-party corpus_studio worker backend"
            )
        # The only admitted preference shape is QLoRA-DPO, so the seal must bind the dpo_qlora objective -
        # a config whose loss semantics disagree with its objective lineage is refused. This is the id
        # check the pure contract can make; verifying objective_ref.hash against the sealed catalog is the
        # resolver/runner's job (the DPO resolver milestone wires it, as the SFT path already does).
        if self.objective_ref.id != "dpo_qlora":
            raise ValueError(
                "preference execution must bind the 'dpo_qlora' objective (the only admitted preference "
                "shape)"
            )
        environment_hash = self.environment_ref.hash
        assert environment_hash is not None and environment_hash.value is not None
        if (
            self.environment_binding == "profile_snapshot"
            and self.environment_ref.id != environment_hash.value
        ):
            raise ValueError("profile-snapshot environment identity must be its content hash")
        if (
            self.environment_binding == "managed_lock"
            and self.environment_ref.id == environment_hash.value
        ):
            raise ValueError("managed-lock environment identity must name the managed environment")
        keys = [item.module for item in self.device_map]
        if keys != sorted(set(keys)) or "" not in keys:
            raise ValueError("device_map must be sorted, unique, and bind the root module")
        if self.runtime_mode == "cpu_toy" and self.device_map != [
            DeviceMapEntry(module="", device="cpu")
        ]:
            raise ValueError("cpu_toy execution must bind the entire model to CPU")
        # The dpo_qlora objective this seal binds requires the qlora adaptation over a 4-bit base
        # (int4/nf4). Restrict the seal to exactly that: the reference is the frozen 4-bit base with the
        # PEFT adapter disabled. Full-parameter DPO and plain LoRA/DoRA (or any non-4-bit base) have no
        # admitting objective and are refused - not left contract-valid-but-unadmittable.
        if self.adapter.method != AdapterMethod.qlora:
            raise ValueError("QLoRA-DPO requires the qlora adapter method")
        if self.precision.quantized_storage_format not in {
            QuantizationMode.int4,
            QuantizationMode.nf4,
        }:
            raise ValueError("QLoRA-DPO requires a 4-bit quantized base (int4 or nf4)")
        if any(
            value is None
            for value in (
                self.adapter.lora_r,
                self.adapter.lora_alpha,
                self.adapter.lora_dropout,
                self.adapter.target_modules,
                self.adapter.bias,
            )
        ):
            raise ValueError("LoRA-family execution must seal every adapter default")
        if self.precision.master_weight_dtype is None:
            raise ValueError("LoRA-family execution must seal the trainable master-weight dtype")
        if (
            self.precision.quantized_storage_format == QuantizationMode.none
            and self.precision.weight_storage_dtype != self.precision.forward_compute_dtype
        ):
            raise ValueError(
                "the first-party unquantized trainer requires weight and forward dtypes to match"
            )
        if (
            self.precision.quantized_storage_format != QuantizationMode.none
            and self.precision.dequantization_dtype != self.precision.forward_compute_dtype
        ):
            raise ValueError(
                "the first-party quantized trainer requires dequantization and forward dtypes to match"
            )
        if self.batching.fallback_grad_accumulation_steps is None:
            raise ValueError("the first-party trainer requires exact gradient accumulation")
        expected_token_target = (
            self.sequence.max_sequence_len
            * self.batching.micro_batch_size
            * self.batching.fallback_grad_accumulation_steps
        )
        if self.batching.supervised_token_accumulation_target != expected_token_target:
            raise ValueError(
                "the fixed-microbatch trainer requires its advisory token target to be derived exactly"
            )
        if self.sequence.buckets:
            raise ValueError("the first-party trainer does not implement sequence buckets")
        # DPO renders discrete prompt+chosen / prompt+rejected pairs; it never packs sequences.
        if self.sequence.packing:
            raise ValueError("preference optimization does not pack sequences")
        # The sealed DPO length budget must fit the sealed sequence window (PreferenceDataPolicy already
        # guarantees max_prompt_length < max_length).
        if self.data.max_length > self.sequence.max_sequence_len:
            raise ValueError("data.max_length must fit within the sealed sequence length")
        # No-silent-truncation cross-check (same contradiction the SFT sibling refuses): a config that
        # declares over-length pairs make it invalid yet permits truncation at runtime would silently
        # truncate a preference pair.
        if not self.sequence.truncation_allowed and self.data.truncation_policy == "allow":
            raise ValueError(
                "sequence.truncation_allowed is False but data.truncation_policy is 'allow' - a config "
                "that declares no truncation yet permits it at runtime would silently truncate"
            )
        # One reproducible sample order: the preference data policy's seed and the top-level execution
        # data seed must agree, so a worker cannot honor two different orderings.
        if self.data.data_seed != self.data_seed:
            raise ValueError(
                "the preference data_seed and the top-level data_seed must match for one reproducible "
                "sample order"
            )
        if any(
            value is None
            for value in (
                self.optimizer.weight_decay,
                self.optimizer.lr_scheduler,
                self.optimizer.warmup_ratio,
            )
        ):
            raise ValueError("the first-party trainer requires all optimizer defaults")
        if self.checkpoint_policy.cadence_seconds is not None:
            raise ValueError("the first-party trainer does not implement time-based checkpoints")
        if self.checkpoint_policy.reload_verify:
            raise ValueError(
                "the first-party trainer does not implement checkpoint reload verification"
            )
        if self.checkpoint_policy.impl != CheckpointImpl.adapter_only:
            raise ValueError("the first-party trainer implements adapter-only checkpoints")
        if self.save_strategy == "steps":
            if self.checkpoint_policy.cadence_optimizer_steps is None:
                raise ValueError("step checkpointing requires an optimizer-step cadence")
        elif (
            self.checkpoint_policy.cadence_optimizer_steps is not None
            or self.checkpoint_policy.keep_last is not None
        ):
            raise ValueError("disabled checkpointing cannot carry cadence or retention settings")
        quantized = self.precision.quantized_storage_format != QuantizationMode.none
        if not quantized and self.bnb_4bit_use_double_quant:
            raise ValueError("double quantization is invalid for unquantized execution")
        if self.export_format != ExportFormat.adapter_peft:
            raise ValueError("the first-party resolved executor emits PEFT adapters only")
        external_package = self.attention.flash_attention_package
        if external_package is not None:
            exact_packages = {
                (item.name.lower(), item.version)
                for item in self.trainer_interface.package_versions
            }
            if (external_package.name.lower(), external_package.version) not in exact_packages:
                raise ValueError(
                    "external FlashAttention must be included in exact trainer package versions"
                )
        return self


class CustomModelCodeSpec(ContractModel):
    """A hash-pinned, ADMITTED local custom-block bundle for a from-scratch run - the mode-3 'your own
    model code' path (your own IMPLEMENTATION, the only not-borrowed mode). It seals WHICH exact bytes
    (``code_bundle_ref``) an ADMITTED :class:`ModelCodeVettingReport` (``vetting_ref``) screened, plus the
    entry class + interface. This path NEVER uses HF ``trust_remote_code`` (``Literal[False]``); the
    module is loaded locally, by path, from the pinned bundle.

    Sealing this admits the design AT PLANNING; a static screen is not a safety proof, so EXECUTION stays
    gated behind the (later) worker sandbox exactly as pretraining itself is refused at the worker today.
    Both refs must be hash-pinned so admission binds to specific bytes and cannot silently re-point."""

    code_bundle_ref: Ref
    entry_symbol: str = Field(min_length=1)
    interface_version: Literal["custom_decoder_v1"]
    vetting_ref: Ref
    vetting_verdict: Literal["admitted"]
    trust_remote_code: Literal[False] = False

    @model_validator(mode="after")
    def _validate_custom_code(self) -> CustomModelCodeSpec:
        if not _is_pinned_ref(self.code_bundle_ref):
            raise ValueError("custom code requires a hash-pinned code_bundle_ref")
        if not _is_pinned_ref(self.vetting_ref):
            raise ValueError("custom code requires a hash-pinned vetting_ref")
        return self


class ModelInitializationSpec(ContractModel):
    """How a PRETRAINING run instantiates its model. From-scratch has NO source weights: it builds a
    model from an architecture config with reproducible random init (the worker's ``from_config`` path,
    never ``from_pretrained``), pinned by ``architecture_ref`` + ``vocab_size`` + ``init_seed``.
    Continued pretraining loads a hash-pinned ``source_checkpoint_ref`` and states explicitly what is
    reset (optimizer / lr scheduler / data cursor) vs carried. Dense/MoE-safe: this seals init INTENT
    and assumes no dense-specific model shape."""

    mode: Literal["random", "continued"]
    # random init: the architecture config identity + the exact vocab/context the init reproduces.
    architecture_ref: Ref | None = None
    vocab_size: int | None = Field(default=None, ge=1)
    max_position_embeddings: int | None = Field(default=None, ge=1)
    init_seed: int | None = Field(default=None, ge=0)
    initializer_range: float | None = Field(default=None, gt=0)
    # random init, mode-3 only: an ADMITTED custom-block bundle (else the architecture is a known family
    # or a composed-on-standard-blocks design that needs no custom code).
    custom_code: CustomModelCodeSpec | None = None
    # continued init: the exact source checkpoint + what carries vs resets.
    source_checkpoint_ref: Ref | None = None
    reset_optimizer: bool = True
    reset_lr_scheduler: bool = True
    reset_data_cursor: bool = True

    @model_validator(mode="after")
    def _validate_init(self) -> ModelInitializationSpec:
        if self.mode == "random":
            if self.architecture_ref is None or not _is_pinned_ref(self.architecture_ref):
                raise ValueError("random init requires a hash-pinned architecture_ref")
            if self.vocab_size is None or self.init_seed is None:
                raise ValueError(
                    "random init requires vocab_size and init_seed so the initialization reproduces"
                )
            if self.source_checkpoint_ref is not None:
                raise ValueError("random init must not name a source checkpoint")
        else:  # continued
            if self.source_checkpoint_ref is None or not _is_pinned_ref(self.source_checkpoint_ref):
                raise ValueError("continued init requires a hash-pinned source_checkpoint_ref")
            if self.architecture_ref is not None:
                raise ValueError("continued init derives its architecture from the checkpoint")
            if self.custom_code is not None:
                raise ValueError("continued init derives its architecture from the checkpoint (no custom code)")
        return self


class TokenizerSourceSpec(ContractModel):
    """How the tokenizer is obtained, frozen by hash BEFORE any token is consumed (a tokenizer change
    invalidates all downstream token accounting). ``train`` builds a NEW tokenizer from a corpus sample
    (a new subsystem the worker slice implements); ``import`` / ``freeze`` pin an existing tokenizer by
    its content digest exactly as the SFT path does today."""

    mode: Literal["train", "import", "freeze"]
    # train: the algorithm + vocab + special tokens the new tokenizer is built with.
    algorithm: Literal["bpe", "unigram", "wordpiece"] | None = None
    vocab_size: int | None = Field(default=None, ge=1)
    special_tokens: list[str] | None = None
    min_frequency: int | None = Field(default=None, ge=1)
    # import / freeze: the exact tokenizer bytes (content digest) + WHERE the worker loads them from.
    tokenizer_content_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    tokenizer_location: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_tokenizer_source(self) -> TokenizerSourceSpec:
        if self.mode == "train":
            if self.algorithm is None or self.vocab_size is None:
                raise ValueError("training a tokenizer requires an algorithm and a vocab_size")
            if not self.special_tokens:
                raise ValueError(
                    "a trained tokenizer must declare its special tokens (e.g. BOS/EOS/PAD/UNK)"
                )
            if not ({"<eos>", "</s>"} & set(self.special_tokens)):
                raise ValueError(
                    "a trained tokenizer must declare an end-of-sequence token ('<eos>' or '</s>'): the "
                    "model needs it as a sequence boundary and downstream SFT/DPO stages need it as the pad "
                    "fallback, so a tokenizer without one produces a base model that cannot be fine-tuned"
                )
            if len(set(self.special_tokens)) != len(self.special_tokens):
                raise ValueError("special tokens must be unique")
            if self.tokenizer_content_sha256 is not None or self.tokenizer_location is not None:
                raise ValueError("a to-be-trained tokenizer has no pre-existing content digest or location")
        else:  # import / freeze
            if self.tokenizer_content_sha256 is None:
                raise ValueError(
                    f"an {self.mode} tokenizer requires a pinned tokenizer_content_sha256"
                )
            # Only import (bring-your-own) needs WHERE to load from; freeze reuses the checkpoint's
            # tokenizer, so it carries the digest but no separate location.
            if self.mode == "import" and self.tokenizer_location is None:
                raise ValueError("an import tokenizer requires a tokenizer_location to load from")
        return self


class VettingFinding(ContractModel):
    """A single finding from statically screening a custom-block bundle (nested in ModelCodeVettingReport,
    not a root contract)."""

    severity: Literal["error", "warning"]
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    lineno: int | None = Field(default=None, ge=1)


class ModelCodeVettingReport(ContractModel):
    """The recorded result of STATICALLY screening a local custom-block bundle - the auditable admission
    token for the mode-3 'your own model code' path (your own IMPLEMENTATION, not a borrowed family nor a
    composed-from-standard-blocks design).

    Content-addressed evidence: it pins the exact bundle bytes it screened (``bundle_sha256``), so a plan
    can bind admission to those bytes and nothing else. A static pre-screen is NECESSARY, NOT SUFFICIENT:
    it executes nothing and does not prove the code safe - runtime containment is the (gated) worker
    sandbox, and admission stays human-gated. This path never uses HF ``trust_remote_code`` (which stays
    ``Literal[False]``); the module is loaded locally, by path, from the pinned bundle. ``verdict`` is
    ``admitted`` iff there are no error-severity findings."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    analyzer_version: str = Field(min_length=1)
    bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    entry_symbol: str = Field(min_length=1)
    interface_version: Literal["custom_decoder_v1"]
    verdict: Literal["admitted", "rejected"]
    findings: list[VettingFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_verdict_matches_findings(self) -> ModelCodeVettingReport:
        # The verdict must be self-consistent with the findings so a report cannot claim "admitted" while
        # carrying an error (or "rejected" with nothing to point at). This is a static screen, not a proof.
        has_error = any(f.severity == "error" for f in self.findings)
        if self.verdict == "admitted" and has_error:
            raise ValueError("an admitted vetting report must carry no error-severity findings")
        if self.verdict == "rejected" and not has_error:
            raise ValueError("a rejected vetting report must carry at least one error-severity finding")
        return self


class SandboxPolicy(ContractModel):
    """The OS-level containment policy for executing VETTED-BUT-UNTRUSTED custom-block code (mode 3, slice
    3). A static screen is not a safety proof; this policy is the real blast-radius limit. Three invariants
    are TYPE-LOCKED so an untrusted-code sandbox can never be weakened: no network, a read-only root, and
    no-new-privileges. ``writable_paths`` are the only rw exceptions (the run-scoped output dir);
    ``gpu_devices`` is an HONEST, documented hole - a GPU training block must reach the CUDA devices, so a
    GPU workload is blast-radius-limited, NOT fully isolated. Enforced by the sandbox launcher; a host with
    no usable backend refuses to run custom code (fail-closed). ``bubblewrap`` is the primary backend, with
    an ``unshare`` + rlimits fallback that is weaker (no filesystem confinement)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    network_isolated: Literal[True] = True
    readonly_root: Literal[True] = True
    no_new_privileges: Literal[True] = True
    writable_paths: list[str] = Field(default_factory=list)
    gpu_devices: list[str] = Field(default_factory=list)
    rlimit_address_space_bytes: int | None = Field(default=None, ge=1)
    rlimit_cpu_seconds: int | None = Field(default=None, ge=1)
    rlimit_open_files: int | None = Field(default=None, ge=1)
    rlimit_processes: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_sandbox_policy(self) -> SandboxPolicy:
        for path in (*self.writable_paths, *self.gpu_devices):
            if not path or not path.startswith("/"):
                raise ValueError(f"sandbox paths must be absolute, got {path!r}")
        return self


class ResolvedPretrainingExecutionConfiguration(ContractModel):
    """The hash-sealed configuration for a from-scratch / continued PRETRAINING run - the sibling of
    :class:`ResolvedExecutionConfiguration` for the ``pretraining`` execution variant.

    The dense-QLoRA-SFT seal is byte-locked (its own ``configuration_hash`` AND a committed semantic
    golden), so pretraining semantics live on THIS separate contract, never as new fields on the SFT
    config. Unlike SFT/DPO this is a FULL-PARAMETER causal-LM run: there is no adapter, no 4-bit base,
    and no single dataset file. The three input kinds are captured by method sub-specs rather than the
    SFT-shaped ``ExecutionInputs`` (which fail-closed requires one local dataset file + a model-weights
    binding, neither of which a from-scratch run has): the model by a :class:`ModelInitializationSpec`
    (random from a config, or a continued checkpoint), the tokenizer by a :class:`TokenizerSourceSpec`,
    and the corpus by the sharded :class:`PretrainingDataPolicy`.

    Carried on ``RunPlan.resolved_pretraining_execution`` (a plan carries exactly one of the SFT /
    preference / pretraining configs). What remains gated is EXECUTION: the pretraining worker loop
    (``from_config`` init, corpus streaming, packing, per-rank cursor), a workload-verified run, and the
    milestone wheel that promotes ``pretraining`` to ``workload_verified``. ``trainer_interface`` is an
    execution-shaped placeholder until that worker seals the exact trainer surface."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    configuration_id: str = Field(pattern=_ID)
    configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_ref: Ref
    environment_binding: Literal["profile_snapshot", "managed_lock"]
    capability_report_ref: Ref
    objective_ref: Ref
    runtime_mode: Literal["training", "cpu_toy"]
    init: ModelInitializationSpec
    tokenizer_source: TokenizerSourceSpec
    precision: PrecisionExecutionPolicy
    attention: AttentionExecutionPolicy
    device_map: list[DeviceMapEntry] = Field(min_length=1)
    optimizer: OptimizerSpec
    loss_impl: LossImpl
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    schedule: TrainingSchedule
    data: PretrainingDataPolicy
    trainer_interface: TrainerInterfacePolicy
    export_format: ExportFormat
    trust_remote_code: Literal[False] = False
    use_safetensors: Literal[True] = True
    gradient_checkpointing: bool = True
    output_dir: str = Field(min_length=1)
    output_layout: Literal["run_scoped_v1"] = "run_scoped_v1"
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _validate_pretraining_configuration(self) -> ResolvedPretrainingExecutionConfiguration:
        # Shared safety invariants are enforced independently here rather than by refactoring the
        # byte-locked SFT validator - the seals stay decoupled so a change to one can never perturb the
        # other's hash.
        for label, ref in (
            ("backend_ref", self.backend_ref),
            ("environment_ref", self.environment_ref),
            ("capability_report_ref", self.capability_report_ref),
            ("objective_ref", self.objective_ref),
        ):
            if not _is_pinned_ref(ref):
                raise ValueError(f"resolved pretraining execution {label} must be hash-pinned")
        if self.backend_ref.id != "corpus_studio":
            raise ValueError(
                "resolved pretraining execution requires the first-party corpus_studio worker backend"
            )
        # The only admitted pretraining shapes are the from-scratch + continued causal-LM objectives.
        if self.objective_ref.id not in {"pretraining", "continued_pretraining"}:
            raise ValueError(
                "pretraining execution must bind the 'pretraining' or 'continued_pretraining' objective"
            )
        # Full-parameter next-token cross entropy - never a preference/DPO loss.
        if self.loss_impl not in {
            LossImpl.cross_entropy,
            LossImpl.liger_fused_ce,
            LossImpl.chunked_ce,
        }:
            raise ValueError(
                "pretraining loss must be a next-token cross entropy "
                "(cross_entropy / liger_fused_ce / chunked_ce)"
            )
        # init.mode and the objective must agree: 'continued' <-> continued_pretraining.
        continued_objective = self.objective_ref.id == "continued_pretraining"
        if (self.init.mode == "continued") != continued_objective:
            raise ValueError(
                "init.mode must match the objective: 'continued' <-> continued_pretraining, "
                "'random' <-> pretraining"
            )
        # A continued run inherits the checkpoint's tokenizer; it cannot train a fresh one over an
        # existing model (that would desync the embedding table from the vocabulary).
        if self.init.mode == "continued" and self.tokenizer_source.mode == "train":
            raise ValueError(
                "continued pretraining cannot train a new tokenizer (it must match the checkpoint)"
            )
        # A from-scratch model's embedding must match the tokenizer it is trained with: a model vocab
        # that disagrees with a freshly-trained tokenizer's vocab is a GUARANTEED embedding/vocab mismatch
        # at train time. (import/freeze pin a tokenizer by hash - verified at load - so there is no count
        # to compare there.)
        if (
            self.init.mode == "random"
            and self.tokenizer_source.mode == "train"
            and self.init.vocab_size != self.tokenizer_source.vocab_size
        ):
            raise ValueError(
                "init.vocab_size must equal the trained tokenizer's vocab_size (the model embedding "
                "must match its tokenizer)"
            )
        # Full-parameter: an unquantized base with coherent storage/forward dtypes (no 4-bit path).
        if self.precision.quantized_storage_format != QuantizationMode.none:
            raise ValueError("full-parameter pretraining does not quantize the base (no 4-bit)")
        if self.precision.weight_storage_dtype is None:
            raise ValueError("full-parameter pretraining must seal the weight storage dtype")
        if self.precision.weight_storage_dtype != self.precision.forward_compute_dtype:
            raise ValueError(
                "full-parameter pretraining requires weight and forward dtypes to match"
            )
        # Exact gradient accumulation with a derived advisory token target (mirror the SFT/DPO trainer).
        if self.batching.fallback_grad_accumulation_steps is None:
            raise ValueError("the first-party trainer requires exact gradient accumulation")
        expected_token_target = (
            self.sequence.max_sequence_len
            * self.batching.micro_batch_size
            * self.batching.fallback_grad_accumulation_steps
        )
        if self.batching.supervised_token_accumulation_target != expected_token_target:
            raise ValueError(
                "the fixed-microbatch trainer requires its advisory token target to be derived exactly"
            )
        if self.sequence.buckets:
            raise ValueError("the first-party trainer does not implement sequence buckets")
        if any(
            value is None
            for value in (
                self.optimizer.weight_decay,
                self.optimizer.lr_scheduler,
                self.optimizer.warmup_ratio,
            )
        ):
            raise ValueError("the first-party trainer requires all optimizer defaults")
        # Full-parameter pretraining checkpoints the whole model - never an adapter-only checkpoint - and
        # emits a full model, never a PEFT adapter. (full_state / sharded / distcp keep it MoE-safe.)
        if self.checkpoint_policy.impl == CheckpointImpl.adapter_only:
            raise ValueError("full-parameter pretraining does not use adapter-only checkpoints")
        if self.checkpoint_policy.cadence_seconds is not None:
            raise ValueError("the first-party trainer does not implement time-based checkpoints")
        if self.checkpoint_policy.reload_verify:
            raise ValueError(
                "the first-party trainer does not implement checkpoint reload verification"
            )
        if self.export_format == ExportFormat.adapter_peft:
            raise ValueError("full-parameter pretraining emits a full model, not a PEFT adapter")
        # One reproducible sample order: the data policy's seed and the top-level data seed must agree.
        if self.data.data_seed != self.data_seed:
            raise ValueError(
                "the pretraining data_seed and the top-level data_seed must match for one "
                "reproducible sample order"
            )
        # device_map well-formedness + cpu_toy placement (mirror the SFT/DPO rule).
        keys = [item.module for item in self.device_map]
        if keys != sorted(set(keys)) or "" not in keys:
            raise ValueError("device_map must be sorted, unique, and bind the root module")
        if self.runtime_mode == "cpu_toy" and self.device_map != [
            DeviceMapEntry(module="", device="cpu")
        ]:
            raise ValueError("cpu_toy execution must bind the entire model to CPU")
        # Environment binding identity (mirror the SFT/DPO rule).
        environment_hash = self.environment_ref.hash
        if environment_hash is None or environment_hash.value is None:
            raise ValueError("environment_ref must be hash-pinned")
        if (
            self.environment_binding == "profile_snapshot"
            and self.environment_ref.id != environment_hash.value
        ):
            raise ValueError("profile-snapshot environment identity must be its content hash")
        if (
            self.environment_binding == "managed_lock"
            and self.environment_ref.id == environment_hash.value
        ):
            raise ValueError("managed-lock environment identity must name the managed environment")
        return self


class EvalSchedule(ContractModel):
    before_run: bool = True
    after_run: bool = True
    every_optimizer_steps: int | None = Field(default=None, ge=1)
    suite_ref: str | None = None


class ExportSpec(ContractModel):
    format: ExportFormat
    output_dir: str = "output"


class PlannedStorageBinding(ContractModel):
    """The exact StorageProfile assessment accepted by a plan. ``marginal``/``unknown`` are usable
    only when that same verdict is explicitly recorded in ``accepted_suitability``; ``unsuitable`` is
    always refused."""

    role: StorageRole
    path: str = Field(min_length=1)
    assessment: StorageRoleAssessment
    accepted_suitability: StorageSuitability = StorageSuitability.suitable

    @model_validator(mode="after")
    def _validate_binding(self) -> PlannedStorageBinding:
        if self.assessment.role != self.role or self.assessment.path != self.path:
            raise ValueError("storage binding role/path must match its embedded assessment")
        if self.assessment.suitability == StorageSuitability.unsuitable:
            raise ValueError("unsuitable storage cannot be sealed into a RunPlan")
        if self.accepted_suitability != self.assessment.suitability:
            raise ValueError(
                "accepted_suitability must explicitly match the embedded storage verdict"
            )
        return self


class PhysicalResource(ContractModel):
    """One planned physical tier/device. This is scheduling intent, never measured residency."""

    resource_id: ParameterId
    tier: MemoryTier
    device_kind: DeviceKind | None = None
    device_id: str | None = None
    storage: PlannedStorageBinding | None = None

    @model_validator(mode="after")
    def _validate_resource(self) -> PhysicalResource:
        storage_tiers = {MemoryTier.nvme, MemoryTier.sata, MemoryTier.remote}
        if self.tier == MemoryTier.unknown:
            raise ValueError("a resolved physical resource cannot use the unknown memory tier")
        if self.tier == MemoryTier.gpu:
            if self.device_kind not in {
                DeviceKind.cuda,
                DeviceKind.rocm,
                DeviceKind.mps,
                DeviceKind.xpu,
            } or not self.device_id:
                raise ValueError("GPU resources require an accelerator kind and stable device_id")
            if self.storage is not None:
                raise ValueError("GPU resources cannot carry a storage binding")
        elif self.tier in {MemoryTier.pinned_ram, MemoryTier.pageable_ram}:
            if self.device_kind != DeviceKind.cpu or not self.device_id:
                raise ValueError("RAM resources require device_kind=cpu and a stable device_id")
            if self.storage is not None:
                raise ValueError("RAM resources cannot carry a storage binding")
        elif self.tier in storage_tiers:
            if self.storage is None:
                raise ValueError("storage-tier resources require a bound StorageProfile assessment")
            if self.device_kind is not None or self.device_id is not None:
                raise ValueError("storage-tier resources use their storage binding, not a device_id")
        return self


class PhysicalScopeSelector(ContractModel):
    """Select planned state by stable logical identity. Empty identity lists mean nothing, never an
    inferred dense model. ``whole_model`` is the explicit dense-safe fallback for unknown topology."""

    whole_model: bool = False
    parameter_scope_ids: list[ParameterId] = Field(default_factory=list)
    component_ids: list[ParameterId] = Field(default_factory=list)
    expert_ids: list[ParameterId] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_selector(self) -> PhysicalScopeSelector:
        for label, values in (
            ("parameter_scope_ids", self.parameter_scope_ids),
            ("component_ids", self.component_ids),
            ("expert_ids", self.expert_ids),
        ):
            if values != sorted(set(values)):
                raise ValueError(f"{label} must be sorted and unique")
        has_scoped_identity = bool(
            self.parameter_scope_ids or self.component_ids or self.expert_ids
        )
        if self.whole_model == has_scoped_identity:
            raise ValueError(
                "physical selectors require either whole_model or stable scoped identities"
            )
        return self

    def identity_key(self) -> tuple[object, ...]:
        return (
            self.whole_model,
            tuple(self.parameter_scope_ids),
            tuple(self.component_ids),
            tuple(self.expert_ids),
        )


class StatePlacement(ContractModel):
    placement_id: ParameterId
    state: PhysicalStateKind
    selector: PhysicalScopeSelector
    resource_id: ParameterId
    role: PlacementRole
    source_placement_id: ParameterId | None = None
    shard_group_id: ParameterId | None = None
    shard_index: int | None = Field(default=None, ge=0)
    shard_count: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def _validate_placement(self) -> StatePlacement:
        if self.role in {PlacementRole.replica, PlacementRole.cache}:
            if self.source_placement_id is None:
                raise ValueError("replica/cache placements require source_placement_id")
        elif self.source_placement_id is not None:
            raise ValueError("authoritative/shard placements cannot name source_placement_id")
        shard_fields = (self.shard_group_id, self.shard_index, self.shard_count)
        if self.role == PlacementRole.shard:
            if any(value is None for value in shard_fields):
                raise ValueError("shard placements require group, index, and count")
            if self.shard_index is not None and self.shard_count is not None:
                if self.shard_index >= self.shard_count:
                    raise ValueError("shard_index must be less than shard_count")
        elif any(value is not None for value in shard_fields):
            raise ValueError("only shard placements may carry shard metadata")
        return self


class OffloadRule(ContractModel):
    rule_id: ParameterId
    state: PhysicalStateKind
    selector: PhysicalScopeSelector
    source_resource_id: ParameterId
    target_resource_id: ParameterId
    mechanism: OffloadMechanism
    trigger: OffloadTrigger
    prefetch_policy: Literal["none", "static", "layer_window", "route_prediction", "heat_based"] = (
        "none"
    )
    eviction_policy: Literal["none", "lru", "lfu", "layer_window", "heat_based"] = "none"
    route_miss_action: RouteMissAction = RouteMissAction.fail

    @model_validator(mode="after")
    def _validate_rule(self) -> OffloadRule:
        if self.source_resource_id == self.target_resource_id:
            raise ValueError("offload source and target resources must differ")
        return self


class RankBinding(ContractModel):
    rank: int = Field(ge=0)
    resource_id: ParameterId
    node_id: ParameterId = "local"
    local_rank: int = Field(default=0, ge=0)


class ParallelGroup(ContractModel):
    group_id: ParameterId
    kind: ParallelismKind
    ranks: list[int] = Field(min_length=2)
    communication_backend: CommunicationBackend
    parameter_scope_ids: list[ParameterId] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_group(self) -> ParallelGroup:
        if self.ranks != sorted(set(self.ranks)):
            raise ValueError("parallel group ranks must be sorted and unique")
        if self.communication_backend == CommunicationBackend.none:
            raise ValueError("multi-rank groups require an explicit communication backend")
        if self.parameter_scope_ids != sorted(set(self.parameter_scope_ids)):
            raise ValueError("parallel group parameter_scope_ids must be sorted and unique")
        if self.kind == ParallelismKind.expert and not self.parameter_scope_ids:
            raise ValueError("expert-parallel groups require stable parameter scope IDs")
        return self


class ParallelismSpec(ContractModel):
    """Explicit rank/group topology. Groups may overlap across axes, so the contract never assumes
    that data x tensor x pipeline x expert degrees form one universal product."""

    world_size: int = Field(default=1, ge=1)
    ranks: list[RankBinding] = Field(min_length=1)
    groups: list[ParallelGroup] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_parallelism(self) -> ParallelismSpec:
        rank_ids = [item.rank for item in self.ranks]
        if rank_ids != list(range(self.world_size)):
            raise ValueError("rank bindings must be ordered and cover exactly 0..world_size-1")
        local_keys = [(item.node_id, item.local_rank) for item in self.ranks]
        if len(local_keys) != len(set(local_keys)):
            raise ValueError("local ranks must be unique within each node")
        group_ids = [item.group_id for item in self.groups]
        if group_ids != sorted(set(group_ids)):
            raise ValueError("parallel groups must be sorted by unique group_id")
        valid_ranks = set(rank_ids)
        if any(not set(group.ranks).issubset(valid_ranks) for group in self.groups):
            raise ValueError("parallel group ranks must reference bound ranks")
        if self.world_size == 1 and self.groups:
            raise ValueError("a single-rank plan cannot declare parallel groups")
        groups_by_kind: dict[ParallelismKind, list[ParallelGroup]] = {}
        for group in self.groups:
            groups_by_kind.setdefault(group.kind, []).append(group)
        for kind, groups in groups_by_kind.items():
            members = [rank for group in groups for rank in group.ranks]
            if len(members) != len(set(members)) or set(members) != valid_ranks:
                raise ValueError(
                    f"{kind.value} groups must partition all ranks without overlap"
                )
        return self


class PhysicalExecutionSpec(ContractModel):
    """The physical scheduler input, kept separate from learned semantic routing. Every field is
    planned intent sealed by RunPlan; it is not runtime residency or fit evidence."""

    evidence_status: Literal["planned_not_measured"] = "planned_not_measured"
    route_fidelity: Literal["preserve_or_fail", "declared_semantic_fallback"] = (
        "preserve_or_fail"
    )
    semantic_fallback_policy_ref: Ref | None = None
    storage_profile_ref: Ref | None = None
    resources: list[PhysicalResource] = Field(min_length=1)
    placements: list[StatePlacement] = Field(min_length=1)
    offload_rules: list[OffloadRule] = Field(default_factory=list)
    parallelism: ParallelismSpec

    def requires_parameter_accounting(self) -> bool:
        """Whether stable parameter/component/expert identities must be resolved from evidence."""

        return any(
            not selector.whole_model
            for selector in [
                *(item.selector for item in self.placements),
                *(item.selector for item in self.offload_rules),
            ]
        ) or any(group.parameter_scope_ids for group in self.parallelism.groups)

    @model_validator(mode="after")
    def _validate_physical_execution(self) -> PhysicalExecutionSpec:
        resource_ids = [item.resource_id for item in self.resources]
        if resource_ids != sorted(set(resource_ids)):
            raise ValueError("physical resources must be sorted by unique resource_id")
        resources = {item.resource_id: item for item in self.resources}
        placement_ids = [item.placement_id for item in self.placements]
        if placement_ids != sorted(set(placement_ids)):
            raise ValueError("state placements must be sorted by unique placement_id")
        rule_ids = [item.rule_id for item in self.offload_rules]
        if rule_ids != sorted(set(rule_ids)):
            raise ValueError("offload rules must be sorted by unique rule_id")
        for placement in self.placements:
            if placement.resource_id not in resources:
                raise ValueError("state placement references an unknown physical resource")
        for rank in self.parallelism.ranks:
            resource = resources.get(rank.resource_id)
            if resource is None:
                raise ValueError("rank binding references an unknown physical resource")
            if resource.tier not in {
                MemoryTier.gpu,
                MemoryTier.pinned_ram,
                MemoryTier.pageable_ram,
            }:
                raise ValueError("rank bindings require a compute resource, not storage")

        placements_by_id = {item.placement_id: item for item in self.placements}
        grouped: dict[tuple[object, ...], list[StatePlacement]] = {}
        for placement in self.placements:
            key = (placement.state, *placement.selector.identity_key())
            grouped.setdefault(key, []).append(placement)
            if placement.source_placement_id is not None:
                source_placement = placements_by_id.get(placement.source_placement_id)
                if source_placement is None or source_placement.role not in {
                    PlacementRole.authoritative,
                    PlacementRole.shard,
                }:
                    raise ValueError("replica/cache source must be an authoritative placement or shard")
                if (
                    source_placement.state != placement.state
                    or source_placement.selector != placement.selector
                ):
                    raise ValueError("replica/cache source must cover the same state and selector")
        for placements in grouped.values():
            authoritative = [
                item for item in placements if item.role == PlacementRole.authoritative
            ]
            shards = [item for item in placements if item.role == PlacementRole.shard]
            if shards:
                if authoritative:
                    raise ValueError("state scope cannot be both authoritative and sharded")
                groups = {item.shard_group_id for item in shards}
                counts = {item.shard_count for item in shards}
                indices = {item.shard_index for item in shards}
                if len(groups) != 1 or len(counts) != 1:
                    raise ValueError("authoritative shards require one coherent shard group")
                shard_count = next(iter(counts))
                if shard_count is None or indices != set(range(shard_count)):
                    raise ValueError("authoritative shard placements must cover every shard index")
            elif len(authoritative) != 1:
                raise ValueError("every planned state scope requires exactly one authoritative placement")

        for rule in self.offload_rules:
            source_resource = resources.get(rule.source_resource_id)
            target = resources.get(rule.target_resource_id)
            if source_resource is None or target is None:
                raise ValueError("offload rules must reference known resources")
            if source_resource.tier == target.tier or target.tier == MemoryTier.gpu:
                raise ValueError("offload rules must move state to a different non-GPU tier")
            source_placements = [
                item
                for item in self.placements
                if item.state == rule.state
                and item.selector == rule.selector
                and item.resource_id == rule.source_resource_id
                and item.role in {PlacementRole.authoritative, PlacementRole.shard}
            ]
            if not source_placements:
                raise ValueError("offload source must match an authoritative placement or shard")
            if rule.mechanism == OffloadMechanism.cpu_copy and target.tier not in {
                MemoryTier.pinned_ram,
                MemoryTier.pageable_ram,
            }:
                raise ValueError("cpu_copy offload requires a RAM target")
            if rule.mechanism == OffloadMechanism.cuda_unified_memory and target.tier not in {
                MemoryTier.pinned_ram,
                MemoryTier.pageable_ram,
            }:
                raise ValueError("cuda_unified_memory offload requires a RAM target")
            if rule.mechanism == OffloadMechanism.nvme_io and target.tier not in {
                MemoryTier.nvme,
                MemoryTier.sata,
            }:
                raise ValueError("nvme_io offload requires an NVMe or SATA target")

        storage_resources = [item for item in self.resources if item.storage is not None]
        if storage_resources:
            if self.storage_profile_ref is None or not _is_pinned_ref(self.storage_profile_ref):
                raise ValueError("storage-backed physical plans require a hash-pinned StorageProfile ref")
        elif self.storage_profile_ref is not None:
            raise ValueError("storage_profile_ref requires a storage-backed physical resource")

        semantic_fallback = any(
            rule.route_miss_action == RouteMissAction.semantic_fallback
            for rule in self.offload_rules
        )
        if semantic_fallback:
            if self.route_fidelity != "declared_semantic_fallback" or (
                self.semantic_fallback_policy_ref is None
                or not _is_pinned_ref(self.semantic_fallback_policy_ref)
            ):
                raise ValueError(
                    "semantic route fallback requires a declared, hash-pinned model-policy ref"
                )
        elif self.route_fidelity != "preserve_or_fail" or self.semantic_fallback_policy_ref is not None:
            raise ValueError("physical scheduling cannot alter semantic routing without an explicit rule")
        return self


class RunPlan(ContractModel):
    """The IMMUTABLE, fully-resolved execution plan the core dispatches to a worker: no ambiguity is
    left for the worker to decide. Formalizes + hardens config_templates.TrainingConfigTemplate. Key
    upgrades: attention_backend defaults to math on Blackwell; the accumulation target is in
    SUPERVISED TOKENS; ``plan_hash`` seals immutability (a change means a NEW plan)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    plan_id: str = Field(min_length=1)
    # sha256 over the canonicalized plan body — the immutability seal (cf. provenance.config_sha256).
    plan_hash: str = Field(pattern=SHA256_PATTERN)
    created_at: str | None = None
    backend_ref: Ref
    environment_ref: Ref
    dataset_ref: Ref
    task_type: TaskType
    base_model: str = Field(min_length=1)
    precision: PrecisionMode
    quantization: QuantizationMode
    adapter: AdapterSpec
    optimizer: OptimizerSpec
    loss_impl: LossImpl
    # MUST be math/eager/sdpa when the target GPU is compute_capability_major>=12 (Blackwell).
    attention_backend: AttentionImpl
    sequence: SequenceSpec
    batching: BatchingSpec
    checkpoint_policy: CheckpointPolicy
    # Deprecated compatibility summary. New plans carry the exact resources/rules below; ZeRO values
    # are not treated as physical evidence or as a substitute for explicit parallel groups.
    offload_strategy: OffloadStrategy = OffloadStrategy.none
    allocator_policy: AllocatorPolicy = AllocatorPolicy.default
    # Sealed numeric parameters for the parameterized allocator policies (they map to
    # PYTORCH_CUDA_ALLOC_CONF fragments). ``max_split_size`` REQUIRES ``allocator_max_split_size_mb``
    # and ``garbage_collection`` REQUIRES ``allocator_gc_threshold``; the worker fails closed if a
    # policy is sealed without its parameter, so a parameterized policy can never be silently downgraded
    # to the default allocator. Left None for the ``default`` / ``expandable_segments`` policies.
    allocator_max_split_size_mb: int | None = Field(default=None, ge=1)
    allocator_gc_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    compile_mode: CompileMode = CompileMode.none
    gradient_checkpointing: bool = True
    eval_schedule: EvalSchedule = Field(default_factory=EvalSchedule)
    export: ExportSpec
    seed: int = Field(default=42, ge=0)
    # Legacy compatibility surface. New plans leave this empty and execute only the independently
    # sealed, typed resolved_execution contract below.
    training_config_snapshot: JsonObject = Field(default_factory=dict)
    resolved_execution: ResolvedExecutionConfiguration | None = None
    # The preference-optimization (DPO) sibling seal. A plan carries EITHER this or resolved_execution,
    # never both. Excluded from the plan serialization when unset, so adding it does NOT perturb the
    # plan_hash of existing SFT plans (the hash is over the model dump, which omits the excluded field).
    resolved_preference_execution: ResolvedPreferenceExecutionConfiguration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # The pretraining (from-scratch / continued) sibling seal. A plan carries exactly one of the SFT /
    # preference / pretraining configs; excluded when unset so it never perturbs existing plan hashes.
    resolved_pretraining_execution: ResolvedPretrainingExecutionConfiguration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # The full-parameter fine-tune sibling seal. A plan carries exactly one of the SFT / preference /
    # pretraining / full-finetune configs; excluded when unset so it never perturbs existing plan hashes.
    resolved_full_finetune_execution: ResolvedFullFinetuneExecutionConfiguration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    resolved_reward_execution: ResolvedRewardExecutionConfiguration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # The on-policy RL (rollout + GRPO/PPO) sibling seal (S5b). A plan carries exactly one of the SFT /
    # preference / pretraining / full-finetune / reward / rollout configs; excluded when unset so it never
    # perturbs existing plan hashes.
    resolved_rollout_execution: ResolvedRolloutExecutionConfiguration | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Pins the parameter evidence the planner consumed; it does not manufacture missing counts.
    parameter_accounting_ref: Ref | None = None
    # ``None`` identifies a legacy plan. The planner always emits a fully resolved spec for new plans.
    physical_execution: PhysicalExecutionSpec | None = None

    @model_validator(mode="after")
    def _validate_physical_plan(self) -> RunPlan:
        if self.parameter_accounting_ref is not None and not _is_pinned_ref(
            self.parameter_accounting_ref
        ):
            raise ValueError("parameter_accounting_ref must pin the sealed report hash")
        # A plan carries exactly one execution authority - checked before the per-config summary
        # cross-checks so a double-authority plan fails on THAT, not on an incidental summary mismatch.
        _execution_authorities = (
            self.resolved_execution,
            self.resolved_preference_execution,
            self.resolved_pretraining_execution,
            self.resolved_full_finetune_execution,
            self.resolved_reward_execution,
            self.resolved_rollout_execution,
        )
        if sum(1 for authority in _execution_authorities if authority is not None) > 1:
            raise ValueError(
                "a RunPlan carries exactly one execution config (SFT, preference, pretraining, "
                "full-finetune, reward, or rollout), never more than one"
            )
        execution = self.resolved_execution
        if execution is not None:
            expected_hash = _canonical_contract_sha256(
                execution.model_dump(mode="json", exclude={"configuration_hash"})
            )
            if execution.configuration_hash != expected_hash:
                raise ValueError("resolved_execution configuration_hash does not match its body")
            if self.training_config_snapshot:
                raise ValueError("new resolved plans cannot carry a second trainer-config authority")
            if execution.backend_ref != self.backend_ref:
                raise ValueError("resolved execution backend_ref must match the RunPlan")
            if execution.environment_ref != self.environment_ref:
                raise ValueError("resolved execution environment_ref must match the RunPlan")
            if execution.inputs.dataset.ref != self.dataset_ref:
                raise ValueError("resolved execution dataset ref must match the RunPlan")
            if execution.inputs.model.location != self.base_model:
                raise ValueError("resolved execution model location must match base_model")
            if execution.precision.forward_compute_dtype != self.precision:
                raise ValueError("resolved forward precision must match the RunPlan summary")
            if execution.precision.quantized_storage_format != self.quantization:
                raise ValueError("resolved quantization must match the RunPlan summary")
            for label, resolved, summary in (
                ("adapter", execution.adapter, self.adapter),
                ("optimizer", execution.optimizer, self.optimizer),
                ("loss", execution.loss_impl, self.loss_impl),
                ("sequence", execution.sequence, self.sequence),
                ("batching", execution.batching, self.batching),
                ("checkpoint", execution.checkpoint_policy, self.checkpoint_policy),
            ):
                if resolved != summary:
                    raise ValueError(f"resolved {label} policy must match the RunPlan summary")
            attention_summary = {
                AttentionKernel.eager: AttentionImpl.eager,
                AttentionKernel.torch_sdpa_math: AttentionImpl.math,
                AttentionKernel.torch_sdpa_flash: AttentionImpl.sdpa,
                AttentionKernel.torch_sdpa_mem_efficient: AttentionImpl.sdpa,
                AttentionKernel.flash_attention_2: AttentionImpl.flash_attention_2,
                AttentionKernel.flash_attention_3: AttentionImpl.flash_attention_3,
                AttentionKernel.xformers: AttentionImpl.xformers,
            }[execution.attention.effective_backend_required]
            if attention_summary != self.attention_backend:
                raise ValueError("resolved attention policy must match the RunPlan summary")
            if execution.seed != self.seed or (
                execution.gradient_checkpointing != self.gradient_checkpointing
            ):
                raise ValueError("resolved seed/checkpointing must match the RunPlan summary")
            if (
                execution.export_format != self.export.format
                or execution.output_dir != self.export.output_dir
            ):
                raise ValueError("resolved export format/output must match the RunPlan summary")
        preference = self.resolved_preference_execution
        if preference is not None:
            expected_preference_hash = _canonical_contract_sha256(
                preference.model_dump(mode="json", exclude={"configuration_hash"})
            )
            if preference.configuration_hash != expected_preference_hash:
                raise ValueError(
                    "resolved_preference_execution configuration_hash does not match its body"
                )
            if self.training_config_snapshot:
                raise ValueError("new resolved plans cannot carry a second trainer-config authority")
            if preference.backend_ref != self.backend_ref:
                raise ValueError("resolved preference execution backend_ref must match the RunPlan")
            if preference.environment_ref != self.environment_ref:
                raise ValueError(
                    "resolved preference execution environment_ref must match the RunPlan"
                )
            if preference.inputs.dataset.ref != self.dataset_ref:
                raise ValueError("resolved preference execution dataset ref must match the RunPlan")
            if preference.inputs.model.location != self.base_model:
                raise ValueError(
                    "resolved preference execution model location must match base_model"
                )
            # The DPO seal belongs on a preference plan, and its summaries must not contradict the seal a
            # future worker consumes (mirror the SFT cross-checks; the DPO loss lives on preference, so
            # there is no loss_impl summary to compare).
            if self.task_type != TaskType.preference:
                raise ValueError("a resolved preference execution requires a preference RunPlan")
            if preference.precision.forward_compute_dtype != self.precision:
                raise ValueError("resolved preference forward precision must match the RunPlan summary")
            if preference.precision.quantized_storage_format != self.quantization:
                raise ValueError("resolved preference quantization must match the RunPlan summary")
            # The DPO loss is the plan's loss: a preference plan whose loss summary still reads a
            # supervised loss (e.g. cross_entropy inherited from an SFT plan) contradicts the seal.
            if self.loss_impl != LossImpl.dpo:
                raise ValueError("a resolved preference (DPO) execution requires the 'dpo' loss summary")
            for label, resolved, summary in (
                ("adapter", preference.adapter, self.adapter),
                ("optimizer", preference.optimizer, self.optimizer),
                ("sequence", preference.sequence, self.sequence),
                ("batching", preference.batching, self.batching),
                ("checkpoint", preference.checkpoint_policy, self.checkpoint_policy),
            ):
                if resolved != summary:
                    raise ValueError(
                        f"resolved preference {label} policy must match the RunPlan summary"
                    )
            preference_attention_summary = {
                AttentionKernel.eager: AttentionImpl.eager,
                AttentionKernel.torch_sdpa_math: AttentionImpl.math,
                AttentionKernel.torch_sdpa_flash: AttentionImpl.sdpa,
                AttentionKernel.torch_sdpa_mem_efficient: AttentionImpl.sdpa,
                AttentionKernel.flash_attention_2: AttentionImpl.flash_attention_2,
                AttentionKernel.flash_attention_3: AttentionImpl.flash_attention_3,
                AttentionKernel.xformers: AttentionImpl.xformers,
            }[preference.attention.effective_backend_required]
            if preference_attention_summary != self.attention_backend:
                raise ValueError("resolved preference attention policy must match the RunPlan summary")
            if preference.seed != self.seed or (
                preference.gradient_checkpointing != self.gradient_checkpointing
            ):
                raise ValueError("resolved preference seed/checkpointing must match the RunPlan summary")
            if (
                preference.export_format != self.export.format
                or preference.output_dir != self.export.output_dir
            ):
                raise ValueError("resolved preference export format/output must match the RunPlan summary")
        pretraining = self.resolved_pretraining_execution
        if pretraining is not None:
            expected_pretraining_hash = _canonical_contract_sha256(
                pretraining.model_dump(mode="json", exclude={"configuration_hash"})
            )
            if pretraining.configuration_hash != expected_pretraining_hash:
                raise ValueError(
                    "resolved_pretraining_execution configuration_hash does not match its body"
                )
            if self.training_config_snapshot:
                raise ValueError("new resolved plans cannot carry a second trainer-config authority")
            if pretraining.backend_ref != self.backend_ref:
                raise ValueError("resolved pretraining execution backend_ref must match the RunPlan")
            if pretraining.environment_ref != self.environment_ref:
                raise ValueError(
                    "resolved pretraining execution environment_ref must match the RunPlan"
                )
            # A full-parameter from-scratch / continued plan has no adapter and no single dataset/model
            # binding (the corpus is a shard set; the model is a config or a checkpoint), so the SFT-shaped
            # dataset/model/adapter cross-checks do not apply - only the shared summary invariants below.
            if self.task_type != TaskType.pretraining:
                raise ValueError("a resolved pretraining execution requires a pretraining RunPlan")
            if pretraining.precision.forward_compute_dtype != self.precision:
                raise ValueError(
                    "resolved pretraining forward precision must match the RunPlan summary"
                )
            if pretraining.precision.quantized_storage_format != self.quantization:
                raise ValueError("resolved pretraining quantization must match the RunPlan summary")
            if pretraining.loss_impl != self.loss_impl:
                raise ValueError("resolved pretraining loss must match the RunPlan summary")
            for label, resolved, summary in (
                ("optimizer", pretraining.optimizer, self.optimizer),
                ("sequence", pretraining.sequence, self.sequence),
                ("batching", pretraining.batching, self.batching),
                ("checkpoint", pretraining.checkpoint_policy, self.checkpoint_policy),
            ):
                if resolved != summary:
                    raise ValueError(
                        f"resolved pretraining {label} policy must match the RunPlan summary"
                    )
            pretraining_attention_summary = {
                AttentionKernel.eager: AttentionImpl.eager,
                AttentionKernel.torch_sdpa_math: AttentionImpl.math,
                AttentionKernel.torch_sdpa_flash: AttentionImpl.sdpa,
                AttentionKernel.torch_sdpa_mem_efficient: AttentionImpl.sdpa,
                AttentionKernel.flash_attention_2: AttentionImpl.flash_attention_2,
                AttentionKernel.flash_attention_3: AttentionImpl.flash_attention_3,
                AttentionKernel.xformers: AttentionImpl.xformers,
            }[pretraining.attention.effective_backend_required]
            if pretraining_attention_summary != self.attention_backend:
                raise ValueError(
                    "resolved pretraining attention policy must match the RunPlan summary"
                )
            if pretraining.seed != self.seed or (
                pretraining.gradient_checkpointing != self.gradient_checkpointing
            ):
                raise ValueError(
                    "resolved pretraining seed/checkpointing must match the RunPlan summary"
                )
            if (
                pretraining.export_format != self.export.format
                or pretraining.output_dir != self.export.output_dir
            ):
                raise ValueError(
                    "resolved pretraining export format/output must match the RunPlan summary"
                )
        full_finetune = self.resolved_full_finetune_execution
        if full_finetune is not None:
            expected_full_finetune_hash = _canonical_contract_sha256(
                full_finetune.model_dump(mode="json", exclude={"configuration_hash"})
            )
            if full_finetune.configuration_hash != expected_full_finetune_hash:
                raise ValueError(
                    "resolved_full_finetune_execution configuration_hash does not match its body"
                )
            if self.training_config_snapshot:
                raise ValueError("new resolved plans cannot carry a second trainer-config authority")
            if full_finetune.backend_ref != self.backend_ref:
                raise ValueError("resolved full-finetune execution backend_ref must match the RunPlan")
            if full_finetune.environment_ref != self.environment_ref:
                raise ValueError(
                    "resolved full-finetune execution environment_ref must match the RunPlan"
                )
            # Full-parameter fine-tuning is a supervised (SFT) task that emits a FULL model. The detailed
            # summary cross-checks (precision/loss/optimizer/export match) land with the resolver slice that
            # produces the coherent RunPlan summary.
            if self.task_type != TaskType.sft:
                raise ValueError("a resolved full-finetune execution requires an SFT RunPlan")
        reward = self.resolved_reward_execution
        if reward is not None:
            reward_dump = reward.model_dump(mode="json", exclude={"configuration_hash"})
            if isinstance(reward_dump.get("reward"), dict):
                normalize_reward_spec_hash_payload(reward_dump["reward"])
            expected_reward_hash = _canonical_contract_sha256(reward_dump)
            if reward.configuration_hash != expected_reward_hash:
                raise ValueError(
                    "resolved_reward_execution configuration_hash does not match its body"
                )
            if self.training_config_snapshot:
                raise ValueError("new resolved plans cannot carry a second trainer-config authority")
            if reward.backend_ref != self.backend_ref:
                raise ValueError("resolved reward execution backend_ref must match the RunPlan")
            if reward.environment_ref != self.environment_ref:
                raise ValueError("resolved reward execution environment_ref must match the RunPlan")
            # A reward model is a reward-modeling task, never SFT / preference / pretraining.
            if self.task_type != TaskType.reward:
                raise ValueError("a resolved reward execution requires a reward-task RunPlan")
        rollout = self.resolved_rollout_execution
        if rollout is not None:
            rollout_dump = rollout.model_dump(mode="json", exclude={"configuration_hash"})
            if isinstance(rollout_dump.get("stability"), dict):
                normalize_stability_controller_hash_payload(rollout_dump["stability"])
            expected_rollout_hash = _canonical_contract_sha256(rollout_dump)
            if rollout.configuration_hash != expected_rollout_hash:
                raise ValueError(
                    "resolved_rollout_execution configuration_hash does not match its body"
                )
            if self.training_config_snapshot:
                raise ValueError("new resolved plans cannot carry a second trainer-config authority")
            if rollout.backend_ref != self.backend_ref:
                raise ValueError("resolved rollout execution backend_ref must match the RunPlan")
            if rollout.environment_ref != self.environment_ref:
                raise ValueError("resolved rollout execution environment_ref must match the RunPlan")
            # On-policy RL is a GRPO task, never SFT / preference / pretraining / reward.
            if self.task_type != TaskType.grpo:
                raise ValueError("a resolved rollout execution requires a grpo-task RunPlan")
        if self.physical_execution is None:
            return self
        if (
            self.physical_execution.requires_parameter_accounting()
            and self.parameter_accounting_ref is None
        ):
            raise ValueError(
                "scope-specific physical planning requires a hash-pinned parameter-accounting report"
            )
        has_rules = bool(self.physical_execution.offload_rules)
        if has_rules != (self.offload_strategy != OffloadStrategy.none):
            raise ValueError(
                "offload_strategy must agree with the explicit physical offload rules"
            )
        if execution is not None:
            planned_devices = {item.device for item in execution.device_map}
            resource_devices = {
                "cpu" if item.device_id == "cpu:0" else item.device_id
                for item in self.physical_execution.resources
                if item.device_id is not None
            }
            if not planned_devices.issubset(resource_devices):
                raise ValueError("resolved device_map references an unplanned physical resource")
        return self


# --------------------------------------------------------------------------------------------------
# ArtifactManifest — a produced weight artifact. Formalizes artifact_registry.ModelArtifactRecord.
# --------------------------------------------------------------------------------------------------
class ArtifactIntegrity(ContractModel):
    """Two-tier integrity: cheap size+mtime fingerprint powers the fast LIST; content_hash (sha256
    over weight bytes) powers the promote GATE. ``current_integrity`` is computed LIVE at read."""

    cheap_fingerprint: str | None = None
    content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    # Adapter manifests bind their semantics-bearing adapter_config.json independently from the
    # weight payload. Older/non-adapter artifacts remain valid without this field.
    metadata_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    current_integrity: Literal["ok", "missing", "modified", "unknown"] = "unknown"


class ArtifactManifest(ContractModel):
    """A first-class record of a weight artifact a run produced. Formalizes
    artifact_registry.ModelArtifactRecord + its two-tier integrity model. The platform NEVER
    moves/copies/deletes the underlying weights — the manifest only references + re-checks them."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    artifact_id: _RecordId
    producer_run_ref: Ref
    created_at: str | None = None
    updated_at: str | None = None
    kind: Literal[
        "adapter", "model", "checkpoint", "merged_model", "gguf", "onnx", "quantized", "other"
    ] = "adapter"
    path: str
    status: Literal["candidate", "kept", "rejected"] = "candidate"
    integrity: ArtifactIntegrity | None = None
    # NEW: whether the producing backend reloaded these weights and asserted equivalence.
    reload_verified: bool = False
    # Resolved LIVE from the source run at display time, never stored.
    base_model: str | None = None
    parameter_accounting_ref: Ref | None = None
    notes: str = ""


# --------------------------------------------------------------------------------------------------
# EvaluationResult — formalizes evaluation/reports + gates + adds the as-served-vs-raw axis.
# --------------------------------------------------------------------------------------------------
class EvalTarget(ContractModel):
    model: str
    artifact_ref: str | None = None
    run_ref: str | None = None
    phase: Literal["before", "after", "standalone"] = "standalone"


class EvalDataset(ContractModel):
    name: str = ""
    version_ref: str | None = None
    dataset_fingerprint: str | None = Field(default=None, pattern=SHA256_PATTERN)


class EvalMetric(ContractModel):
    """The scorer AND what it measures — so a number is never treated as quality without
    qualification (reports.EvaluationReport.metric honesty note)."""

    name: Literal["keyword_overlap", "llm_judge", "exact_match", "pass_rate", "custom"] = (
        "keyword_overlap"
    )
    measures: str = ""
    judge_model: str | None = None
    score_threshold: float | None = None


class AsServed(ContractModel):
    """How the model was actually served — the RAW-vs-AS-SERVED axis. Two evals of the 'same' model
    differ if quantization/adapter/template/decoding differ."""

    backend: str | None = None
    precision: PrecisionMode | None = None
    quantization: QuantizationMode | None = None
    adapter_applied: bool | None = None
    chat_template_applied: bool | None = None
    decoding: JsonObject = Field(default_factory=dict)


class EvalSummary(ContractModel):
    examples_tested: int = Field(ge=0)
    average_score: float
    failed_examples: int = Field(default=0, ge=0)
    pass_rate: float | None = Field(default=None, ge=0, le=1)
    weak_tags: list[str] = Field(default_factory=list)
    average_manual_score: float | None = None


class EvalGate(ContractModel):
    """Grounded in gates/models.GateReport/GateStatus (pass/warn/block, counts, effective
    thresholds behind the verdict for reproducibility)."""

    overall_status: Literal["pass", "warn", "block"]
    pass_count: int = Field(default=0, ge=0)
    warn_count: int = Field(default=0, ge=0)
    block_count: int = Field(default=0, ge=0)
    min_eval_average_score: float | None = None
    min_eval_pass_rate: float | None = None
    max_regression_score_drop: float | None = None


class EvaluationResult(ContractModel):
    """The outcome of evaluating a model/dataset, with an explicit as-served vs raw distinction so a
    number is never presented as a quality signal without saying what produced it. Formalizes
    evaluation/reports.EvaluationReport + gates/models.GateReport."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    eval_id: str = Field(min_length=1)
    generated_at: str | None = None
    target: EvalTarget
    dataset: EvalDataset | None = None
    metric: EvalMetric
    as_served: AsServed | None = None
    summary: EvalSummary
    gate: EvalGate | None = None
    # Presenting a before/after delta requires this to be null (weight_card provenance guard).
    provenance_caveat: str | None = None
    report_ref: str | None = None
    parameter_accounting_ref: Ref | None = None


# --------------------------------------------------------------------------------------------------
# RunEvent — the streamed telemetry envelope (NEW).
# --------------------------------------------------------------------------------------------------
class EventMetrics(ContractModel):
    """Present on metric/heartbeat events. All optional — a worker emits what it can sample. The
    memory block + step_time make the WDDM spill (10-25x slowdown, non-zero shared bytes) visible."""

    memory: MemoryMetrics | None = None
    gpu_utilization: float | None = Field(default=None, ge=0, le=100)
    memory_controller_utilization: float | None = Field(default=None, ge=0, le=100)
    power_watts: float | None = Field(default=None, ge=0)
    temperature_c: float | None = None
    pcie_tx_bytes_per_sec: int | None = Field(default=None, ge=0)
    pcie_rx_bytes_per_sec: int | None = Field(default=None, ge=0)
    step_time_seconds: float | None = Field(default=None, ge=0)
    tokens_per_sec: float | None = Field(default=None, ge=0)
    # The honest training rate that ignores padding, paired with the plan's supervised-token target.
    supervised_tokens_per_sec: float | None = Field(default=None, ge=0)
    # Raw per-optimizer-step token counts actually observed by the trainer (summed over the step's
    # accumulation microbatches), and how many microbatches were observed. These are the source of truth
    # the rates are derived from, so a rate can be validated against ``count / step_time``.
    # ``observed_microbatches == 0`` means the observer never saw a batch: the counts are UNAVAILABLE
    # (null), never a measured zero. A present count of 0 supervised tokens on a completed step is a real
    # (and, for supervised training, invalid) observation - it is NOT silently coerced away.
    nonpadding_tokens: int | None = Field(default=None, ge=0)
    supervised_tokens: int | None = Field(default=None, ge=0)
    observed_microbatches: int | None = Field(default=None, ge=0)
    loss: float | None = None
    grad_norm: float | None = Field(default=None, ge=0)
    learning_rate: float | None = Field(default=None, ge=0)
    parameter_observations: list[ParameterObservation] = Field(default_factory=list)

    @field_validator("parameter_observations")
    @classmethod
    def _sorted_parameter_observations(
        cls, values: list[ParameterObservation]
    ) -> list[ParameterObservation]:
        ids = [item.observation_id for item in values]
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            raise ValueError("event parameter observations must be sorted by unique observation_id")
        return values

    @field_validator("loss")
    @classmethod
    def _finite_loss(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("event loss must be finite")
        return value


class RunEvent(ContractModel):
    """One envelope in the structured telemetry stream a worker emits for a run — the RunEvent half
    of the immutable-RunPlan-in / RunEvent-stream-out worker protocol. NEW; the engine has no
    streaming telemetry today (run_registry is a durable per-run record, not an event stream)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    event_type: Literal[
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
    run_id: str = Field(min_length=1)
    # Monotonic per-run sequence number so a consumer can order/dedupe a resumed stream.
    seq: int = Field(ge=0)
    emitted_at: str
    stage: StageMarker | None = None
    microstep: int | None = Field(default=None, ge=0)
    optimizer_step: int | None = Field(default=None, ge=0)
    epoch: float | None = Field(default=None, ge=0)
    message: str | None = None
    metrics: EventMetrics | None = None
    # A live fit reclassification when the memory signature shifts (e.g. NATIVE_TIGHT → SPILL).
    fit: FitClassification | None = None
    payload: JsonObject | None = None


# --------------------------------------------------------------------------------------------------
# RunManifest — the durable run instance. Formalizes run_registry.TrainingRunRecord.
# --------------------------------------------------------------------------------------------------
class RunProcessInfo(ContractModel):
    """Process identity so a recycled pid is never mistaken for a live run. A 'running' record whose
    pid is not alive reconciles to 'interrupted' (run_registry.reconcile_running_records)."""

    pid: int | None = None
    process_started_at: str | None = None
    argv: list[str] = Field(default_factory=list)
    exit_code: int | None = None


class RunEvaluationLink(ContractModel):
    before_eval_ref: str | None = None
    after_eval_ref: str | None = None
    # The model/adapter the after-eval actually targeted (run_registry.after_eval_model).
    after_eval_model: str | None = None


class RunReproducibility(ContractModel):
    """Embedded reproducibility manifest (provenance.RunProvenance) for a self-contained audit."""

    dataset_fingerprint: str | None = Field(default=None, pattern=SHA256_PATTERN)
    dataset_row_count: int = Field(default=0, ge=0)
    config_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    engine_version: str = ""
    platform: str = ""
    python_version: str = ""


class OptimizerStepLossEvidence(ContractModel):
    """One finite loss bound to exactly one completed optimizer step."""

    optimizer_step: int = Field(ge=1)
    loss: float

    @field_validator("loss", mode="before")
    @classmethod
    def _strict_numeric_loss(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("optimizer-step loss evidence must be a JSON number")
        return value

    @field_validator("loss")
    @classmethod
    def _finite_loss(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("optimizer-step loss evidence must be finite")
        return value


class TrainableStateChangeEvidence(ContractModel):
    """Canonical before/after identity for the complete trainable adapter state."""

    hash_algorithm: Literal["sha256-trainable-state-v1"] = "sha256-trainable-state-v1"
    before_sha256: str = Field(pattern=SHA256_PATTERN)
    after_sha256: str = Field(pattern=SHA256_PATTERN)
    trainable_tensor_count: int = Field(ge=1)
    trainable_tensor_names: list[str] = Field(min_length=1)
    changed_tensor_count: int = Field(ge=1)
    changed_tensor_names: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _proved_change(self) -> TrainableStateChangeEvidence:
        if self.before_sha256 == self.after_sha256:
            raise ValueError("trainable state hashes must differ after a successful update")
        if self.trainable_tensor_names != sorted(set(self.trainable_tensor_names)):
            raise ValueError("trainable tensor names must be sorted and unique")
        if self.trainable_tensor_count != len(self.trainable_tensor_names):
            raise ValueError("trainable tensor count must match its complete name inventory")
        if self.changed_tensor_names != sorted(set(self.changed_tensor_names)):
            raise ValueError("changed trainable tensor names must be sorted and unique")
        if self.changed_tensor_count != len(self.changed_tensor_names):
            raise ValueError("changed trainable tensor count must match its name inventory")
        if self.changed_tensor_count > self.trainable_tensor_count:
            raise ValueError("changed trainable tensor count exceeds the trainable inventory")
        if not set(self.changed_tensor_names).issubset(self.trainable_tensor_names):
            raise ValueError("changed trainable tensor names must belong to the trainable inventory")
        return self


class GradientCoverageEvidence(ContractModel):
    """Observed materialized adapter gradients without claiming unused tensors had gradients."""

    eligible_tensor_count: int = Field(ge=1)
    eligible_tensor_names: list[str] = Field(min_length=1)
    observed_tensor_count: int = Field(ge=1)
    observed_tensor_names: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _honest_coverage(self) -> GradientCoverageEvidence:
        if self.eligible_tensor_names != sorted(set(self.eligible_tensor_names)):
            raise ValueError("eligible gradient tensor names must be sorted and unique")
        if self.eligible_tensor_count != len(self.eligible_tensor_names):
            raise ValueError("eligible gradient count must match its complete name inventory")
        if self.observed_tensor_names != sorted(set(self.observed_tensor_names)):
            raise ValueError("observed gradient tensor names must be sorted and unique")
        if self.observed_tensor_count != len(self.observed_tensor_names):
            raise ValueError("observed gradient count must match its name inventory")
        if self.observed_tensor_count > self.eligible_tensor_count:
            raise ValueError("observed gradient count exceeds the eligible trainable inventory")
        if not set(self.observed_tensor_names).issubset(self.eligible_tensor_names):
            raise ValueError("observed gradient names must belong to the eligible inventory")
        return self


def _validate_safetensors_export_change(
    *,
    before_sha256: str,
    after_sha256: str,
    tensor_count: int,
    tensor_names: list[str],
    changed_tensor_count: int,
    changed_tensor_names: list[str],
    noun: str,
    activity: str,
) -> None:
    """Shared fail-closed checks for a safetensors export-state identity, so the adapter and full-model
    sibling evidence models cannot drift. ``noun`` ('adapter' / 'model') + ``activity`` ('training' /
    'pretraining') reproduce each model's exact messages; the checks themselves are identical."""
    if before_sha256 == after_sha256:
        raise ValueError(f"{noun} export state must change during successful {activity}")
    if tensor_names != sorted(set(tensor_names)):
        raise ValueError(f"{noun} export tensor names must be sorted and unique")
    if tensor_count != len(tensor_names):
        raise ValueError(f"{noun} export tensor count must match its complete name inventory")
    if changed_tensor_names != sorted(set(changed_tensor_names)):
        raise ValueError(f"changed {noun} export names must be sorted and unique")
    if changed_tensor_count != len(changed_tensor_names):
        raise ValueError(f"changed {noun} export count must match its name inventory")
    if not set(changed_tensor_names).issubset(tensor_names):
        raise ValueError(f"changed {noun} export names must belong to the export inventory")


class AdapterExportStateEvidence(ContractModel):
    """Canonical identity for the exact PEFT state expected in adapter_model.safetensors."""

    hash_algorithm: Literal["sha256-safetensors-tensor-state-v1"] = (
        "sha256-safetensors-tensor-state-v1"
    )
    before_sha256: str = Field(pattern=SHA256_PATTERN)
    after_sha256: str = Field(pattern=SHA256_PATTERN)
    tensor_count: int = Field(ge=1)
    tensor_names: list[str] = Field(min_length=1)
    changed_tensor_count: int = Field(ge=1)
    changed_tensor_names: list[str] = Field(min_length=1)
    adapter_config_semantic_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _proved_export_change(self) -> AdapterExportStateEvidence:
        _validate_safetensors_export_change(
            before_sha256=self.before_sha256,
            after_sha256=self.after_sha256,
            tensor_count=self.tensor_count,
            tensor_names=self.tensor_names,
            changed_tensor_count=self.changed_tensor_count,
            changed_tensor_names=self.changed_tensor_names,
            noun="adapter",
            activity="training",
        )
        return self


class TrainingExecutionEvidence(ContractModel):
    """Trainer-side proof produced before adapter export is admitted as a success."""

    trainable_state: TrainableStateChangeEvidence
    adapter_export_state: AdapterExportStateEvidence
    gradient_coverage: GradientCoverageEvidence
    optimizer_created: Literal[True]
    completed_optimizer_steps: int = Field(ge=1)
    # A resumed run's HF global_step CONTINUES from the restored checkpoint, so its per-step evidence
    # covers the ABSOLUTE steps [resumed_from+1 .. completed], not [1 .. completed]. 0 = a fresh run.
    resumed_from_optimizer_step: int = Field(default=0, ge=0)
    step_losses: list[OptimizerStepLossEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_loss_per_completed_step(self) -> TrainingExecutionEvidence:
        observed_steps = [item.optimizer_step for item in self.step_losses]
        expected_steps = list(
            range(self.resumed_from_optimizer_step + 1, self.completed_optimizer_steps + 1)
        )
        if observed_steps != expected_steps:
            raise ValueError(
                "step_losses must contain exactly one ordered finite loss for every completed step"
            )
        changed = set(self.trainable_state.changed_tensor_names)
        observed_gradients = set(self.gradient_coverage.observed_tensor_names)
        if (
            self.gradient_coverage.eligible_tensor_names
            != self.trainable_state.trainable_tensor_names
        ):
            raise ValueError(
                "gradient eligibility must equal the complete trainable-state inventory"
            )
        if not changed.intersection(observed_gradients):
            raise ValueError(
                "at least one changed trainable tensor must have an observed materialized gradient"
            )
        if self.adapter_export_state.tensor_count != self.trainable_state.trainable_tensor_count:
            raise ValueError(
                "adapter export tensor count must equal the complete trainable-state inventory"
            )
        return self


class TrainingSuccessEvidence(ContractModel):
    """All gates required before a resolved run or measured fit may be called successful."""

    execution: TrainingExecutionEvidence
    output_path_verified: Literal[True]
    adapter_bytes_verified: Literal[True]
    artifact_integrity_verified: Literal[True]
    adapter_safetensors_sha256: str = Field(pattern=SHA256_PATTERN)
    adapter_config_sha256: str = Field(pattern=SHA256_PATTERN)
    measured_peak: MemoryMetrics | None = None


class FullModelExportStateEvidence(ContractModel):
    """Canonical identity for the exact full-parameter model state expected in model.safetensors.

    The full-parameter sibling of :class:`AdapterExportStateEvidence`: from-scratch / continued
    pretraining exports the WHOLE model (model.safetensors), not a PEFT adapter, so the pinned config is
    the model config (``model_config_semantic_sha256``), never an adapter config. Dense- and MoE-safe:
    the tensor inventory is a plain name/hash set, so a MoE model simply carries more expert tensors."""

    hash_algorithm: Literal["sha256-safetensors-tensor-state-v1"] = (
        "sha256-safetensors-tensor-state-v1"
    )
    before_sha256: str = Field(pattern=SHA256_PATTERN)
    after_sha256: str = Field(pattern=SHA256_PATTERN)
    tensor_count: int = Field(ge=1)
    tensor_names: list[str] = Field(min_length=1)
    changed_tensor_count: int = Field(ge=1)
    changed_tensor_names: list[str] = Field(min_length=1)
    model_config_semantic_sha256: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _proved_export_change(self) -> FullModelExportStateEvidence:
        _validate_safetensors_export_change(
            before_sha256=self.before_sha256,
            after_sha256=self.after_sha256,
            tensor_count=self.tensor_count,
            tensor_names=self.tensor_names,
            changed_tensor_count=self.changed_tensor_count,
            changed_tensor_names=self.changed_tensor_names,
            noun="model",
            activity="pretraining",
        )
        return self


class PretrainingExecutionEvidence(ContractModel):
    """Trainer-side proof produced before a full-parameter pretraining model is admitted as a success.

    The full-parameter sibling of :class:`TrainingExecutionEvidence`. It REUSES the generic, adapter-free
    evidence pieces - :class:`TrainableStateChangeEvidence` (here the trainable set is the COMPLETE
    parameter inventory, not an adapter), :class:`GradientCoverageEvidence`, and
    :class:`OptimizerStepLossEvidence` - and swaps the adapter export for the full-model export
    (:class:`FullModelExportStateEvidence`). None of these are part of the sealed execution config, so the
    reuse cannot perturb the byte-locked SFT / pretraining seals."""

    trainable_state: TrainableStateChangeEvidence
    model_export_state: FullModelExportStateEvidence
    gradient_coverage: GradientCoverageEvidence
    optimizer_created: Literal[True]
    completed_optimizer_steps: int = Field(ge=1)
    step_losses: list[OptimizerStepLossEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_loss_per_completed_step(self) -> PretrainingExecutionEvidence:
        observed_steps = [item.optimizer_step for item in self.step_losses]
        expected_steps = list(range(1, self.completed_optimizer_steps + 1))
        if observed_steps != expected_steps:
            raise ValueError(
                "step_losses must contain exactly one ordered finite loss for every completed step"
            )
        changed = set(self.trainable_state.changed_tensor_names)
        observed_gradients = set(self.gradient_coverage.observed_tensor_names)
        if (
            self.gradient_coverage.eligible_tensor_names
            != self.trainable_state.trainable_tensor_names
        ):
            raise ValueError(
                "gradient eligibility must equal the complete trainable-state inventory"
            )
        if not changed.intersection(observed_gradients):
            raise ValueError(
                "at least one changed trainable tensor must have an observed materialized gradient"
            )
        if self.model_export_state.tensor_count != self.trainable_state.trainable_tensor_count:
            raise ValueError(
                "model export tensor count must equal the complete trainable-state inventory"
            )
        return self


class PretrainingSuccessEvidence(ContractModel):
    """All gates required before a resolved from-scratch / continued pretraining run may be called
    successful. The full-parameter sibling of :class:`TrainingSuccessEvidence` - it verifies the exported
    model bytes (model.safetensors), not an adapter."""

    execution: PretrainingExecutionEvidence
    output_path_verified: Literal[True]
    model_bytes_verified: Literal[True]
    artifact_integrity_verified: Literal[True]
    model_safetensors_sha256: str = Field(pattern=SHA256_PATTERN)
    model_config_sha256: str = Field(pattern=SHA256_PATTERN)
    measured_peak: MemoryMetrics | None = None


class PreferenceRewardMarginEvidence(ContractModel):
    """One optimizer step's DPO reward signal: the implicit rewards for the chosen and rejected
    completions (each ``beta * (policy_logratio - reference_logratio)`` against the FROZEN reference)
    and their margin. A real DPO step separates the pair; recording the margin proves the preference
    signal was live and not a degenerate copy of an SFT loss."""

    optimizer_step: int = Field(ge=1)
    chosen_reward: float
    rejected_reward: float
    margin: float

    @field_validator("chosen_reward", "rejected_reward", "margin", mode="before")
    @classmethod
    def _strict_numeric(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("preference reward evidence must be JSON numbers")
        return value

    @field_validator("chosen_reward", "rejected_reward", "margin")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("preference reward evidence must be finite")
        return value

    @model_validator(mode="after")
    def _margin_matches_rewards(self) -> PreferenceRewardMarginEvidence:
        if not math.isclose(
            self.margin, self.chosen_reward - self.rejected_reward, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError("preference reward margin must equal chosen_reward - rejected_reward")
        return self


class PreferenceExecutionEvidence(ContractModel):
    """Trainer-side proof for an offline DPO (preference) run before its adapter is admitted a success.

    The adapter sibling of :class:`TrainingExecutionEvidence` for preference optimization: it REUSES the
    generic adapter evidence pieces (:class:`TrainableStateChangeEvidence` over the PEFT adapter,
    :class:`AdapterExportStateEvidence`, :class:`GradientCoverageEvidence`,
    :class:`OptimizerStepLossEvidence`) and adds the preference-specific honesty signals: the reference
    model was FROZEN (produced no gradient), real preference PAIRS were consumed, and every completed step
    carries the DPO reward margin the loss was built from. None of these are part of the sealed execution
    config, so the reuse cannot perturb the byte-locked SFT / pretraining / preference seals."""

    trainable_state: TrainableStateChangeEvidence
    adapter_export_state: AdapterExportStateEvidence
    gradient_coverage: GradientCoverageEvidence
    optimizer_created: Literal[True]
    completed_optimizer_steps: int = Field(ge=1)
    step_losses: list[OptimizerStepLossEvidence] = Field(min_length=1)
    reference_model_frozen: Literal[True]
    preference_pairs_consumed: int = Field(ge=1)
    step_reward_margins: list[PreferenceRewardMarginEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_loss_and_margin_per_completed_step(self) -> PreferenceExecutionEvidence:
        expected_steps = list(range(1, self.completed_optimizer_steps + 1))
        if [item.optimizer_step for item in self.step_losses] != expected_steps:
            raise ValueError(
                "step_losses must contain exactly one ordered finite loss for every completed step"
            )
        if [item.optimizer_step for item in self.step_reward_margins] != expected_steps:
            raise ValueError(
                "step_reward_margins must contain exactly one ordered DPO reward margin for every "
                "completed optimizer step"
            )
        changed = set(self.trainable_state.changed_tensor_names)
        observed_gradients = set(self.gradient_coverage.observed_tensor_names)
        if (
            self.gradient_coverage.eligible_tensor_names
            != self.trainable_state.trainable_tensor_names
        ):
            raise ValueError(
                "gradient eligibility must equal the complete trainable-state inventory"
            )
        if not changed.intersection(observed_gradients):
            raise ValueError(
                "at least one changed trainable tensor must have an observed materialized gradient"
            )
        if self.adapter_export_state.tensor_count != self.trainable_state.trainable_tensor_count:
            raise ValueError(
                "adapter export tensor count must equal the complete trainable-state inventory"
            )
        return self


class PreferenceSuccessEvidence(ContractModel):
    """All gates required before a resolved offline DPO run may be called successful. The preference
    sibling of :class:`TrainingSuccessEvidence` - it verifies the exported PEFT adapter bytes
    (adapter_model.safetensors), not a full model."""

    execution: PreferenceExecutionEvidence
    output_path_verified: Literal[True]
    adapter_bytes_verified: Literal[True]
    artifact_integrity_verified: Literal[True]
    adapter_safetensors_sha256: str = Field(pattern=SHA256_PATTERN)
    adapter_config_sha256: str = Field(pattern=SHA256_PATTERN)
    measured_peak: MemoryMetrics | None = None


class RewardExecutionEvidence(ContractModel):
    """Trainer-side proof for a pairwise reward-model run before its adapter is admitted a success (RL
    slice S5a). The reward sibling of :class:`PreferenceExecutionEvidence`: it REUSES the generic adapter
    evidence pieces (:class:`TrainableStateChangeEvidence`, :class:`AdapterExportStateEvidence`,
    :class:`GradientCoverageEvidence`, :class:`OptimizerStepLossEvidence`) and adds the reward-specific
    honesty signals: real preference PAIRS were consumed, and every completed step carries the reward
    margin (``score(chosen) - score(rejected)``) the Bradley-Terry loss was built from. A reward model has
    NO reference model - it scores directly via the SEQ_CLS head - so there is no reference-frozen signal.
    None of these are part of the sealed execution config, so the reuse cannot perturb the byte-locked
    SFT / pretraining / preference / reward seals."""

    trainable_state: TrainableStateChangeEvidence
    adapter_export_state: AdapterExportStateEvidence
    gradient_coverage: GradientCoverageEvidence
    optimizer_created: Literal[True]
    completed_optimizer_steps: int = Field(ge=1)
    step_losses: list[OptimizerStepLossEvidence] = Field(min_length=1)
    reward_pairs_consumed: int = Field(ge=1)
    # Reuses the generic chosen/rejected/margin record; for a reward model the values are the EXPLICIT
    # SEQ_CLS scores (not DPO implicit rewards), margin = score(chosen) - score(rejected).
    step_reward_margins: list[PreferenceRewardMarginEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_loss_and_margin_per_completed_step(self) -> RewardExecutionEvidence:
        expected_steps = list(range(1, self.completed_optimizer_steps + 1))
        if [item.optimizer_step for item in self.step_losses] != expected_steps:
            raise ValueError(
                "step_losses must contain exactly one ordered finite loss for every completed step"
            )
        if [item.optimizer_step for item in self.step_reward_margins] != expected_steps:
            raise ValueError(
                "step_reward_margins must contain exactly one ordered reward margin for every completed "
                "optimizer step"
            )
        changed = set(self.trainable_state.changed_tensor_names)
        observed_gradients = set(self.gradient_coverage.observed_tensor_names)
        if (
            self.gradient_coverage.eligible_tensor_names
            != self.trainable_state.trainable_tensor_names
        ):
            raise ValueError(
                "gradient eligibility must equal the complete trainable-state inventory"
            )
        if not changed.intersection(observed_gradients):
            raise ValueError(
                "at least one changed trainable tensor must have an observed materialized gradient"
            )
        if self.adapter_export_state.tensor_count != self.trainable_state.trainable_tensor_count:
            raise ValueError(
                "adapter export tensor count must equal the complete trainable-state inventory"
            )
        return self


class RewardSuccessEvidence(ContractModel):
    """All gates required before a resolved pairwise reward-model run may be called successful. The reward
    sibling of :class:`PreferenceSuccessEvidence` - it verifies the exported reward artifact (a SEQ_CLS
    LoRA adapter + scalar score head) AND the PROMOTION GATE: held-out pairwise ranking accuracy. A falling
    training loss is never the gate - a reward model must RANK held-out chosen>rejected pairs correctly."""

    execution: RewardExecutionEvidence
    output_path_verified: Literal[True]
    adapter_bytes_verified: Literal[True]
    artifact_integrity_verified: Literal[True]
    adapter_safetensors_sha256: str = Field(pattern=SHA256_PATTERN)
    adapter_config_sha256: str = Field(pattern=SHA256_PATTERN)
    # The promotion gate: the fraction of HELD-OUT pairs the model scores chosen > rejected.
    heldout_pairwise_accuracy: float = Field(ge=0.0, le=1.0)
    heldout_pairs_evaluated: int = Field(ge=1)
    measured_peak: MemoryMetrics | None = None


class RolloutStepEvidence(ContractModel):
    """One optimizer step's on-policy RL signal (RL slice S5b): the GROUP of rollouts sampled from the
    current policy, their mean reward (from the served reward source), the KL divergence to the FROZEN
    reference (the safety rail - a blown-up KL is reward-hacking / collapse), the policy entropy, and the
    mean group-relative advantage the GRPO update was built from. Recording these proves the step was
    on-policy + reward-driven, not a degenerate SFT loss."""

    optimizer_step: int = Field(ge=1)
    rollouts_sampled: int = Field(ge=2)
    mean_reward: float
    kl_to_reference: float = Field(ge=0.0)
    entropy: float
    mean_advantage: float

    @field_validator("mean_reward", "kl_to_reference", "entropy", "mean_advantage", mode="before")
    @classmethod
    def _strict_numeric(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("rollout step evidence must be JSON numbers")
        return value

    @field_validator("mean_reward", "kl_to_reference", "entropy", "mean_advantage")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("rollout step evidence must be finite")
        return value


class RolloutExecutionEvidence(ContractModel):
    """Trainer-side proof for an on-policy RL (GRPO) run before its policy adapter is admitted a success
    (RL slice S5b). The on-policy sibling of :class:`RewardExecutionEvidence`: it REUSES the generic
    adapter evidence pieces (:class:`TrainableStateChangeEvidence`, :class:`AdapterExportStateEvidence`,
    :class:`GradientCoverageEvidence`, :class:`OptimizerStepLossEvidence`) and adds the on-policy honesty
    signals: the KL reference model was FROZEN, real rollouts were sampled, and every completed step carries
    its rollout stats (group size, mean reward, KL, entropy, advantage). None of these are part of the
    sealed execution config, so the reuse cannot perturb the byte-locked SFT / pretraining / preference /
    reward / rollout seals."""

    trainable_state: TrainableStateChangeEvidence
    adapter_export_state: AdapterExportStateEvidence
    gradient_coverage: GradientCoverageEvidence
    optimizer_created: Literal[True]
    completed_optimizer_steps: int = Field(ge=1)
    step_losses: list[OptimizerStepLossEvidence] = Field(min_length=1)
    reference_model_frozen: Literal[True]
    total_rollouts_sampled: int = Field(ge=2)
    step_rollout_stats: list[RolloutStepEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_loss_and_rollout_per_completed_step(self) -> RolloutExecutionEvidence:
        expected_steps = list(range(1, self.completed_optimizer_steps + 1))
        if [item.optimizer_step for item in self.step_losses] != expected_steps:
            raise ValueError(
                "step_losses must contain exactly one ordered finite loss for every completed step"
            )
        if [item.optimizer_step for item in self.step_rollout_stats] != expected_steps:
            raise ValueError(
                "step_rollout_stats must contain exactly one ordered rollout record for every completed "
                "optimizer step"
            )
        changed = set(self.trainable_state.changed_tensor_names)
        observed_gradients = set(self.gradient_coverage.observed_tensor_names)
        if (
            self.gradient_coverage.eligible_tensor_names
            != self.trainable_state.trainable_tensor_names
        ):
            raise ValueError(
                "gradient eligibility must equal the complete trainable-state inventory"
            )
        if not changed.intersection(observed_gradients):
            raise ValueError(
                "at least one changed trainable tensor must have an observed materialized gradient"
            )
        if self.adapter_export_state.tensor_count != self.trainable_state.trainable_tensor_count:
            raise ValueError(
                "adapter export tensor count must equal the complete trainable-state inventory"
            )
        return self


class RolloutSuccessEvidence(ContractModel):
    """All gates required before a resolved on-policy RL (GRPO) run may be called successful (RL slice S5b).
    The on-policy sibling of :class:`RewardSuccessEvidence` - it verifies the exported policy adapter AND
    the PROMOTION GATE: a MEASURED held-out mean-reward LIFT while the KL to the reference stayed within
    bound. A falling training loss is never the gate; training reward alone is not either (it reward-hacks).
    A run that blew the KL bound is NOT an admissible on-policy success - the frozen reference is the safety
    rail."""

    execution: RolloutExecutionEvidence
    output_path_verified: Literal[True]
    adapter_bytes_verified: Literal[True]
    artifact_integrity_verified: Literal[True]
    adapter_safetensors_sha256: str = Field(pattern=SHA256_PATTERN)
    adapter_config_sha256: str = Field(pattern=SHA256_PATTERN)
    # The promotion gate: a held-out mean-reward LIFT (policy - baseline/reference) while KL stays bounded.
    heldout_prompts_evaluated: int = Field(ge=1)
    heldout_baseline_mean_reward: float
    heldout_policy_mean_reward: float
    heldout_mean_reward_lift: float
    heldout_max_kl_to_reference: float = Field(ge=0.0)
    kl_bound: float = Field(gt=0.0)
    measured_peak: MemoryMetrics | None = None

    @field_validator(
        "heldout_baseline_mean_reward",
        "heldout_policy_mean_reward",
        "heldout_mean_reward_lift",
        "heldout_max_kl_to_reference",
    )
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("held-out reward evidence must be finite")
        return value

    @model_validator(mode="after")
    def _lift_consistent_and_kl_bounded(self) -> RolloutSuccessEvidence:
        if not math.isclose(
            self.heldout_mean_reward_lift,
            self.heldout_policy_mean_reward - self.heldout_baseline_mean_reward,
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "heldout_mean_reward_lift must equal heldout_policy_mean_reward - "
                "heldout_baseline_mean_reward"
            )
        # KL is the hard safety rail: a success that diverged past the bound is reward-hacking / collapse.
        if self.heldout_max_kl_to_reference > self.kl_bound:
            raise ValueError(
                "an admissible on-policy success must keep the held-out KL to the reference within kl_bound"
            )
        return self


class RunManifest(ContractModel):
    """A single run INSTANCE: the crash-safe durable record of one execution of a RunPlan.
    Formalizes run_registry.TrainingRunRecord almost field-for-field + its state machine (terminal =
    {succeeded, failed, cancelled, interrupted}; a dead-pid 'running' record reconciles to
    interrupted)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    run_id: _RecordId
    plan_ref: Ref
    environment_ref: Ref | None = None
    dataset_ref: Ref | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    state: Literal[
        "prepared", "running", "succeeded", "failed", "cancelled", "interrupted"
    ] = "prepared"
    base_model: str = ""
    target: str = ""
    process: RunProcessInfo | None = None
    output_dir: str = ""
    checkpoints: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    parameter_accounting_refs: list[Ref] = Field(default_factory=list)
    evaluation: RunEvaluationLink | None = None
    reproducibility: RunReproducibility | None = None
    # Present on abnormal termination (state in {failed, interrupted}).
    failure: FailureRecord | None = None
    # Post-run fit reconciliation from observed peak memory (planned NATIVE_SAFE, or a spill?).
    final_fit: FitClassification | None = None
    training_success_evidence: TrainingSuccessEvidence | None = None
    # The full-parameter pretraining sibling of training_success_evidence: present on a succeeded
    # from-scratch / continued pretraining run (model.safetensors export), mutually exclusive with the
    # adapter evidence above. Absent until the (gated) pretraining worker capture lands.
    pretraining_success_evidence: PretrainingSuccessEvidence | None = None
    # Offline DPO (preference) run - a PEFT adapter over a frozen reference; mutually exclusive with the
    # SFT-adapter and full-model evidence above. Absent until the (gated) DPO worker capture lands.
    preference_success_evidence: PreferenceSuccessEvidence | None = None
    # Full-parameter SFT run - a full model (like pretraining), NOT an adapter. It reuses the full-model
    # PretrainingSuccessEvidence shape (the same model.safetensors + full-model export evidence); the
    # dedicated field keeps it distinct from a pretraining run. Mutually exclusive with the families above.
    full_finetune_success_evidence: PretrainingSuccessEvidence | None = None
    # The pairwise reward-model sibling (RL slice S5a): present on a succeeded reward run, absent otherwise.
    reward_success_evidence: RewardSuccessEvidence | None = None
    # The on-policy RL (GRPO) sibling (RL slice S5b): present on a succeeded rollout run, absent otherwise.
    rollout_success_evidence: RolloutSuccessEvidence | None = None
    # Present only on a run that resumed from a parent checkpoint - explicit parent-run + parent-
    # checkpoint provenance for a fresh run identity (#440). Absent for an ordinary from-scratch run.
    resume_lineage: ResumeLineage | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _one_success_evidence_family(self) -> RunManifest:
        # A run has AT MOST ONE success-evidence family - they describe incompatible artifacts (an SFT
        # adapter, a full pretraining model, or a DPO adapter). Enforce the invariant the field docs
        # assert rather than leaving conflict resolution to callers; a prepared / running / failed run
        # carries none.
        families = (
            self.training_success_evidence is not None,
            self.pretraining_success_evidence is not None,
            self.preference_success_evidence is not None,
            self.full_finetune_success_evidence is not None,
            self.reward_success_evidence is not None,
            self.rollout_success_evidence is not None,
        )
        if sum(families) > 1:
            raise ValueError(
                "a run carries at most one success-evidence family: SFT adapter "
                "(training_success_evidence) XOR full-model pretraining "
                "(pretraining_success_evidence) XOR preference/DPO adapter "
                "(preference_success_evidence) XOR full-parameter SFT "
                "(full_finetune_success_evidence) XOR pairwise reward model "
                "(reward_success_evidence) XOR on-policy RL policy "
                "(rollout_success_evidence)"
            )
        return self

    @field_validator("parameter_accounting_refs")
    @classmethod
    def _sorted_parameter_accounting_refs(cls, values: list[Ref]) -> list[Ref]:
        keys = [
            (
                item.id,
                item.hash.algo if item.hash is not None else "",
                (item.hash.value or "") if item.hash is not None else "",
            )
            for item in values
        ]
        if keys != sorted(set(keys)):
            raise ValueError("parameter_accounting_refs must be sorted and unique")
        return values

    @model_validator(mode="after")
    def _success_evidence_is_terminal_only(self) -> RunManifest:
        if self.state != "succeeded" and self.training_success_evidence is not None:
            raise ValueError("only a succeeded run may carry training success evidence")
        if self.state != "succeeded" and self.pretraining_success_evidence is not None:
            raise ValueError("only a succeeded run may carry pretraining success evidence")
        if self.state != "succeeded" and self.preference_success_evidence is not None:
            raise ValueError("only a succeeded run may carry preference success evidence")
        if self.state != "succeeded" and self.full_finetune_success_evidence is not None:
            raise ValueError("only a succeeded run may carry full-finetune success evidence")
        if self.state != "succeeded" and self.reward_success_evidence is not None:
            raise ValueError("only a succeeded run may carry reward success evidence")
        if self.state != "succeeded" and self.rollout_success_evidence is not None:
            raise ValueError("only a succeeded run may carry rollout success evidence")
        if (
            self.state != "succeeded"
            and self.final_fit is not None
            and self.final_fit.classification in {FitClass.NATIVE_SAFE, FitClass.NATIVE_TIGHT}
        ):
            raise ValueError("a non-succeeded run cannot carry a proven native fit")
        if (
            self.final_fit is not None
            and self.final_fit.classification in {FitClass.NATIVE_SAFE, FitClass.NATIVE_TIGHT}
            and self.training_success_evidence is None
            and self.pretraining_success_evidence is None
            and self.preference_success_evidence is None
            and self.full_finetune_success_evidence is None
            and self.reward_success_evidence is None
            and self.rollout_success_evidence is None
        ):
            # A proven native fit is earned by an SFT adapter, a full-model pretraining, a DPO adapter, a
            # full-parameter SFT, or a reward-model success - never none. The one-family XOR guard keeps them
            # from co-existing; this keeps a proven fit from standing on no success evidence at all.
            raise ValueError(
                "a proven native fit requires complete success evidence (an SFT adapter, a full-model "
                "pretraining, a DPO adapter, a full-parameter SFT run, or a reward-model run)"
            )
        return self


# --------------------------------------------------------------------------------------------------
# Measurement harness (Section 11) — raw telemetry samples + the derived, paper-facing summary.
#
# Two rules govern this block. (1) Raw is authoritative: a ``TelemetrySample`` line and the durable
# ``RunEvent`` stream are the collected truth; every ``RunTelemetrySummary`` field is DERIVED from
# those raw records and binds them by sha256 (``RawRecordBinding``) so a summary can never silently
# diverge from its source. (2) A telemetry gap never manufactures paper data: missing driver fields
# stay ``null`` (never zero-filled), and a run can be a genuine workload success while
# ``scientifically_complete`` is False because a required paper field was not captured.
# --------------------------------------------------------------------------------------------------
class GpuTelemetrySample(ContractModel):
    """One raw GPU environmental reading bound to an exact device index + UUID. Every field is
    optional: a driver that does not expose a field leaves it ``null`` and names the probe on the
    parent sample's ``probe_unavailable`` list. Values are never zero-filled. GPU/host *memory* lives
    in the sample's shared :class:`MemoryMetrics`, not here."""

    device_index: int | None = Field(default=None, ge=0)
    device_uuid: str | None = None
    utilization_percent: float | None = Field(default=None, ge=0, le=100)
    memory_controller_utilization_percent: float | None = Field(default=None, ge=0, le=100)
    power_watts: float | None = Field(default=None, ge=0)
    temperature_c: float | None = None
    graphics_clock_mhz: float | None = Field(default=None, ge=0)
    memory_clock_mhz: float | None = Field(default=None, ge=0)
    performance_state: str | None = None
    throttle_reasons: list[str] = Field(default_factory=list)


class HostTelemetrySample(ContractModel):
    """One raw host environmental reading. ``process_tree_rss_bytes`` is the worker *process tree*
    RSS (distinct from the single-process ``MemoryMetrics.process_rss_bytes``). Disk counters are
    cumulative byte totals; the aggregator differences them across the window."""

    process_tree_rss_bytes: int | None = Field(default=None, ge=0)
    system_ram_used_bytes: int | None = Field(default=None, ge=0)
    system_ram_available_bytes: int | None = Field(default=None, ge=0)
    swap_used_bytes: int | None = Field(default=None, ge=0)
    # A multi-core aggregate may exceed 100 (e.g. 380 across 4 busy cores); only a floor is enforced.
    cpu_utilization_percent: float | None = Field(default=None, ge=0)
    disk_read_bytes: int | None = Field(default=None, ge=0)
    disk_write_bytes: int | None = Field(default=None, ge=0)


class TelemetrySample(ContractModel):
    """One raw environmental sample (the harness's per-tick record). Written append-only, one JSON
    object per line, to ``<run-dir>/TelemetrySamples.jsonl`` as it is taken - the authoritative raw
    series the summary is derived from. ``monotonic_ns`` drives interval math; ``wall_utc`` is
    lineage only. ``sample_source`` keeps native-Linux, WSL, and Windows samples DISTINCT and is
    never collapsed into one category."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    run_id: str = Field(min_length=1)
    # Monotonic per-run sequence so a consumer can order/dedupe a reordered or resumed stream.
    sample_seq: int = Field(ge=0)
    monotonic_ns: int = Field(ge=0)
    wall_utc: str
    phase: Literal["baseline", "setup", "warmup", "measured", "teardown"]
    sample_source: OperatingSystem
    # The optimizer step in progress when the sample was taken (null before the first step).
    optimizer_step: int | None = Field(default=None, ge=0)
    gpu: GpuTelemetrySample | None = None
    host: HostTelemetrySample | None = None
    memory: MemoryMetrics | None = None
    # Fail-soft: probes that could not produce data for THIS sample (never zero-filled downstream).
    probe_unavailable: list[str] = Field(default_factory=list)


class TelemetryIdentity(ContractModel):
    """The complete lineage a metric record must link to be paper-valid (research ``METRICS.md``).
    All fields are optional strings; the harness fills what the plan/manifest expose, and
    :class:`ScientificCompleteness` decides whether the required subset is present."""

    study_id: str | None = None
    protocol_version: str | None = None
    amendment_id: str | None = None
    effective_matrix_sha256: str | None = None
    cell_id: str | None = None
    trial_id: str | None = None
    repository_commit: str | None = None
    worker_wheel_sha256: str | None = None
    environment_lock_hash: str | None = None
    capability_report_hash: str | None = None
    execution_probe_hash: str | None = None
    plan_id: str | None = None
    plan_hash: str | None = None
    execution_configuration_hash: str | None = None
    model_ref: str | None = None
    tokenizer_ref: str | None = None
    chat_template_sha256: str | None = None
    dataset_fingerprint: str | None = None
    run_id: str | None = None
    sequence_view: int | None = Field(default=None, ge=0)
    # Resume lineage so a resumed trial is never conflated with an uninterrupted one in paper evidence.
    # ``resumed`` is False for an ordinary from-scratch run; when True the parent run and the exact
    # continued-from optimizer step are recorded (mirrors RunManifest.resume_lineage).
    resumed: bool = False
    parent_run_id: str | None = None
    resumed_from_global_step: int | None = Field(default=None, ge=1)


class MetricSummary(ContractModel):
    """Descriptive statistics for one metric over a value set (measured steps/samples for a single
    run, or trial values for a cross-trial set). ``sample_standard_deviation`` uses the ``n-1``
    denominator and is null for ``count < 2``. Inputs are always the unrounded raw values."""

    unit: str
    count: int = Field(ge=0)
    mean: float | None = None
    median: float | None = None
    sample_standard_deviation: float | None = Field(default=None, ge=0)
    minimum: float | None = None
    maximum: float | None = None


class TrialConfidenceInterval(ContractModel):
    """A two-sided 95% Student-t interval for a per-trial mean (research ``METRICS.md``): for the
    ``n=3`` planned-trial design ``t_(0.975,2) = 4.3026527299``. Absent below three successful
    trials - reported as null, never fabricated."""

    unit: str
    trial_count: int = Field(ge=0)
    mean: float | None = None
    sample_standard_deviation: float | None = Field(default=None, ge=0)
    t_multiplier: float | None = Field(default=None, ge=0)
    half_width: float | None = Field(default=None, ge=0)
    lower: float | None = None
    upper: float | None = None
    reported: bool = False


class EnergyIntegration(ContractModel):
    """GPU energy from the trapezoidal rule over adjacent power samples
    ``E = sum(0.5*(P_i+P_{i+1})*(t_{i+1}-t_i))`` (research ``METRICS.md``). Intervals crossing the
    measured-window boundary are linearly clipped. All power in watts, time from the monotonic clock;
    joules are null when no power sample exists (never zero)."""

    method: Literal["trapezoidal-power-over-monotonic-time-v1"] = (
        "trapezoidal-power-over-monotonic-time-v1"
    )
    run_joules: float | None = Field(default=None, ge=0)
    measured_window_joules: float | None = Field(default=None, ge=0)
    joules_per_measured_optimizer_step: float | None = Field(default=None, ge=0)
    energy_per_1000_nonpadding_tokens: float | None = Field(default=None, ge=0)
    power_sample_count: int = Field(default=0, ge=0)
    time_weighted_mean_power_watts: float | None = Field(default=None, ge=0)
    median_measured_power_watts: float | None = Field(default=None, ge=0)
    max_power_watts: float | None = Field(default=None, ge=0)
    # Fraction of the measured window covered by at least one power-sample interval.
    coverage_fraction: float | None = Field(default=None, ge=0, le=1)
    boundary_clipped: bool = False


class SamplingCadence(ContractModel):
    """The observed inter-sample cadence, so a claimed 200 ms rate is checked against reality and no
    precision beyond the true cadence is invented."""

    requested_interval_ms: float | None = Field(default=None, ge=0)
    sample_count: int = Field(default=0, ge=0)
    observed_median_interval_ms: float | None = Field(default=None, ge=0)
    observed_min_interval_ms: float | None = Field(default=None, ge=0)
    observed_max_interval_ms: float | None = Field(default=None, ge=0)
    source: OperatingSystem | None = None


class MeasurementOverhead(ContractModel):
    """The sampler's own cost, so telemetry overhead is quantified rather than assumed negligible."""

    method: Literal["cumulative-sampler-busy-time-v1"] = "cumulative-sampler-busy-time-v1"
    total_sampler_seconds: float | None = Field(default=None, ge=0)
    per_sample_mean_seconds: float | None = Field(default=None, ge=0)
    wall_seconds: float | None = Field(default=None, ge=0)
    overhead_fraction_of_wall: float | None = Field(default=None, ge=0)


class ScientificCompleteness(ContractModel):
    """Whether the run captured every field the paper requires. A telemetry gap NEVER converts a
    workload success into paper data: ``scientifically_complete`` may be False even when the run
    succeeded, and it does not alter the run's terminal state.

    Completeness is reported in three separable dimensions so a workload success with incomplete
    instrumentation is never conflated with a paper-ready measurement (the v6 lesson: token throughput
    read 0.0 because an observer missed batches, yet the run itself succeeded):

    - ``scientific_resource_complete`` - every required RESOURCE paper field (loss, step time, GPU power,
      GPU memory, energy, host RSS, and the identity chain) is present. This is exactly the historical
      ``scientifically_complete`` set and is kept equal to it for backward compatibility.
    - ``scientific_throughput_complete`` - token accounting is VALID for every measured optimizer step:
      a positive supervised-token count actually observed, a positive step duration, and a token rate
      that equals observed tokens / observed duration (no NaN/Inf, no negative, no sequence-length
      fabrication, no averaging a missing step as zero).
    - ``paper_performance_complete`` - both of the above; required for any paper PERFORMANCE cell.

    ``workload_success`` is orthogonal and lives on the RunManifest terminal state - an observer failure
    marks telemetry incomplete here without failing the workload."""

    scientifically_complete: bool
    missing_required_paper_fields: list[str] = Field(default_factory=list)
    telemetry_degraded: bool = False
    degraded_sample_count: int = Field(default=0, ge=0)
    reason: str = ""
    # Separable completeness dimensions (default False so older summaries deserialize unchanged).
    scientific_resource_complete: bool = False
    scientific_throughput_complete: bool = False
    paper_performance_complete: bool = False
    throughput_validity_reason: str = ""

    @field_validator("missing_required_paper_fields")
    @classmethod
    def _sorted_unique_missing(cls, values: list[str]) -> list[str]:
        if values != sorted(set(values)):
            raise ValueError("missing_required_paper_fields must be sorted and unique")
        return values


class RawRecordBinding(ContractModel):
    """The exact raw file a summary was derived from - path, sha256, and line count - so a summary is
    provably a function of its raw source and cannot silently drift from it."""

    record_kind: Literal["run_events", "telemetry_samples", "run_manifest"]
    path: str
    sha256: str = Field(pattern=SHA256_PATTERN)
    line_count: int = Field(ge=0)


class MemoryWindowSummary(ContractModel):
    """Baseline, measured-window maximum, and whole-run maximum of the memory signature, kept
    separate so a model-load peak is never confused with steady-state residency (``METRICS.md``)."""

    baseline: MemoryMetrics | None = None
    measured_window_max: MemoryMetrics | None = None
    whole_run_max: MemoryMetrics | None = None


class GpuTelemetrySummary(ContractModel):
    """Derived GPU aggregates over the MEASURED window (plus explicit whole-run temperature bounds)."""

    device_index: int | None = Field(default=None, ge=0)
    device_uuid: str | None = None
    utilization_percent: MetricSummary | None = None
    memory_controller_utilization_percent: MetricSummary | None = None
    power_watts: MetricSummary | None = None
    temperature_c: MetricSummary | None = None
    starting_temperature_c: float | None = None
    max_run_temperature_c: float | None = None
    graphics_clock_mhz: MetricSummary | None = None
    memory_clock_mhz: MetricSummary | None = None
    observed_performance_states: list[str] = Field(default_factory=list)
    observed_throttle_reasons: list[str] = Field(default_factory=list)
    memory: MemoryWindowSummary | None = None


class HostTelemetrySummary(ContractModel):
    """Derived host aggregates over the MEASURED window. Disk deltas are end-minus-start of the
    cumulative counters across the run interval."""

    process_tree_rss: MemoryWindowSummary | None = None
    process_tree_rss_bytes: MetricSummary | None = None
    system_ram_used_bytes: MetricSummary | None = None
    swap_used_bytes: MetricSummary | None = None
    swap_used_delta_bytes: int | None = None
    cpu_utilization_percent: MetricSummary | None = None
    disk_read_delta_bytes: int | None = Field(default=None, ge=0)
    disk_write_delta_bytes: int | None = Field(default=None, ge=0)


class StepTelemetrySummary(ContractModel):
    """Derived per-step training aggregates. Warm-up (steps 1-2) and measured (steps 3-12) are kept
    partitioned; loss is recorded for EVERY completed step, warm-up included."""

    completed_optimizer_steps: int = Field(default=0, ge=0)
    warmup_optimizer_steps: list[int] = Field(default_factory=list)
    measured_optimizer_steps: list[int] = Field(default_factory=list)
    step_losses: list[OptimizerStepLossEvidence] = Field(default_factory=list)
    first_loss: float | None = None
    last_loss: float | None = None
    min_loss: float | None = None
    step_time_seconds: MetricSummary | None = None
    nonpadding_tokens_per_second: MetricSummary | None = None
    supervised_tokens_per_second: MetricSummary | None = None
    samples_per_second: MetricSummary | None = None
    optimizer_steps_per_minute: float | None = Field(default=None, ge=0)
    gradient_observed_tensor_count: int | None = Field(default=None, ge=0)
    changed_adapter_tensor_count: int | None = Field(default=None, ge=0)
    trainable_state_before_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    trainable_state_after_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _ordered_step_partitions(self) -> StepTelemetrySummary:
        for name, values in (
            ("warmup_optimizer_steps", self.warmup_optimizer_steps),
            ("measured_optimizer_steps", self.measured_optimizer_steps),
        ):
            if values != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        if set(self.warmup_optimizer_steps) & set(self.measured_optimizer_steps):
            raise ValueError("warm-up and measured optimizer steps must be disjoint")
        return self


class RunOutcomeSummary(ContractModel):
    """The terminal outcome, copied verbatim from the authoritative RunManifest - never re-derived so
    a summary can never disagree with the run's own terminal truth."""

    state: Literal["prepared", "running", "succeeded", "failed", "cancelled", "interrupted"]
    training_success: bool = False
    failure_taxonomy: FailureTaxonomy | None = None
    failure_stage: StageMarker | None = None
    measured_fit: FitClassification | None = None


class RunTelemetrySummary(ContractModel):
    """The single, paper-facing summary of one run's measurement. Every field is DERIVED from the raw
    records named in ``raw_records`` (durable ``RunEvent`` stream + ``TelemetrySample`` series +
    ``RunManifest``); CSV, tables, and plot series all render from this same derived object so they
    can never disagree with each other or with the raw source."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    schema_kind: Literal["run-telemetry-summary-v1"] = "run-telemetry-summary-v1"
    run_id: str = Field(min_length=1)
    generated_at: str
    identity: TelemetryIdentity
    outcome: RunOutcomeSummary
    step: StepTelemetrySummary
    gpu: GpuTelemetrySummary | None = None
    host: HostTelemetrySummary | None = None
    energy: EnergyIntegration
    sampling: SamplingCadence
    overhead: MeasurementOverhead
    completeness: ScientificCompleteness
    raw_records: list[RawRecordBinding] = Field(default_factory=list)

    @field_validator("raw_records")
    @classmethod
    def _one_binding_per_kind(cls, values: list[RawRecordBinding]) -> list[RawRecordBinding]:
        kinds = [item.record_kind for item in values]
        if len(kinds) != len(set(kinds)):
            raise ValueError("raw_records must bind each record kind at most once")
        return values


# --------------------------------------------------------------------------------------------------
# Checkpoint + resume lineage (#440) — a hash-sealed, byte-integrity checkpoint manifest so a long
# first-party run can be resumed with EXACT lineage. Control-plane-first and torch-free: the worker
# populates the state counters and file hashes; the platform seals + verifies the manifest and admits
# a resume only against a byte-identical, fully compatible target. This does not enable automatic
# resume - execution stays checkpoint-free until a separate reviewed trainer change consumes it.
# --------------------------------------------------------------------------------------------------
class CheckpointFileEntry(ContractModel):
    """One required file inside a checkpoint, pinned by exact bytes. ``path`` is relative to the
    checkpoint directory and must be a canonical, non-escaping POSIX path."""

    path: str = Field(min_length=1)
    role: Literal[
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
        "sampler",
        "trainer_state",
        "adapter_weights",
        "other",
    ]
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def _canonical_relative_path(self) -> CheckpointFileEntry:
        pure = PurePosixPath(self.path)
        if pure.is_absolute() or ".." in pure.parts or "." in pure.parts or str(pure) != self.path:
            raise ValueError("checkpoint file path must be a canonical, non-escaping relative path")
        return self


class SealedTrainingState(ContractModel):
    """The resumable training state the worker sealed, described WITHOUT torch. Presence flags assert
    each component was actually captured (its bytes live in a :class:`CheckpointFileEntry`); the
    counters place the checkpoint exactly on the optimizer-step / microstep / epoch timeline so a
    resume continues from the precise position, never an approximate one."""

    optimizer_captured: Literal[True] = True
    scheduler_captured: bool
    scaler_captured: bool
    rng_captured: bool
    sampler_state_captured: bool
    rng_algorithm: str | None = None
    epoch: float = Field(ge=0)
    global_optimizer_step: int = Field(ge=1)
    microstep_within_step: int = Field(ge=0)
    gradient_accumulation_steps: int = Field(ge=1)
    consumed_microsteps: int = Field(ge=0)

    @model_validator(mode="after")
    def _consistent_step_position(self) -> SealedTrainingState:
        if self.microstep_within_step >= self.gradient_accumulation_steps:
            raise ValueError(
                "microstep_within_step must be less than gradient_accumulation_steps"
            )
        if self.rng_captured and not self.rng_algorithm:
            raise ValueError("a captured RNG state must name its algorithm")
        return self


class CheckpointBoundIdentities(ContractModel):
    """Everything a resumed run must match to reuse this checkpoint. A mismatch on ANY field makes the
    checkpoint inadmissible (incompatible) - the resume fails closed. ``environment_lock_hash`` /
    ``worker_wheel_sha256`` are null only for an unmanaged (profile-snapshot) source run."""

    plan_hash: str = Field(pattern=SHA256_PATTERN)
    execution_configuration_hash: str = Field(pattern=SHA256_PATTERN)
    backend_ref: Ref
    environment_lock_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    worker_wheel_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    model_ref: Ref
    tokenizer_ref: Ref
    dataset_ref: Ref
    chat_template_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    formatter_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    objective_ref: Ref
    seed: int = Field(ge=0)
    data_seed: int = Field(ge=0)


class CheckpointManifest(ContractModel):
    """A single hash-sealed checkpoint instance. ``complete`` is the atomic completion marker: it is
    False until every file has been hashed and the manifest sealed, so a torn write is never mistaken
    for a resumable checkpoint. ``checkpoint_manifest_hash`` is the canonical digest of the manifest
    body (every field except the hash itself), and ``parent_checkpoint_hash`` chains lineage back to
    the parent checkpoint by that same digest."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    schema_kind: Literal["checkpoint-manifest-v1"] = "checkpoint-manifest-v1"
    checkpoint_id: str = Field(pattern=_ID)
    checkpoint_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    source_run_id: str = Field(pattern=_ID)
    parent_checkpoint_id: str | None = Field(default=None, pattern=_ID)
    parent_checkpoint_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    created_at: str
    complete: bool = False
    bound: CheckpointBoundIdentities
    state: SealedTrainingState
    files: list[CheckpointFileEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _sorted_files_and_lineage(self) -> CheckpointManifest:
        paths = [entry.path for entry in self.files]
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise ValueError("checkpoint files must be sorted and unique by path")
        if not any(entry.role == "optimizer" for entry in self.files):
            raise ValueError("a resumable checkpoint must include the optimizer state file")
        if (self.parent_checkpoint_id is None) != (self.parent_checkpoint_hash is None):
            raise ValueError("parent checkpoint id and hash must be provided together or not at all")
        if self.parent_checkpoint_id == self.checkpoint_id:
            raise ValueError("a checkpoint cannot be its own parent")
        return self


class ResumeLineage(ContractModel):
    """Recorded on a resumed run's :class:`RunManifest` so a resumed run always shows the exact parent
    run and parent checkpoint it continued from - a fresh run identity with explicit provenance, never
    a silent reuse of the parent run."""

    parent_run_id: str = Field(pattern=_ID)
    parent_checkpoint_id: str = Field(pattern=_ID)
    parent_checkpoint_hash: str = Field(pattern=SHA256_PATTERN)
    resumed_from_global_step: int = Field(ge=1)


class CheckpointResumeRequest(ContractModel):
    """Core->worker resume instruction (reserved for the trainer change that will consume it): the
    exact checkpoint identity + sealed manifest hash to restore before continuing. The worker must
    refuse it unless the restored bytes reproduce the sealed hash."""

    checkpoint_id: str = Field(pattern=_ID)
    checkpoint_manifest_hash: str = Field(pattern=SHA256_PATTERN)
    checkpoint_dir: str = Field(min_length=1)


# --------------------------------------------------------------------------------------------------
# WorkerProtocol — the versioned core↔worker message envelope (NEW).
# --------------------------------------------------------------------------------------------------
class HelloBody(ContractModel):
    """Worker→core handshake: who I am + what I can do."""

    worker_id: str = Field(min_length=1)
    backend: BackendManifest
    # The exact environment identity the worker process is running inside. Managed environments use
    # their immutable lock hash; an unmanaged probe/demo environment may carry only its stable id.
    environment_ref: Ref
    environment: EnvironmentProfile | None = None


class CapabilityProbeRequestBody(ContractModel):
    """Core→worker: run these probes on this host and reply with a CapabilityReport."""

    probes: list[str] = Field(default_factory=list)
    environment_ref: Ref | None = None


class RunDispatchBody(ContractModel):
    """Core→worker: execute this immutable plan (passed by value so the worker needs no shared
    state)."""

    run_id: str = Field(min_length=1)
    plan: RunPlan
    heartbeat_interval_seconds: int = Field(default=30, ge=1)
    # Reserved for the trainer change that will consume it: restore this sealed checkpoint before
    # continuing. Absent for an ordinary from-scratch dispatch; the worker refuses it unless the
    # restored bytes reproduce the sealed manifest hash (#440).
    resume: CheckpointResumeRequest | None = None


class RunAcceptedBody(ContractModel):
    run_id: str = Field(min_length=1)
    pid: int | None = None
    process_started_at: str | None = None
    execution_configuration_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    # The PYTORCH_CUDA_ALLOC_CONF the worker applied from the plan's sealed allocator_policy BEFORE torch
    # loaded ("default" when the policy is default). Evidence that a declared policy was executed - the
    # set-before-import ordering is what makes the claim verifiable (declared != executable).
    applied_allocator_conf: str | None = None


class RunControlBody(ContractModel):
    run_id: str = Field(min_length=1)
    action: Literal["cancel", "pause", "resume", "checkpoint_now"]


class HeartbeatBody(ContractModel):
    run_id: str = Field(min_length=1)
    stage: StageMarker | None = None
    optimizer_step: int | None = Field(default=None, ge=0)
    pid_alive: bool = True


class TerminalResultBody(ContractModel):
    """Worker→core: the run ended. A FailureRecord is present iff the outcome was not PASS."""

    run_id: str = Field(min_length=1)
    outcome: FailureTaxonomy
    run_manifest: RunManifest
    artifacts: list[ArtifactManifest] = Field(default_factory=list)
    final_eval: EvaluationResult | None = None
    failure: FailureRecord | None = None

    @model_validator(mode="after")
    def _terminal_consistency(self) -> TerminalResultBody:
        if self.run_manifest.run_id != self.run_id:
            raise ValueError("terminal_result run_id must match run_manifest.run_id")
        if self.outcome == FailureTaxonomy.PASS:
            if self.failure is not None or self.run_manifest.failure is not None:
                raise ValueError("PASS terminal_result cannot carry a failure")
            if self.run_manifest.state != "succeeded":
                raise ValueError("PASS terminal_result requires a succeeded run_manifest")
        else:
            if self.failure is None:
                raise ValueError("non-PASS terminal_result requires a failure")
            if self.failure.taxonomy != self.outcome:
                raise ValueError("terminal_result outcome must match failure taxonomy")
            if self.failure.run_id not in {None, self.run_id}:
                raise ValueError("terminal_result failure run_id must match run_id")
            if self.run_manifest.state == "succeeded":
                raise ValueError("non-PASS terminal_result cannot carry a succeeded run_manifest")
        if self.run_manifest.failure != self.failure:
            raise ValueError("terminal_result failure must match run_manifest.failure")
        return self


WorkerMessageType = Literal[
    "hello",
    "capability_probe_request",
    "capability_report",
    "run_dispatch",
    "run_accepted",
    "run_rejected",
    "run_control",
    "event",
    "heartbeat",
    "terminal_result",
    "failure",
]
WORKER_PROTOCOL_VERSION: Literal["2.0.0"] = "2.0.0"

# The body model that a given message `type` selects. The envelope retains a language-neutral JSON
# object on the wire, while WorkerMessage validates it against this map before accepting the message.
WORKER_BODY_BY_TYPE: dict[str, type[ContractModel]] = {
    "hello": HelloBody,
    "capability_probe_request": CapabilityProbeRequestBody,
    "capability_report": CapabilityReport,
    "run_dispatch": RunDispatchBody,
    "run_accepted": RunAcceptedBody,
    "run_rejected": FailureRecord,
    "run_control": RunControlBody,
    "event": RunEvent,
    "heartbeat": HeartbeatBody,
    "terminal_result": TerminalResultBody,
    "failure": FailureRecord,
}

WorkerBody = (
    HelloBody
    | CapabilityProbeRequestBody
    | CapabilityReport
    | RunDispatchBody
    | RunAcceptedBody
    | FailureRecord
    | RunControlBody
    | RunEvent
    | HeartbeatBody
    | TerminalResultBody
)


class WorkerMessage(ContractModel):
    """The versioned envelope for the core↔worker channel — realizes the 'immutable RunPlan IN,
    structured RunEvent stream OUT' boundary. Protocol 2.0 uses a mandatory worker-first identity
    handshake. ``protocol_version`` evolves independently of any single contract's version. The body
    union is language-neutral and must match ``type`` (see :data:`WORKER_BODY_BY_TYPE`)."""

    protocol_version: Literal["2.0.0"]
    message_id: str = Field(min_length=1)
    correlation_id: str | None = None
    direction: Literal["core_to_worker", "worker_to_core"]
    sent_at: str | None = None
    type: WorkerMessageType
    body: WorkerBody

    @model_validator(mode="before")
    @classmethod
    def _select_body_for_message_type(cls, data: Any) -> Any:
        """Validate ``body`` against the model ``type`` names, before the untagged union.

        Several bodies share ``run_id`` and default the rest, so a minimal heartbeat
        ``{"run_id": "..."}`` also satisfies ``RunAcceptedBody``. The untagged union would
        pick that earlier member, and re-validating its dump against ``HeartbeatBody`` then
        fails on the extra null fields. Selecting the model from ``type`` first keeps the
        codec aligned with the published schema, whose heartbeat requires only ``run_id``.
        """
        if not isinstance(data, dict):
            return data
        message_type = data.get("type")
        raw_body = data.get("body")
        model = WORKER_BODY_BY_TYPE.get(message_type) if isinstance(message_type, str) else None
        if model is None or not isinstance(raw_body, dict):
            return data
        parsed = model.model_validate(raw_body)
        return {**data, "body": parsed}

    @model_validator(mode="after")
    def _direction_and_body_match_type(self) -> WorkerMessage:
        core_to_worker = {"capability_probe_request", "run_dispatch", "run_control"}
        expected_direction = (
            "core_to_worker" if self.type in core_to_worker else "worker_to_core"
        )
        if self.direction != expected_direction:
            raise ValueError(
                f"message type {self.type!r} requires direction {expected_direction!r}"
            )
        expected = WORKER_BODY_BY_TYPE[self.type]
        if type(self.body) is not expected:
            raise ValueError(
                f"message type {self.type!r} body is {type(self.body).__name__}, "
                f"expected {expected.__name__}"
            )
        if self.type in {"run_rejected", "failure"}:
            if not isinstance(self.body, FailureRecord):
                raise ValueError(f"{self.type} body is not a FailureRecord")
            if self.body.taxonomy == FailureTaxonomy.PASS:
                raise ValueError(f"{self.type} cannot carry PASS taxonomy")
        return self


# --------------------------------------------------------------------------------------------------
# TrainingPlan composition (Training Systems P0b, #482)
#
# A pre-resolution, user-facing composition of the training registries + free parameters that lowers
# into one-or-more RunPlans via the planner. It is NOT an execution authority: it carries no
# plan_hash / configuration_hash, and any compatibility check on it is an advisory UX pre-check.
# RunPlan and ResolvedExecutionConfiguration remain the sole sealing/execution authority.
# --------------------------------------------------------------------------------------------------


class TrainingPlanParameters(ContractModel):
    """The free (numeric / identity) knobs of a training run - a serializable mirror of the planner's
    ``PlannerConstraints`` user intent. The resolver lowers these verbatim into a RunPlan, so this is
    the executable-knob source of truth; the registry SELECTIONS in ``TrainingPlanComposition`` are the
    higher-level capability view. A drift test keeps this mirror field-for-field with
    ``PlannerConstraints`` so the resolver can reproduce a direct build's ``plan_hash`` exactly."""

    base_model: str
    dataset_path: str
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    model_content_sha256: str | None = None
    tokenizer_content_sha256: str | None = None
    dataset_content_sha256: str | None = None
    task_type: str = "sft"
    # The specific training objective (required for a preference task; see PlannerConstraints).
    objective_id: str | None = None
    dataset_format: str = "instruction"
    adapter_method: str | None = None
    # Explicit precision/quantization override (nf4 | int8 | fp4 | none); None -> auto (see
    # PlannerConstraints). Mirrors PlannerConstraints field-for-field so the resolver copies it verbatim.
    quantization: str | None = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_target_modules: tuple[str, ...] = ("all-linear",)
    sequence_len: int = 4096
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    lr_scheduler: str = "linear"
    warmup_ratio: float = 0.0
    seed: int = 42
    data_seed: int | None = None
    output_dir: str = "output"
    # On-policy RL (S5b) reward-source provenance binding - mirrors PlannerConstraints field-for-field.
    reward_source_manifest: str | None = None
    reward_source_plan: str | None = None
    supervised_token_accumulation_target: int | None = None
    attention_backend: str | None = None
    verification_requirement: str = "require_verified"
    export_format: str = "adapter_peft"
    backend: str = "corpus_studio"
    optim: str = "adamw_torch"
    use_liger: bool = False
    allocator_policy: str = "default"
    allocator_max_split_size_mb: int | None = None
    allocator_gc_threshold: float | None = None
    max_steps: int | None = None
    num_train_epochs: float = 1.0
    checkpoint_steps: int | None = None
    checkpoint_keep_last: int | None = None
    truncation_allowed: bool = False
    chat_template_sha256: str | None = None
    allow_cpu_toy: bool = False
    # Preference (DPO) knobs - mirrored from PlannerConstraints (the drift test enforces lockstep);
    # consumed only by the preference resolver, ignored on SFT/pretraining.
    preference_beta: float = 0.1
    preference_label_smoothing: float = 0.0
    preference_max_prompt_length: int | None = None
    # Pretraining (S3a-2) - mirrors PlannerConstraints field-for-field so the resolver lowers these
    # verbatim into a pretraining RunPlan (init / tokenizer knobs; the corpus rides beside the plan).
    init_mode: str | None = None
    architecture_ref_id: str | None = None
    architecture_ref_sha256: str | None = None
    init_vocab_size: int | None = None
    init_seed: int | None = None
    init_initializer_range: float | None = None
    source_checkpoint_ref_id: str | None = None
    source_checkpoint_ref_sha256: str | None = None
    tokenizer_source_mode: str | None = None
    tokenizer_algorithm: str | None = None
    tokenizer_vocab_size: int | None = None
    tokenizer_special_tokens: tuple[str, ...] | None = None
    tokenizer_min_frequency: int | None = None
    tokenizer_location: str | None = None
    # Custom-block (mode 3): mirror of the PlannerConstraints admission fields (kept field-for-field so
    # the resolver copies parameters -> constraints verbatim). Set only for an admitted custom_decoder.
    custom_code_bundle_ref_id: str | None = None
    custom_code_bundle_ref_sha256: str | None = None
    custom_code_entry_symbol: str | None = None
    custom_code_interface_version: str | None = None
    custom_code_vetting_ref_id: str | None = None
    custom_code_vetting_ref_sha256: str | None = None


class TrainingPlanComposition(ContractModel):
    """One entry selected per registry dimension (the architecture doc's registries). Pre-resolution
    intent, dense-default and MoE-compatible - it never assumes dense execution. These are capability
    SELECTIONS (refs into the thin registries), not sealed execution fields; the ``parameters`` block
    carries the executable knobs and the compatibility pre-check validates the two are consistent."""

    objective_id: str
    model_topology: Literal["dense", "moe"] = "dense"
    update_method: AdapterMethod = AdapterMethod.qlora
    framework: str = "pytorch"
    orchestrator: str = "corpus_studio"
    parallelism: tuple[ParallelismKind, ...] = (ParallelismKind.data,)
    precision: PrecisionMode = PrecisionMode.bf16
    quantization: QuantizationMode = QuantizationMode.nf4
    hardware_target: DeviceKind = DeviceKind.cuda
    checkpoint_strategy: CheckpointImpl = CheckpointImpl.adapter_only
    evaluation_profile: str | None = None
    preset: str | None = None


class TrainingPlan(ContractModel):
    """A pre-resolution, user-facing composition of the training registries + free parameters (Training
    Systems P0b, #482). It lowers into one-or-more RunPlans via the planner; it is NOT an execution
    authority. Two invariants: (1) it carries NO ``plan_hash`` / ``configuration_hash``-sealed field -
    RunPlan and ResolvedExecutionConfiguration remain the sole sealing authority; (2) any cross-
    dimension compatibility check on it is an early UX pre-check, never the authoritative gate."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    plan_intent_id: str = Field(pattern=_ID)
    composition: TrainingPlanComposition
    parameters: TrainingPlanParameters
    created_at: str | None = None


class TrainingPlanCompatibilityFinding(ContractModel):
    """One advisory cross-dimension compatibility finding from the UX pre-check. Advisory ONLY - it
    never gates resolution or execution; the authoritative gate stays the planner's declared-and-proven
    capability check plus the exact ``ExecutionCapabilityCombination``-in-a-passing-probe match."""

    code: str
    severity: Literal["info", "warning"] = "warning"
    message: str


class TrainingPlanResolution(ContractModel):
    """The result of lowering a :class:`TrainingPlan` into one-or-more RunPlans (Training Systems P0b,
    #482). It references the resolved RunPlan(s) by their sealed plan identity, carries the advisory
    pre-check findings, and links back to the intent. It has NO sealing authority of its own:
    ``RunPlan.plan_hash`` remains the execution seal, and every ref here must carry it."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    plan_intent_id: str = Field(pattern=_ID)
    composition: TrainingPlanComposition
    run_plan_refs: tuple[Ref, ...] = Field(min_length=1)
    precheck_findings: tuple[TrainingPlanCompatibilityFinding, ...] = ()
    resolved_at: str | None = None

    @model_validator(mode="after")
    def _require_sealed_run_plan_refs(self) -> TrainingPlanResolution:
        for ref in self.run_plan_refs:
            if ref.hash is None or ref.hash.value is None:
                raise ValueError("a resolved RunPlan ref must carry its sealed plan_hash")
        return self


# --------------------------------------------------------------------------------------------------
# FrameworkBackend / OrchestratorAdapter split + security posture (Training Systems P0c, #483)
#
# APPEND-ONLY: BackendManifest is NOT mutated. Its digest (backend_manifest_digest) pins backend_ref
# across RunPlan / ResolvedExecutionConfiguration / CheckpointBoundIdentities, so the split lands as a
# NEW backend identity, never a change to the sealed reference manifest. These are additive registry
# contracts + a DECLARABLE security posture the planner can refuse by assurance tier.
# --------------------------------------------------------------------------------------------------


class BackendSecurityPosture(ContractModel):
    """A backend's DECLARED security posture - what its isolated worker process is allowed to do. The
    TrainingPlan resolver REFUSES a posture that exceeds the run's assurance tier (fail-closed; see
    ``training_plan.resolve_training_plan`` -> ``backend_registry.refuse_backend_security``). ``trust_remote_code`` is arbitrary code execution:
    it is declarable ON PURPOSE (so a managed adapter cannot enable it invisibly inside its own
    process) and refused at every tier. ``network_access`` / ``download_access`` tighten as the tier
    hardens. This is separate from the sealed reference execution path, which keeps its own
    ``trust_remote_code`` hard-lock (``Literal[False]``)."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    trust_remote_code: bool = False
    network_access: AccessScope = AccessScope.none
    download_access: AccessScope = AccessScope.none
    security_boundaries: tuple[str, ...] = ()


class FrameworkBackend(ContractModel):
    """The compute substrate a training run executes on (PyTorch / JAX / TF-Keras / MLX) - split out of
    the conflated ``BackendManifest`` (P0c, #483). Additive + append-only; dense-default and MoE-safe.
    Every capability carries a ``SupportLevel``; "installed" is never "supported"."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    framework_id: str = Field(pattern=_ID)
    display_name: str = ""
    framework_version: str = ""
    supported_os: tuple[OperatingSystem, ...] = ()
    supported_devices: tuple[DeviceKind, ...] = ()
    model_topologies: tuple[Literal["dense", "moe"], ...] = ("dense",)
    license: License | None = None
    candidate_class: BackendCandidateClass = BackendCandidateClass.defer
    support_level: SupportLevel = SupportLevel.declared


class OrchestratorAdapter(ContractModel):
    """The training-loop driver (HF/TRL, Unsloth, torchtune, Axolotl, Megatron, ...) bound to a
    ``FrameworkBackend`` - split out of the conflated ``BackendManifest`` (P0c, #483). It declares its
    config generator / launcher / progress + failure parsers and its ``BackendSecurityPosture``, which
    the planner can refuse by assurance tier. Additive + append-only; ``BackendManifest`` is untouched."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    orchestrator_id: str = Field(pattern=_ID)
    display_name: str = ""
    framework_ref: str = Field(pattern=_ID)
    candidate_class: BackendCandidateClass = BackendCandidateClass.defer
    config_generator: str = ""
    launcher: str = ""
    progress_parser: str = ""
    failure_parser: str = ""
    security_posture: BackendSecurityPosture = Field(default_factory=BackendSecurityPosture)
    support_level: SupportLevel = SupportLevel.declared


# --------------------------------------------------------------------------------------------------
# Execution variants of the ONE canonical training harness (Training Systems P0d, #484)
#
# ADDITIVE + control-plane only. ResolvedExecutionConfiguration (the sealed dense-QLoRA-SFT worker
# contract) is UNTOUCHED - byte-identical serialization + configuration_hash. BackendExecutionVariant
# is a CAPABILITY DESCRIPTOR, never a worker configuration; declaring a variant does not make it
# executable, and only a workload_verified variant passes the fail-closed execution admission gate
# (execution_variants.admit_execution_variant). Its per-kind capability envelope is DERIVED from the
# variant kind (execution_variants.variant_envelope), so an impossible combination is unrepresentable.
# --------------------------------------------------------------------------------------------------


class BackendExecutionVariant(ContractModel):
    """A control-plane CAPABILITY DESCRIPTOR: a backend's support for one execution variant of the
    canonical training harness. It is NOT the sealed worker configuration
    (:class:`ResolvedExecutionConfiguration`) and is never passed to a worker as one; the variant's
    capability envelope (task type, PEFT/full-parameter, dataset cardinality) is DERIVED from
    ``variant_kind`` (see ``execution_variants.variant_envelope``), so a contradictory envelope cannot
    be expressed. Declaring a variant does not make it executable - only ``workload_verified`` passes
    the execution admission gate."""

    contract_version: CONTRACT_VERSION_LITERAL = "1.0.0"
    backend_id: str = Field(pattern=_ID)
    variant_kind: ExecutionVariantKind
    support: ExecutionVariantSupport = ExecutionVariantSupport.declared
