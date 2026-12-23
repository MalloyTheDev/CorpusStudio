"""First-party SFT/QLoRA trainer (the opt-in ``[train]`` extra).

Runs training **in-process** so CorpusStudio can go config → *train* → adapter without the user
bringing an external trainer. Every heavy import (torch / transformers / peft / trl / datasets /
bitsandbytes) is **lazy** — done inside :func:`run_training`, never at module load — so importing this
module in the dependency-light engine costs nothing and never fails when the extra is absent.

Two paths share one code route:

* **GPU 4-bit QLoRA** — the real run: NF4 bitsandbytes quantization + LoRA on the config's base model.
* **CPU toy** (``cpu_toy=True``) — a tiny model, no quantization, a few steps, so the *plumbing* is
  provable without a GPU (this is what makes the trainer verifiable in CI-less environments).

The pure helpers (config load, row→text formatting, the LoRA/SFT arg mapping, run-plan resolution)
carry no heavy imports and are unit-tested with the deps mocked; :func:`run_training` itself is
verified via the CPU toy path.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
from numbers import Real
import re
import sys
from pathlib import Path
from typing import Any, Callable, Literal, cast

from pydantic import BaseModel, Field, model_validator

from corpus_studio.importers.jsonl_importer import read_jsonl, read_jsonl_bytes
from corpus_studio.platform.contracts import (
    AdapterExportStateEvidence,
    CheckpointBoundIdentities,
    CheckpointResumeRequest,
    GradientCoverageEvidence,
    OptimizerStepLossEvidence,
    TrainableStateChangeEvidence,
    TrainingExecutionEvidence,
)
from corpus_studio.platform.enums import FailureTaxonomy, StageMarker
from corpus_studio.training.environment import INSTALL_HINT, probe_training_runtime
from corpus_studio.training.quantization import find_linear4bit_modules

# Tiny Llama-architecture model for the CPU toy path. The CPU toy builds the model FROM CONFIG
# (random weights — no weights download, so it works offline/behind a firewall), and only the small
# config + tokenizer are fetched (once). nn.Linear layers → LoRA "all-linear" works, matching the real
# Qwen family. It is a smoke test of the pipeline, not a model meant to learn the task.
TINY_TOY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"

ProgressCallback = Callable[[int, int, float | None], None]
# (optimizer_step, nonpadding_tokens, supervised_tokens, observed_microbatches) — the real token counts
# the trainer consumed for one completed optimizer step (summed across its accumulation microbatches),
# plus HOW MANY microbatches were actually observed. ``observed_microbatches == 0`` means the observer
# never saw a batch (the count is UNAVAILABLE, not a measured zero); a downstream sink must map that to
# null, never 0.0. Kept separate from ProgressCallback so the loss path is untouched; token accounting is
# pure observation and never influences training.
TokenCallback = Callable[[int, int, int, int], None]
# (stage_name, message) — platform-agnostic strings so the trainer stays decoupled from the platform
# enums. Fires at setup milestones so a supervisor sees progress during the long silent model-load.
StageCallback = Callable[[str, str], None]
_MAX_PREFLIGHT_PROGRESS_EVENTS = 20


def _flatten_ints(value: Any) -> Iterator[int]:
    """Yield every scalar in ``value`` as an int, flattening nested rows. Frameworks expose ``tolist``
    (torch/numpy), which collapses a tensor to nested python lists; a plain nested list/tuple is walked
    directly. Read-only - it never mutates the batch it inspects."""

    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten_ints(item)
    else:
        yield int(value)


def _count_ne(value: Any, sentinel: int) -> int:
    """Number of scalar elements of ``value`` not equal to ``sentinel``.

    Prefers a vectorized, non-materializing path for objects with tensor/ndarray semantics
    (``value != sentinel`` -> boolean tensor -> ``.sum()`` -> scalar), which does NOT move the input off
    its device, change its dtype, or retain it. Falls back to flattening for python lists/tuples. Purely
    observational and read-only."""

    if not isinstance(value, (list, tuple)) and hasattr(value, "sum"):
        try:
            comparison = value != sentinel
            total = comparison.sum()
            item = getattr(total, "item", None)
            return int(item() if callable(item) else total)
        except Exception:  # noqa: BLE001 - fall back to the framework-agnostic path
            pass
    return sum(1 for element in _flatten_ints(value) if element != sentinel)


def _count_all(value: Any) -> int:
    """Total scalar element count of a tensor/ndarray/nested list (non-materializing when possible)."""

    numel = getattr(value, "numel", None)  # torch tensor
    if callable(numel):
        try:
            return int(numel())
        except Exception:  # noqa: BLE001
            pass
    size = getattr(value, "size", None)  # numpy ndarray exposes an int ``size`` attribute
    if isinstance(size, int):
        return size
    return sum(1 for _ in _flatten_ints(value))


def count_batch_tokens(batch: Mapping[str, Any]) -> tuple[int, int]:
    """Count ``(nonpadding, supervised)`` tokens in one collated microbatch. Non-padding = attention
    mask ones (or, absent a mask, every ``input_ids`` position); supervised = label positions not equal
    to the ``-100`` cross-entropy ignore index. Framework-agnostic (torch tensor / numpy / nested list)
    and purely observational, so it is unit-testable without the training stack and can never change a
    training byte. Reads a tensor's counts with vectorized ops - it never moves, mutates, or retains it."""

    mask = batch.get("attention_mask")
    input_ids = batch.get("input_ids")
    labels = batch.get("labels")
    if mask is not None:
        nonpadding = _count_ne(mask, 0)
    elif input_ids is not None:
        nonpadding = _count_all(input_ids)
    else:
        nonpadding = 0
    supervised = _count_ne(labels, -100) if labels is not None else 0
    return nonpadding, supervised


class _TokenAccumulator:
    """Sums per-microbatch token counts into a per-optimizer-step total, and counts HOW MANY microbatches
    it actually observed, flushed and reset at each step boundary. With the sealed single-worker
    dataloader (no background prefetch) every microbatch for step N is consumed by ``training_step``
    before step N's boundary fires, so the flush attributes exactly step N's tokens. Fully observational:
    a counting fault is swallowed (and NOT counted as an observed microbatch) so training is never
    disturbed and an observer failure surfaces downstream as ``observed == 0`` (unavailable), never as a
    measured zero."""

    def __init__(self) -> None:
        self._nonpadding = 0
        self._supervised = 0
        self._observed = 0

    def observe(self, batch: Mapping[str, Any]) -> None:
        try:
            nonpadding, supervised = count_batch_tokens(batch)
        except Exception:  # noqa: BLE001 - token accounting must never affect training
            return
        self._nonpadding += nonpadding
        self._supervised += supervised
        self._observed += 1

    def flush(self) -> tuple[int, int, int]:
        totals = (self._nonpadding, self._supervised, self._observed)
        self._nonpadding = 0
        self._supervised = 0
        self._observed = 0
        return totals


class WorkerCancelledError(RuntimeError):
    """Raised when an operator cancel request is observed inside a training step loop."""


class TrainerError(Exception):
    """Raised for an unrunnable request (runtime missing, bad config) — a clean CLI exit, not a crash."""


class ExecutionPlacementDeviation(TrainerError):
    """The loaded model does not match the device placement sealed by the RunPlan."""


class TrainerEnvironmentError(TrainerError):
    """The sealed runtime, package set, or device is unavailable or drifted."""


class TrainingEvidenceError(TrainerError):
    """A classified trainer-side success invariant failed at an exact lifecycle stage."""

    def __init__(
        self,
        message: str,
        *,
        taxonomy: FailureTaxonomy,
        stage: StageMarker,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.taxonomy = taxonomy
        self.stage = stage
        self.remediation = remediation


class TrainRunConfig(BaseModel):
    """Resolved inputs for one training run (from a CorpusStudio training config + overrides)."""

    base_model: str
    dataset_path: str
    execution_configuration_hash: str | None = None
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    tokenizer_location: str | None = None
    model_source: str | None = None
    tokenizer_source: str | None = None
    model_content_sha256: str | None = None
    tokenizer_content_sha256: str | None = None
    dataset_sha256: str | None = None
    output_dir: str = "output"
    dataset_format: str = "instruction"
    sequence_len: int = Field(default=4096, gt=0)
    lora_r: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0, le=1)
    lora_bias: str = "none"
    lora_target_modules: list[str] = Field(default_factory=lambda: ["all-linear"])
    micro_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    adam_beta1: float = Field(default=0.9, ge=0, lt=1)
    adam_beta2: float = Field(default=0.999, ge=0, lt=1)
    adam_epsilon: float = Field(default=1e-8, gt=0)
    max_grad_norm: float = Field(default=1.0, ge=0)
    lr_scheduler: str = "linear"
    warmup_ratio: float = Field(default=0.0, ge=0, le=1)
    seed: int = Field(default=42, ge=0)
    data_seed: int = Field(default=42, ge=0)
    cpu_toy: bool = False
    max_steps: int | None = None
    num_train_epochs: float | None = None
    # Attention backend passed to from_pretrained (e.g. "eager" / "sdpa" / "flash_attention_2").
    # None = auto: honor transformers' default, except native-Windows/WDDM Blackwell where measured
    # fused flash deadlock evidence requires the safe fallback. Other hosts still need their probes.
    attn_implementation: str | None = None
    attention_kernel: str | None = None
    flash_sdp_enabled: bool | None = None
    mem_efficient_sdp_enabled: bool | None = None
    math_sdp_enabled: bool | None = None
    quantization_mode: str | None = None
    weight_storage_dtype: str | None = None
    dequantization_dtype: str = "bf16"
    forward_compute_dtype: str = "bf16"
    gradient_dtype: str = "fp32"
    optimizer_state_dtype: str = "fp32"
    optimizer_auxiliary_dtype: str = "fp32"
    master_weight_dtype: str | None = None
    device_map: dict[str, str] | None = None
    trust_remote_code: bool = False
    use_safetensors: bool = True
    bnb_4bit_use_double_quant: bool = True
    adapter_task_type: str = "CAUSAL_LM"
    export_format: str = "adapter_peft"
    # --- memory / spill-avoidance levers (opt-in) ---
    # The optimizer TRL/transformers uses. "paged_adamw_8bit" (bitsandbytes) pages optimizer state to
    # host RAM under pressure via CUDA managed memory — a spike-safe SAFE-SPILL for the optimizer
    # (verified on a real 5070 under WSL2). For QLoRA the optimizer is small (LoRA params only), so this
    # is more crash-safety than a big saving; the base 4-bit model dominates VRAM.
    optim: str = "adamw_torch"
    # Fuse the cross-entropy loss (Liger) so the full-vocab logits are never materialized — removes the
    # ~2.5 GB fp32 logits spike at long sequence_len + large vocab (the real long-seq memory lever).
    # Requires the `liger-kernel` package and a matching proven SFTConfig field. Sealed runs refuse
    # this option if the installed trainer cannot honor it. Blackwell support is not verified here.
    use_liger: bool = False
    gradient_checkpointing: bool = True
    # Intermediate checkpoints are disabled because the first-party trainer has no compatible
    # resume lineage yet. ``steps`` remains parseable only for legacy document compatibility and is
    # refused before execution.
    save_steps: int | None = Field(default=None, gt=0)
    save_total_limit: int | None = Field(default=None, ge=1)
    save_strategy: Literal["no", "steps"] = "no"
    logging_strategy: Literal["steps"] = "steps"
    logging_steps: Literal[1] = 1
    logging_nan_inf_filter: Literal[False] = False
    report_to: list[str] = Field(default_factory=list)
    dataset_text_field: str = "text"
    disable_tqdm: bool = True
    packing: bool = False
    truncation_allowed: bool = True
    formatter_id: str | None = None
    formatter_sha256: str | None = None
    chat_template_sha256: str | None = None
    package_versions: dict[str, str] = Field(default_factory=dict)
    required_sft_config_fields: list[str] = Field(default_factory=list)
    sequence_length_field: str = "auto"
    tokenizer_parameter: str = "auto"

    @model_validator(mode="after")
    def _validate_checkpoint_settings(self) -> TrainRunConfig:
        if self.save_strategy == "no":
            if self.save_steps is not None or self.save_total_limit is not None:
                raise ValueError("disabled checkpointing cannot carry save cadence or retention")
        elif self.save_steps is None:
            raise ValueError("step checkpointing requires save_steps")
        return self


class TrainResult(BaseModel):
    output_dir: str
    adapter_path: str
    base_model: str
    cpu_toy: bool
    steps: int = 0
    final_loss: float | None = None
    checkpoints: list[str] = Field(default_factory=list)
    execution_evidence: TrainingExecutionEvidence | None = None


@dataclass(frozen=True)
class CheckpointExecutionPolicy:
    """The resolved checkpoint policy for one run: ``enabled=False`` is the checkpoint-free policy a
    short run keeps (byte-identical to a no-checkpoint run); ``enabled=True`` writes exact-lineage
    checkpoints every ``cadence_optimizer_steps`` and keeps at most ``keep_last`` of them."""

    enabled: bool
    cadence_optimizer_steps: int | None = None
    keep_last: int | None = None


def resolve_checkpoint_execution_policy(config: TrainRunConfig) -> CheckpointExecutionPolicy:
    """Classify a run's checkpoint policy from its sealed save settings. ``save_strategy="no"`` is the
    checkpoint-free policy (short runs, unchanged behavior); ``save_strategy="steps"`` is the sealed
    checkpoint-enabled policy that requires a positive optimizer-step cadence. Fails closed on any
    inconsistent spelling so a run can never half-enable checkpoints."""

    if config.save_strategy == "no":
        if config.save_steps is not None or config.save_total_limit is not None:
            raise TrainerError("disabled checkpointing cannot carry save cadence or retention")
        return CheckpointExecutionPolicy(enabled=False)
    if config.save_steps is None or config.save_steps < 1:
        raise TrainerError("step checkpointing requires a positive save_steps cadence")
    return CheckpointExecutionPolicy(
        enabled=True,
        cadence_optimizer_steps=config.save_steps,
        keep_last=config.save_total_limit,
    )


def train_config_from_resolved(execution: Any) -> TrainRunConfig:
    """Map the typed platform contract to the import-light trainer boundary without defaults."""

    if (
        execution.trainer_interface.logging_strategy != "steps"
        or execution.trainer_interface.logging_steps != 1
        or execution.trainer_interface.logging_nan_inf_filter is not False
    ):
        raise TrainerError(
            "resolved execution predates exact per-step loss logging; regenerate the RunPlan"
        )
    package_versions = {
        item.name: item.version
        for item in execution.trainer_interface.package_versions
        if item.version is not None
    }
    device_map = {item.module: item.device for item in execution.device_map}
    return TrainRunConfig(
        base_model=execution.inputs.model.location,
        model_revision=execution.inputs.model.resolved_revision,
        tokenizer_revision=execution.inputs.tokenizer.resolved_revision,
        tokenizer_location=execution.inputs.tokenizer.location,
        model_source=execution.inputs.model.source,
        tokenizer_source=execution.inputs.tokenizer.source,
        model_content_sha256=execution.inputs.model.content_sha256,
        tokenizer_content_sha256=execution.inputs.tokenizer.content_sha256,
        dataset_path=execution.inputs.dataset.location,
        dataset_sha256=execution.inputs.dataset.content_sha256,
        execution_configuration_hash=execution.configuration_hash,
        output_dir=execution.output_dir,
        dataset_format=execution.data.dataset_format,
        sequence_len=execution.sequence.max_sequence_len,
        lora_r=execution.adapter.lora_r,
        lora_alpha=execution.adapter.lora_alpha,
        lora_dropout=execution.adapter.lora_dropout,
        lora_bias=execution.adapter.bias,
        lora_target_modules=execution.adapter.target_modules,
        micro_batch_size=execution.batching.micro_batch_size,
        gradient_accumulation_steps=execution.batching.fallback_grad_accumulation_steps,
        learning_rate=execution.optimizer.learning_rate,
        weight_decay=execution.optimizer.weight_decay,
        adam_beta1=execution.optimizer.adam_beta1,
        adam_beta2=execution.optimizer.adam_beta2,
        adam_epsilon=execution.optimizer.adam_epsilon,
        max_grad_norm=execution.optimizer.max_grad_norm,
        lr_scheduler=execution.optimizer.lr_scheduler,
        warmup_ratio=execution.optimizer.warmup_ratio,
        seed=execution.seed,
        data_seed=execution.data_seed,
        cpu_toy=execution.runtime_mode == "cpu_toy",
        max_steps=execution.schedule.max_steps,
        num_train_epochs=execution.schedule.num_train_epochs,
        attn_implementation=execution.attention.model_attention_api.value,
        attention_kernel=execution.attention.effective_backend_required.value,
        flash_sdp_enabled=execution.attention.flash_sdp_enabled,
        mem_efficient_sdp_enabled=execution.attention.mem_efficient_sdp_enabled,
        math_sdp_enabled=execution.attention.math_sdp_enabled,
        quantization_mode=execution.precision.quantized_storage_format.value,
        weight_storage_dtype=(
            execution.precision.weight_storage_dtype.value
            if execution.precision.weight_storage_dtype is not None
            else None
        ),
        dequantization_dtype=execution.precision.dequantization_dtype.value,
        forward_compute_dtype=execution.precision.forward_compute_dtype.value,
        gradient_dtype=execution.precision.gradient_dtype.value,
        optimizer_state_dtype=execution.precision.optimizer_state_dtype.value,
        optimizer_auxiliary_dtype=execution.precision.optimizer_auxiliary_dtype.value,
        master_weight_dtype=(
            execution.precision.master_weight_dtype.value
            if execution.precision.master_weight_dtype is not None
            else None
        ),
        device_map=device_map,
        trust_remote_code=execution.trust_remote_code,
        use_safetensors=execution.use_safetensors,
        bnb_4bit_use_double_quant=execution.bnb_4bit_use_double_quant,
        adapter_task_type=execution.adapter_task_type,
        export_format=execution.export_format.value,
        optim=execution.optimizer.impl.value,
        use_liger=execution.loss_impl.value == "liger_fused_ce",
        gradient_checkpointing=execution.gradient_checkpointing,
        save_steps=execution.checkpoint_policy.cadence_optimizer_steps,
        save_total_limit=execution.checkpoint_policy.keep_last,
        save_strategy=execution.save_strategy,
        logging_strategy=execution.trainer_interface.logging_strategy,
        logging_steps=execution.trainer_interface.logging_steps,
        logging_nan_inf_filter=execution.trainer_interface.logging_nan_inf_filter,
        report_to=execution.trainer_interface.report_to,
        disable_tqdm=execution.trainer_interface.disable_tqdm,
        packing=execution.data.packing,
        dataset_text_field=execution.data.dataset_text_field,
        truncation_allowed=execution.data.truncation_policy == "allow",
        formatter_id=execution.data.formatter_id,
        formatter_sha256=execution.data.formatter_sha256,
        chat_template_sha256=execution.data.chat_template_sha256,
        package_versions=package_versions,
        required_sft_config_fields=execution.trainer_interface.required_sft_config_fields,
        sequence_length_field=execution.trainer_interface.sequence_length_field,
        tokenizer_parameter=execution.trainer_interface.tokenizer_parameter,
    )


def _parse_config_text(text: str) -> dict[str, Any]:
    """Parse a training config that may be JSON **or** YAML. The ``corpus_studio`` target renders JSON,
    but a user can point ``train-run`` at a YAML config (e.g. one named ``*.yaml``, or an axolotl-style
    file) — so a valid config never dies on format. Tries JSON first (fast, no dep); on failure falls
    back to YAML (PyYAML ships with the ``[train]`` deps that ``train-run`` needs anyway)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # noqa: PLC0415 - lazy; PyYAML is a transitive [train] dep (transformers/datasets).
        except ImportError as exc:
            raise TrainerError(
                "The training config is not valid JSON, and PyYAML isn't available to parse it as YAML. "
                "Use a JSON config (the corpus_studio target emits one) or install pyyaml."
            ) from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise TrainerError(f"The training config is neither valid JSON nor valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise TrainerError("The training config must be a JSON object / YAML mapping of fields.")
    return data


def load_run_config_from_file(
    config_path: Path | str,
    *,
    dataset_path: str | None = None,
    output_dir: str | None = None,
    base_model: str | None = None,
    cpu_toy: bool = False,
    max_steps: int | None = None,
    attn_implementation: str | None = None,
    optim: str | None = None,
    use_liger: bool | None = None,
) -> TrainRunConfig:
    """Build a :class:`TrainRunConfig` from a CorpusStudio training config (the ``training-config``
    output: base_model / dataset_path / format / sequence_len / lora_* / seed …), applying overrides.
    Accepts JSON or YAML so a config never dies on format.

    The CPU toy path forces a tiny model + a short sequence + a few steps so it runs in seconds,
    unless the caller overrides them explicitly."""
    data: dict[str, Any] = _parse_config_text(Path(config_path).read_text(encoding="utf-8-sig"))

    resolved_base = base_model or data.get("base_model") or ""
    resolved_dataset = dataset_path or data.get("dataset_path") or ""
    seq = int(data.get("sequence_len", 4096))
    steps = max_steps

    if cpu_toy:
        resolved_base = base_model or TINY_TOY_MODEL
        seq = min(seq, 128)
        steps = max_steps if max_steps is not None else 3

    if not resolved_base:
        raise TrainerError("No base model: pass --base-model or a config with 'base_model'.")
    if not resolved_dataset:
        raise TrainerError("No dataset: pass --dataset-path or a config with 'dataset_path'.")

    return TrainRunConfig(
        base_model=resolved_base,
        dataset_path=resolved_dataset,
        output_dir=output_dir or data.get("output_dir", "output"),
        dataset_format=str(data.get("format", "instruction")),
        sequence_len=seq,
        lora_r=int(data.get("lora_r", 16)),
        lora_alpha=int(data.get("lora_alpha", 32)),
        micro_batch_size=int(data.get("micro_batch_size", 1)),
        gradient_accumulation_steps=int(data.get("gradient_accumulation_steps", 8)),
        learning_rate=float(data.get("learning_rate", 2e-4)),
        seed=int(data.get("seed", 42)),
        data_seed=int(data.get("data_seed", data.get("seed", 42))),
        cpu_toy=cpu_toy,
        max_steps=steps,
        attn_implementation=attn_implementation or data.get("attn_implementation"),
        optim=optim or str(data.get("optim", "adamw_torch")),
        use_liger=use_liger if use_liger is not None else bool(data.get("use_liger", False)),
        save_steps=data.get("save_steps"),
        save_total_limit=data.get("save_total_limit"),
        save_strategy=cast(Literal["no", "steps"], data.get("save_strategy", "no")),
    )


def verify_sealed_runtime(
    config: TrainRunConfig,
    *,
    dataset_progress_callback: Callable[[int, int], None] | None = None,
) -> bytes | None:
    """Fail closed on package or dataset drift and return the exact stable dataset bytes.

    A sealed caller parses these returned bytes instead of reopening the path. This preserves the
    before/open/after file-identity checks while eliminating the prior second full read and hash.
    Unsealed compatibility execution has no pinned dataset identity and returns ``None``.
    """

    if config.execution_configuration_hash is None:
        return None
    for package, expected in sorted(config.package_versions.items()):
        try:
            observed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise TrainerEnvironmentError(
                f"sealed package is missing at execution: {package}=={expected}"
            ) from exc
        if observed != expected:
            raise TrainerEnvironmentError(
                f"sealed package drift: {package} expected {expected}, observed {observed}"
            )
    # The same one-read verification every other first-party lane uses (training/sealed_inputs.py),
    # so the digest comparison and its refusal wording cannot drift between lanes.
    from corpus_studio.training.sealed_inputs import (  # noqa: PLC0415
        SealedInputError,
        verify_sealed_dataset_bytes,
    )

    try:
        dataset_bytes, _observed_dataset = verify_sealed_dataset_bytes(
            config.dataset_path,
            config.dataset_sha256,
            progress_callback=dataset_progress_callback,
        )
    except SealedInputError as exc:
        raise TrainerError(str(exc)) from exc
    return dataset_bytes


def verify_local_inputs_after_load(config: TrainRunConfig) -> None:
    """Detect local model/tokenizer mutation across the third-party loading window."""

    if config.execution_configuration_hash is None:
        return
    from corpus_studio.platform.execution_config import (  # noqa: PLC0415
        ExecutionConfigurationError,
        stable_directory_sha256,
    )

    targets: dict[str, str] = {}
    for label, source, location, expected in (
        ("model", config.model_source, config.base_model, config.model_content_sha256),
        (
            "tokenizer",
            config.tokenizer_source,
            config.tokenizer_location or config.base_model,
            config.tokenizer_content_sha256,
        ),
    ):
        if source == "huggingface":
            continue
        if source != "local_directory" or expected is None:
            raise TrainerError(f"sealed {label} input has an unsupported local binding")
        previous = targets.setdefault(location, expected)
        if previous != expected:
            raise TrainerError("model and tokenizer bindings disagree for the same local directory")
    for location, expected in targets.items():
        try:
            observed = stable_directory_sha256(location)
        except ExecutionConfigurationError as exc:
            raise TrainerError(str(exc)) from exc
        if observed != expected:
            raise TrainerError(f"local model/tokenizer bytes changed while loading: {location}")


def _torch_dtype(torch_module: Any, name: str) -> Any:
    mapping = {
        "fp32": "float32",
        "tf32": "float32",
        "fp16": "float16",
        "mixed_fp16": "float16",
        "bf16": "bfloat16",
        "mixed_bf16": "bfloat16",
    }
    attribute = mapping.get(name)
    if attribute is None or not hasattr(torch_module, attribute):
        raise TrainerEnvironmentError(
            f"the sealed tensor dtype {name!r} is not supported by this torch build"
        )
    return getattr(torch_module, attribute)


def apply_attention_execution_policy(torch_module: Any, config: TrainRunConfig) -> str:
    """Apply all three SDP toggles exactly and verify the observed global state."""

    if config.execution_configuration_hash is None:
        return config.attn_implementation or "auto"
    requested = (
        config.flash_sdp_enabled,
        config.mem_efficient_sdp_enabled,
        config.math_sdp_enabled,
    )
    if any(value is None for value in requested) or config.attention_kernel is None:
        raise TrainerError("sealed execution omitted the exact attention-kernel policy")
    backend = getattr(torch_module, "backends", None)
    cuda = getattr(backend, "cuda", None)
    required_methods = (
        "enable_flash_sdp",
        "enable_mem_efficient_sdp",
        "enable_math_sdp",
        "flash_sdp_enabled",
        "mem_efficient_sdp_enabled",
        "math_sdp_enabled",
    )
    if cuda is None or any(not hasattr(cuda, name) for name in required_methods):
        raise TrainerEnvironmentError(
            "this torch build cannot enforce and observe all SDP kernel toggles"
        )
    try:
        cuda.enable_flash_sdp(bool(config.flash_sdp_enabled))
        cuda.enable_mem_efficient_sdp(bool(config.mem_efficient_sdp_enabled))
        cuda.enable_math_sdp(bool(config.math_sdp_enabled))
    except Exception as exc:  # noqa: BLE001 - normalize torch/driver enforcement failures.
        raise TrainerEnvironmentError(
            f"the sealed SDP kernel policy could not be applied or observed: {exc}"
        ) from exc
    verify_attention_execution_policy(torch_module, config)
    return config.attention_kernel


def verify_attention_execution_policy(torch_module: Any, config: TrainRunConfig) -> str:
    """Observe the three global SDP toggles without correcting a mid-execution deviation."""

    requested = (
        config.flash_sdp_enabled,
        config.mem_efficient_sdp_enabled,
        config.math_sdp_enabled,
    )
    backend = getattr(torch_module, "backends", None)
    cuda = getattr(backend, "cuda", None)
    if cuda is None:
        raise TrainerEnvironmentError("this torch build cannot observe SDP kernel toggles")
    try:
        observed = (
            bool(cuda.flash_sdp_enabled()),
            bool(cuda.mem_efficient_sdp_enabled()),
            bool(cuda.math_sdp_enabled()),
        )
    except Exception as exc:  # noqa: BLE001 - normalize torch/driver observation failures.
        raise TrainerEnvironmentError(
            f"the sealed SDP kernel policy could not be observed: {exc}"
        ) from exc
    if observed != requested:
        raise TrainerEnvironmentError(
            f"attention policy deviation: requested SDP toggles {requested}, observed {observed}"
        )
    return config.attention_kernel or "auto"


@contextlib.contextmanager
def enforced_attention_training_kernel(
    torch_module: Any,
    config: TrainRunConfig,
    *,
    kernel_context_factory: Callable[[list[Any]], Any] | None = None,
    backend_values: Mapping[str, Any] | None = None,
):
    """Keep the sealed torch-SDPA backend exclusive for the complete train call."""

    if config.execution_configuration_hash is None or config.attention_kernel in {
        "eager",
        "flash_attention_2",
        "flash_attention_3",
        "xformers",
    }:
        yield
        return
    kernel_name = config.attention_kernel
    if kernel_name is None:  # pragma: no cover - sealed config validation rejects this.
        raise TrainerError("sealed attention kernel is missing")
    if kernel_context_factory is None or backend_values is None:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - normalize an incompatible torch build.
            raise TrainerEnvironmentError(
                "this torch build cannot provide an exclusive SDPA training context"
            ) from exc
        kernel_context_factory = sdpa_kernel
        backend_values = {
            "torch_sdpa_math": SDPBackend.MATH,
            "torch_sdpa_flash": SDPBackend.FLASH_ATTENTION,
            "torch_sdpa_mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
        }
    try:
        selected_backend = backend_values[kernel_name]
        context = kernel_context_factory([selected_backend])
        stack = contextlib.ExitStack()
        stack.enter_context(context)
    except Exception as exc:  # noqa: BLE001 - normalize context construction/entry failures.
        raise TrainerEnvironmentError(
            f"the sealed SDPA training context could not be entered: {exc}"
        ) from exc
    try:
        apply_attention_execution_policy(torch_module, config)
        yield
        verify_attention_execution_policy(torch_module, config)
    finally:
        # If the training body already raised, that workload failure is the primary truth. A cleanup
        # or seal-restoration error must not replace its taxonomy/stage, so subordinate any exception
        # raised while a workload failure is already propagating (torch's SDPA host-side toggles do
        # not normally fail, but a masked GRADIENT/OPTIMIZER failure would be reported as an
        # environment error). On a clean run, a restoration failure still surfaces.
        primary_failure = sys.exc_info()[1]
        try:
            stack.close()
        except Exception:  # noqa: BLE001 - normalize SDPA context-exit failures.
            if primary_failure is None:
                raise
        try:
            # sdpa_kernel restores the prior process-global state. Reassert the seal so later export
            # and any subsequent operation cannot inherit an unsealed fallback policy.
            apply_attention_execution_policy(torch_module, config)
        except Exception:  # noqa: BLE001 - a restoration failure must not mask the workload failure.
            if primary_failure is None:
                raise


def probe_effective_attention_kernel(torch_module: Any, config: TrainRunConfig) -> None:
    """Run one tiny forward/backward with only the sealed SDPA kernel permitted."""

    if config.execution_configuration_hash is None or config.attention_kernel in {
        "eager",
        "flash_attention_2",
        "flash_attention_3",
        "xformers",
    }:
        return
    if not torch_module.cuda.is_available():
        raise TrainerEnvironmentError(
            "the sealed GPU attention policy cannot be probed without CUDA"
        )
    kernel_name = config.attention_kernel
    if kernel_name is None:  # narrowed for type checkers; sealed validation rejects this above.
        raise TrainerError("sealed attention kernel is missing")
    try:
        import torch.nn.functional as functional  # noqa: PLC0415
        from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: PLC0415

        backend = {
            "torch_sdpa_math": SDPBackend.MATH,
            "torch_sdpa_flash": SDPBackend.FLASH_ATTENTION,
            "torch_sdpa_mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
        }[kernel_name]
        dtype = _torch_dtype(torch_module, config.forward_compute_dtype)
        q = torch_module.randn(1, 2, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
        k = torch_module.randn(1, 2, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
        v = torch_module.randn(1, 2, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
        with sdpa_kernel([backend]):
            out = functional.scaled_dot_product_attention(q, k, v)
        out.sum().backward()
    except Exception as exc:  # noqa: BLE001 - normalize framework/kernel failures.
        raise TrainerEnvironmentError(
            f"the sealed attention kernel {config.attention_kernel!r} failed its runtime probe: {exc}"
        ) from exc


def build_model_load_kwargs(
    config: TrainRunConfig,
    torch_module: Any,
    *,
    quantize: bool,
    bitsandbytes_config_cls: Any | None = None,
) -> dict[str, Any]:
    """Build the exact ``from_pretrained`` arguments; sealed placement is never ``auto``."""

    kwargs: dict[str, Any] = {"trust_remote_code": config.trust_remote_code}
    if config.model_revision is not None:
        kwargs["revision"] = config.model_revision
    if config.execution_configuration_hash is not None:
        kwargs["use_safetensors"] = config.use_safetensors
    if quantize:
        if bitsandbytes_config_cls is None:
            raise TrainerError("quantized execution requires BitsAndBytesConfig")
        quantization_mode = config.quantization_mode or "nf4"
        if quantization_mode == "int8":
            # 8-bit (bitsandbytes LLM.int8()): a lighter-quantized frozen base than 4-bit.
            kwargs["quantization_config"] = bitsandbytes_config_cls(load_in_8bit=True)
        elif quantization_mode in ("nf4", "fp4"):
            kwargs["quantization_config"] = bitsandbytes_config_cls(
                load_in_4bit=True,
                bnb_4bit_quant_type=quantization_mode,
                bnb_4bit_compute_dtype=_torch_dtype(torch_module, config.dequantization_dtype),
                bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
            )
        else:
            raise TrainerError(
                f"the first-party executor implements 4-bit (nf4/fp4) and 8-bit (int8) quantized "
                f"weights, not {quantization_mode!r}"
            )
    else:
        kwargs["torch_dtype"] = _torch_dtype(
            torch_module,
            config.weight_storage_dtype or "fp32",
        )
    if config.execution_configuration_hash is not None:
        if config.device_map is None or "auto" in config.device_map.values():
            raise TrainerError("sealed execution requires an explicit non-auto device map")
        kwargs["device_map"] = config.device_map
        if config.attn_implementation is None:
            raise TrainerError("sealed execution omitted the model attention API")
        kwargs["attn_implementation"] = config.attn_implementation
    return kwargs


def _normalized_device(value: Any) -> str:
    if isinstance(value, bool):
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: boolean values are not device identities"
        )
    if isinstance(value, int):
        if value < 0:
            raise ExecutionPlacementDeviation(
                "PLACEMENT_DEVIATION: a CUDA device index cannot be negative"
            )
        return f"cuda:{value}"
    if isinstance(value, str):
        if value == "cuda":
            return "cuda:0"
        if re.fullmatch(r"cuda:[0-9]+", value):
            return value
        if value in {"cpu", "cpu:0"}:
            return "cpu"
        if value in {"meta", "disk"}:
            return value
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: device string is malformed or unsupported"
        )

    # Do not trust an arbitrary object's ``type``/``index`` attributes or a spoofed class name as
    # device evidence. Import torch only on this runtime path (never at module import) and require
    # exact identity with its extension type.
    value_type = type(value)
    try:
        import torch as torch_module  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001 - missing torch cannot prove an opaque device object.
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: unknown device object type "
            f"{value_type.__module__}.{value_type.__qualname__}; "
            "torch.device identity is unavailable"
        ) from exc
    if value_type is not torch_module.device:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: unknown device object type "
            f"{value_type.__module__}.{value_type.__qualname__}"
        )
    device_type = getattr(value, "type", None)
    index = getattr(value, "index", None)
    if device_type == "cuda" and (index is None or type(index) is int):
        if index is not None and index < 0:
            raise ExecutionPlacementDeviation(
                "PLACEMENT_DEVIATION: a CUDA device index cannot be negative"
            )
        return f"cuda:{0 if index is None else index}"
    if device_type == "cpu" and index in {None, 0}:
        return "cpu"
    if device_type == "meta" and index is None:
        return "meta"
    raise ExecutionPlacementDeviation(
        "PLACEMENT_DEVIATION: torch.device value is malformed or unsupported"
    )


def _is_singleton_root_map(device_map: dict[str, str] | None) -> bool:
    """True when the sealed plan places the whole model on one root device via {\"\": device}."""

    return (
        isinstance(device_map, dict)
        and set(device_map.keys()) == {""}
        and bool(device_map[""])
        and device_map[""] != "auto"
    )


def _raw_hf_device_map(model: Any) -> dict[str, str] | None:
    raw = getattr(model, "hf_device_map", None)
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: hf_device_map is malformed"
        )
    if any(not isinstance(module, str) for module in raw):
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: hf_device_map contains a non-string module name"
        )
    return {module: _normalized_device(device) for module, device in raw.items()}


def _named_tensor_items(model: Any, method_name: str) -> list[tuple[str, Any]]:
    method = getattr(model, method_name, None)
    if not callable(method):
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: loaded model exposes no {method_name} inventory"
        )
    try:
        raw_items = method(remove_duplicate=False)
    except TypeError:
        # Older torch and dependency-light test doubles do not expose remove_duplicate. This fallback
        # still checks every item they expose; current torch uses the alias-preserving call above.
        raw_items = method()
    items: list[tuple[str, Any]] = []
    for item in raw_items:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not hasattr(item[1], "device")
        ):
            raise ExecutionPlacementDeviation(
                f"PLACEMENT_DEVIATION: {method_name} returned malformed state"
            )
        items.append((item[0], item[1]))
    return items


def _parameter_devices(model: Any) -> list[tuple[str, str]]:
    return [
        (name, _normalized_device(parameter.device))
        for name, parameter in _named_tensor_items(model, "named_parameters")
    ]


def _buffer_devices(model: Any) -> list[tuple[str, str]]:
    """Every registered buffer, including integer quantization and execution state."""

    return [
        (name, _normalized_device(buffer.device))
        for name, buffer in _named_tensor_items(model, "named_buffers")
    ]


def _named_modules(model: Any) -> list[tuple[str, Any]]:
    method = getattr(model, "named_modules", None)
    if not callable(method):
        return [("", model)]
    try:
        raw_modules = method(remove_duplicate=False)
    except TypeError:
        raw_modules = method()
    modules: list[tuple[str, Any]] = []
    for item in raw_modules:
        if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
            raise ExecutionPlacementDeviation(
                "PLACEMENT_DEVIATION: named_modules returned malformed state"
            )
        modules.append((item[0], item[1]))
    return modules or [("", model)]


def _expected_device_for_state(name: str, device_map: dict[str, str]) -> str | None:
    """Resolve a tensor/module name through the longest matching sealed device-map prefix."""

    matches = [
        (len(module_name), device)
        for module_name, device in device_map.items()
        if module_name == "" or name == module_name or name.startswith(f"{module_name}.")
    ]
    return max(matches, default=(0, None), key=lambda item: item[0])[1]


def _offload_hook_deviations(model: Any, expected_map: dict[str, str]) -> list[str]:
    """Return safe module labels for any hidden Accelerate/offload execution state."""

    deviations: list[str] = []
    seen_hooks: set[tuple[int, str]] = set()

    def _inspect_hook(hook: Any, module_name: str) -> None:
        hook_identity = (id(hook), module_name)
        if hook is None or hook_identity in seen_hooks:
            return
        # One hook object can be attached to more than one module. Inspect it once per attachment so
        # a shared execution_device cannot evade a different sealed-map prefix; the pair still
        # prevents a malformed SequentialHook cycle from recursing forever.
        seen_hooks.add(hook_identity)
        hook_runtime_type = type(hook)
        hook_type = hook_runtime_type.__name__
        label = module_name or "<root>"
        if hook_runtime_type.__module__ != "accelerate.hooks":
            deviations.append(
                f"{label}: unsupported _hf_hook runtime "
                f"{hook_runtime_type.__module__}.{hook_runtime_type.__qualname__}"
            )
            return
        if hook_type == "SequentialHook":
            nested = getattr(hook, "hooks", None)
            if not isinstance(nested, (list, tuple)) or not nested:
                deviations.append(f"{label}: malformed SequentialHook")
                return
            for child in nested:
                _inspect_hook(child, module_name)
            return
        if hook_type != "AlignDevicesHook":
            deviations.append(f"{label}: unsupported _hf_hook type {hook_type}")
            return
        offload = getattr(hook, "offload", False)
        if isinstance(offload, dict):
            offload_enabled = any(value is not False for value in offload.values())
        else:
            offload_enabled = offload is not False and offload is not None
        if offload_enabled:
            deviations.append(f"{label}: Accelerate offload hook")
        if getattr(hook, "weights_map", None) is not None:
            deviations.append(f"{label}: Accelerate weights_map")
        if getattr(hook, "offload_buffers", False) is not False:
            deviations.append(f"{label}: Accelerate buffer offload")
        for attribute in (
            "original_devices",
            "param_original_devices",
            "buffer_original_devices",
        ):
            original = getattr(hook, attribute, None)
            if original:
                deviations.append(f"{label}: Accelerate {attribute}")
        execution_device = getattr(hook, "execution_device", None)
        if execution_device is not None:
            if isinstance(execution_device, dict):
                values = tuple(execution_device.values())
                if not values:
                    deviations.append(f"{label}: hook execution-device map is empty")
                    return
            else:
                values = (execution_device,)
            expected_device = _expected_device_for_state(module_name, expected_map)
            if expected_device is None or any(
                _normalized_device(device) != expected_device for device in values
            ):
                deviations.append(f"{label}: hook execution device differs")

    for module_name, module in _named_modules(model):
        _inspect_hook(getattr(module, "_hf_hook", None), module_name)
        label = module_name or "<root>"
        for attribute in (
            "weights_map",
            "_weights_map",
            "offload_index",
            "_offload_index",
            "offload_dir",
            "_offload_dir",
        ):
            if getattr(module, attribute, None) is not None:
                deviations.append(f"{label}: {attribute} is populated")
        for attribute in ("offload", "offload_buffers", "disk_offload"):
            value = getattr(module, attribute, None)
            if value is not None and value is not False and not callable(value):
                deviations.append(f"{label}: {attribute} is enabled")
    return sorted(set(deviations))


def _verify_singleton_root_placement(
    model: Any,
    *,
    expected_device: str,
    expected_map: dict[str, str],
) -> None:
    """Accept root, expanded, or missing hf_device_map only when placement is fully on expected_device.

    Preserves fail-closed behavior for CPU/disk/meta/other-GPU map entries and any parameter or
    registered buffer off the sealed singleton device. Hidden Accelerate CPU/disk offload state is
    rejected even when the current parameter snapshot happens to be resident. Does not rewrite the
    sealed requested map and never treats "CUDA is available" as proof.
    """

    normalized_map = _raw_hf_device_map(model)
    parameter_devices = _parameter_devices(model)
    buffer_devices = _buffer_devices(model)

    if not parameter_devices:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: sealed singleton placement cannot be verified - "
            "the loaded model exposes no parameters"
        )

    if normalized_map is not None:
        bad_map = {
            module: device
            for module, device in normalized_map.items()
            if device != expected_device
        }
        if bad_map:
            preview = ", ".join(f"{module}={device}" for module, device in list(bad_map.items())[:5])
            raise ExecutionPlacementDeviation(
                f"PLACEMENT_DEVIATION: requested device map {expected_map}, "
                f"observed hf_device_map entries outside {expected_device}: {preview}"
            )

    offload_deviations = _offload_hook_deviations(model, expected_map)
    if offload_deviations:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: hidden offload or hook state: "
            + ", ".join(offload_deviations[:5])
        )

    bad_parameters = [
        (name, device) for name, device in parameter_devices if device != expected_device
    ]
    if bad_parameters:
        preview = ", ".join(
            f"{name}={device}" for name, device in bad_parameters[:5]
        )
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: parameters outside {expected_device}: {preview}"
        )

    bad_buffers = [(name, device) for name, device in buffer_devices if device != expected_device]
    if bad_buffers:
        preview = ", ".join(f"{name}={device}" for name, device in bad_buffers[:5])
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: execution-relevant buffers outside {expected_device}: {preview}"
        )
    # Success: sealed singleton root is realized. hf_device_map may be None, a root map, or an
    # expanded all-expected_device map; parameter+buffer inventory is the fail-closed authority.


def _verify_non_singleton_placement(
    model: Any,
    *,
    expected_map: dict[str, str],
) -> None:
    """Verify exact multi-entry map structure and every real tensor against its mapped device."""

    observed = _raw_hf_device_map(model)
    if observed != expected_map:
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: requested device map {expected_map}, observed {observed}"
        )
    parameter_devices = _parameter_devices(model)
    if not parameter_devices:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: sealed non-singleton placement cannot be verified - "
            "the loaded model exposes no parameters"
        )
    offload_deviations = _offload_hook_deviations(model, expected_map)
    if offload_deviations:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: hidden offload or hook state: "
            + ", ".join(offload_deviations[:5])
        )

    def _bad_state(items: list[tuple[str, str]]) -> list[tuple[str, str, str | None]]:
        return [
            (name, actual, expected)
            for name, actual in items
            if (expected := _expected_device_for_state(name, expected_map)) is None
            or actual != expected
        ]

    bad_parameters = _bad_state(parameter_devices)
    if bad_parameters:
        preview = ", ".join(
            f"{name}={actual} (expected {expected or 'covered map entry'})"
            for name, actual, expected in bad_parameters[:5]
        )
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: parameters disagree with the sealed device map: {preview}"
        )
    bad_buffers = _bad_state(_buffer_devices(model))
    if bad_buffers:
        preview = ", ".join(
            f"{name}={actual} (expected {expected or 'covered map entry'})"
            for name, actual, expected in bad_buffers[:5]
        )
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: buffers disagree with the sealed device map: {preview}"
        )



def verify_loaded_model_execution(model: Any, config: TrainRunConfig) -> None:
    """Observe the model API and placement chosen by Transformers/Accelerate, then fail closed.

    For a sealed singleton root map ``{\"\": \"cuda:0\"}`` (the production GPU plan shape), placement
    is verified semantically: every parameter and every registered buffer must
    resolve to the sealed device, and any ``hf_device_map`` entry must also resolve there. Expanded
    all-cuda maps and missing ``hf_device_map`` attributes (common with some bitsandbytes loads) are
    accepted only when that inventory is fully on the sealed device. Multi-key non-singleton sealed
    maps still require exact structural equality after device normalization.
    """

    if config.execution_configuration_hash is None:
        return
    model_config = getattr(model, "config", None)
    observed_attention = getattr(model_config, "_attn_implementation", None)
    if observed_attention != config.attn_implementation:
        raise TrainerError(
            "attention policy deviation: the loaded model reports "
            f"{observed_attention!r}, expected {config.attn_implementation!r}"
        )
    expected = config.device_map
    if expected is None:
        raise ExecutionPlacementDeviation("PLACEMENT_DEVIATION: sealed device map is missing")
    if config.cpu_toy:
        normalized_expected = {
            str(module): _normalized_device(device) for module, device in expected.items()
        }
        if not _is_singleton_root_map(normalized_expected):
            raise ExecutionPlacementDeviation(
                "PLACEMENT_DEVIATION: CPU toy execution requires one sealed root device"
            )
        _verify_singleton_root_placement(
            model,
            expected_device=normalized_expected[""],
            expected_map=normalized_expected,
        )
        return

    normalized_expected = {
        str(module): _normalized_device(device) for module, device in expected.items()
    }
    if _is_singleton_root_map(normalized_expected):
        expected_device = normalized_expected[""]
        _verify_singleton_root_placement(
            model,
            expected_device=expected_device,
            expected_map=normalized_expected,
        )
        return

    # Non-singleton maps remain structurally exact, but the map is not accepted as a substitute for
    # observing every real tensor. A matching all-CUDA map can still hide CPU/meta state otherwise.
    _verify_non_singleton_placement(model, expected_map=normalized_expected)


@dataclass(frozen=True)
class TrainableStateSnapshot:
    """Canonical logical bytes and shape/dtype inventory for every trainable tensor."""

    state_sha256: str
    tensor_sha256: dict[str, str]
    tensor_shapes: dict[str, tuple[int, ...]]
    tensor_dtypes: dict[str, str]


@dataclass(frozen=True)
class AdapterExportStateSnapshot:
    """Canonical PEFT export-key identity using the exact logical bytes saved by Safetensors."""

    state_sha256: str
    tensor_sha256: dict[str, str]
    tensor_shapes: dict[str, tuple[int, ...]]
    tensor_dtypes: dict[str, str]


class GradientObservationTracker:
    """Tracks which eligible adapter tensors ever materialized a verified leaf gradient."""

    def __init__(self, names: Sequence[str]) -> None:
        self.eligible_names = tuple(sorted(names))
        self.eligible_parameter_ids: dict[str, int] = {}
        self.observed_names: set[str] = set()

    def observe(self, name: str) -> None:
        self.observed_names.add(name)

    def verify_model_inventory(
        self,
        model: Any,
        *,
        stage: StageMarker = StageMarker.adapter_attached,
    ) -> None:
        """Refuse constructor-time additions or replacements that have no registered hook."""

        current = {
            name: id(parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if tuple(sorted(current)) != self.eligible_names or (
            self.eligible_parameter_ids and current != self.eligible_parameter_ids
        ):
            raise TrainingEvidenceError(
                "trainable adapter inventory changed after gradient hooks were registered",
                taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                stage=stage,
                remediation="preserve the failed run and inspect trainer model wrapping",
            )

    def evidence(self) -> GradientCoverageEvidence:
        observed = sorted(self.observed_names)
        if not observed:
            raise TrainingEvidenceError(
                "no materialized adapter gradient was observed during training",
                taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                stage=StageMarker.backward,
                remediation="preserve the failed run and inspect the adapter targets and loss graph",
            )
        return GradientCoverageEvidence(
            eligible_tensor_count=len(self.eligible_names),
            eligible_tensor_names=list(self.eligible_names),
            observed_tensor_count=len(observed),
            observed_tensor_names=observed,
        )


def _logical_tensor_bytes(
    tensor: Any,
    torch_module: Any,
    *,
    stage: StageMarker = StageMarker.optimizer_step,
) -> bytes:
    """Copy a tensor's logical contiguous bytes to CPU without hashing unused storage."""

    try:
        value = tensor.detach().cpu().contiguous().view(torch_module.uint8)
        return bytes(value.numpy().tobytes())
    except Exception as exc:  # noqa: BLE001 - normalize framework-specific tensor failures.
        raise TrainingEvidenceError(
            "could not read canonical trainable tensor bytes",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=stage,
            remediation="preserve the failed run and inspect the adapter tensor representation",
        ) from exc


def _require_finite_tensor(
    tensor: Any,
    torch_module: Any,
    *,
    name: str,
    stage: StageMarker,
) -> None:
    try:
        observed = torch_module.isfinite(tensor.detach()).all()
        finite = bool(observed.item() if hasattr(observed, "item") else observed)
    except Exception as exc:  # noqa: BLE001 - absence is an evidence failure, never a pass.
        raise TrainingEvidenceError(
            f"could not verify finite adapter tensor state for {name}",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=stage,
            remediation="preserve the failed run and inspect the adapter tensor representation",
        ) from exc
    if not finite:
        raise TrainingEvidenceError(
            f"adapter tensor {name} contains non-finite values",
            taxonomy=FailureTaxonomy.NUMERICAL_FAILURE,
            stage=stage,
            remediation="preserve the failed run and inspect loss scaling, gradients, and optimizer state",
        )


def capture_trainable_state(
    model: Any,
    torch_module: Any,
    *,
    stage: StageMarker = StageMarker.optimizer_step,
) -> TrainableStateSnapshot:
    """Hash the sorted complete trainable-state inventory and exact logical tensor bytes."""

    tensor_sha256: dict[str, str] = {}
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    tensor_dtypes: dict[str, str] = {}
    canonical_entries: list[dict[str, object]] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name in tensor_sha256:
            raise TrainingEvidenceError(
                f"duplicate trainable tensor name in adapter inventory: {name}",
                taxonomy=FailureTaxonomy.UPDATE_FAILURE,
                stage=stage,
            )
        _require_finite_tensor(parameter, torch_module, name=name, stage=stage)
        shape = tuple(int(value) for value in parameter.shape)
        dtype = str(parameter.dtype)
        digest = hashlib.sha256(
            _logical_tensor_bytes(parameter, torch_module, stage=stage)
        ).hexdigest()
        tensor_sha256[name] = digest
        tensor_shapes[name] = shape
        tensor_dtypes[name] = dtype
        canonical_entries.append(
            {"name": name, "shape": list(shape), "dtype": dtype, "content_sha256": digest}
        )
    if not canonical_entries:
        raise TrainingEvidenceError(
            "the sealed adapter configuration produced no trainable state to hash",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=stage,
        )
    canonical_entries.sort(key=lambda item: str(item["name"]))
    encoded = json.dumps(
        canonical_entries,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return TrainableStateSnapshot(
        state_sha256=hashlib.sha256(encoded).hexdigest(),
        tensor_sha256=tensor_sha256,
        tensor_shapes=tensor_shapes,
        tensor_dtypes=tensor_dtypes,
    )


def _safetensors_dtype_name(dtype: object) -> str:
    normalized = str(dtype).removeprefix("torch.")
    try:
        return {
            "bfloat16": "BF16",
            "float16": "F16",
            "float32": "F32",
            "float64": "F64",
            "int8": "I8",
            "int16": "I16",
            "int32": "I32",
            "int64": "I64",
            "uint8": "U8",
        }[normalized]
    except KeyError as exc:
        raise TrainingEvidenceError(
            f"adapter export tensor dtype {dtype!s} has no sealed Safetensors identity",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        ) from exc


def capture_adapter_export_state(
    state: Mapping[str, Any],
    torch_module: Any,
    *,
    stage: StageMarker,
) -> AdapterExportStateSnapshot:
    """Hash the exact PEFT state-dict keys and logical bytes used by save_pretrained."""

    from corpus_studio.platform.parameter_accounting import (  # noqa: PLC0415
        canonical_tensor_state_sha256,
    )

    records: list[dict[str, object]] = []
    tensor_sha256: dict[str, str] = {}
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    tensor_dtypes: dict[str, str] = {}
    for name, tensor in state.items():
        if not isinstance(name, str) or not name or name in tensor_sha256:
            raise TrainingEvidenceError(
                "PEFT export state contains an invalid or duplicate tensor name",
                taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
                stage=stage,
            )
        _require_finite_tensor(tensor, torch_module, name=name, stage=stage)
        shape = tuple(int(value) for value in tensor.shape)
        dtype = _safetensors_dtype_name(tensor.dtype)
        digest = hashlib.sha256(
            _logical_tensor_bytes(tensor, torch_module, stage=stage)
        ).hexdigest()
        tensor_sha256[name] = digest
        tensor_shapes[name] = shape
        tensor_dtypes[name] = dtype
        records.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(shape),
                "content_sha256": digest,
            }
        )
    if not records:
        raise TrainingEvidenceError(
            "PEFT produced no adapter tensors for export",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=stage,
        )
    return AdapterExportStateSnapshot(
        state_sha256=canonical_tensor_state_sha256(records),
        tensor_sha256=tensor_sha256,
        tensor_shapes=tensor_shapes,
        tensor_dtypes=tensor_dtypes,
    )


def compare_adapter_export_states(
    before: AdapterExportStateSnapshot,
    after: AdapterExportStateSnapshot,
    *,
    adapter_config_semantic_sha256: str,
) -> AdapterExportStateEvidence:
    if (
        before.tensor_shapes != after.tensor_shapes
        or before.tensor_dtypes != after.tensor_dtypes
        or set(before.tensor_sha256) != set(after.tensor_sha256)
    ):
        raise TrainingEvidenceError(
            "adapter export inventory changed shape, dtype, or membership during training",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    changed = sorted(
        name
        for name, digest in before.tensor_sha256.items()
        if after.tensor_sha256[name] != digest
    )
    if not changed or before.state_sha256 == after.state_sha256:
        raise TrainingEvidenceError(
            "the canonical PEFT export state did not change during training",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    return AdapterExportStateEvidence(
        before_sha256=before.state_sha256,
        after_sha256=after.state_sha256,
        tensor_count=len(after.tensor_sha256),
        tensor_names=sorted(after.tensor_sha256),
        changed_tensor_count=len(changed),
        changed_tensor_names=changed,
        adapter_config_semantic_sha256=adapter_config_semantic_sha256,
    )


def compare_trainable_states(
    before: TrainableStateSnapshot,
    after: TrainableStateSnapshot,
) -> TrainableStateChangeEvidence:
    """Require one stable trainable inventory and at least one exact byte change."""

    if (
        before.tensor_shapes != after.tensor_shapes
        or before.tensor_dtypes != after.tensor_dtypes
        or set(before.tensor_sha256) != set(after.tensor_sha256)
    ):
        raise TrainingEvidenceError(
            "trainable adapter inventory changed shape, dtype, or membership during training",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
        )
    changed = sorted(
        name
        for name, digest in before.tensor_sha256.items()
        if after.tensor_sha256[name] != digest
    )
    if not changed or before.state_sha256 == after.state_sha256:
        raise TrainingEvidenceError(
            "completed optimizer steps did not change any trainable adapter tensor",
            taxonomy=FailureTaxonomy.UPDATE_FAILURE,
            stage=StageMarker.optimizer_step,
            remediation="preserve the failed run and inspect gradients, optimizer wiring, and targets",
        )
    return TrainableStateChangeEvidence(
        before_sha256=before.state_sha256,
        after_sha256=after.state_sha256,
        trainable_tensor_count=len(before.tensor_sha256),
        trainable_tensor_names=sorted(before.tensor_sha256),
        changed_tensor_count=len(changed),
        changed_tensor_names=changed,
    )


def enforce_trainable_precision(
    model: Any,
    torch_module: Any,
    config: TrainRunConfig,
) -> GradientObservationTracker | None:
    """Put adapter weights in the sealed master dtype and guard materialized gradients."""

    if config.execution_configuration_hash is None:
        return None
    if config.master_weight_dtype is None:
        raise TrainingEvidenceError(
            "sealed execution omitted the trainable master-weight dtype",
            taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
            stage=StageMarker.adapter_attached,
        )
    master_dtype = _torch_dtype(torch_module, config.master_weight_dtype)
    gradient_dtype = _torch_dtype(torch_module, config.gradient_dtype)
    expected_map = config.device_map or {}
    expected_device = _normalized_device(expected_map.get("", ""))
    trainable: list[str] = []
    tracker = GradientObservationTracker(trainable)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter.data = parameter.data.to(dtype=master_dtype)
        if parameter.dtype != master_dtype:
            raise TrainingEvidenceError(
                f"could not enforce master-weight dtype for {name}",
                taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                stage=StageMarker.adapter_attached,
            )

        register_post_accumulate = getattr(
            parameter, "register_post_accumulate_grad_hook", None
        )
        if not callable(register_post_accumulate):
            raise TrainingEvidenceError(
                "the training runtime cannot verify materialized adapter gradients after "
                f"accumulation: {name}",
                taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                stage=StageMarker.backward,
            )

        def _verify_gradient(
            materialized_parameter: Any,
            *,
            parameter_name: str = name,
            expected_parameter: Any = parameter,
        ) -> None:
            if materialized_parameter is not expected_parameter:
                raise TrainingEvidenceError(
                    f"post-accumulation gradient hook identity changed for {parameter_name}",
                    taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                    stage=StageMarker.backward,
                )
            gradient = getattr(expected_parameter, "grad", None)
            if gradient is None:
                raise TrainingEvidenceError(
                    f"materialized gradient is missing for {parameter_name}",
                    taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                    stage=StageMarker.backward,
                )
            if gradient.dtype != gradient_dtype:
                raise TrainingEvidenceError(
                    f"gradient dtype deviation for {parameter_name}: "
                    f"expected {gradient_dtype}, observed {gradient.dtype}",
                    taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                    stage=StageMarker.backward,
                )
            if _normalized_device(gradient.device) != expected_device:
                raise TrainingEvidenceError(
                    f"PLACEMENT_DEVIATION: gradient {parameter_name} is on {gradient.device}, "
                    f"expected {expected_device}",
                    taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                    stage=StageMarker.backward,
                )
            isfinite = getattr(torch_module, "isfinite", None)
            if callable(isfinite) and not bool(isfinite(gradient).all().item()):
                raise TrainingEvidenceError(
                    f"materialized gradient is non-finite for {parameter_name}",
                    taxonomy=FailureTaxonomy.NUMERICAL_FAILURE,
                    stage=StageMarker.backward,
                )
            tracker.observe(parameter_name)

        register_post_accumulate(_verify_gradient)
        trainable.append(name)
    if not trainable:
        raise TrainingEvidenceError(
            "the sealed adapter configuration produced no trainable parameters",
            taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
            stage=StageMarker.adapter_attached,
        )
    # ``tracker`` was constructed before iteration so hook closures share one stable object.  Bind
    # the final eligible inventory only after all hooks were registered successfully.
    tracker.eligible_names = tuple(sorted(trainable))
    tracker.eligible_parameter_ids = {
        name: id(parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    return tracker


def reassert_trainable_precision(
    model: Any,
    torch_module: Any,
    config: TrainRunConfig,
    tracker: GradientObservationTracker,
) -> tuple[str, ...]:
    """Restore the sealed master dtype after trainer construction without replacing hooks.

    TRL may recast QLoRA adapter parameters while constructing ``SFTTrainer``.  The sealed executor
    owns the effective precision policy, so it must restore the exact master dtype after all trainer
    initialization mutations and before the first backward pass.  Parameter identity is checked both
    before and after the recast so an upstream wrapper cannot transfer an old hook observation to new
    trainable state.
    """

    if config.execution_configuration_hash is None:
        return ()
    tracker.verify_model_inventory(model, stage=StageMarker.adapter_attached)
    if config.master_weight_dtype is None:
        raise TrainingEvidenceError(
            "sealed execution omitted the trainable master-weight dtype",
            taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
            stage=StageMarker.adapter_attached,
        )
    master_dtype = _torch_dtype(torch_module, config.master_weight_dtype)
    restored: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dtype != master_dtype:
            try:
                parameter.data = parameter.data.to(dtype=master_dtype)
            except Exception as exc:  # noqa: BLE001 - normalize framework tensor failures.
                raise TrainingEvidenceError(
                    f"could not restore sealed master-weight dtype for {name} after trainer "
                    "initialization",
                    taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                    stage=StageMarker.adapter_attached,
                ) from exc
            restored.append(name)
        if parameter.dtype != master_dtype:
            raise TrainingEvidenceError(
                f"could not restore sealed master-weight dtype for {name} after trainer "
                "initialization",
                taxonomy=FailureTaxonomy.GRADIENT_FAILURE,
                stage=StageMarker.adapter_attached,
            )
    tracker.verify_model_inventory(model, stage=StageMarker.adapter_attached)
    return tuple(sorted(restored))


def verify_eval_quantized_model_state(
    model: Any,
    torch_module: Any,
    config: TrainRunConfig,
    *,
    quantize: bool,
    linear4bit_type: type[Any] | None = None,
) -> None:
    """Observe post-adapter placement and quantized storage/dequantization dtype for a frozen eval model.

    Unlike verify_model_state_execution, this does not require trainable parameters
    (requires_grad=True), so an inference-only served reward model can still have its nf4
    storage type, dequantization dtype, and post-adapter placement verified against the seal."""

    if config.execution_configuration_hash is None:
        return
    expected_map = config.device_map or {}
    expected_device = _normalized_device(expected_map.get("", ""))
    offload_deviations = _offload_hook_deviations(model, {"": expected_device})
    if offload_deviations:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: post-adapter hidden offload or hook state: "
            + ", ".join(offload_deviations[:5])
        )
    misplaced = [
        name
        for name, parameter in model.named_parameters()
        if _normalized_device(parameter.device) != expected_device
    ]
    if misplaced:
        preview = ", ".join(misplaced[:5])
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: post-adapter parameters are outside {expected_device}: {preview}"
        )
    misplaced_buffers = [
        name for name, device in _buffer_devices(model) if device != expected_device
    ]
    if misplaced_buffers:
        preview = ", ".join(misplaced_buffers[:5])
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: post-adapter buffers are outside {expected_device}: {preview}"
        )
    if quantize and (config.quantization_mode or "nf4") == "int8":
        from bitsandbytes.nn import Linear8bitLt  # noqa: PLC0415

        if not any(isinstance(module, Linear8bitLt) for module in model.modules()):
            raise TrainerError("int8 execution loaded no Linear8bitLt modules")
    elif quantize:
        if linear4bit_type is None:
            from bitsandbytes.nn import Linear4bit as BnbLinear4bit  # noqa: PLC0415

            linear4bit_type = BnbLinear4bit
        linear4bit = find_linear4bit_modules(model, linear4bit_type)
        if not linear4bit:
            raise TrainerError("4-bit execution loaded no Linear4bit modules")
        quant_types = {
            getattr(
                getattr(getattr(module, "weight", None), "quant_state", None),
                "quant_type",
                None,
            )
            or getattr(getattr(module, "weight", None), "quant_type", None)
            for module in linear4bit
        }
        expected_quantization = config.quantization_mode or "nf4"
        if quant_types != {expected_quantization}:
            raise TrainerError(
                f"quantized storage deviation: observed {quant_types}, "
                f"expected {expected_quantization}"
            )
        compute_dtypes = {getattr(module, "compute_dtype", None) for module in linear4bit}
        if config.dequantization_dtype is None:
            raise TrainerError("sealed quantized execution omitted its dequantization dtype")
        expected_compute = _torch_dtype(torch_module, config.dequantization_dtype)
        if compute_dtypes != {expected_compute}:
            raise TrainerError(
                f"dequantization dtype deviation: observed {compute_dtypes}, "
                f"expected {expected_compute}"
            )


def verify_model_state_execution(
    model: Any,
    torch_module: Any,
    config: TrainRunConfig,
    *,
    quantize: bool,
    linear4bit_type: type[Any] | None = None,
) -> None:
    """Observe post-PEFT placement plus frozen/trainable storage and dequantization formats."""

    if config.execution_configuration_hash is None:
        return
    expected_map = config.device_map or {}
    expected_device = _normalized_device(expected_map.get("", ""))
    offload_deviations = _offload_hook_deviations(model, {"": expected_device})
    if offload_deviations:
        raise ExecutionPlacementDeviation(
            "PLACEMENT_DEVIATION: post-adapter hidden offload or hook state: "
            + ", ".join(offload_deviations[:5])
        )
    misplaced = [
        name
        for name, parameter in model.named_parameters()
        if _normalized_device(parameter.device) != expected_device
    ]
    if misplaced:
        preview = ", ".join(misplaced[:5])
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: post-adapter parameters are outside {expected_device}: {preview}"
        )
    misplaced_buffers = [
        name for name, device in _buffer_devices(model) if device != expected_device
    ]
    if misplaced_buffers:
        preview = ", ".join(misplaced_buffers[:5])
        raise ExecutionPlacementDeviation(
            f"PLACEMENT_DEVIATION: post-adapter buffers are outside {expected_device}: {preview}"
        )
    if config.master_weight_dtype is None:
        raise TrainerError("sealed execution omitted the trainable master-weight dtype")
    master_dtype = _torch_dtype(torch_module, config.master_weight_dtype)
    trainable_dtypes = {
        parameter.dtype for parameter in model.parameters() if parameter.requires_grad
    }
    if trainable_dtypes != {master_dtype}:
        raise TrainerError(
            f"trainable master-weight dtype deviation: observed {trainable_dtypes}, "
            f"expected {master_dtype}"
        )
    if quantize and (config.quantization_mode or "nf4") == "int8":
        # 8-bit (bitsandbytes LLM.int8()): verify the frozen base actually loaded as Linear8bitLt.
        from bitsandbytes.nn import Linear8bitLt  # noqa: PLC0415

        if not any(isinstance(module, Linear8bitLt) for module in model.modules()):
            raise TrainerError("int8 execution loaded no Linear8bitLt modules")
    elif quantize:
        if linear4bit_type is None:
            from bitsandbytes.nn import Linear4bit as BnbLinear4bit  # noqa: PLC0415

            linear4bit_type = BnbLinear4bit
        linear4bit = find_linear4bit_modules(model, linear4bit_type)
        if not linear4bit:
            raise TrainerError("4-bit execution loaded no Linear4bit modules")
        quant_types = {
            getattr(
                getattr(getattr(module, "weight", None), "quant_state", None),
                "quant_type",
                None,
            )
            or getattr(getattr(module, "weight", None), "quant_type", None)
            for module in linear4bit
        }
        expected_quantization = config.quantization_mode or "nf4"
        if quant_types != {expected_quantization}:
            raise TrainerError(
                f"quantized storage deviation: observed {quant_types}, "
                f"expected {expected_quantization}"
            )
        compute_dtypes = {getattr(module, "compute_dtype", None) for module in linear4bit}
        if config.dequantization_dtype is None:
            raise TrainerError("sealed quantized execution omitted its dequantization dtype")
        expected_compute = _torch_dtype(torch_module, config.dequantization_dtype)
        if compute_dtypes != {expected_compute}:
            raise TrainerError(
                f"dequantization dtype deviation: observed {compute_dtypes}, "
                f"expected {expected_compute}"
            )
    else:
        if config.weight_storage_dtype is None:
            raise TrainerError("sealed unquantized execution omitted its weight-storage dtype")
        expected_storage = _torch_dtype(torch_module, config.weight_storage_dtype)
        frozen_dtypes = {
            parameter.dtype
            for parameter in model.parameters()
            if not parameter.requires_grad and parameter.is_floating_point()
        }
        if frozen_dtypes != {expected_storage}:
            raise TrainerError(
                f"base weight-storage dtype deviation: observed {frozen_dtypes}, "
                f"expected {expected_storage}"
            )


def verify_optimizer_state_precision(
    optimizer: Any,
    torch_module: Any,
    config: TrainRunConfig,
) -> None:
    """Verify materialized optimizer tensors against the sealed primary/auxiliary formats."""

    if config.execution_configuration_hash is None:
        return
    auxiliary = _torch_dtype(torch_module, config.optimizer_auxiliary_dtype)
    if config.optimizer_state_dtype == "int8":
        allowed = {torch_module.int8, torch_module.uint8, auxiliary}
    else:
        allowed = {_torch_dtype(torch_module, config.optimizer_state_dtype), auxiliary}
    expected_device = _normalized_device((config.device_map or {}).get("", ""))

    def _safe_state_name(value: object) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "?", str(value))[:80] or "?"

    def _materialized_values(
        value: Any,
        *,
        path: str,
        seen: set[int],
    ) -> list[tuple[str, Any]]:
        if hasattr(value, "dtype") or hasattr(value, "device"):
            return [(path, value)]
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in seen:
                return []
            seen.add(identity)
            found: list[tuple[str, Any]] = []
            for key, nested in value.items():
                found.extend(
                    _materialized_values(
                        nested,
                        path=f"{path}.{_safe_state_name(key)}",
                        seen=seen,
                    )
                )
            return found
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            identity = id(value)
            if identity in seen:
                return []
            seen.add(identity)
            found = []
            for index, nested in enumerate(value):
                found.extend(
                    _materialized_values(
                        nested,
                        path=f"{path}[{index}]",
                        seen=seen,
                    )
                )
            return found
        return []

    for parameter_state in optimizer.state.values():
        for name, value in _materialized_values(
            parameter_state,
            path="optimizer_state",
            seen=set(),
        ):
            if hasattr(value, "dtype") and value.dtype not in allowed:
                raise TrainingEvidenceError(
                    f"optimizer-state dtype deviation for {name}: "
                    f"expected one of {allowed}, observed {value.dtype}",
                    taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                    stage=StageMarker.optimizer_step,
                )
            if hasattr(value, "device"):
                observed_device = _normalized_device(value.device)
                # AdamW keeps its per-parameter ``step`` as a 0-dim scalar counter that, on the
                # default non-fused/non-capturable path, torch deliberately places on CPU even when
                # the parameters live on CUDA (torch.optim.adam._init_group: torch.tensor(0.0) with
                # no device). That bookkeeping counter is not numeric optimizer state, so it may sit
                # on the expected device OR on CPU. The real moment tensors (exp_avg/exp_avg_sq) are
                # never scalar, so a CPU-offloaded moment tensor is still rejected below.
                # torch.Size([]) (a 0-dim tensor's shape) compares equal to the empty tuple; a
                # missing or non-empty shape is treated as a real state tensor that must stay on the
                # expected device.
                is_scalar_counter = getattr(value, "shape", None) == ()
                # A paged optimizer (bitsandbytes paged_adamw_8bit) DELIBERATELY keeps its moment state
                # in host-paged CUDA-managed memory that reports as CPU - that offload IS the point: it
                # frees resident VRAM, the lever that lets long-sequence QLoRA fit (measured: it moved 7B
                # r16 seq-4096 past the optimizer-step memory wall). For a paged optimizer, CPU-resident
                # state is expected, not a deviation; the non-paged path still pins moments to the device.
                paged_optimizer = "paged" in (config.optim or "")
                permitted = (
                    {expected_device, "cpu"}
                    if (is_scalar_counter or paged_optimizer)
                    else {expected_device}
                )
                if observed_device not in permitted:
                    raise TrainingEvidenceError(
                        f"PLACEMENT_DEVIATION: optimizer state {name} is on {value.device}, "
                        f"expected {expected_device}",
                        taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                        stage=StageMarker.optimizer_step,
                    )


def verify_completed_step_count(config: TrainRunConfig, steps: int) -> None:
    """Refuse a completed sealed artifact when the trainer exceeded or missed ``max_steps``."""

    if (
        config.execution_configuration_hash is not None
        and config.max_steps is not None
        and steps != config.max_steps
    ):
        raise TrainingEvidenceError(
            "sealed max_steps execution deviation: "
            f"expected {config.max_steps}, observed {steps}",
            taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
            stage=StageMarker.optimizer_step,
        )


class TrainingExecutionTracker:
    """Collect and reconcile optimizer, loss, gradient, and update evidence for one sealed run."""

    def __init__(
        self,
        *,
        config: TrainRunConfig,
        torch_module: Any,
        gradients: GradientObservationTracker,
        progress_callback: ProgressCallback | None,
        stage_callback: StageCallback | None,
    ) -> None:
        self.config = config
        self.torch_module = torch_module
        self.gradients = gradients
        self.progress_callback = progress_callback
        self.stage_callback = stage_callback
        self.optimizer: Any | None = None
        self.optimizer_parameter_ids: tuple[int, ...] = ()
        self.completed_steps: list[int] = []
        self.losses: dict[int, float] = {}
        # A resumed run's HF global_step continues from the restored checkpoint, so its per-step evidence
        # covers [resumed_from+1 .. schedule], NOT [1 .. schedule]. run_training sets this to the
        # resumed-from optimizer step so finalize expects the right (post-resume) contiguous range.
        self.resumed_from_step: int = 0

    def _bound_optimizer_parameter_ids(
        self,
        optimizer: Any,
        *,
        stage: StageMarker,
    ) -> tuple[int, ...]:
        param_groups = getattr(optimizer, "param_groups", None)
        if (
            not isinstance(param_groups, Sequence)
            or isinstance(param_groups, (str, bytes, bytearray))
            or not param_groups
            or not all(isinstance(group, Mapping) for group in param_groups)
        ):
            raise TrainingEvidenceError(
                "optimizer does not expose materialized parameter groups",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=stage,
            )
        parameters: list[Any] = []
        for group in param_groups:
            group_parameters = group.get("params")
            if not isinstance(group_parameters, Sequence) or isinstance(
                group_parameters, (str, bytes, bytearray)
            ):
                raise TrainingEvidenceError(
                    "optimizer parameter groups are not materialized sequences",
                    taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                    stage=stage,
                )
            parameters.extend(group_parameters)
        observed_ids = [id(parameter) for parameter in parameters]
        eligible_ids = sorted(self.gradients.eligible_parameter_ids.values())
        if (
            not eligible_ids
            or len(observed_ids) != len(set(observed_ids))
            or sorted(observed_ids) != eligible_ids
        ):
            raise TrainingEvidenceError(
                "optimizer parameters do not exactly match the complete trainable adapter inventory",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=stage,
                remediation="preserve the failed run and inspect Trainer optimizer construction",
            )
        return tuple(eligible_ids)

    def on_train_begin(self, optimizer: Any) -> None:
        if self.optimizer is not None:
            raise TrainingEvidenceError(
                "optimizer creation was reported more than once",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_created,
            )
        if (
            optimizer is None
            or not callable(getattr(optimizer, "step", None))
            or not callable(getattr(optimizer, "zero_grad", None))
        ):
            raise TrainingEvidenceError(
                "on_train_begin did not expose a real optimizer with materialized parameter groups",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_created,
                remediation="preserve the failed run and inspect Trainer optimizer construction",
            )
        optimizer_parameter_ids = self._bound_optimizer_parameter_ids(
            optimizer,
            stage=StageMarker.optimizer_created,
        )
        self.optimizer = optimizer
        self.optimizer_parameter_ids = optimizer_parameter_ids
        if self.stage_callback is not None:
            self.stage_callback(
                "optimizer_created",
                "observed the real optimizer at on_train_begin",
            )

    def on_step_end(self, step: int, optimizer: Any) -> None:
        if self.optimizer is None or optimizer is not self.optimizer:
            raise TrainingEvidenceError(
                "optimizer identity was absent or changed at optimizer-step completion",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
        if self._bound_optimizer_parameter_ids(
            optimizer,
            stage=StageMarker.optimizer_step,
        ) != self.optimizer_parameter_ids:
            raise TrainingEvidenceError(
                "optimizer parameter identity changed after creation",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
        # A resumed run's HF global_step continues from the restored checkpoint, so the FIRST observed
        # step is resumed_from+1 (0 for a fresh run), and each subsequent step is contiguous from there.
        expected = self.resumed_from_step + len(self.completed_steps) + 1
        if step != expected:
            raise TrainingEvidenceError(
                f"optimizer-step sequence deviation: expected {expected}, observed {step}",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
        verify_optimizer_state_precision(optimizer, self.torch_module, self.config)
        self.completed_steps.append(step)

    def on_log(self, step: int, total: int, logs: Mapping[str, Any] | None) -> None:
        if not logs or "loss" not in logs:
            return
        if step not in self.completed_steps:
            raise TrainingEvidenceError(
                f"loss record for optimizer step {step} arrived before that step completed",
                taxonomy=FailureTaxonomy.LOSS_EVIDENCE_FAILURE,
                stage=StageMarker.loss,
            )
        if step in self.losses:
            raise TrainingEvidenceError(
                f"duplicate loss record for optimizer step {step}",
                taxonomy=FailureTaxonomy.LOSS_EVIDENCE_FAILURE,
                stage=StageMarker.loss,
            )
        raw_loss = logs["loss"]
        if isinstance(raw_loss, bool) or not isinstance(raw_loss, Real):
            raise TrainingEvidenceError(
                f"loss record for optimizer step {step} is not numeric",
                taxonomy=FailureTaxonomy.LOSS_EVIDENCE_FAILURE,
                stage=StageMarker.loss,
            )
        loss = float(raw_loss)
        if not math.isfinite(loss):
            raise TrainingEvidenceError(
                f"loss record for optimizer step {step} is non-finite",
                taxonomy=FailureTaxonomy.NUMERICAL_FAILURE,
                stage=StageMarker.loss,
                remediation="preserve the failed run and inspect the batch, precision, and learning rate",
            )
        self.losses[step] = loss
        if self.progress_callback is not None:
            self.progress_callback(step, total, loss)

    def finalize(
        self,
        *,
        steps: int,
        before: TrainableStateSnapshot,
        before_export: AdapterExportStateSnapshot,
        after_export: AdapterExportStateSnapshot,
        adapter_config_semantic_sha256: str,
        model: Any,
    ) -> TrainingExecutionEvidence:
        verify_completed_step_count(self.config, steps)
        if self.optimizer is None:
            raise TrainingEvidenceError(
                "training completed without real optimizer-creation evidence",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_created,
            )
        expected = list(range(self.resumed_from_step + 1, steps + 1))
        if self.completed_steps != expected:
            raise TrainingEvidenceError(
                "completed optimizer-step evidence does not match trainer global_step",
                taxonomy=FailureTaxonomy.OPTIMIZER_FAILURE,
                stage=StageMarker.optimizer_step,
            )
        if sorted(self.losses) != expected:
            raise TrainingEvidenceError(
                "training did not emit exactly one finite loss for every completed optimizer step",
                taxonomy=FailureTaxonomy.LOSS_EVIDENCE_FAILURE,
                stage=StageMarker.loss,
                remediation=(
                    "keep logging_strategy=steps, logging_steps=1, and "
                    "logging_nan_inf_filter=false"
                ),
            )
        # Bind the after-state bytes to the same parameter objects that owned the registered
        # post-accumulation hooks. A framework must not be able to replace a parameter during
        # ``train()`` and reuse an old gradient observation under the replacement's name.
        self.gradients.verify_model_inventory(model, stage=StageMarker.optimizer_step)
        after = capture_trainable_state(
            model,
            self.torch_module,
            stage=StageMarker.optimizer_step,
        )
        return TrainingExecutionEvidence(
            trainable_state=compare_trainable_states(before, after),
            adapter_export_state=compare_adapter_export_states(
                before_export,
                after_export,
                adapter_config_semantic_sha256=adapter_config_semantic_sha256,
            ),
            gradient_coverage=self.gradients.evidence(),
            optimizer_created=True,
            completed_optimizer_steps=steps,
            resumed_from_optimizer_step=self.resumed_from_step,
            step_losses=[
                OptimizerStepLossEvidence(optimizer_step=step, loss=self.losses[step])
                for step in expected
            ],
        )


def unrenderable_row_refusal(
    total_rows: int, rendered_count: int, *, dataset_format: str
) -> str | None:
    """Fail-closed message when rows rendered to nothing and would be silently dropped, or None when
    every row rendered. Dropping unrenderable rows is a silent partial-truncation of the training
    target: the run would train on ``rendered_count`` rows while provenance seals ``total_rows``.
    #565 - surface/refuse the drop; never train on a silent subset."""
    dropped = total_rows - rendered_count
    if dropped <= 0:
        return None
    return (
        f"REFUSED: {dropped} of {total_rows} row(s) produced no renderable text for dataset_format "
        f"'{dataset_format}' and would be silently dropped; the run would train on {rendered_count} "
        f"row(s) while provenance seals {total_rows}. Fix the rows or seal truncation_policy 'allow' "
        f"to opt into a lossy subset."
    )


def format_example_text(row: dict, dataset_format: str, tokenizer: Any | None = None) -> str:
    """Format one dataset row into a single training-text string.

    ``chat`` uses the model's chat template when a tokenizer is supplied (the correct format for a
    chat model), else a simple ``role: content`` join. ``instruction`` uses an Alpaca-style template.
    ``trace`` renders a reasoning trace (prompt + ``<think>reasoning</think>`` + answer — see
    ``training.traces``). Returns "" for an empty/unusable row (the caller drops it)."""
    if dataset_format == "trace":
        from corpus_studio.training.traces import format_trace, trace_from_row  # noqa: PLC0415

        return format_trace(trace_from_row(row), tokenizer=tokenizer)
    if dataset_format == "chat":
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            return ""
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                return str(tokenizer.apply_chat_template(messages, tokenize=False))
            except Exception as exc:  # noqa: BLE001 - normalize third-party template exceptions.
                raise TrainerError(f"the tokenizer chat template failed: {exc}") from exc
        return "\n".join(
            f"{m.get('role', '')}: {m.get('content', '')}" for m in messages if isinstance(m, dict)
        )

    instruction = str(row.get("instruction", "")).strip()
    extra_input = str(row.get("input", "")).strip()
    output = str(row.get("output", "")).strip()
    if not instruction and not output:
        return ""
    prompt = instruction + (f"\n\n{extra_input}" if extra_input else "")
    return f"### Instruction:\n{prompt}\n\n### Response:\n{output}"


def format_preference_pair(row: dict, tokenizer: Any | None = None) -> dict[str, str]:
    """Render one preference row (the ``chosen_rejected`` schema: ``prompt`` / ``chosen`` / ``rejected``)
    into the three strings the DPO worker scores - the preference analog of :func:`format_example_text`,
    which renders the SFT ``instruction`` / ``messages`` / trace shapes and cannot format a preference pair.

    The prompt is wrapped with the model's chat template as a single user turn WITH a generation prompt
    (when a tokenizer is supplied), so ``chosen`` / ``rejected`` are the assistant completions the policy is
    trained to prefer / disprefer; without a tokenizer it falls back to the raw prompt. Returns
    ``{"prompt", "chosen", "rejected"}`` and fails closed on a row missing a required field (a downstream
    empty branch would NaN the length-normalized log-prob - see :func:`refuse_degenerate_preference_pairs`)."""
    prompt = str(row.get("prompt", "")).strip()
    chosen = str(row.get("chosen", "")).strip()
    rejected = str(row.get("rejected", "")).strip()
    if not prompt or not chosen or not rejected:
        raise TrainerError(
            "a preference row requires non-empty 'prompt', 'chosen', and 'rejected' fields"
        )
    # Wrap the prompt with the model's chat template ONLY when the tokenizer actually defines one. The
    # apply_chat_template METHOD always exists on a fast tokenizer, so the real signal is a non-empty
    # chat_template. A base model whose tokenizer has none (e.g. a from-scratch pretrain output fed through
    # SFT) legitimately gets the RAW prompt - the chat template is an instruction/chat-model convenience,
    # not a DPO requirement - instead of crashing on "chat_template is not set".
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            prompt = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception as exc:  # noqa: BLE001 - normalize third-party template exceptions.
            raise TrainerError(f"the tokenizer chat template failed: {exc}") from exc
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def format_rollout_prompt(row: dict, tokenizer: Any | None = None) -> str:
    """Render one on-policy RL prompt row (the ``chat`` schema: a ``messages`` list) into the prompt string
    the policy generates a completion from - the on-policy analog of :func:`format_preference_pair`. Applies
    the model's chat template WITH a generation prompt (``add_generation_prompt=True``), so the model
    continues as the assistant. The sealed formatter identity
    (``execution_config.rollout_formatter_identity``) hashes THIS function's source, so the rollout worker
    must call it for the run to be reproducible from its seal. Fails closed on a row missing a non-empty
    ``messages`` list or a tokenizer without a chat template (on-policy RL prompts require one)."""
    messages = row.get("messages")
    if not messages:
        raise TrainerError("each rollout prompt row requires a non-empty 'messages' list")
    if tokenizer is None or not getattr(tokenizer, "chat_template", None):
        raise TrainerError(
            "formatting an on-policy RL prompt requires a tokenizer with a chat template"
        )
    try:
        return str(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    except Exception as exc:  # noqa: BLE001 - normalize third-party template exceptions.
        raise TrainerError(f"the tokenizer chat template failed: {exc}") from exc


def build_lora_kwargs(config: TrainRunConfig) -> dict[str, Any]:
    """peft ``LoraConfig`` kwargs. ``target_modules='all-linear'`` targets every linear layer, so it
    works across architectures (tiny Llama toy → real Qwen) without a per-model module list."""
    return {
        "r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "bias": config.lora_bias,
        "task_type": config.adapter_task_type,
        "target_modules": (
            config.lora_target_modules[0]
            if config.lora_target_modules == ["all-linear"]
            else config.lora_target_modules
        ),
    }


def expected_saved_adapter_config_sha256(model: Any, config: TrainRunConfig) -> str:
    """Bind the complete in-memory PEFT config as save_pretrained will serialize it."""

    configs = getattr(model, "peft_config", None)
    if not isinstance(configs, Mapping) or len(configs) != 1:
        raise TrainingEvidenceError(
            "the sealed run requires exactly one materialized PEFT adapter config",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    peft_config = next(iter(configs.values()))
    to_dict = getattr(peft_config, "to_dict", None)
    if not callable(to_dict):
        raise TrainingEvidenceError(
            "the materialized PEFT adapter config is not serializable",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        )
    try:
        payload = dict(to_dict())
    except Exception as exc:  # noqa: BLE001 - normalize PEFT serialization drift.
        raise TrainingEvidenceError(
            f"the PEFT adapter config could not be captured: {exc}",
            taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
            stage=StageMarker.export,
        ) from exc
    payload["inference_mode"] = True
    if payload.get("base_model_name_or_path") is None:
        payload["base_model_name_or_path"] = config.base_model
    from corpus_studio.platform.artifacts import (  # noqa: PLC0415
        canonical_adapter_config_sha256,
    )

    return canonical_adapter_config_sha256(payload)


def build_training_kwargs(config: TrainRunConfig) -> dict[str, Any]:
    """TRL ``SFTConfig`` kwargs from the run config. The SFTConfig is ALWAYS HF-checkpoint-free
    (``save_strategy="no"``): exact-lineage intermediate checkpointing is owned by the
    CheckpointCoordinator in ``run_training``, never HF's own saver, so the two never double-write."""
    kwargs: dict[str, Any] = {
        "output_dir": config.output_dir,
        "per_device_train_batch_size": config.micro_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
        "data_seed": config.data_seed,
        "weight_decay": config.weight_decay,
        "adam_beta1": config.adam_beta1,
        "adam_beta2": config.adam_beta2,
        "adam_epsilon": config.adam_epsilon,
        "max_grad_norm": config.max_grad_norm,
        "lr_scheduler_type": config.lr_scheduler,
        "warmup_ratio": config.warmup_ratio,
        "logging_strategy": config.logging_strategy,
        "logging_steps": config.logging_steps,
        "logging_nan_inf_filter": config.logging_nan_inf_filter,
        "save_strategy": "no",  # HF-checkpoint-free; the CheckpointCoordinator owns exact-lineage writing.
        "report_to": config.report_to,
        "dataset_text_field": config.dataset_text_field,
        "disable_tqdm": config.disable_tqdm,
        "packing": config.packing,
        "gradient_checkpointing": config.gradient_checkpointing,
    }
    sequence_field = (
        config.sequence_length_field
        if config.sequence_length_field != "auto"
        else "max_seq_length"
    )
    kwargs[sequence_field] = config.sequence_len
    if config.max_steps is not None:
        kwargs["max_steps"] = config.max_steps
    else:
        kwargs["num_train_epochs"] = config.num_train_epochs or 1
    if config.cpu_toy:
        # Force CPU + no half precision so the toy runs on a machine with no GPU. The paged optimizer
        # (bitsandbytes) and Liger (Triton) are CUDA-only, so the toy path never uses them — it would
        # crash on a GPU-less machine, defeating the point of the smoke test.
        kwargs["use_cpu"] = True
        kwargs["bf16"] = False
        kwargs["fp16"] = False
        kwargs["optim"] = "adamw_torch"
    else:
        kwargs["optim"] = config.optim
        kwargs["bf16"] = config.forward_compute_dtype in {"bf16", "mixed_bf16"}
        kwargs["fp16"] = config.forward_compute_dtype in {"fp16", "mixed_fp16"}
        if config.use_liger:
            kwargs["use_liger_kernel"] = True
    return kwargs


class TruncationReport(BaseModel):
    """How badly a ``sequence_len`` truncates a dataset — the guardrail against silently training on
    cut-off examples (a real WBG bug: seq_len 1536 truncated 100% of ~2.2k-token examples, cutting the
    end of every assistant/output and teaching the model to emit incomplete JSON)."""

    n_examples: int
    n_truncated: int
    pct_truncated: float
    seq_len: int
    max_tokens: int
    median_tokens: int
    # the smallest sequence_len that would truncate NOTHING (== the longest example)
    seq_len_for_zero_truncation: int

    @property
    def truncates(self) -> bool:
        return self.n_truncated > 0


def analyze_truncation(token_lengths: list[int], seq_len: int) -> TruncationReport:
    """PURE + unit-tested. Given tokenized example lengths + the training ``seq_len``, report how many
    are truncated (their tails — including the model's output — cut off) and the seq_len that keeps
    them whole."""
    lengths = sorted(token_lengths)
    n = len(lengths)
    n_trunc = sum(1 for x in lengths if x > seq_len)
    return TruncationReport(
        n_examples=n,
        n_truncated=n_trunc,
        pct_truncated=(100.0 * n_trunc / n) if n else 0.0,
        seq_len=seq_len,
        max_tokens=lengths[-1] if lengths else 0,
        median_tokens=lengths[n // 2] if lengths else 0,
        seq_len_for_zero_truncation=lengths[-1] if lengths else seq_len,
    )


def truncation_warning(report: TruncationReport) -> str | None:
    """The operator-facing warning for a truncating ``seq_len`` - or None when nothing is cut."""
    if not report.truncates:
        return None
    return (
        f"[WARNING] TRUNCATION: {report.n_truncated}/{report.n_examples} examples "
        f"({report.pct_truncated:.0f}%) exceed sequence_len={report.seq_len} and will be CUT - the end "
        f"of each (including the assistant/output) is lost, so the model learns incomplete outputs. "
        f"Longest example is {report.max_tokens} tokens; raise sequence_len to "
        f">= {report.seq_len_for_zero_truncation} to keep every example whole (costs more VRAM), or "
        "shorten/split the data."
    )


class ExampleTokenSpan(BaseModel):
    """One example's token accounting for the coverage ledger, produced by the tokenizer/formatter that
    owns the loss mask. ``dropped_supervised_tokens`` is the count of loss-bearing (supervised) tokens
    that fall PAST ``seq_len`` for this example - the caller computes it from the actual mask because
    only it knows where the supervised span sits (typically the assistant/output tail, exactly what a
    right-truncation cuts)."""

    total_tokens: int = Field(ge=0)
    supervised_tokens: int = Field(ge=0)
    dropped_supervised_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def _bounds(self) -> ExampleTokenSpan:
        if self.supervised_tokens > self.total_tokens:
            raise ValueError("supervised_tokens cannot exceed total_tokens")
        if self.dropped_supervised_tokens > self.supervised_tokens:
            raise ValueError("dropped_supervised_tokens cannot exceed supervised_tokens")
        return self


class TokenCoverageLedger(BaseModel):
    """TOKEN-level coverage of a dataset at a given ``seq_len`` - the honest answer to "was the whole
    dataset processed as intended?" beyond the example-level :class:`TruncationReport`. The
    load-bearing metric is ``supervised_coverage_pct``: dropping *any* supervised token means the model
    is trained on a severed completion (a silent-loss bug wearing a no-truncation badge)."""

    n_examples: int = Field(ge=0)
    seq_len: int = Field(ge=1)
    input_tokens_total: int = Field(ge=0)
    retained_tokens: int = Field(ge=0)
    dropped_tokens: int = Field(ge=0)
    coverage_pct: float
    supervised_tokens_total: int = Field(ge=0)
    supervised_retained: int = Field(ge=0)
    supervised_dropped: int = Field(ge=0)
    supervised_coverage_pct: float
    # examples where at least one SUPERVISED token was dropped - the completion was severed from its
    # prompt. This is the count that must be zero for a clean full run.
    boundary_severances: int = Field(ge=0)

    @property
    def is_lossless(self) -> bool:
        """No token dropped at all - the dataset is fully covered at this seq_len."""
        return self.dropped_tokens == 0

    @property
    def supervision_intact(self) -> bool:
        """No SUPERVISED token dropped - every completion is trained whole even if some prompt context
        was cut. The weaker-but-often-acceptable bar; ``is_lossless`` is the strong bar."""
        return self.supervised_dropped == 0


def compute_token_coverage(spans: list[ExampleTokenSpan], seq_len: int) -> TokenCoverageLedger:
    """PURE + torch-free. Aggregate per-example token spans into a coverage ledger at ``seq_len``.
    Total dropped tokens are derived here (``max(0, total - seq_len)`` per example); supervised drops
    come from the caller's mask (``ExampleTokenSpan.dropped_supervised_tokens``)."""
    n = len(spans)
    input_total = sum(s.total_tokens for s in spans)
    retained = sum(min(s.total_tokens, seq_len) for s in spans)
    dropped = input_total - retained
    supervised_total = sum(s.supervised_tokens for s in spans)
    supervised_dropped = sum(s.dropped_supervised_tokens for s in spans)
    severances = sum(1 for s in spans if s.dropped_supervised_tokens > 0)
    return TokenCoverageLedger(
        n_examples=n,
        seq_len=seq_len,
        input_tokens_total=input_total,
        retained_tokens=retained,
        dropped_tokens=dropped,
        coverage_pct=(100.0 * retained / input_total) if input_total else 100.0,
        supervised_tokens_total=supervised_total,
        supervised_retained=supervised_total - supervised_dropped,
        supervised_dropped=supervised_dropped,
        supervised_coverage_pct=(
            (100.0 * (supervised_total - supervised_dropped) / supervised_total)
            if supervised_total
            else 100.0
        ),
        boundary_severances=severances,
    )


def token_coverage_refusal(ledger: TokenCoverageLedger) -> str | None:
    """Fail-closed gate for the no-silent-truncation invariant: refuse a run that would drop SUPERVISED
    tokens (train on severed completions). Returns the operator-facing refusal, or None when supervision
    is intact. Dropping only non-supervised prompt context is a warning, not a refusal - callers decide."""
    if ledger.supervision_intact:
        return None
    return (
        f"REFUSED: {ledger.supervised_dropped} supervised (loss-bearing) token(s) across "
        f"{ledger.boundary_severances} example(s) fall past sequence_len={ledger.seq_len} and would be "
        f"CUT - the model would train on completions severed from their prompts "
        f"(supervised coverage {ledger.supervised_coverage_pct:.2f}%). Split those records (structure-"
        f"aware chunking), raise sequence_len, or explicitly opt into a lossy policy - never a silent cut."
    )


class PreferencePairTokens(BaseModel):
    """One preference pair's token accounting for the DPO no-silent-truncation guard: the shared prompt
    plus each response's (loss-bearing) length. DPO trains TWO sequences per pair - prompt+chosen and
    prompt+rejected - and compares their log-probs, so the response tail on BOTH sides must survive: a
    truncated response on either branch corrupts the preference comparison exactly as a severed SFT
    completion corrupts supervised learning."""

    prompt_tokens: int = Field(ge=0)
    chosen_response_tokens: int = Field(ge=0)
    rejected_response_tokens: int = Field(ge=0)


def preference_pair_spans(
    pairs: list[PreferencePairTokens], seq_len: int
) -> list[ExampleTokenSpan]:
    """PURE + torch-free. Expand preference pairs into per-branch token spans (chosen + rejected) for the
    SHARED token-coverage ledger, so DPO reuses the exact SFT no-silent-truncation authority. Each
    branch's supervised span is its response; a right-truncation at ``seq_len`` cuts the response tail
    first, so dropped supervised tokens = the response tokens past ``seq_len`` (all of them once the
    prompt alone exceeds ``seq_len``)."""
    spans: list[ExampleTokenSpan] = []
    for pair in pairs:
        for response in (pair.chosen_response_tokens, pair.rejected_response_tokens):
            total = pair.prompt_tokens + response
            dropped = min(response, max(0, total - seq_len))
            spans.append(
                ExampleTokenSpan(
                    total_tokens=total,
                    supervised_tokens=response,
                    dropped_supervised_tokens=dropped,
                )
            )
    return spans


def analyze_preference_truncation(
    pairs: list[PreferencePairTokens], seq_len: int
) -> TokenCoverageLedger:
    """The no-silent-truncation guard extended to preference PAIRS: a pair is safe only if BOTH its
    branches fit, since DPO needs the full response on each side to compare them. Returns the shared
    :class:`TokenCoverageLedger`; feed it to :func:`token_coverage_refusal` to fail closed."""
    return compute_token_coverage(preference_pair_spans(pairs, seq_len), seq_len)


def sequence_chunked_logprob(
    hidden: Any,
    labels: Any,
    lm_head_weight: Any,
    *,
    chunk_size: int = 512,
    average_log_prob: bool = True,
) -> Any:
    """The memory key that lets 4B DPO reach seq 4096 on a 12GB card where trl and off-the-shelf liger
    cap at ~seq 1024: sum a sequence's response log-probs in SEQUENCE sub-chunks, each wrapped in
    gradient checkpointing, so only ``[chunk_size x vocab]`` logits (~300MB) are ever materialized -
    never the full ``[seq x vocab]`` (~2.4GB, and x4 for chosen/rejected x policy/reference). This is
    the DPO analog of liger's fused-linear-CE sequence chunking, which liger ships only for SFT.

    ``hidden`` is one sequence's ``[seq, hidden]`` states (before the LM head); ``labels`` is ``[seq]``
    with prompt/pad positions == -100 so only the response tail is scored. This is a POSITION-ALIGNED
    primitive: it scores ``labels[i]`` from ``hidden[i]`` and does NOT apply the causal next-token shift.
    For the standard DPO response log-prob use :func:`preference_response_logprob`, which applies the shift
    (``hidden[i]`` -> ``labels[i+1]``) once; scoring ``labels[i]`` from ``hidden[i]`` directly would leak
    each target into its own hidden state. ``average_log_prob`` returns the per-token mean (length-
    normalized, the production default so the margin does not scale with response length); otherwise the
    sum. Exploratory (uncommitted scratchpad) prototype measured ~9.99 GiB for 4B QLoRA DPO at seq 4096 -
    not a sealed/recorded result."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    def _chunk(h: Any, lab: Any, weight: Any) -> Any:
        # Align to the head's device: under a device_map the final block and the output head can sit on
        # different devices, so a raw h @ weight would fail. Score there, return to the accumulator device.
        logp = F.log_softmax((h.to(weight.device) @ weight.t()).float(), dim=-1)
        lab = lab.to(weight.device)
        token_logp = logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (token_logp * (lab != -100)).sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.size(0), chunk_size):
        total = total + checkpoint(
            _chunk, hidden[start : start + chunk_size], labels[start : start + chunk_size],
            lm_head_weight, use_reentrant=False,
        ).to(total.device)
    if average_log_prob:
        return total / (labels != -100).sum().clamp(min=1).float()
    return total


def preference_response_logprob(
    hidden: Any,
    labels: Any,
    lm_head_weight: Any,
    *,
    chunk_size: int = 512,
    average_log_prob: bool = True,
) -> Any:
    """The SEALED DPO response log-prob - the one place the next-token scoring semantics live, so policy
    and reference, training and held-out eval, all score identically.

    A causal model's ``hidden[i]`` predicts token ``i+1``, so the standard log-prob of a response is
    ``sum_t log P(x_t | x_<t) = sum_t logp(hidden[t-1])[x_t]`` - i.e. score ``labels[i+1]`` from
    ``hidden[i]``. This applies that shift ONCE (matching HF/TRL ``get_batch_logps``: ``logits[:-1]`` vs
    ``labels[1:]``) and delegates the summation to the memory-bounded :func:`sequence_chunked_logprob`.
    Without the shift each token would be scored from a hidden state that has already ingested it - a
    target leak that trains DPO on a misaligned objective. Centralizing the shift removes that easily
    forgotten slice from every call site."""
    return sequence_chunked_logprob(
        hidden[:-1], labels[1:], lm_head_weight,
        chunk_size=chunk_size, average_log_prob=average_log_prob,
    )


def dpo_preference_loss(
    policy_chosen_logp: Any,
    policy_rejected_logp: Any,
    ref_chosen_logp: Any,
    ref_rejected_logp: Any,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[Any, Any]:
    """The DPO sigmoid loss and the implicit reward margin from the four (chunked) response log-probs.
    The reference log-probs are constants (computed once with the PEFT adapter disabled, under no_grad).
    At a zero margin and ``label_smoothing == 0`` the loss is exactly ``-log sigmoid(0) == log 2``; it
    decreases as the policy learns to prefer chosen over rejected (the margin rises). ``loss_type='sigmoid'``
    is the canonical DPO. ``label_smoothing`` (cDPO) assumes the preference label is flipped with that
    probability, so a sealed non-zero value is HONORED here rather than silently dropped:
    ``-(1-e)*logsig(beta*m) - e*logsig(-beta*m)``."""
    import torch.nn.functional as F  # noqa: PLC0415

    reward_margin = (policy_chosen_logp - ref_chosen_logp) - (policy_rejected_logp - ref_rejected_logp)
    loss = (
        -F.logsigmoid(beta * reward_margin) * (1.0 - label_smoothing)
        - F.logsigmoid(-beta * reward_margin) * label_smoothing
    )
    return loss, reward_margin


def refuse_preference_truncation(
    pairs: list[PreferencePairTokens], seq_len: int, *, truncation_allowed: bool
) -> TokenCoverageLedger:
    """Fail-closed preflight for the DPO worker (PURE + torch-free): refuse a preference run that would
    silently truncate EITHER branch of any pair - training on a response severed from its prompt, exactly
    the degeneracy that produces NaN log-probs - unless a lossy policy was explicitly sealed. Returns the
    ledger either way. Mirrors the SFT worker's refuse-don't-truncate contract, extended to pairs."""
    ledger = analyze_preference_truncation(pairs, seq_len)
    refusal = token_coverage_refusal(ledger)
    if refusal is not None and not truncation_allowed:
        raise TrainerError(refusal.removeprefix("REFUSED: "))
    return ledger


class PreferencePairIntegrityIssue(BaseModel):
    """One structural defect in a preference set, surfaced by the DPO integrity preflight."""

    index: int = Field(ge=0)
    kind: str
    detail: str


_FATAL_PAIR_ISSUES = frozenset({"empty_prompt", "empty_chosen", "empty_rejected", "identical"})


def preference_pair_integrity_issues(
    pairs: Sequence[Mapping[str, str]],
) -> list[PreferencePairIntegrityIssue]:
    """PURE + torch-free. Structural defects DPO cannot learn from, which otherwise corrupt the preference
    signal silently:

    - ``empty_chosen`` / ``empty_rejected`` - a blank response is zero supervised tokens on that branch,
      so its length-normalized log-prob divides by zero -> NaN (the exact degeneracy the WBG seq-512 probe
      hit when the prompt consumed the whole window);
    - ``empty_prompt`` - a blank prompt leaves the response unconditioned; the causal next-token shift then
      drops the first response token (nothing precedes it), and a chat-templated prompt is never empty;
    - ``identical`` - ``chosen == rejected`` makes the implicit reward margin 0 by construction: a step
      with no gradient and nothing to prefer;
    - ``duplicate`` - the same ``(prompt, chosen, rejected)`` repeated over-counts one comparison;
    - ``contradiction`` - the same prompt appears once as ``(chosen=A, rejected=B)`` and again as
      ``(chosen=B, rejected=A)``: directly conflicting supervision.

    Emptiness is whitespace-insensitive; equality/duplication are exact. Returns every issue in input
    order; :func:`refuse_degenerate_preference_pairs` decides which fail closed."""
    issues: list[PreferencePairIntegrityIssue] = []
    seen: dict[tuple[str, str, str], int] = {}
    orientation: dict[tuple[str, frozenset[str]], tuple[int, str]] = {}
    for index, pair in enumerate(pairs):
        prompt = pair.get("prompt", "")
        chosen = pair.get("chosen", "")
        rejected = pair.get("rejected", "")
        if not prompt.strip():
            issues.append(PreferencePairIntegrityIssue(
                index=index, kind="empty_prompt",
                detail="prompt is empty/whitespace - the response would be unconditioned"))
        if not chosen.strip():
            issues.append(PreferencePairIntegrityIssue(
                index=index, kind="empty_chosen",
                detail="chosen response is empty/whitespace - its log-prob would divide by zero"))
        if not rejected.strip():
            issues.append(PreferencePairIntegrityIssue(
                index=index, kind="empty_rejected",
                detail="rejected response is empty/whitespace - its log-prob would divide by zero"))
        if chosen == rejected:
            issues.append(PreferencePairIntegrityIssue(
                index=index, kind="identical",
                detail="chosen == rejected - the implicit reward margin is 0 by construction"))
        key = (prompt, chosen, rejected)
        if key in seen:
            issues.append(PreferencePairIntegrityIssue(
                index=index, kind="duplicate", detail=f"exact duplicate of pair {seen[key]}"))
        else:
            seen[key] = index
        if chosen != rejected:
            okey = (prompt, frozenset((chosen, rejected)))
            prior = orientation.get(okey)
            if prior is None:
                orientation[okey] = (index, chosen)
            elif prior[1] != chosen:
                issues.append(PreferencePairIntegrityIssue(
                    index=index, kind="contradiction",
                    detail=f"same prompt+responses as pair {prior[0]} but chosen/rejected are reversed"))
    return issues


def refuse_degenerate_preference_pairs(
    pairs: Sequence[Mapping[str, str]],
    *,
    allow_duplicates: bool = False,
    allow_contradictions: bool = False,
) -> list[PreferencePairIntegrityIssue]:
    """Fail-closed DPO integrity preflight (PURE + torch-free), run before any GPU work. ALWAYS refuses
    NaN/zero-gradient pairs (empty response, ``chosen == rejected``); refuses duplicates and
    contradictions too unless explicitly opted out of (they bias or undercut the objective without
    crashing). Returns the full issue list as evidence. Fail-closed by default, mirroring the truncation
    guard - a corrupt preference set is refused, never silently trained on."""
    issues = preference_pair_integrity_issues(pairs)
    fatal = [issue for issue in issues if issue.kind in _FATAL_PAIR_ISSUES]
    if not allow_duplicates:
        fatal += [issue for issue in issues if issue.kind == "duplicate"]
    if not allow_contradictions:
        fatal += [issue for issue in issues if issue.kind == "contradiction"]
    if fatal:
        head = "; ".join(f"pair {issue.index}: {issue.kind}" for issue in fatal[:5])
        more = f" (+{len(fatal) - 5} more)" if len(fatal) > 5 else ""
        raise TrainerError(
            f"preference set has {len(fatal)} degenerate pair(s) DPO cannot train on: {head}{more}. "
            f"Fix the data (drop empties, de-duplicate, resolve reversed pairs) or explicitly opt into a "
            f"lossy policy - never train on a corrupt preference comparison."
        )
    return issues


def _pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson r, or ``None`` when undefined (fewer than 2 points, or a constant series). PURE."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    var_x = sum(a * a for a in dx)
    var_y = sum(b * b for b in dy)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(var_x * var_y)


def summarize_preference_evidence(
    losses: Sequence[float],
    margins: Sequence[float],
    length_deltas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """PURE + torch-free. Distill DPO step traces into promotion-relevant evidence: whether every step
    stayed finite (a NaN margin means a corrupt/truncated pair slipped past the guards), the preference
    accuracy (fraction of steps whose implicit reward margin favors chosen), the final/mean margin, and -
    when per-step ``length_deltas`` (``chosen_len - rejected_len``) are supplied - the length/reward
    correlation, a reward-hacking smell where the model learns to prefer LONGER answers rather than better
    ones. A falling loss is never the promotion gate; these are the numbers that are."""
    finite = all(math.isfinite(v) for v in losses) and all(math.isfinite(v) for v in margins)
    accuracy = (sum(1 for m in margins if m > 0.0) / len(margins)) if margins else 0.0
    summary: dict[str, Any] = {
        "steps": len(losses),
        "all_finite": finite,
        "preference_accuracy": accuracy,
        "final_margin": margins[-1] if margins else 0.0,
        "mean_margin": (sum(margins) / len(margins)) if margins else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
    }
    if length_deltas is not None:
        summary["length_reward_correlation"] = _pearson_correlation(length_deltas, margins)
    return summary


def disable_dropout(model: Any) -> int:
    """Force every dropout probability in ``model`` to 0 - TRL's DPO discipline. DPO compares a policy
    forward against a reference forward of the SAME network with the PEFT adapter disabled; any active
    dropout (base attention/hidden dropout OR LoRA dropout) makes BOTH forwards stochastic, so the
    implicit reward margin - a difference of log-probs - carries fresh sampling noise every step and the
    reference stops being a fixed anchor. Returns the count of dropout modules that were active (evidence).
    Idempotent; call after ``model.train()``, which re-arms dropout."""
    import torch  # noqa: PLC0415

    neutralized = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            if module.p:
                neutralized += 1
            module.p = 0.0
    return neutralized


def _encode_preference_branch(
    tokenizer: Any,
    prompt: str,
    response: str,
    seq_len: int,
    *,
    max_prompt_length: int | None = None,
    score_eos: bool = True,
) -> tuple[list[int], list[int], int]:
    """Encode one preference branch IDENTICALLY for training and held-out eval (so policy and reference
    see the exact same tokenization/template): prompt tokens masked to -100, the response scored,
    right-truncated then right-padded to ``seq_len``. Returns ``(input_ids, labels, content_len)`` - the
    content length (pre-pad) drives an explicit attention mask, so a tokenizer whose pad token equals its
    EOS token never masks the response's real trailing EOS. Fails closed on a missing EOS/pad id rather
    than silently appending ``None``.

    ``max_prompt_length`` left-truncates the prompt (keeping the most recent tokens) to honor the sealed
    cap. ``score_eos`` controls whether the appended EOS is a loss-bearing label: the sealed ``dpo_qlora``
    mask sets ``include_special_tokens=False``, so the worker passes ``score_eos=False`` and the EOS is
    appended (well-formed sequence) but labeled ``-100`` - the primitive must not silently score a special
    token the sealed objective excludes."""
    if tokenizer.eos_token_id is None:
        raise TrainerError("preference encoding requires the tokenizer to define an eos_token_id")
    if tokenizer.pad_token_id is None:
        raise TrainerError("preference encoding requires a pad_token_id (set tokenizer.pad_token = eos)")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if max_prompt_length is not None and len(prompt_ids) > max_prompt_length:
        prompt_ids = prompt_ids[-max_prompt_length:]  # left-truncate: keep the most recent prompt context
    response_body = tokenizer(response, add_special_tokens=False)["input_ids"]
    response_ids = response_body + [tokenizer.eos_token_id]
    # The EOS is always in the input (well-formed), but only scored when the sealed mask includes it.
    response_labels = response_body + ([tokenizer.eos_token_id] if score_eos else [-100])
    ids = (prompt_ids + response_ids)[:seq_len]
    labels = ([-100] * len(prompt_ids) + response_labels)[:seq_len]
    content_len = len(ids)
    labels = labels + [-100] * (seq_len - len(labels))
    ids = ids + [tokenizer.pad_token_id] * (seq_len - len(ids))
    return ids, labels, content_len


def _causal_backbone_and_head(model: Any) -> tuple[Any, Any]:
    """Locate the decoder backbone (the module whose forward returns ``last_hidden_state``) and the LM
    head weight of a PEFT-wrapped causal model, tolerant of architecture naming - ``.model`` (Llama/Qwen),
    ``.transformer`` (GPT-2/Falcon), ``.gpt_neox`` (NeoX) - and a tied/untied head via ``.lm_head`` or
    ``get_output_embeddings()``. The backbone is called WITHOUT the head so the sequence-chunked log-prob
    applies the head itself. Fails closed with a clear :class:`TrainerError` instead of an
    ``AttributeError`` on an unrecognized layout."""
    base = model.get_base_model()
    backbone = next(
        (getattr(base, attr) for attr in ("model", "transformer", "gpt_neox")
         if getattr(base, attr, None) is not None),
        None,
    )
    head = getattr(base, "lm_head", None)
    if head is None and hasattr(base, "get_output_embeddings"):
        head = base.get_output_embeddings()
    if backbone is None or head is None or getattr(head, "weight", None) is None:
        raise TrainerError(
            "DPO worker could not locate a decoder backbone + LM head on this model architecture; the "
            "sequence-chunked log-prob needs a hidden-state backbone (.model/.transformer/.gpt_neox) and "
            "an lm_head."
        )
    return backbone, head.weight


def run_dpo_training(  # pragma: no cover - optional training-stack integration (exploratory; sealed GPU run gated)
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    *,
    seq_len: int,
    chunk_size: int = 512,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    average_log_prob: bool = True,
    learning_rate: float = 5e-5,
    max_steps: int,
    gradient_accumulation_steps: int = 1,
    pairs_per_microbatch: int = 1,
    max_prompt_length: int | None = None,
    score_response_eos: bool = True,
    gradient_checkpointing: bool = True,
    max_grad_norm: float = float("inf"),
    optimizer: Any = None,
    checkpoint_callback: Callable[[int], None] | None = None,
    checkpoint_every: int = 0,
    truncation_allowed: bool = False,
    stage_callback: StageCallback | None = None,
    step_callback: Callable[[int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """The harness's DPO training primitive - the seq-4096-capable path trl/off-the-shelf-liger cannot do.
    ``pairs`` are ``{"prompt","chosen","rejected"}`` (the prompt already chat-templated). Fail-closes on
    truncation BEFORE touching the GPU, then trains with the sequence-chunked loss. This HARDENED primitive
    was GPU-validated (2026-08-04, Qwen3-4B nf4 + LoRA, 12 WBG pairs, seq 4096, RTX 5070): a textbook DPO
    curve - loss 0.6931 (=log2) -> 0.28 monotonic, implicit reward margin 0 -> 11.2 (sane, versus the
    PRE-shift-fix prototype's exploded ~1150 = a leaked objective), peak 9.49 GiB, held-out ranking
    accuracy 1.0. That is EXPLORATORY/product evidence from a direct primitive call, NOT a sealed
    platform-run - the config->args adapter + milestone wheel + a sealed run (which promotes preference_dpo
    to workload_verified) remain gated. Reference log-probs use the PEFT adapter disabled.

    Sealed execution semantics are HONORED, not silently defaulted: ``beta`` / ``label_smoothing`` /
    ``gradient_accumulation_steps`` come from the plan, and the caller passes the sealed ``optimizer``
    (e.g. paged 8-bit AdamW) - only when it is ``None`` does this build a plain AdamW as a dev convenience.
    Each optimizer step accumulates ``gradient_accumulation_steps`` preference microbatches.
    ``max_prompt_length`` / ``score_response_eos`` / ``gradient_checkpointing`` / ``max_grad_norm`` are
    threaded from the seal (the sealed ceiling clips each optimizer step; the pre-clip norm is the evidence).
    ``max_steps`` is CONCRETE: a sealed ``schedule.num_train_epochs`` is converted to steps by the worker
    adapter (which knows the dataset size), not here. The sealed checkpoint cadence is honored via
    ``checkpoint_callback`` (invoked with the completed optimizer-step count every ``checkpoint_every``
    steps) - the primitive does not own the atomic save; the worker wires it to the checkpoint coordinator.

    Constraints this primitive REFUSES rather than silently violating: (1) a sealed
    ``batching.micro_batch_size > 1`` (``pairs_per_microbatch``) - the seq-4096 memory envelope processes
    ONE pair per microbatch, so a larger per-device batch must be expressed via
    ``gradient_accumulation_steps``; (2) a LoRA adapter with ``bias != "none"`` - ``disable_adapter()`` does
    not restore trained biases, so the reference would drift from the frozen base. It also ASSUMES a frozen
    (unadapted) LM head - ``target_modules`` must exclude it, so the shared ``lm_head`` weight cancels in
    the margin; and it computes the reference inline under ``disable_adapter`` (equivalent to
    ``precompute_ref_log_probs`` for a frozen reference, and trl's precompute is broken in-env). The sealed
    ``adapter.lora_dropout`` should be 0 for DPO; :func:`disable_dropout` is a runtime backstop and the
    count it neutralizes is surfaced in the evidence.

    Consumed by the platform DPO worker (a thin adapter maps a sealed
    ``ResolvedPreferenceExecutionConfiguration`` to these arguments). Returns an evidence bundle (per-step
    loss + implicit reward margin, preference accuracy, finiteness, grad norm, length/reward correlation,
    peak VRAM)."""
    import torch  # noqa: PLC0415

    if not pairs:
        raise TrainerError("DPO training requires at least one preference pair (got an empty set).")
    if max_steps < 1:
        raise TrainerError(f"DPO training requires max_steps >= 1 (got {max_steps}).")
    if gradient_accumulation_steps < 1:
        raise TrainerError(
            f"gradient_accumulation_steps must be >= 1 (got {gradient_accumulation_steps}).")
    if pairs_per_microbatch != 1:
        raise TrainerError(
            f"this DPO primitive processes one pair per microbatch (got pairs_per_microbatch="
            f"{pairs_per_microbatch}); the seq-4096 memory envelope cannot hold a larger per-device batch "
            f"- express a bigger effective batch via gradient_accumulation_steps."
        )

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    def _response_logprob(hidden: Any, labels: Any) -> Any:
        return preference_response_logprob(
            hidden, labels, lm_head_weight, chunk_size=chunk_size, average_log_prob=average_log_prob
        )

    # Fail-closed data preflight over EVERY pair, before any GPU weights are touched: (1) no degenerate
    # pair (empty/identical/duplicate/contradiction) that would NaN or waste a step, (2) the sealed
    # max_prompt_length, (3) no silent truncation of either branch.
    _stage("data_integrity", f"checking {len(pairs)} preference pairs for degenerate/duplicate rows")
    integrity_issues = refuse_degenerate_preference_pairs(pairs)
    _stage("truncation_analysis", f"tokenizing {len(pairs)} preference pairs for the coverage ledger")
    lengths = [
        PreferencePairTokens(
            prompt_tokens=len(tokenizer(p["prompt"], add_special_tokens=False)["input_ids"]),
            chosen_response_tokens=len(tokenizer(p["chosen"], add_special_tokens=False)["input_ids"]) + 1,
            rejected_response_tokens=len(tokenizer(p["rejected"], add_special_tokens=False)["input_ids"]) + 1,
        )
        for p in pairs
    ]
    if max_prompt_length is not None:
        over = [i for i, length in enumerate(lengths) if length.prompt_tokens > max_prompt_length]
        if over and not truncation_allowed:
            raise TrainerError(
                f"{len(over)} pair(s) exceed the sealed max_prompt_length={max_prompt_length} "
                f"(first at index {over[0]}); the prompt would be cut - split or re-encode the data, or "
                f"seal a lossy policy."
            )
    ledger = refuse_preference_truncation(lengths, seq_len, truncation_allowed=truncation_allowed)

    backbone, lm_head_weight = _causal_backbone_and_head(model)
    if gradient_checkpointing:  # honor the sealed switch - it changes recomputation + memory behavior
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainerError(
            "DPO policy has no trainable parameters - attach a PEFT adapter before training (a base with "
            "no adapter has nothing to optimize and no implicit-reward anchor)."
        )
    # The reference is the frozen base reached via disable_adapter(); a trained LoRA BIAS is NOT reverted
    # by disable_adapter (only the low-rank delta is), so a bias-carrying adapter makes the reference drift
    # from the frozen base and corrupts the implicit reward. Refuse it.
    for adapter_name, adapter_cfg in getattr(model, "peft_config", {}).items():
        if getattr(adapter_cfg, "bias", "none") not in (None, "none"):
            raise TrainerError(
                f"DPO requires a bias-free adapter, but '{adapter_name}' has bias="
                f"{adapter_cfg.bias!r}: disable_adapter() does not restore trained biases, so the "
                f"reference would not be the frozen base. Seal the adapter with bias='none'."
            )
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    device = next(model.parameters()).device
    cuda_device = device if getattr(device, "type", None) == "cuda" else None

    _stage("training", f"sequence-chunked DPO at seq_len={seq_len}, chunk={chunk_size}")
    model.train()
    # DPO discipline: the reference must be a FIXED anchor, so kill all dropout (base + LoRA) - otherwise
    # both forwards are stochastic and the margin carries per-step sampling noise. After model.train().
    dropout_neutralized = disable_dropout(model)
    if cuda_device is not None:
        torch.cuda.reset_peak_memory_stats(cuda_device)
    losses: list[float] = []
    margins: list[float] = []
    chosen_rewards: list[float] = []
    rejected_rewards: list[float] = []
    grad_norms: list[float] = []
    length_deltas: list[float] = []
    checked = False
    pair_cursor = 0
    for step in range(max_steps):
        optimizer.zero_grad()
        micro_loss = 0.0
        micro_margin = 0.0
        micro_chosen = 0.0
        micro_rejected = 0.0
        micro_delta = 0.0
        for _micro in range(gradient_accumulation_steps):
            row = pairs[pair_cursor % len(pairs)]
            pair_cursor += 1
            chosen_ids, chosen_labels, chosen_len = _encode_preference_branch(
                tokenizer, row["prompt"], row["chosen"], seq_len,
                max_prompt_length=max_prompt_length, score_eos=score_response_eos)
            rejected_ids, rejected_labels, rejected_len = _encode_preference_branch(
                tokenizer, row["prompt"], row["rejected"], seq_len,
                max_prompt_length=max_prompt_length, score_eos=score_response_eos)
            input_ids = torch.tensor([chosen_ids, rejected_ids], device=device)
            labels = torch.tensor([chosen_labels, rejected_labels], device=device)
            # Attention mask from the true content length, not pad-token equality: when pad == eos (common)
            # the equality test would wrongly mask the response's real trailing EOS.
            attention_mask = torch.zeros_like(input_ids)
            attention_mask[0, :chosen_len] = 1
            attention_mask[1, :rejected_len] = 1
            policy = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            policy_chosen = _response_logprob(policy[0], labels[0])
            policy_rejected = _response_logprob(policy[1], labels[1])
            with torch.no_grad(), model.disable_adapter():
                reference = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                ref_chosen = _response_logprob(reference[0], labels[0])
                ref_rejected = _response_logprob(reference[1], labels[1])
            if not checked:
                # Reference-correctness, proven once and cheaply. NOTE: policy == reference on a FRESH
                # adapter is EXPECTED (PEFT inits the LoRA B matrices to zero -> zero delta), so an
                # output-equality assertion would false-positive; instead require a trainable adapter, no
                # grad on the reference, and grad on the policy.
                if ref_chosen.requires_grad or ref_rejected.requires_grad:
                    raise TrainerError("DPO reference log-probs require grad - the frozen reference leaked into autograd.")
                if not policy_chosen.requires_grad:
                    raise TrainerError("DPO policy log-probs do not require grad - the adapter is not trainable.")
            loss, margin = dpo_preference_loss(
                policy_chosen, policy_rejected, ref_chosen, ref_rejected,
                beta=beta, label_smoothing=label_smoothing,
            )
            if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(margin)):
                raise TrainerError(
                    f"DPO produced a non-finite loss/margin at step {step} - refusing to update the "
                    f"adapter (check data, precision, or beta)."
                )
            (loss / gradient_accumulation_steps).backward()
            if not checked:
                # No gradient may reach a frozen (reference/base) parameter; only the adapter trains.
                leaked = sum(1 for p in model.parameters() if p.grad is not None and not p.requires_grad)
                if leaked:
                    raise TrainerError(f"DPO backward leaked gradient into {leaked} frozen parameter(s).")
                checked = True
            micro_loss += loss.item()  # .item() detaches; float() on a grad tensor warns
            micro_margin += margin.item()
            # The implicit DPO rewards the margin is built from - the chosen/rejected policy-vs-reference
            # log-ratios - captured for the formal PreferenceExecutionEvidence (their difference IS the
            # margin, so the evidence's margin-consistency check holds). .item() detaches (these carry grad).
            micro_chosen += (policy_chosen - ref_chosen).item()
            micro_rejected += (policy_rejected - ref_rejected).item()
            micro_delta += float(chosen_len - rejected_len)
        # Honor the sealed max_grad_norm: clip_grad_norm_ RETURNS the pre-clip total norm (recorded as the
        # evidence grad_norm) and clips in place at the sealed ceiling (default inf for direct callers = the
        # unclipped exploratory behavior; the worker passes optimizer.max_grad_norm from the seal).
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)))
        optimizer.step()
        step_loss = micro_loss / gradient_accumulation_steps
        losses.append(step_loss)
        if step_callback is not None:
            step_callback(len(losses), float(step_loss))
        if should_cancel is not None and should_cancel():
            raise WorkerCancelledError("run cancelled by operator")
        margins.append(micro_margin / gradient_accumulation_steps)
        chosen_rewards.append(micro_chosen / gradient_accumulation_steps)
        rejected_rewards.append(micro_rejected / gradient_accumulation_steps)
        length_deltas.append(micro_delta / gradient_accumulation_steps)
        # Honor the sealed checkpoint cadence: the worker wires this callback to the checkpoint coordinator
        # (which owns the atomic, identity-bound save); the primitive only signals the step boundary.
        if checkpoint_callback is not None and checkpoint_every > 0 and (step + 1) % checkpoint_every == 0:
            checkpoint_callback(step + 1)
    peak_gib = (
        torch.cuda.max_memory_allocated(cuda_device) / (1024**3) if cuda_device is not None else 0.0
    )
    evidence = summarize_preference_evidence(losses, margins, length_deltas)
    evidence.update({
        "losses": losses,
        "reward_margins": margins,
        "chosen_rewards": chosen_rewards,
        "rejected_rewards": rejected_rewards,
        "grad_norms": grad_norms,
        "final_grad_norm": grad_norms[-1] if grad_norms else 0.0,
        "peak_gib": peak_gib,
        "dropout_modules_neutralized": dropout_neutralized,
        "supervision_intact": ledger.supervision_intact,
        "integrity_issues": [issue.model_dump() for issue in integrity_issues],
    })
    return evidence


def evaluate_preference_accuracy(  # pragma: no cover - optional training-stack integration (exploratory; sealed GPU run gated)
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    *,
    seq_len: int,
    chunk_size: int = 512,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    average_log_prob: bool = True,
    max_prompt_length: int | None = None,
    score_response_eos: bool = True,
    truncation_allowed: bool = False,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Held-out preference evaluation - the DPO PROMOTION GATE. Under ``no_grad``, score each held-out
    pair's implicit reward margin with the SAME sealed encoding + shifted log-prob as training, and report
    the fraction the model ranks correctly (chosen over rejected), the mean margin, and the mean DPO loss.
    A falling TRAINING loss is never the promotion gate; a measured held-out preference accuracy is. Never
    mutates weights: eval mode (restored on exit), no optimizer, no backward - a pure measurement.

    Fail-closes on degenerate pairs, held-out truncation, AND the sealed ``max_prompt_length`` exactly
    like training: a degenerate or silently cut held-out pair would corrupt the very metric the gate is
    measured on."""
    import torch  # noqa: PLC0415

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    # Same degenerate-pair + no-silent-truncation + prompt-length guards as training - the gate metric
    # must not be measured on malformed or cut pairs.
    if pairs:
        refuse_degenerate_preference_pairs(pairs)
        eval_lengths = [
            PreferencePairTokens(
                prompt_tokens=len(tokenizer(p["prompt"], add_special_tokens=False)["input_ids"]),
                chosen_response_tokens=len(tokenizer(p["chosen"], add_special_tokens=False)["input_ids"]) + 1,
                rejected_response_tokens=len(tokenizer(p["rejected"], add_special_tokens=False)["input_ids"]) + 1,
            )
            for p in pairs
        ]
        if max_prompt_length is not None:
            over = [i for i, length in enumerate(eval_lengths) if length.prompt_tokens > max_prompt_length]
            if over and not truncation_allowed:
                raise TrainerError(
                    f"{len(over)} held-out pair(s) exceed the sealed max_prompt_length={max_prompt_length} "
                    f"(first at index {over[0]}); measuring the gate on cut prompts would corrupt it."
                )
        refuse_preference_truncation(eval_lengths, seq_len, truncation_allowed=truncation_allowed)

    backbone, lm_head_weight = _causal_backbone_and_head(model)
    was_training = model.training
    prior_use_cache = getattr(model.config, "use_cache", None)
    model.eval()  # eval() already neutralizes dropout for the forward without mutating its probabilities
    # Disable KV caching for the scoring forwards: a fresh model defaults use_cache=True, which would
    # materialize a full KV cache for both branches at seq_len (wasted memory on a standalone eval).
    model.config.use_cache = False
    device = next(model.parameters()).device
    margins: list[float] = []
    losses: list[float] = []
    correct = 0
    _stage("held_out_eval", f"scoring {len(pairs)} held-out preference pairs")
    try:
        with torch.no_grad():
            for row in pairs:
                chosen_ids, chosen_labels, chosen_len = _encode_preference_branch(
                    tokenizer, row["prompt"], row["chosen"], seq_len,
                    max_prompt_length=max_prompt_length, score_eos=score_response_eos)
                rejected_ids, rejected_labels, rejected_len = _encode_preference_branch(
                    tokenizer, row["prompt"], row["rejected"], seq_len,
                    max_prompt_length=max_prompt_length, score_eos=score_response_eos)
                input_ids = torch.tensor([chosen_ids, rejected_ids], device=device)
                labels = torch.tensor([chosen_labels, rejected_labels], device=device)
                attention_mask = torch.zeros_like(input_ids)
                attention_mask[0, :chosen_len] = 1
                attention_mask[1, :rejected_len] = 1
                policy = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                pol_chosen = preference_response_logprob(
                    policy[0], labels[0], lm_head_weight, chunk_size=chunk_size,
                    average_log_prob=average_log_prob)
                pol_rejected = preference_response_logprob(
                    policy[1], labels[1], lm_head_weight, chunk_size=chunk_size,
                    average_log_prob=average_log_prob)
                with model.disable_adapter():
                    reference = backbone(
                        input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                    ref_chosen = preference_response_logprob(
                        reference[0], labels[0], lm_head_weight, chunk_size=chunk_size,
                        average_log_prob=average_log_prob)
                    ref_rejected = preference_response_logprob(
                        reference[1], labels[1], lm_head_weight, chunk_size=chunk_size,
                        average_log_prob=average_log_prob)
                loss, margin = dpo_preference_loss(
                    pol_chosen, pol_rejected, ref_chosen, ref_rejected,
                    beta=beta, label_smoothing=label_smoothing)
                margins.append(float(margin))
                losses.append(float(loss))
                correct += int(float(margin) > 0.0)
    finally:
        if was_training:
            model.train()
        if prior_use_cache is not None:
            model.config.use_cache = prior_use_cache
    n = len(pairs)
    return {
        "n": n,
        "preference_accuracy": (correct / n) if n else 0.0,
        "mean_margin": (sum(margins) / n) if n else 0.0,
        "mean_loss": (sum(losses) / n) if n else 0.0,
        "all_finite": all(math.isfinite(m) for m in margins),
    }


# --------------------------------------------------------------------------------------------------
# Pairwise reward modeling (RL slice S5a) - the ADAPTER sibling of the DPO primitives above. A reward
# model scores a (prompt, response) DIRECTLY with a scalar SEQ_CLS head, so unlike DPO there is NO
# reference model, NO sequence-chunked [seq x vocab] log-prob, and NO disable_adapter() - just a scalar
# score per branch and a Bradley-Terry pairwise loss. The fail-closed data preflight (degenerate pairs,
# max_prompt_length, no-silent-truncation), the sealed-optimizer + gradient/adapter evidence capture, and
# the held-out ranking accuracy PROMOTION GATE are all reused unchanged from the DPO path.
# --------------------------------------------------------------------------------------------------


def reward_pairwise_loss(
    chosen_score: Any, rejected_score: Any, *, margin: float = 0.0
) -> tuple[Any, Any]:
    """The Bradley-Terry pairwise reward loss and the score margin from the two scalar SEQ_CLS scores.
    A reward model scores directly (no reference), so unlike DPO there is no implicit-reward log-ratio -
    the margin IS ``score(chosen) - score(rejected)``. The sealed ``margin`` (default 0) requires the
    chosen score to beat the rejected by at least that gap: ``-log sigmoid(s_c - s_r - margin)``. At an
    equal-score, zero-margin pair the loss is exactly ``-log sigmoid(0) == log 2``, falling as the model
    learns to rank chosen over rejected. The RETURNED margin is ``s_c - s_r`` WITHOUT the hyperparameter
    subtracted, so it equals ``chosen - rejected`` exactly (the evidence tracker's margin-consistency
    check holds); the ``margin`` only shifts the loss."""
    import torch.nn.functional as F  # noqa: PLC0415

    score_margin = chosen_score - rejected_score
    loss = -F.logsigmoid(score_margin - margin)
    return loss, score_margin


def reward_heldout_split(
    n: int, *, data_seed: int, heldout_ratio: float = 0.2
) -> tuple[list[int], list[int]]:
    """Deterministic seeded train / held-out index split for pairwise reward modeling (PURE + torch-free).
    The reward promotion gate is HELD-OUT pairwise ranking accuracy, but the sealed config binds one
    (train) preference dataset, so the worker carves a reproducible held-out ranking set from it: seed the
    split with the sealed ``data_seed`` and hold out ``round(n * heldout_ratio)`` pairs (at least one, and
    always leaving at least one training pair). Same (n, seed, ratio) -> same split, so the sealed run is
    reproducible; the held-out COUNT is recorded as evidence, so the carve-out is never silent. Fails
    closed below two pairs (cannot both hold out a ranking pair and keep a training pair)."""
    import random  # noqa: PLC0415

    if n < 2:
        raise TrainerError(
            f"pairwise reward modeling needs >= 2 preference pairs to hold out a ranking-eval pair while "
            f"keeping a training pair (got {n}); held-out pairwise accuracy is the promotion gate."
        )
    if not 0.0 < heldout_ratio < 1.0:
        raise TrainerError(f"reward held-out ratio must be in the open interval (0, 1) (got {heldout_ratio}).")
    heldout_count = min(max(1, round(n * heldout_ratio)), n - 1)
    heldout = sorted(random.Random(data_seed).sample(range(n), k=heldout_count))
    heldout_set = set(heldout)
    train = [index for index in range(n) if index not in heldout_set]
    return train, heldout


def _seqcls_backbone_and_score_head(model: Any) -> tuple[Any, Any]:
    """Locate the decoder backbone + the scalar SEQ_CLS score head of a PEFT-wrapped reward model,
    tolerant of architecture naming - ``.model`` (Llama/Qwen/Mistral), ``.transformer`` (GPT-2/Falcon),
    ``.gpt_neox`` (NeoX) - and head naming (``.score`` for decoder SEQ_CLS, ``.classifier`` otherwise).
    The backbone is called WITHOUT the head so the reward score is pooled at the EXPLICIT last content
    token (never HF's internal ``pad_token_id`` last-token detection, which a pad==eos tokenizer fools).
    Fails closed with a clear :class:`TrainerError` instead of an ``AttributeError`` on an unrecognized
    layout."""
    base = model.get_base_model()
    backbone = next(
        (getattr(base, attr) for attr in ("model", "transformer", "gpt_neox")
         if getattr(base, attr, None) is not None),
        None,
    )
    head = next(
        (getattr(base, attr) for attr in ("score", "classifier")
         if getattr(base, attr, None) is not None),
        None,
    )
    if backbone is None or head is None:
        raise TrainerError(
            "reward worker could not locate a decoder backbone + scalar score head on this model "
            "architecture; sequence-classification reward scoring needs a hidden-state backbone "
            "(.model/.transformer/.gpt_neox) and a SEQ_CLS head (.score/.classifier)."
        )
    return backbone, head


def _score_reward_branch(  # pragma: no cover - optional training-stack integration; proven by a GPU run
    backbone: Any, score_head: Any, ids: list[int], content_len: int, device: Any
) -> Any:
    """Scalar reward score for one branch: forward the branch as its own batch-1 sequence at its true
    content length (NO cross-branch padding, so the last position IS the last content token - the sealed
    ``last_token`` pooling - with no pad==eos ambiguity), then apply the SEQ_CLS score head to the final
    hidden state. Cheaper than DPO: one content-length forward and a scalar head, no [seq x vocab] matmul."""
    import torch  # noqa: PLC0415

    seq = torch.tensor([ids[:content_len]], device=device)
    mask = torch.ones_like(seq)
    hidden = backbone(input_ids=seq, attention_mask=mask).last_hidden_state
    return score_head(hidden[0, -1]).squeeze(-1)


def run_reward_training(  # pragma: no cover - optional training-stack integration; proven by a GPU run
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    *,
    seq_len: int,
    margin: float = 0.0,
    learning_rate: float = 5e-5,
    max_steps: int,
    gradient_accumulation_steps: int = 1,
    pairs_per_microbatch: int = 1,
    max_prompt_length: int | None = None,
    gradient_checkpointing: bool = True,
    max_grad_norm: float = float("inf"),
    optimizer: Any = None,
    checkpoint_callback: Callable[[int], None] | None = None,
    checkpoint_every: int = 0,
    truncation_allowed: bool = False,
    stage_callback: StageCallback | None = None,
    step_callback: Callable[[int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """The harness's pairwise reward-modeling primitive - the SEQ_CLS sibling of :func:`run_dpo_training`.
    ``pairs`` are ``{"prompt","chosen","rejected"}`` (the prompt already chat-templated). Fail-closes on
    degenerate pairs and truncation BEFORE touching the GPU, then trains a scalar SEQ_CLS score head + LoRA
    with the Bradley-Terry loss ``-log sigmoid(score(chosen) - score(rejected) - margin)``. Reward is
    CHEAPER than DPO - no reference model, no [seq x vocab] log-prob, no ``disable_adapter`` - so it scores
    each branch as its own content-length forward and pools the last token explicitly.

    Sealed execution semantics are HONORED, not silently defaulted: ``margin`` /
    ``gradient_accumulation_steps`` come from the plan, and the caller passes the sealed ``optimizer`` (only
    when it is ``None`` does this build a plain AdamW as a dev convenience). ``max_prompt_length`` /
    ``gradient_checkpointing`` / ``max_grad_norm`` are threaded from the seal (the sealed ceiling clips each
    step; the pre-clip norm is the evidence). ``max_steps`` is CONCRETE (the worker converts an epoch
    schedule). The sealed checkpoint cadence is honored via ``checkpoint_callback``.

    Constraints it REFUSES rather than silently violating: a sealed ``micro_batch_size > 1``
    (``pairs_per_microbatch``) - express a bigger batch via ``gradient_accumulation_steps``; a base with no
    trainable parameters; and a FROZEN score head (the randomly-initialized reward head MUST train - PEFT
    keeps it trainable when the adapter is sealed ``task_type=SEQ_CLS``). Returns an evidence bundle
    (per-step loss + score margin + the raw chosen/rejected scores, finiteness, grad norm, length/reward
    correlation, peak VRAM)."""
    import torch  # noqa: PLC0415

    if not pairs:
        raise TrainerError("reward training requires at least one preference pair (got an empty set).")
    if max_steps < 1:
        raise TrainerError(f"reward training requires max_steps >= 1 (got {max_steps}).")
    if gradient_accumulation_steps < 1:
        raise TrainerError(
            f"gradient_accumulation_steps must be >= 1 (got {gradient_accumulation_steps}).")
    if pairs_per_microbatch != 1:
        raise TrainerError(
            f"this reward primitive processes one pair per microbatch (got pairs_per_microbatch="
            f"{pairs_per_microbatch}); express a bigger effective batch via gradient_accumulation_steps."
        )

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    # Fail-closed data preflight over EVERY pair, before any GPU weights are touched - reused verbatim from
    # the DPO path: (1) no degenerate pair (empty/identical/duplicate/contradiction), (2) the sealed
    # max_prompt_length, (3) no silent truncation of either branch.
    _stage("data_integrity", f"checking {len(pairs)} preference pairs for degenerate/duplicate rows")
    integrity_issues = refuse_degenerate_preference_pairs(pairs)
    _stage("truncation_analysis", f"tokenizing {len(pairs)} preference pairs for the coverage ledger")
    lengths = [
        PreferencePairTokens(
            prompt_tokens=len(tokenizer(p["prompt"], add_special_tokens=False)["input_ids"]),
            chosen_response_tokens=len(tokenizer(p["chosen"], add_special_tokens=False)["input_ids"]) + 1,
            rejected_response_tokens=len(tokenizer(p["rejected"], add_special_tokens=False)["input_ids"]) + 1,
        )
        for p in pairs
    ]
    if max_prompt_length is not None:
        over = [i for i, length in enumerate(lengths) if length.prompt_tokens > max_prompt_length]
        if over and not truncation_allowed:
            raise TrainerError(
                f"{len(over)} pair(s) exceed the sealed max_prompt_length={max_prompt_length} "
                f"(first at index {over[0]}); the prompt would be cut - split or re-encode the data, or "
                f"seal a lossy policy."
            )
    ledger = refuse_preference_truncation(lengths, seq_len, truncation_allowed=truncation_allowed)

    backbone, score_head = _seqcls_backbone_and_score_head(model)
    if gradient_checkpointing:  # honor the sealed switch - it changes recomputation + memory behavior
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainerError(
            "reward policy has no trainable parameters - attach a PEFT adapter before training (a base "
            "with no adapter and no trainable score head has nothing to optimize)."
        )
    # The randomly-initialized score head MUST train: an untrained head scores noise, so a frozen head
    # would produce a meaningless (yet high-looking) training curve. PEFT keeps it trainable when the
    # adapter is sealed task_type=SEQ_CLS; refuse rather than silently train a frozen reward head.
    if not any(p.requires_grad for p in score_head.parameters()):
        raise TrainerError(
            "the SEQ_CLS score head is frozen - the randomly-initialized reward head must train. Seal the "
            "adapter with adapter_task_type='SEQ_CLS' so PEFT keeps the score head trainable."
        )
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    device = next(model.parameters()).device
    cuda_device = device if getattr(device, "type", None) == "cuda" else None

    _stage("training", f"pairwise reward modeling at seq_len={seq_len} (Bradley-Terry, margin={margin})")
    model.train()
    if cuda_device is not None:
        torch.cuda.reset_peak_memory_stats(cuda_device)
    losses: list[float] = []
    margins: list[float] = []
    chosen_rewards: list[float] = []
    rejected_rewards: list[float] = []
    grad_norms: list[float] = []
    length_deltas: list[float] = []
    checked = False
    pair_cursor = 0
    for step in range(max_steps):
        optimizer.zero_grad()
        micro_loss = 0.0
        micro_margin = 0.0
        micro_chosen = 0.0
        micro_rejected = 0.0
        micro_delta = 0.0
        for _micro in range(gradient_accumulation_steps):
            row = pairs[pair_cursor % len(pairs)]
            pair_cursor += 1
            chosen_ids, _chosen_labels, chosen_len = _encode_preference_branch(
                tokenizer, row["prompt"], row["chosen"], seq_len,
                max_prompt_length=max_prompt_length, score_eos=True)
            rejected_ids, _rejected_labels, rejected_len = _encode_preference_branch(
                tokenizer, row["prompt"], row["rejected"], seq_len,
                max_prompt_length=max_prompt_length, score_eos=True)
            chosen_score = _score_reward_branch(backbone, score_head, chosen_ids, chosen_len, device)
            rejected_score = _score_reward_branch(backbone, score_head, rejected_ids, rejected_len, device)
            if not checked and not chosen_score.requires_grad:
                raise TrainerError(
                    "reward scores do not require grad - the adapter + score head are not trainable.")
            loss, score_margin = reward_pairwise_loss(chosen_score, rejected_score, margin=margin)
            if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(score_margin)):
                raise TrainerError(
                    f"reward training produced a non-finite loss/margin at step {step} - refusing to "
                    f"update the adapter (check data, precision, or margin)."
                )
            (loss / gradient_accumulation_steps).backward()
            if not checked:
                # No gradient may reach a frozen (base) parameter; only the adapter + score head train.
                leaked = sum(1 for p in model.parameters() if p.grad is not None and not p.requires_grad)
                if leaked:
                    raise TrainerError(f"reward backward leaked gradient into {leaked} frozen parameter(s).")
                checked = True
            micro_loss += loss.item()  # .item() detaches; float() on a grad tensor warns
            micro_margin += score_margin.item()
            micro_chosen += chosen_score.item()
            micro_rejected += rejected_score.item()
            micro_delta += float(chosen_len - rejected_len)
        # Honor the sealed max_grad_norm: clip_grad_norm_ RETURNS the pre-clip total norm (the evidence
        # grad_norm) and clips in place at the sealed ceiling (default inf for direct callers).
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)))
        optimizer.step()
        step_loss = micro_loss / gradient_accumulation_steps
        losses.append(step_loss)
        if step_callback is not None:
            step_callback(len(losses), float(step_loss))
        if should_cancel is not None and should_cancel():
            raise WorkerCancelledError("run cancelled by operator")
        margins.append(micro_margin / gradient_accumulation_steps)
        chosen_rewards.append(micro_chosen / gradient_accumulation_steps)
        rejected_rewards.append(micro_rejected / gradient_accumulation_steps)
        length_deltas.append(micro_delta / gradient_accumulation_steps)
        if checkpoint_callback is not None and checkpoint_every > 0 and (step + 1) % checkpoint_every == 0:
            checkpoint_callback(step + 1)
    # peak_gib is allocated-only (comparable across the SFT/DPO/pretraining primitives); peak_reserved_gib
    # adds the caching allocator's reservations - the truer occupancy ceiling against the device budget.
    # Both are exploratory telemetry; the authoritative memory-fit measurement is the runner's measure-fit.
    peak_gib = (
        torch.cuda.max_memory_allocated(cuda_device) / (1024**3) if cuda_device is not None else 0.0
    )
    peak_reserved_gib = (
        torch.cuda.max_memory_reserved(cuda_device) / (1024**3) if cuda_device is not None else 0.0
    )
    evidence = summarize_preference_evidence(losses, margins, length_deltas)
    evidence.update({
        "losses": losses,
        "reward_margins": margins,
        "chosen_rewards": chosen_rewards,
        "rejected_rewards": rejected_rewards,
        "grad_norms": grad_norms,
        "final_grad_norm": grad_norms[-1] if grad_norms else 0.0,
        "peak_gib": peak_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "supervision_intact": ledger.supervision_intact,
        "integrity_issues": [issue.model_dump() for issue in integrity_issues],
    })
    return evidence


def evaluate_reward_accuracy(  # pragma: no cover - optional training-stack integration; proven by a GPU run
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    *,
    seq_len: int,
    max_prompt_length: int | None = None,
    truncation_allowed: bool = False,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Held-out pairwise ranking evaluation - the reward-model PROMOTION GATE. Under ``no_grad``, score
    each held-out pair with the SAME sealed encoding + last-token pooling as training and report the
    fraction the model ranks correctly (``score(chosen) > score(rejected)``), the mean score margin, and
    finiteness. A falling TRAINING loss is never the promotion gate; a measured held-out ranking accuracy
    is. Never mutates weights: eval mode (restored on exit), no optimizer, no backward.

    Fail-closes on degenerate pairs, held-out truncation, AND the sealed ``max_prompt_length`` exactly
    like training - a degenerate or silently cut held-out pair would corrupt the very metric the gate is
    measured on."""
    import torch  # noqa: PLC0415

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    if pairs:
        refuse_degenerate_preference_pairs(pairs)
        eval_lengths = [
            PreferencePairTokens(
                prompt_tokens=len(tokenizer(p["prompt"], add_special_tokens=False)["input_ids"]),
                chosen_response_tokens=len(tokenizer(p["chosen"], add_special_tokens=False)["input_ids"]) + 1,
                rejected_response_tokens=len(tokenizer(p["rejected"], add_special_tokens=False)["input_ids"]) + 1,
            )
            for p in pairs
        ]
        if max_prompt_length is not None:
            over = [i for i, length in enumerate(eval_lengths) if length.prompt_tokens > max_prompt_length]
            if over and not truncation_allowed:
                raise TrainerError(
                    f"{len(over)} held-out pair(s) exceed the sealed max_prompt_length={max_prompt_length} "
                    f"(first at index {over[0]}); measuring the gate on cut prompts would corrupt it."
                )
        refuse_preference_truncation(eval_lengths, seq_len, truncation_allowed=truncation_allowed)

    backbone, score_head = _seqcls_backbone_and_score_head(model)
    was_training = model.training
    prior_use_cache = getattr(model.config, "use_cache", None)
    model.eval()  # eval() neutralizes dropout for the scoring forward without mutating its probabilities
    model.config.use_cache = False
    device = next(model.parameters()).device
    margins: list[float] = []
    correct = 0
    _stage("held_out_eval", f"scoring {len(pairs)} held-out preference pairs")
    try:
        with torch.no_grad():
            for row in pairs:
                chosen_ids, _chosen_labels, chosen_len = _encode_preference_branch(
                    tokenizer, row["prompt"], row["chosen"], seq_len,
                    max_prompt_length=max_prompt_length, score_eos=True)
                rejected_ids, _rejected_labels, rejected_len = _encode_preference_branch(
                    tokenizer, row["prompt"], row["rejected"], seq_len,
                    max_prompt_length=max_prompt_length, score_eos=True)
                chosen_score = _score_reward_branch(backbone, score_head, chosen_ids, chosen_len, device)
                rejected_score = _score_reward_branch(
                    backbone, score_head, rejected_ids, rejected_len, device)
                margin = float(chosen_score - rejected_score)
                margins.append(margin)
                correct += int(margin > 0.0)
    finally:
        if was_training:
            model.train()
        if prior_use_cache is not None:
            model.config.use_cache = prior_use_cache
    n = len(pairs)
    return {
        "n": n,
        "preference_accuracy": (correct / n) if n else 0.0,
        "mean_margin": (sum(margins) / n) if n else 0.0,
        "all_finite": all(math.isfinite(m) for m in margins),
    }


# --------------------------------------------------------------------------------------------------
# On-policy RL / GRPO (RL slice S5b) - the critic-free group-relative math core. Kept PURE (advantage) +
# torch-thin (loss) so the correctness is locked in the base gate; the rollout-generation + reward-serving
# loop that drives them is ``run_rollout_training`` below (pragma, proven by a GPU run).
# --------------------------------------------------------------------------------------------------


def grpo_group_advantage(
    rewards: Sequence[float], *, eps: float = 1e-6, normalize: bool = True
) -> list[float]:
    """Group-relative advantage for ONE GRPO prompt group (PURE, torch-free). GRPO has no critic: it
    centers each rollout's scalar reward on the GROUP mean and (when ``normalize``, the default + the sealed
    ``advantage_normalization``) scales by the group std - ``A_i = (r_i - mean) / (std + eps)``. A rollout
    scored above its group's average earns a positive advantage (reinforce it), below-average negative
    (suppress it); a UNIFORM group (std 0 - the reward source could not separate the rollouts) yields
    all-zero advantages, so an indistinguishable group teaches nothing. With ``normalize=False`` the sealed
    config asked for CENTERING only (``r_i - mean``, no std scaling). Requires a group of >= 2 rollouts."""
    group = list(rewards)
    if len(group) < 2:
        raise TrainerError("GRPO needs a group of at least two rollouts to compute a relative advantage")
    for reward in group:
        if isinstance(reward, bool) or not isinstance(reward, Real) or not math.isfinite(float(reward)):
            raise TrainerError("GRPO rewards must be finite numbers")
    mean = sum(group) / len(group)
    if not normalize:
        return [reward - mean for reward in group]
    std = math.sqrt(sum((reward - mean) ** 2 for reward in group) / len(group))
    return [(reward - mean) / (std + eps) for reward in group]


def grpo_policy_loss(  # pragma: no cover - torch-only; verified by the torch-guarded tests + the GPU run
    policy_logprobs: Any,
    old_logprobs: Any,
    ref_logprobs: Any,
    advantages: Any,
    completion_mask: Any,
    *,
    clip_range: float = 0.2,
    kl_coefficient: float = 0.05,
    entropy: Any = None,
    entropy_bonus: float = 0.0,
) -> tuple[Any, Any]:
    """The GRPO surrogate loss + the mean KL-to-reference for one rollout GROUP, from per-completion token
    tensors ``[G, T]`` (G rollouts padded to T tokens) with a ``completion_mask`` ``[G, T]`` (1 for valid
    completion tokens, 0 for padding), and per-completion ``advantages`` ``[G]``. Returns ``(loss, mean_kl)``.

    Reduction is per-completion token-mean over VALID tokens, THEN group-mean - so a variable-length group
    is NOT length-biased and padding never leaks into the objective (a flat ``.mean()`` would over-weight
    long completions and average in pad positions). The policy-gradient term is the PPO-style CLIPPED
    surrogate over the importance ratio ``exp(policy_logprob - old_logprob)`` times the advantage
    (broadcast across that completion's tokens): ``-min(ratio*A, clip(ratio, 1-clip_range, 1+clip_range)*A)``.
    On the FIRST on-policy update ``old == policy`` so ``ratio == 1`` and the surrogate VALUE is ``-mean(A)``
    while its GRADIENT equals REINFORCE's ``-mean(A * grad logprob)`` (the ``A*logprob`` identity is the
    gradient, not the value); the clip binds once the policy moves off the sampling distribution. The KL
    penalty anchors the policy to the FROZEN reference via Schulman's k3 estimator, computed in FLOAT32
    (``expm1(x) - x``, ``x = ref_logprob - policy_logprob``) - bf16 suffers catastrophic cancellation and
    could silently under-report the KL safety rail. A nonzero entropy bonus REQUIRES an entropy tensor
    (never silently drop a sealed exploration term). KL is the safety rail the success gate re-checks."""
    import torch  # noqa: PLC0415

    if entropy_bonus and entropy is None:
        raise TrainerError(
            "a nonzero entropy_bonus requires an entropy tensor - refusing to silently drop the sealed "
            "exploration term"
        )

    # Every completion must have >= 1 valid token: an empty/failed rollout (all-zero mask row) must be
    # REFUSED, not silently diluted into the group mean (clamping its denominator to 1 would scale down the
    # real completions + change the objective).
    valid_tokens = completion_mask.to(policy_logprobs.dtype).sum(dim=-1)  # [G]
    if bool((valid_tokens < 1).any()):
        raise TrainerError(
            "every rollout completion must have at least one valid (unmasked) token - refusing an "
            "empty/failed rollout that would silently dilute the group objective"
        )

    valid = completion_mask > 0

    def _completion_mean(per_token: Any) -> Any:
        # per-completion mean over VALID tokens, then group-mean (length-unbiased, padding-free). Use
        # torch.where (NOT per_token * mask) so a padded cell is REPLACED by 0, not multiplied
        # (0 * NaN/inf == NaN would poison the whole group's mean).
        masked = torch.where(valid, per_token, torch.zeros_like(per_token))
        per_completion = masked.sum(dim=-1) / valid_tokens.to(per_token.dtype)
        return per_completion.mean()

    adv = advantages.unsqueeze(-1)  # [G, 1] -> broadcast across each completion's tokens
    # Mask the log-ratios BEFORE the nonlinear exp / expm1: an overflowing PAD value keeps the FORWARD loss
    # finite (via _completion_mean's output mask), but autograd would still flow 0 * exp'(pad) == 0 * inf ==
    # NaN into the policy gradient and corrupt the update. Substituting 0 at masked positions (exp(0)=1,
    # expm1(0)=0) keeps BOTH the forward and the gradient clean; the pad is then excluded from the mean.
    safe_logratio = torch.where(
        valid, policy_logprobs - old_logprobs, torch.zeros_like(policy_logprobs)
    )
    ratio = torch.exp(safe_logratio)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv
    pg_loss = _completion_mean(-torch.min(unclipped, clipped))
    # k3 KL in float32: expm1(x) - x == exp(x) - 1 - x, cancellation-free even for a tiny log-ratio.
    ref_logratio = (ref_logprobs - policy_logprobs).float()
    safe_ref_logratio = torch.where(valid, ref_logratio, torch.zeros_like(ref_logratio))
    kl = _completion_mean(torch.expm1(safe_ref_logratio) - safe_ref_logratio)
    loss = pg_loss + kl_coefficient * kl.to(pg_loss.dtype)
    if entropy_bonus:
        loss = loss - entropy_bonus * _completion_mean(entropy)
    return loss, kl


def token_logprobs_and_entropy(  # pragma: no cover - torch-only; verified by torch-guarded tests + GPU run
    logits: Any, target_ids: Any
) -> tuple[Any, Any]:
    """Per-token ``log P(target | context)`` and per-token entropy from causal-LM logits - the
    alignment-critical core of the rollout log-prob path, kept a small torch primitive so it is unit-tested
    (torch-guarded) rather than only GPU-proven. ``logits`` is ``[.., T, V]`` where ``logits[t]`` already
    predicts ``target_ids[t]`` (the CALLER applies the causal shift), ``target_ids`` is ``[.., T]``. Returns
    ``(logprobs [.., T], entropy [.., T])`` in float32 (softmax is precision-sensitive)."""
    import torch  # noqa: PLC0415

    logp = torch.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, target_ids.long().unsqueeze(-1)).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    return token_logp, entropy


def completion_token_mask(completion_targets: Any, eos_id: "int | list[int]") -> Any:
    """The ``[G, C]`` completion mask that keeps every generated token UP TO AND INCLUDING the first EOS and
    masks the padding after it - kept a small torch primitive so it is unit-tested (torch-guarded), not only
    GPU-proven. HF ``generate`` ends a completion with an EOS then right-pads with ``pad_id``; when the
    tokenizer has no dedicated pad token ``pad_id == eos_id``, so a naive ``targets != pad_id`` mask drops the
    REAL end-of-completion EOS (its policy gradient + KL vanish, and an immediate-EOS completion reads as ZERO
    valid tokens and is wrongly refused). ``eos_id`` is the COMPLETE stop set generation may end on (a list
    for multi-EOS chat models); keying on the first of ANY of them keeps that token scored and excludes only
    the trailing pad. A completion truncated at ``max_new_tokens`` with no EOS keeps every token. float32."""
    import torch  # noqa: PLC0415

    eos_ids = [eos_id] if isinstance(eos_id, int) else list(eos_id)
    eos_tensor = torch.tensor(
        eos_ids, device=completion_targets.device, dtype=completion_targets.dtype)
    is_eos = torch.isin(completion_targets, eos_tensor).to(torch.long)
    # EOS count STRICTLY before each position; valid iff none has occurred yet - so the first EOS is valid,
    # everything after it is not.
    eos_before = is_eos.cumsum(dim=-1) - is_eos
    return (eos_before == 0).to(torch.float32)


def _configured_stop_ids(policy_model: Any, tokenizer: Any) -> list[int]:  # pragma: no cover - integration
    """The set of end-of-sequence ids ``generate()`` actually stops on, so the completion mask keys on the
    SAME stop tokens generation honored. Prefer the model's ``generation_config.eos_token_id`` (a LIST for
    multi-EOS chat models such as Llama-3) when it is set - generate() honors it OVER the tokenizer's nominal
    eos, so unioning the two could make an ordinary generated tokenizer-eos wrongly terminate the mask. Fall
    back to the tokenizer's eos only when the generation config declares none, then to the pad id."""
    gen_cfg = getattr(policy_model, "generation_config", None)
    src = getattr(gen_cfg, "eos_token_id", None)
    if src is None:
        src = getattr(tokenizer, "eos_token_id", None)
    if isinstance(src, (list, tuple)):
        ids = [int(x) for x in src if x is not None]
    elif src is not None:
        ids = [int(src)]
    else:
        ids = []
    if not ids and tokenizer.pad_token_id is not None:
        ids.append(int(tokenizer.pad_token_id))
    return list(dict.fromkeys(ids))  # dedupe, order-stable


def _encode_rollout_prompt(
    tokenizer: Any, prompt: str, max_prompt_length: int | None, *, truncation_allowed: bool = False
) -> list[int]:  # pragma: no cover - tokenizer integration; proven by a GPU run
    """Tokenize a (chat-templated) rollout prompt. An over-length prompt is REFUSED unless a lossy policy
    is sealed (the no-silent-truncation invariant, as in the SFT/DPO workers); when allowed it left-
    truncates (keep the most recent context)."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if max_prompt_length is not None and len(prompt_ids) > max_prompt_length:
        if not truncation_allowed:
            raise TrainerError(
                f"a rollout prompt exceeds the sealed max_prompt_length={max_prompt_length} "
                f"({len(prompt_ids)} tokens); refusing to silently truncate - split/re-encode the prompt "
                f"or seal a lossy truncation policy."
            )
        prompt_ids = prompt_ids[-max_prompt_length:]
    return prompt_ids


def _rollout_completion_logprobs(  # pragma: no cover - torch integration; proven by a GPU run
    backbone: Any, lm_head_weight: Any, full_ids: Any, attention_mask: Any, prompt_len: int
) -> tuple[Any, Any, Any]:
    """Per-token policy log-probs + entropy over the COMPLETION tokens of a padded generation batch
    ``full_ids`` ``[G, L]`` (prompt of ``prompt_len`` then the sampled completion). A causal model's
    ``hidden[i]`` predicts token ``i+1``, so the completion tokens ``full_ids[:, prompt_len:]`` are predicted
    by hidden states ``[:, prompt_len-1:-1]`` - compute logits for ONLY those positions (never the whole
    ``[G, L, V]`` grid) and gather. Returns ``(logprobs [G, C], entropy [G, C], completion_targets [G, C])``."""
    import torch  # noqa: PLC0415

    hidden = backbone(input_ids=full_ids, attention_mask=attention_mask).last_hidden_state
    pred_hidden = hidden[:, prompt_len - 1 : -1, :]  # [G, C, H] - predicts the completion tokens
    completion_targets = full_ids[:, prompt_len:]  # [G, C]
    logits = torch.nn.functional.linear(pred_hidden, lm_head_weight)  # [G, C, V]
    logprobs, entropy = token_logprobs_and_entropy(logits, completion_targets)
    return logprobs, entropy, completion_targets


def run_rollout_training(  # pragma: no cover - generation + optional training-stack; proven by a GPU run
    policy_model: Any,
    tokenizer: Any,
    prompts: list[str],
    reward_scorer: Callable[[str, str], float],
    *,
    seq_len: int,
    max_new_tokens: int,
    group_size: int,
    max_steps: int,
    sampling_temperature: float = 1.0,
    sampling_top_p: float = 0.95,
    kl_coefficient: float = 0.05,
    clip_range: float = 0.2,
    entropy_bonus: float = 0.0,
    advantage_normalization: bool = True,
    max_prompt_length: int | None = None,
    truncation_allowed: bool = False,
    seed: int = 42,
    learning_rate: float = 5e-5,
    lr_scheduler: str = "constant",
    warmup_ratio: float = 0.0,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = float("inf"),
    optimizer: Any = None,
    stage_callback: StageCallback | None = None,
    step_callback: Callable[[int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """The harness's on-policy GRPO primitive (RL slice S5b). Gradient checkpointing is configured on the
    model by the worker (``prepare_model_for_kbit_training``), so this primitive does not toggle it. The
    sealed ``seed`` is applied before the stochastic rollout sampling so the run is reproducible, and an
    over-length prompt is refused unless ``truncation_allowed`` (the no-silent-truncation invariant). Each optimizer step, for each prompt in the
    accumulation window: SAMPLE a group of ``group_size`` completions from the current policy, SCORE each
    with ``reward_scorer`` (the served reward model), compute the group-relative advantage
    (:func:`grpo_group_advantage`), then update the policy with the clipped surrogate + KL-to-FROZEN-reference
    (:func:`grpo_policy_loss`). The reference is the frozen base reached via ``disable_adapter`` (the DPO
    pattern), so a bias-free adapter is required (``disable_adapter`` does not restore trained biases). Returns
    an evidence bundle (per-step loss + rollouts + mean reward + KL + entropy + mean advantage) the worker
    replays into the RolloutExecutionTracker. Sealed hyperparameters are HONORED, not defaulted."""
    import torch  # noqa: PLC0415

    if not prompts:
        raise TrainerError("rollout training requires at least one prompt (got an empty set).")
    if max_steps < 1:
        raise TrainerError(f"rollout training requires max_steps >= 1 (got {max_steps}).")
    if group_size < 2:
        raise TrainerError(f"GRPO requires a rollout group of at least 2 (got group_size={group_size}).")
    if gradient_accumulation_steps < 1:
        raise TrainerError(
            f"gradient_accumulation_steps must be >= 1 (got {gradient_accumulation_steps}).")

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    backbone, lm_head_weight = _causal_backbone_and_head(policy_model)
    trainable = [p for p in policy_model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainerError(
            "on-policy RL has no trainable parameters - attach a PEFT policy adapter before training.")
    # The KL reference is the frozen base via disable_adapter(); a trained LoRA BIAS is NOT reverted by
    # disable_adapter, so a bias-carrying adapter makes the reference drift from the frozen base. Refuse it.
    for adapter_name, adapter_cfg in getattr(policy_model, "peft_config", {}).items():
        if getattr(adapter_cfg, "bias", "none") not in (None, "none"):
            raise TrainerError(
                f"on-policy RL requires a bias-free adapter, but '{adapter_name}' has bias="
                f"{adapter_cfg.bias!r}: disable_adapter() does not restore trained biases, so the KL "
                f"reference would not be the frozen base. Seal the adapter with bias='none'."
            )
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    # Build + step the SEALED LR schedule (the custom loop must honor lr_scheduler + warmup_ratio, else the
    # manifest claims a linear/cosine+warmup trajectory while the LR stays constant - irreproducible).
    from transformers import get_scheduler  # noqa: PLC0415

    scheduler = get_scheduler(
        lr_scheduler, optimizer=optimizer,
        # Ceiling conversion, matching TrainingArguments.get_warmup_steps: a positive warmup_ratio must not
        # round down to zero warmup on a short run (e.g. 12 steps * 0.03 -> 1, not 0).
        num_warmup_steps=math.ceil(warmup_ratio * max_steps), num_training_steps=max_steps)
    device = next(policy_model.parameters()).device
    cuda_device = device if getattr(device, "type", None) == "cuda" else None
    pad_id = tokenizer.pad_token_id
    stop_ids = _configured_stop_ids(policy_model, tokenizer)  # the full EOS set generate() may stop on
    prior_use_cache = getattr(policy_model.config, "use_cache", None)

    _stage("training", f"GRPO at group_size={group_size}, max_new_tokens={max_new_tokens}")
    dropout_neutralized = disable_dropout(policy_model)  # deterministic ref + policy log-probs
    torch.manual_seed(seed)  # honor the sealed seed so the stochastic rollout sampling is reproducible
    if cuda_device is not None:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(cuda_device)
    losses: list[float] = []
    mean_rewards: list[float] = []
    kls: list[float] = []
    entropies: list[float] = []
    mean_advantages: list[float] = []
    grad_norms: list[float] = []
    rollouts_per_step: list[int] = []
    prompt_cursor = 0
    checked = False
    for step in range(max_steps):
        optimizer.zero_grad()
        micro_loss = 0.0
        micro_reward = 0.0
        micro_kl = 0.0
        micro_entropy = 0.0
        micro_adv = 0.0
        micro_rollouts = 0
        for _micro in range(gradient_accumulation_steps):
            prompt = prompts[prompt_cursor % len(prompts)]
            prompt_cursor += 1
            prompt_ids = _encode_rollout_prompt(
                tokenizer, prompt, max_prompt_length, truncation_allowed=truncation_allowed)
            prompt_len = len(prompt_ids)
            # --- SAMPLE a group of completions from the current policy (no grad, cache on) ---
            policy_model.eval()
            policy_model.config.use_cache = True
            prompt_tensor = torch.tensor([prompt_ids], device=device)
            with torch.no_grad():
                generated = policy_model.generate(
                    prompt_tensor,
                    do_sample=True,
                    temperature=sampling_temperature,
                    top_p=sampling_top_p,
                    max_new_tokens=max_new_tokens,
                    num_return_sequences=group_size,
                    pad_token_id=pad_id,
                )  # [G, prompt_len + C]
            # --- SCORE each completion with the served reward model ---
            rewards = [
                float(
                    reward_scorer(
                        prompt,
                        tokenizer.decode(generated[i, prompt_len:], skip_special_tokens=True),
                    )
                )
                for i in range(generated.shape[0])
            ]
            advantages = grpo_group_advantage(rewards, normalize=advantage_normalization)
            adv_tensor = torch.tensor(advantages, device=device, dtype=torch.float32)
            # --- RECOMPUTE policy log-probs WITH grad + the frozen reference (disable_adapter) ---
            policy_model.train()
            policy_model.config.use_cache = False
            attention_mask = (generated != pad_id).long()
            attention_mask[:, :prompt_len] = 1  # the prompt is always attended (pad==eos safe)
            policy_logp, entropy, completion_targets = _rollout_completion_logprobs(
                backbone, lm_head_weight, generated, attention_mask, prompt_len)
            # Mask keyed on the FIRST of ANY configured EOS (not != pad_id): with pad==eos the real
            # end-of-completion EOS must stay scored, and an immediate-EOS completion must count as one valid
            # token, not zero.
            completion_mask = completion_token_mask(completion_targets, stop_ids).to(policy_logp.dtype)
            # old_logp is the SAMPLING-policy log-prob (same weights as this pre-update forward, dropout off),
            # so the ratio is 1 at this single update - clip_range is correctly APPLIED but inert under one
            # update per rollout. It binds only with mini-epoch reuse of these rollouts (a future enhancement);
            # the KL-to-reference term is what regularizes each single-step update here.
            old_logp = policy_logp.detach()
            with torch.no_grad(), policy_model.disable_adapter():
                ref_logp, _ref_entropy, _ = _rollout_completion_logprobs(
                    backbone, lm_head_weight, generated, attention_mask, prompt_len)
            if not checked:
                if not policy_logp.requires_grad:
                    raise TrainerError("policy log-probs do not require grad - the adapter is not trainable.")
                if ref_logp.requires_grad:
                    raise TrainerError("the frozen reference leaked into autograd (ref log-probs require grad).")
            loss, kl = grpo_policy_loss(
                policy_logp, old_logp, ref_logp, adv_tensor, completion_mask,
                clip_range=clip_range, kl_coefficient=kl_coefficient,
                entropy=entropy, entropy_bonus=entropy_bonus)
            if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(kl)):
                raise TrainerError(
                    f"on-policy RL produced a non-finite loss/KL at step {step} - refusing to update the "
                    f"policy (check rewards, precision, or KL).")
            (loss / gradient_accumulation_steps).backward()
            if not checked:
                leaked = sum(
                    1 for p in policy_model.parameters() if p.grad is not None and not p.requires_grad)
                if leaked:
                    raise TrainerError(f"GRPO backward leaked gradient into {leaked} frozen parameter(s).")
                checked = True
            micro_loss += loss.item()
            micro_reward += sum(rewards) / len(rewards)
            micro_kl += kl.item()
            # entropy over valid completion tokens (mean), for the evidence
            valid = completion_mask.sum().clamp(min=1.0)
            micro_entropy += float((entropy * completion_mask).sum() / valid)
            micro_adv += sum(advantages) / len(advantages)
            micro_rollouts += int(generated.shape[0])
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)))
        optimizer.step()
        scheduler.step()  # advance the sealed LR schedule once per optimizer step
        step_loss = micro_loss / gradient_accumulation_steps
        losses.append(step_loss)
        if step_callback is not None:
            step_callback(len(losses), float(step_loss))
        if should_cancel is not None and should_cancel():
            raise WorkerCancelledError("run cancelled by operator")
        mean_rewards.append(micro_reward / gradient_accumulation_steps)
        kls.append(micro_kl / gradient_accumulation_steps)
        entropies.append(micro_entropy / gradient_accumulation_steps)
        mean_advantages.append(micro_adv / gradient_accumulation_steps)
        rollouts_per_step.append(micro_rollouts)
    if prior_use_cache is not None:
        policy_model.config.use_cache = prior_use_cache
    peak_gib = (
        torch.cuda.max_memory_allocated(cuda_device) / (1024**3) if cuda_device is not None else 0.0
    )
    return {
        "losses": losses,
        "mean_rewards": mean_rewards,
        "kls": kls,
        "entropies": entropies,
        "mean_advantages": mean_advantages,
        "rollouts_per_step": rollouts_per_step,
        "grad_norms": grad_norms,
        "final_grad_norm": grad_norms[-1] if grad_norms else 0.0,
        "peak_gib": peak_gib,
        "dropout_modules_neutralized": dropout_neutralized,
    }


def evaluate_rollout_reward(  # pragma: no cover - generation + optional training-stack; proven by a GPU run
    policy_model: Any,
    tokenizer: Any,
    prompts: list[str],
    reward_scorer: Callable[[str, str], float],
    *,
    max_new_tokens: int,
    sampling_temperature: float = 1.0,
    sampling_top_p: float = 0.95,
    max_prompt_length: int | None = None,
    truncation_allowed: bool = False,
    use_reference: bool = False,
    stage_callback: StageCallback | None = None,
) -> dict[str, Any]:
    """Held-out mean reward - ONE GREEDY (deterministic) completion per prompt, scored by the served reward
    model. With ``use_reference=True`` the adapter is DISABLED (the frozen base = the pre-RL policy), giving
    the BASELINE reward; the lift ``policy - baseline`` under a bounded KL is the on-policy PROMOTION GATE.
    Greedy decoding is deliberate: the lift must reflect the WEIGHT change, not sampling noise - with
    ``do_sample=True`` the policy and reference draw different stochastic completions and a small held-out
    split (down to the permitted single held-out prompt) could admit a run purely on noise. A pure
    measurement: eval mode, no optimizer, no backward."""
    import torch  # noqa: PLC0415

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    was_training = policy_model.training
    prior_use_cache = getattr(policy_model.config, "use_cache", None)
    policy_model.eval()
    policy_model.config.use_cache = True
    device = next(policy_model.parameters()).device
    pad_id = tokenizer.pad_token_id
    rewards: list[float] = []
    _stage("held_out_eval", f"scoring {len(prompts)} held-out prompts (reference={use_reference})")

    def _score_all() -> None:
        with torch.no_grad():
            for prompt in prompts:
                prompt_ids = _encode_rollout_prompt(
                    tokenizer, prompt, max_prompt_length, truncation_allowed=truncation_allowed)
                prompt_tensor = torch.tensor([prompt_ids], device=device)
                generated = policy_model.generate(
                    prompt_tensor, do_sample=False,
                    max_new_tokens=max_new_tokens, pad_token_id=pad_id)
                text = tokenizer.decode(generated[0, len(prompt_ids):], skip_special_tokens=True)
                rewards.append(float(reward_scorer(prompt, text)))

    try:
        if use_reference:
            with policy_model.disable_adapter():
                _score_all()
        else:
            _score_all()
    finally:
        if was_training:
            policy_model.train()
        if prior_use_cache is not None:
            policy_model.config.use_cache = prior_use_cache
    n = len(rewards)
    return {"n": n, "mean_reward": (sum(rewards) / n) if n else 0.0}


def evaluate_rollout_kl(  # pragma: no cover - generation + optional training-stack; proven by a GPU run
    policy_model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    max_prompt_length: int | None = None,
    truncation_allowed: bool = False,
    seed: int = 42,
    stage_callback: StageCallback | None = None,
) -> float:
    """The MAX per-completion KL to the frozen reference over held-out prompts - the on-policy safety-rail
    signal the success gate re-checks (a policy that stayed within the KL bound has not reward-hacked /
    collapsed). The k3 estimator is unbiased ONLY for actions drawn from the SAME distribution its log-probs
    score, so completions are sampled from the UNFILTERED policy (``temperature=1.0``, ``top_p=1.0``) - not
    greedy, and not the training temperature/nucleus - with the sealed ``seed`` for reproducibility; each is
    then scored under BOTH the policy and the reference (``disable_adapter``) with the SAME float32 k3 KL the
    loss uses. (Greedy tokens report ~zero KL even when the policy moved mass off the argmax; a truncated/
    tempered sample estimates the KL of the WRONG distribution and could hide tail divergence - either way the
    bounded-KL gate could admit a collapsed or drifted policy.)"""
    import torch  # noqa: PLC0415

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    backbone, lm_head_weight = _causal_backbone_and_head(policy_model)
    was_training = policy_model.training
    prior_use_cache = getattr(policy_model.config, "use_cache", None)
    policy_model.eval()
    device = next(policy_model.parameters()).device
    cuda_device = device if getattr(device, "type", None) == "cuda" else None
    pad_id = tokenizer.pad_token_id
    stop_ids = _configured_stop_ids(policy_model, tokenizer)  # the full EOS set generate() may stop on
    torch.manual_seed(seed)  # reproducible policy samples for the k3 KL estimate
    if cuda_device is not None:
        torch.cuda.manual_seed_all(seed)
    max_kl = 0.0
    _stage("held_out_kl", f"measuring held-out KL over {len(prompts)} prompts")
    try:
        with torch.no_grad():
            for prompt in prompts:
                prompt_ids = _encode_rollout_prompt(
                    tokenizer, prompt, max_prompt_length, truncation_allowed=truncation_allowed)
                prompt_len = len(prompt_ids)
                policy_model.config.use_cache = True
                # SAMPLED from the UNFILTERED policy (temperature=1.0, top_p=1.0), seeded: the k3 estimator
                # below is unbiased only for actions drawn from the same distribution its log-probs score.
                # One completion per prompt, then scored under BOTH policy and reference (matched).
                generated = policy_model.generate(
                    torch.tensor([prompt_ids], device=device), do_sample=True,
                    temperature=1.0, top_p=1.0,
                    max_new_tokens=max_new_tokens, pad_token_id=pad_id)
                policy_model.config.use_cache = False
                attention_mask = (generated != pad_id).long()
                attention_mask[:, :prompt_len] = 1
                policy_logp, _entropy, targets = _rollout_completion_logprobs(
                    backbone, lm_head_weight, generated, attention_mask, prompt_len)
                with policy_model.disable_adapter():
                    ref_logp, _r, _t = _rollout_completion_logprobs(
                        backbone, lm_head_weight, generated, attention_mask, prompt_len)
                mask = completion_token_mask(targets, stop_ids)
                valid = float(mask.sum())
                if valid < 1.0:
                    continue  # a zero-length completion (no generated tokens) has no KL to contribute
                # Mask the log-ratio BEFORE expm1 (same 0*inf=NaN guard as grpo_policy_loss): a padded cell
                # with an extreme divergence must be replaced by 0, not multiplied.
                raw = (ref_logp - policy_logp).float()
                safe = torch.where(mask > 0, raw, torch.zeros_like(raw))
                per_token_kl = torch.where(
                    mask > 0, torch.expm1(safe) - safe, torch.zeros_like(safe))
                kl = float(per_token_kl.sum() / valid)
                max_kl = max(max_kl, kl)
    finally:
        if was_training:
            policy_model.train()
        if prior_use_cache is not None:
            policy_model.config.use_cache = prior_use_cache
    return max_kl


class SealedLaneDataRefusal(TrainerError):
    """The sealed data policy refused a DPO, reward, or rollout dataset during pre-weight preflight.

    policy_refusal is True only when the sealed no-truncation policy itself refused (over-length
    pair or prompt), where --allow-truncation could admit it. Structural or formatter failures set
    policy_refusal=False so remediation never suggests truncation.
    """

    def __init__(self, message: str, *, policy_refusal: bool = False) -> None:
        super().__init__(message)
        self.policy_refusal = policy_refusal


@dataclass(frozen=True)
class SealedLaneTokenCoverage:
    """Structured token-coverage record for DPO, reward, and rollout pre-weight preflights."""

    configuration_hash: str
    truncation_permitted: bool
    sealed_rows: int
    unrenderable_rows: int
    ledger: TokenCoverageLedger

    def evidence(self) -> dict[str, Any]:
        from corpus_studio.platform.execution_config import canonical_sha256  # noqa: PLC0415

        ledger = self.ledger.model_dump(mode="json")
        return {
            "execution_configuration_hash": self.configuration_hash,
            "truncation_policy": "allow" if self.truncation_permitted else "refuse",
            "sealed_rows": self.sealed_rows,
            "unrenderable_rows": self.unrenderable_rows,
            "ledger": ledger,
            "ledger_sha256": canonical_sha256(ledger),
        }

    def summary(self) -> str:
        evidence = self.evidence()
        ledger = self.ledger
        return (
            f"token coverage for execution {self.configuration_hash}: "
            f"policy={evidence['truncation_policy']} rows={self.sealed_rows} "
            f"examples={ledger.n_examples} seq_len={ledger.seq_len} "
            f"input_tokens={ledger.input_tokens_total} retained_tokens={ledger.retained_tokens} "
            f"dropped_tokens={ledger.dropped_tokens} supervised_dropped={ledger.supervised_dropped} "
            f"severed_examples={ledger.boundary_severances} "
            f"unrenderable_rows={self.unrenderable_rows} ledger_sha256={evidence['ledger_sha256']}"
        )


def preflight_preference_dataset(
    pairs: Sequence[Mapping[str, str]],
    *,
    tokenizer: Any,
    max_length: int,
    max_prompt_length: int | None,
    truncation_allowed: bool,
    configuration_hash: str,
    stage_callback: StageCallback | None = None,
) -> SealedLaneTokenCoverage:
    """Torch-free pre-weight preflight for DPO and reward preference pairs (train + held-out)."""

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    _stage("dataset_formatting", f"checking {len(pairs)} preference pairs for structural defects")
    try:
        refuse_degenerate_preference_pairs(pairs)
    except TrainerError as exc:
        raise SealedLaneDataRefusal(str(exc), policy_refusal=False) from exc

    _stage("truncation_analysis", f"tokenizing {len(pairs)} preference pairs for coverage preflight")
    try:
        lengths = [
            PreferencePairTokens(
                prompt_tokens=len(tokenizer(pair["prompt"], add_special_tokens=False)["input_ids"]),
                chosen_response_tokens=(
                    len(tokenizer(pair["chosen"], add_special_tokens=False)["input_ids"]) + 1
                ),
                rejected_response_tokens=(
                    len(tokenizer(pair["rejected"], add_special_tokens=False)["input_ids"]) + 1
                ),
            )
            for pair in pairs
        ]
    except Exception as exc:  # noqa: BLE001 - normalize third-party tokenizer failures
        raise SealedLaneDataRefusal(
            f"preference tokenization failed during preflight: {exc}", policy_refusal=False
        ) from exc

    if max_prompt_length is not None:
        over = [i for i, length in enumerate(lengths) if length.prompt_tokens > max_prompt_length]
        if over and not truncation_allowed:
            raise SealedLaneDataRefusal(
                f"{len(over)} pair(s) exceed the sealed max_prompt_length={max_prompt_length} "
                f"(first at index {over[0]}); the prompt would be cut - split or re-encode the "
                "data, or seal a lossy policy.",
                policy_refusal=True,
            )
    try:
        ledger = refuse_preference_truncation(
            lengths, max_length, truncation_allowed=truncation_allowed
        )
    except TrainerError as exc:
        raise SealedLaneDataRefusal(str(exc), policy_refusal=True) from exc

    return SealedLaneTokenCoverage(
        configuration_hash=configuration_hash,
        truncation_permitted=truncation_allowed,
        sealed_rows=len(pairs),
        unrenderable_rows=0,
        ledger=ledger,
    )


def preflight_rollout_prompts(
    prompts: Sequence[str],
    *,
    tokenizer: Any,
    max_prompt_length: int,
    truncation_allowed: bool,
    configuration_hash: str,
    stage_callback: StageCallback | None = None,
) -> SealedLaneTokenCoverage:
    """Torch-free pre-weight preflight for on-policy RL rollout prompts (train + held-out)."""

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    _stage("truncation_analysis", f"tokenizing {len(prompts)} rollout prompts for coverage preflight")
    spans: list[ExampleTokenSpan] = []
    over: list[tuple[int, int]] = []
    try:
        for index, prompt in enumerate(prompts):
            ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            n = len(ids)
            if n == 0:
                raise SealedLaneDataRefusal(
                    f"rollout prompt at index {index} tokenized to zero tokens",
                    policy_refusal=False,
                )
            dropped = max(0, n - max_prompt_length)
            if dropped > 0:
                over.append((index, n))
            spans.append(
                ExampleTokenSpan(
                    total_tokens=n,
                    supervised_tokens=n,
                    dropped_supervised_tokens=dropped,
                )
            )
    except SealedLaneDataRefusal:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize third-party tokenizer failures
        raise SealedLaneDataRefusal(
            f"rollout prompt tokenization failed during preflight: {exc}", policy_refusal=False
        ) from exc

    if over and not truncation_allowed:
        first_idx, first_len = over[0]
        raise SealedLaneDataRefusal(
            f"{len(over)} rollout prompt(s) exceed the sealed max_prompt_length={max_prompt_length} "
            f"(first at index {first_idx} with {first_len} tokens); shorten the prompts, raise the "
            "sealed prompt budget, or seal a lossy policy.",
            policy_refusal=True,
        )
    ledger = compute_token_coverage(spans, max_prompt_length)
    return SealedLaneTokenCoverage(
        configuration_hash=configuration_hash,
        truncation_permitted=truncation_allowed,
        sealed_rows=len(prompts),
        unrenderable_rows=0,
        ledger=ledger,
    )


class SftDataPolicyRefusal(TrainerError):
    """The sealed no-truncation policy refused the SFT dataset: a row renders to nothing, or a row drops
    supervised tokens past the sealed sequence length. Only different data, a longer sealed sequence, or
    a sealed lossy policy admits it, unlike a formatter or tokenizer failure, which no policy fixes."""


@dataclass(frozen=True)
class SftDatasetPreflight:
    """What the full-content SFT preflight measured over every sealed row.

    ``texts`` is index-aligned with the input rows; ``""`` marks a row that rendered to nothing (only
    possible when truncation is allowed, otherwise the preflight refuses it). ``token_ids`` holds the
    exact, untruncated ids measured for each RENDERED text, in order, when the caller asked to keep them,
    so a caller that trains those ids trains exactly what the ledger counted."""

    texts: list[str]
    report: TruncationReport
    ledger: TokenCoverageLedger
    unrenderable_rows: int
    token_ids: list[list[int]] | None


def preflight_sft_dataset(
    rows: Sequence[dict[str, Any]],
    *,
    dataset_format: str,
    sequence_len: int,
    truncation_allowed: bool,
    tokenizer: Any,
    encode: Callable[[str], Sequence[int]] | None = None,
    keep_token_ids: bool = False,
    stage_callback: StageCallback | None = None,
) -> SftDatasetPreflight:
    """The full-content SFT preflight shared by the adapter SFT and full-parameter SFT lanes.

    Formats every row with the sealed formatter and the bound tokenizer (chat template included),
    refuses rows that render to nothing, tokenizes every rendered row at FULL length, and refuses any
    dropped supervised token through the token-coverage ledger, unless ``truncation_allowed`` (a
    sealed lossy policy), in which case the drops are reported on stderr. Callers run it before any
    model weights are allocated.

    ``encode`` maps one rendered text to its ids; by default ``tokenizer(text)["input_ids"]``. A caller
    that builds its own training rows passes an explicit full-length encode and ``keep_token_ids`` so
    the ids it trains are the ids measured here (one tokenization, never a second, possibly different
    one).

    A callback fires only after actual rows complete. At most
    ``_MAX_PREFLIGHT_PROGRESS_EVENTS`` progress events are emitted per phase, so a hung formatter or
    tokenizer cannot be concealed by an independent liveness loop or unbounded event spam.
    """

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    def _interval(total: int) -> int:
        return max(
            1,
            (total + _MAX_PREFLIGHT_PROGRESS_EVENTS - 1)
            // _MAX_PREFLIGHT_PROGRESS_EVENTS,
        )

    total_rows = len(rows)
    formatting_interval = _interval(total_rows)
    texts: list[str] = []
    _stage("dataset_formatting", f"formatting {total_rows} sealed dataset rows")
    try:
        for index, row in enumerate(rows, start=1):
            texts.append(format_example_text(row, dataset_format, tokenizer))
            if index % formatting_interval == 0 or index == total_rows:
                _stage("dataset_formatting", f"formatted {index}/{total_rows} dataset rows")
    except TrainerError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize formatter failures.
        raise TrainerError(f"full-dataset formatting failed: {exc}") from exc
    _stage("dataset_formatting", f"formatted all {total_rows} dataset rows")

    rendered = [text for text in texts if text]
    rendered_count = len(rendered)
    # A row that renders to "" is dropped downstream. Refusing here (unless a lossy policy was sealed)
    # keeps the run from silently training on a subset while provenance seals total_rows - the same
    # no-silent-truncation stance the token-coverage ledger takes below (#565).
    drop_refusal = unrenderable_row_refusal(
        total_rows, rendered_count, dataset_format=dataset_format
    )
    if drop_refusal is not None:
        if not truncation_allowed:
            raise SftDataPolicyRefusal(drop_refusal.removeprefix("REFUSED: "))
        print(drop_refusal, file=sys.stderr)
    truncation_interval = _interval(rendered_count)
    lengths: list[int] = []
    kept: list[list[int]] = []
    _stage(
        "truncation_analysis",
        f"tokenizing all {rendered_count} rendered rows for truncation analysis",
    )
    try:
        for index, text in enumerate(rendered, start=1):
            ids = encode(text) if encode is not None else tokenizer(text)["input_ids"]
            lengths.append(len(ids))
            if keep_token_ids:
                kept.append(list(ids))
            if index % truncation_interval == 0 or index == rendered_count:
                _stage(
                    "truncation_analysis",
                    f"tokenized {index}/{rendered_count} rendered rows",
                )
        report = analyze_truncation(lengths, sequence_len)
        # Token-level coverage ledger - the no-silent-truncation authority (PR #618), now the gate.
        # Until the first-party trainer applies a completion-only loss mask, the loss covers the whole
        # rendered text, so supervised_tokens == total_tokens and dropped_supervised is exactly the
        # right-truncated tail. That makes this a strict superset of the example-level check: ANY
        # over-length example severs supervised tokens and refuses (it never weakens the old gate).
        spans = [
            ExampleTokenSpan(
                total_tokens=length,
                supervised_tokens=length,
                dropped_supervised_tokens=max(0, length - sequence_len),
            )
            for length in lengths
        ]
        ledger = compute_token_coverage(spans, sequence_len)
        refusal = token_coverage_refusal(ledger)
        if refusal is not None:
            if not truncation_allowed:
                raise SftDataPolicyRefusal(refusal.removeprefix("REFUSED: "))
            # Operator opted into a lossy policy at plan time: record it, do not raise.
            print(refusal, file=sys.stderr)
            warning = truncation_warning(report)
            if warning:
                print(warning, file=sys.stderr)
    except TrainerError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize tokenizer failures.
        raise TrainerError(f"full-dataset truncation analysis failed: {exc}") from exc
    _stage(
        "truncation_analysis",
        f"verified {rendered_count} rendered rows; maximum {report.max_tokens} tokens",
    )
    return SftDatasetPreflight(
        texts=texts,
        report=report,
        ledger=ledger,
        unrenderable_rows=total_rows - rendered_count,
        token_ids=kept if keep_token_ids else None,
    )


def _prepare_training_texts(
    rows: list[dict[str, Any]],
    config: TrainRunConfig,
    tokenizer: Any,
    *,
    stage_callback: StageCallback | None = None,
) -> tuple[list[str], TruncationReport]:
    """The adapter SFT lane's view of :func:`preflight_sft_dataset`: the sealed format, sequence length
    and truncation policy come from ``config``, the tokenizer measures with its default call, and only
    the rendered texts and the example-level report are returned."""
    preflight = preflight_sft_dataset(
        rows,
        dataset_format=config.dataset_format,
        sequence_len=config.sequence_len,
        truncation_allowed=config.truncation_allowed,
        tokenizer=tokenizer,
        stage_callback=stage_callback,
    )
    return preflight.texts, preflight.report


def resolve_run_plan(config: TrainRunConfig, report: Any) -> dict[str, Any]:
    """Decide device + quantization from the runtime report, or raise a clean :class:`TrainerError`.

    Quantization is precision-driven: ``quantization_mode == "none"`` (16-/32-bit LoRA on an
    unquantized base) does not quantize, so it needs neither bitsandbytes nor the full ``ready`` set;
    a quantized mode (nf4/fp4/int8) does. CPU toy → CPU, no quantization (needs only
    ``cpu_toy_ready``). Real quantized run → CUDA + the full ``ready`` set (deps + GPU + bitsandbytes);
    real unquantized run → CUDA + the CPU-toy dep set + a GPU (bitsandbytes not required)."""
    if config.cpu_toy:
        if not report.cpu_toy_ready:
            raise TrainerEnvironmentError(
                "CPU toy training needs torch + transformers + peft + trl + datasets + accelerate. "
                f"{INSTALL_HINT}"
            )
        return {"device": "cpu", "quantize": False}

    quantize = config.quantization_mode != "none"
    if quantize:
        if not report.ready:
            raise TrainerEnvironmentError(
                "A quantized (4-bit/8-bit) GPU run needs the full [train] runtime + a CUDA GPU + "
                f"bitsandbytes. Run 'corpus-studio train-check' to see what's missing. {INSTALL_HINT} "
                "(or pass --cpu-toy to smoke-test the pipeline on CPU)."
            )
    elif not (report.cpu_toy_ready and report.gpu.available):
        raise TrainerEnvironmentError(
            "An unquantized (16-bit/32-bit) GPU run needs torch + transformers + peft + trl + "
            "datasets + accelerate and a CUDA GPU. Run 'corpus-studio train-check' to see what's "
            f"missing. {INSTALL_HINT} (or pass --cpu-toy to smoke-test the pipeline on CPU)."
        )
    return {"device": "cuda", "quantize": quantize}


# Blackwell (RTX 50-series) is sm_120 → compute-capability major 12. The fused FLASH SDPA backward
# deadlocks there ONLY under the native-Windows WDDM driver model — the canonical rule lives in
# corpus_studio.platform.host_platform.flash_sdpa_deadlocks; kept as a plain check here so the trainer
# stays decoupled from the platform layer (which sits above it).
_BLACKWELL_CAPABILITY_MAJOR = 12


def resolve_attention_implementation(
    explicit: str | None,
    device_capability_major: int | None,
    *,
    native_windows: bool = False,
) -> tuple[str | None, bool]:
    """Decide the attention backend for ``from_pretrained``. PURE + unit-tested.

    Returns ``(attn_implementation, disable_flash_sdp)``:
    * an **explicit** choice (config / CLI ``--attn-implementation``) always wins, with no SDP toggling
      — the user owns it;
    * else on **native Windows (WDDM) + Blackwell** (sm_120) → ``(None, True)``: keep transformers'
      default SDPA but signal the caller to DISABLE the fused flash SDP backend — the only kernel that
      deadlocks there (mem-efficient + math are safe), so SDPA uses a non-deadlocking kernel;
    * else ``(None, False)`` - no forced change. This includes WSL and bare Linux because the known
      refusal is specific to Windows WDDM. Leaving a kernel enabled is not proof it works: the
      environment capability probe remains authoritative. WSL has separate passing evidence;
      bare-Linux RTX 5070 behavior is unverified.
    """
    if explicit:
        return explicit, False
    blackwell = device_capability_major is not None and device_capability_major >= _BLACKWELL_CAPABILITY_MAJOR
    if native_windows and blackwell:
        return None, True
    return None, False


def _list_checkpoints(output_dir: Path) -> list[str]:
    if not output_dir.is_dir():
        return []
    return sorted(str(p) for p in output_dir.glob("checkpoint-*") if p.is_dir())


# The dependency-light unit gate deliberately omits torch/Transformers/PEFT/TRL.  This orchestration
# body is exercised only by the managed worker smoke/integration lane; its pure configuration,
# immutable-input, placement, precision, and policy helpers are unit-tested independently.  Keeping
# it out of unit-coverage accounting also avoids implying that a passing core gate verified training
# hardware or the optional stack.
def run_training(  # pragma: no cover - optional training-stack integration
    config: TrainRunConfig,
    *,
    progress_callback: ProgressCallback | None = None,
    stage_callback: StageCallback | None = None,
    token_callback: TokenCallback | None = None,
    checkpoint_bound: CheckpointBoundIdentities | None = None,
    source_run_id: str | None = None,
    checkpoints_root: str | None = None,
    resume: CheckpointResumeRequest | None = None,
    worker_wheel_sha256: str | None = None,
) -> TrainResult:
    """Run the training. Lazy-imports the heavy stack; verified via the CPU toy path (a real GPU QLoRA
    can only be user-smoke-tested). Raises :class:`TrainerError` if the runtime can't run the request.
    ``stage_callback(name, message)`` fires for stable dataset verification, formatting, full-corpus
    tokenization, tokenizer/model-load boundaries, and later setup milestones. Row and byte progress
    is emitted synchronously by the work thread. Model loading has true start/end events and a bounded
    supervisor deadline; no independent heartbeat can make a stuck load look healthy.
    """

    def _stage(name: str, message: str) -> None:
        if stage_callback is not None:
            stage_callback(name, message)

    checkpoint_policy = resolve_checkpoint_execution_policy(config)
    if checkpoint_policy.enabled and (
        checkpoint_bound is None or source_run_id is None or checkpoints_root is None
    ):
        # An unreachable control is not a control: a checkpoint-enabled run MUST have received the sealed
        # bound identities + a source run id + a checkpoints root from the runner. Fail closed rather than
        # silently run without writing the exact-lineage checkpoints the sealed policy requires.
        raise TrainerError(
            "a checkpoint-enabled run requires sealed checkpoint identities, a source run id, and a "
            "checkpoints root; none may be derived inside the trainer"
        )

    from corpus_studio.training.sealed_inputs import bounded_byte_progress  # noqa: PLC0415

    _dataset_progress = bounded_byte_progress(
        lambda message: _stage("dataset_verification", message),
        max_events=_MAX_PREFLIGHT_PROGRESS_EVENTS,
    )

    if config.execution_configuration_hash is not None:
        _stage("dataset_verification", "reading and hashing the sealed dataset once")
    dataset_bytes = verify_sealed_runtime(
        config,
        dataset_progress_callback=(
            _dataset_progress if config.execution_configuration_hash is not None else None
        ),
    )
    if config.execution_configuration_hash is not None and config.export_format != "adapter_peft":
        raise TrainerError("the first-party resolved executor can emit only a PEFT adapter")
    if config.execution_configuration_hash is not None:
        if dataset_bytes is None:  # pragma: no cover - sealed verification always returns bytes.
            raise TrainerError("sealed dataset verification returned no stable bytes")
        try:
            rows = list(read_jsonl_bytes(dataset_bytes))
        except ValueError as exc:
            raise TrainerError(f"sealed dataset is invalid: {exc}") from exc
        finally:
            del dataset_bytes
        _stage(
            "dataset_verification",
            f"verified and parsed {len(rows)} sealed dataset rows",
        )
        _stage(
            "execution_config_verified",
            f"verified resolved execution {config.execution_configuration_hash}",
        )
    else:
        rows = list(read_jsonl(Path(config.dataset_path)))
    if config.dataset_format == "trace":
        from corpus_studio.platform.trace_records import (  # noqa: PLC0415
            check_trace_dataset_for_training,
        )
        from corpus_studio.providers.overrides import load_overrides  # noqa: PLC0415

        trace_check = check_trace_dataset_for_training(
            rows,
            provider_overrides=load_overrides(Path(config.dataset_path).parent),
        )
        if not trace_check.ready:
            preview = "; ".join(trace_check.blocked[:10])
            remainder = len(trace_check.blocked) - min(len(trace_check.blocked), 10)
            suffix = f"; plus {remainder} more issue(s)" if remainder else ""
            raise TrainerError(f"Trace dataset is not training-ready: {preview}{suffix}")
        if trace_check.legacy_rows:
            print(
                f"[WARNING] {trace_check.legacy_rows} legacy trace row(s) are unsealed and have no "
                "review provenance; migrate and review them for the versioned safety gate.",
                file=sys.stderr,
            )
    runtime_report = probe_training_runtime()
    if config.execution_configuration_hash is not None:
        quantize = config.quantization_mode != "none"
        if config.cpu_toy:
            if not runtime_report.cpu_toy_ready:
                raise TrainerEnvironmentError(
                    "the sealed CPU-toy runtime packages are not usable in this worker"
                )
        else:
            if not runtime_report.gpu.available:
                raise TrainerEnvironmentError(
                    "the sealed CUDA device is not available in this worker"
                )
            if quantize and not runtime_report.bitsandbytes_ok:
                raise TrainerEnvironmentError(
                    "the sealed quantized path is not available in this worker"
                )
    else:
        plan = resolve_run_plan(config, runtime_report)
        quantize = bool(plan["quantize"])

    import torch  # noqa: PLC0415 - intentionally lazy heavy imports.
    from datasets import Dataset  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainerCallback,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer  # noqa: PLC0415

    _stage("env_loaded", "loaded the optional training runtime")
    set_seed(config.seed)

    # SECURITY: never execute a downloaded model repo's custom code. trust_remote_code defaults False,
    # but we set it explicitly (defence-in-depth; guards against a future default change). A model that
    # genuinely needs custom code is a deliberate, separate decision — not something a fetched repo can
    # trigger silently.
    tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": config.trust_remote_code}
    if config.tokenizer_revision is not None:
        tokenizer_kwargs["revision"] = config.tokenizer_revision
    _stage("tokenizer_load", "loading the sealed tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_location or config.base_model, **tokenizer_kwargs
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if config.execution_configuration_hash is not None:
        from corpus_studio.platform.execution_config import formatter_identity  # noqa: PLC0415

        expected_formatter = formatter_identity(config.dataset_format)
        if (config.formatter_id, config.formatter_sha256) != expected_formatter:
            raise TrainerError("the sealed formatter identity does not match this worker implementation")
        if config.dataset_format == "chat":
            template = getattr(tokenizer, "chat_template", None)
            if not isinstance(template, str) or not template:
                raise TrainerError("the pinned tokenizer has no usable chat template")
            if not callable(getattr(tokenizer, "apply_chat_template", None)):
                raise TrainerError("the pinned tokenizer cannot apply its chat template")
            observed_template_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()
            if observed_template_hash != config.chat_template_sha256:
                raise TrainerError("the tokenizer chat template changed after planning")
    _stage("tokenizer_load", "loaded and verified the sealed tokenizer")

    # Complete formatting and truncation analysis before allocating model weights. A sealed refusing
    # policy never spends GPU memory before this preflight has passed for every pinned row.
    texts, _truncation_report = _prepare_training_texts(
        rows,
        config,
        tokenizer,
        stage_callback=_stage,
    )
    del rows

    effective_kernel: str | None = None
    if config.execution_configuration_hash is not None:
        _stage(
            "attention_policy_applied",
            "applying the sealed SDP toggles before model allocation",
        )
        effective_kernel = apply_attention_execution_policy(torch, config)
        probe_effective_attention_kernel(torch, config)

    _stage("model_load", "loading the sealed model weights")
    if config.cpu_toy:
        # Build from config (random weights) — no weights download, so the smoke test runs offline.
        model_config_kwargs = dict(tokenizer_kwargs)
        if config.execution_configuration_hash is not None:
            model_config_kwargs["attn_implementation"] = config.attn_implementation
        model_config = AutoConfig.from_pretrained(config.base_model, **model_config_kwargs)
        if config.execution_configuration_hash is not None:
            model_config._attn_implementation = config.attn_implementation
        model = AutoModelForCausalLM.from_config(model_config)
    else:
        bitsandbytes_config_cls = None
        if quantize:
            from transformers import BitsAndBytesConfig  # noqa: PLC0415

            bitsandbytes_config_cls = BitsAndBytesConfig
        model_kwargs = build_model_load_kwargs(
            config,
            torch,
            quantize=quantize,
            bitsandbytes_config_cls=bitsandbytes_config_cls,
        )

        if config.execution_configuration_hash is not None:
            attn_impl = config.attn_implementation
        else:
            # Legacy, explicitly unsealed train-run compatibility path. New RunPlans never use it.
            try:
                capability_major = (
                    torch.cuda.get_device_capability()[0]
                    if torch.cuda.is_available()
                    else None
                )
            except Exception:  # noqa: BLE001 - a probe failure means no special case.
                capability_major = None
            attn_impl, disable_flash_sdp = resolve_attention_implementation(
                config.attn_implementation,
                capability_major,
                native_windows=sys.platform == "win32",
            )
            if disable_flash_sdp:
                try:
                    torch.backends.cuda.enable_flash_sdp(False)
                    torch.backends.cuda.enable_mem_efficient_sdp(False)
                    torch.backends.cuda.enable_math_sdp(True)
                    attn_impl = "sdpa"
                except Exception as exc:  # noqa: BLE001
                    raise TrainerError(
                        "could not enforce the native-Windows Blackwell math attention path"
                    ) from exc
        if attn_impl is not None:
            model_kwargs["attn_implementation"] = attn_impl

        model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    _stage("model_load", "materialized the sealed model weights")
    if config.execution_configuration_hash is not None:
        verify_local_inputs_after_load(config)
        try:
            verify_loaded_model_execution(model, config)
        except ExecutionPlacementDeviation as exc:
            _stage("placement_deviation", str(exc))
            raise
        _stage("placement_verified", f"observed exact device map {config.device_map}")
        _stage(
            "attention_policy_applied",
            "applied exact SDP toggles and observed model attention API; "
            f"required kernel={effective_kernel}",
        )
    _stage("model_loaded", f"loaded {config.base_model}")  # the end of the long silent load window
    if quantize:
        from peft import prepare_model_for_kbit_training  # noqa: PLC0415

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.gradient_checkpointing,
        )
        _stage("quantized", "prepared for 4-bit k-bit training")
    elif config.gradient_checkpointing:
        # Unquantized (16-/32-bit) LoRA: prepare_model_for_kbit_training does not run, so enable
        # gradient checkpointing directly and make the frozen base pass gradients into the adapter
        # (without enable_input_require_grads the checkpointed base yields no adapter gradient).
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        _stage("unquantized", "enabled gradient checkpointing on the unquantized base")
    model = get_peft_model(model, LoraConfig(**build_lora_kwargs(config)))
    gradient_tracker = enforce_trainable_precision(model, torch, config)
    verify_model_state_execution(model, torch, config, quantize=quantize)
    if config.execution_configuration_hash is not None:
        _stage(
            "placement_verified",
            f"observed post-adapter parameter placement on {(config.device_map or {}).get('', '')}",
        )
        _stage(
            "precision_verified",
            "observed base storage, dequantization, adapter master-weight, and gradient policies",
        )
    _stage("adapter_attached", "LoRA adapter attached")

    dataset = Dataset.from_list([{"text": text} for text in texts if text])
    del texts
    if len(dataset) == 0:
        raise TrainerError("The dataset produced no usable training rows.")

    # New sealed plans bind the exact field surface observed during capability probing. No semantic
    # field may disappear through version-dependent filtering.
    import dataclasses  # noqa: PLC0415

    raw_kwargs = build_training_kwargs(config)
    valid_fields = {f.name for f in dataclasses.fields(SFTConfig)}
    if config.execution_configuration_hash is not None:
        required = set(config.required_sft_config_fields)
        if set(raw_kwargs) != required:
            missing = sorted(required - set(raw_kwargs))
            unexpected = sorted(set(raw_kwargs) - required)
            raise TrainerError(
                f"sealed trainer argument drift (missing={missing}, unexpected={unexpected})"
            )
        unavailable = sorted(required - valid_fields)
        if unavailable:
            raise TrainerError(
                "the installed SFTConfig no longer exposes sealed fields: "
                + ", ".join(unavailable)
            )
        sft_config = SFTConfig(**raw_kwargs)
    else:
        if "max_seq_length" not in valid_fields and "max_seq_length" in raw_kwargs:
            seq_len = raw_kwargs.pop("max_seq_length")
            if "max_length" in valid_fields:
                raw_kwargs["max_length"] = seq_len
        sft_config = SFTConfig(**{k: v for k, v in raw_kwargs.items() if k in valid_fields})

    execution_tracker = (
        TrainingExecutionTracker(
            config=config,
            torch_module=torch,
            gradients=gradient_tracker,
            progress_callback=progress_callback,
            stage_callback=_stage,
        )
        if gradient_tracker is not None
        else None
    )

    # Token accounting is fully observational: the accumulator only reads collated batches, and its
    # per-step total is reported through ``token_callback`` at the step boundary. Any fault degrades to
    # no token evidence (null downstream) - it can never fail or alter training.
    token_accumulator = _TokenAccumulator() if token_callback is not None else None

    # For a RESUMED run the honesty-core adapter-change gate must measure the delta over the RESUMED
    # interval, NOT the checkpoint restore. HF restores the parent state at the start of train(), so a
    # baseline captured before train() would let the restore alone satisfy before != after (a resumed
    # interval that performed no real update could pass). We capture the trainable/export baseline in
    # on_train_begin - which fires AFTER the restore, before the first resumed update - and use it in
    # place of the pre-train baseline at finalize below.
    post_restore_baseline: dict[str, Any] = {}

    class _ProgressCallback(TrainerCallback):  # type: ignore[misc]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            optimizer = kwargs.get("optimizer")
            if execution_tracker is not None:
                execution_tracker.on_train_begin(optimizer)
            elif optimizer is not None:
                _stage("optimizer_created", "observed the optimizer at on_train_begin")
            if resume is not None and execution_tracker is not None and not post_restore_baseline:
                restored_model = kwargs.get("model")
                if restored_model is not None:
                    post_restore_baseline["trainable"] = capture_trainable_state(
                        restored_model, torch, stage=StageMarker.adapter_attached
                    )
                    post_restore_baseline["export"] = capture_adapter_export_state(
                        get_peft_model_state_dict(restored_model),
                        torch,
                        stage=StageMarker.adapter_attached,
                    )

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            # Mark the forward/backward COMPUTE region of this optimizer step. Without it the live stage
            # stays at the prior step's `loss` log (or a setup marker), so a runtime OOM during the step
            # is classified at `loss` - a stage the flash-eligibility mapping does not list, which
            # fail-closes flash as NOT_RUN. The seq-scaling OOMs (fp32 attention scores, the vocab-logits
            # transient) occur in the forward pass, so `forward` is the truthful last-confirmed stage; a
            # backward-region OOM also lands here, and `forward` and `backward` are both eligible. Emitted
            # once per optimizer step (NOT per microstep): low volume, the loss-log cadence, and it also
            # gives the supervisor a progress signal at step START so a long single step is not misread as
            # a stall before its end-of-step log.
            _stage("forward", f"step {int(state.global_step) + 1}: forward/backward compute")

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            optimizer = kwargs.get("optimizer")
            if execution_tracker is not None:
                execution_tracker.on_step_end(int(state.global_step), optimizer)
            elif optimizer is not None:
                verify_optimizer_state_precision(optimizer, torch, config)
            if token_accumulator is not None and token_callback is not None:
                nonpadding, supervised, observed = token_accumulator.flush()
                try:
                    token_callback(int(state.global_step), nonpadding, supervised, observed)
                except Exception:  # noqa: BLE001 - token accounting must never affect training
                    pass

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: Mapping[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            step = int(state.global_step)
            total = int(state.max_steps or 0)
            if execution_tracker is not None:
                execution_tracker.on_log(step, total, logs)
            elif progress_callback is not None and logs and "loss" in logs:
                loss = float(logs["loss"])
                progress_callback(step, total, loss)

    # Exact-lineage checkpoint WRITING (#440/#486): when the sealed policy enables checkpointing, an
    # on-step-end hook drives the reviewed CheckpointCoordinator - a sealed checkpoint every
    # `cadence_optimizer_steps`, pruned to `keep_last`. A disabled policy attaches no callback, so a
    # short run stays byte-identical to a no-checkpoint run. (Consuming a checkpoint to RESUME is a
    # separate slice; this writes the checkpoints a `training-run-resume-prepare` can then admit.)
    checkpoint_coordinator = None
    if checkpoint_policy.enabled:
        from datetime import datetime, timezone  # noqa: PLC0415

        from corpus_studio.training.checkpoint_io import (  # noqa: PLC0415
            CheckpointCoordinator,
            capture_rng_state,
        )

        # All three were proven present at entry when the policy is enabled (fail-closed guard above).
        assert checkpoint_bound is not None and source_run_id is not None and checkpoints_root is not None
        checkpoint_coordinator = CheckpointCoordinator(
            torch_module=torch,
            checkpoints_root=checkpoints_root,
            source_run_id=source_run_id,
            bound=checkpoint_bound,
            clock=lambda: datetime.now(timezone.utc).isoformat(),
            cadence_optimizer_steps=checkpoint_policy.cadence_optimizer_steps,
            keep_last=checkpoint_policy.keep_last,
        )

    class _CheckpointCallback(TrainerCallback):  # type: ignore[misc]
        """Writes a sealed exact-lineage checkpoint at the policy cadence. Observation-only w.r.t.
        training: a checkpoint-write fault degrades to no checkpoint (logged to stderr) rather than
        raising into the loop, so it can never alter the trajectory."""

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if checkpoint_coordinator is None:
                return
            optimizer = kwargs.get("optimizer")
            live_model = kwargs.get("model", model)
            if optimizer is None:
                return
            # Seal HF's own TrainerState so a hybrid resume can round-trip it into the HF-layout
            # checkpoint (dataclasses.asdict matches HF's save_to_json; best-effort - a capture fault
            # must not stop the checkpoint).
            try:
                import dataclasses  # noqa: PLC0415

                hf_trainer_state: dict[str, Any] | None = dataclasses.asdict(state)
            except Exception:  # noqa: BLE001
                hf_trainer_state = None
            try:
                checkpoint_coordinator.maybe_checkpoint(
                    global_optimizer_step=int(state.global_step),
                    epoch=float(getattr(state, "epoch", 0.0) or 0.0),
                    gradient_accumulation_steps=config.gradient_accumulation_steps,
                    adapter_state=get_peft_model_state_dict(live_model),
                    optimizer=optimizer,
                    lr_scheduler=kwargs.get("lr_scheduler"),
                    # include_numpy: HF's resume _load_rng_state requires a 'numpy' rng key.
                    rng_state=capture_rng_state(torch, include_numpy=True),
                    sampler_state={"consumed_optimizer_steps": int(state.global_step)},
                    consumed_microsteps=int(state.global_step) * config.gradient_accumulation_steps,
                    trainer_state=hf_trainer_state,
                )
            except Exception as exc:  # noqa: BLE001 - a checkpoint write must never break training.
                print(
                    f"[WARNING] checkpoint write at step {int(state.global_step)} failed: {exc}",
                    file=sys.stderr,
                )

    callbacks: list[Any] = [_ProgressCallback()]
    if checkpoint_coordinator is not None:
        callbacks.append(_CheckpointCallback())

    # The tokenizer arg was renamed `tokenizer` -> `processing_class`; pass it under whichever exists.
    import inspect  # noqa: PLC0415

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": dataset,
        "callbacks": callbacks,
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if config.execution_configuration_hash is not None:
        if config.tokenizer_parameter not in trainer_params:
            raise TrainerError(
                f"SFTTrainer no longer exposes sealed tokenizer parameter "
                f"{config.tokenizer_parameter!r}"
            )
        trainer_kwargs[config.tokenizer_parameter] = tokenizer
    elif "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    class _TokenObservingSFTTrainer(SFTTrainer):  # type: ignore[misc,valid-type]
        """SFTTrainer that observes the exact collated batch each optimizer microstep consumes, for
        token accounting, without altering it. It reads ``inputs`` at ``training_step`` - the trainer's
        own consumption boundary - because the accelerate-prepared dataloader (``accelerator.prepare``)
        does NOT honor a ``collate_fn`` reassignment on the returned shard, so a dataloader-level wrap is
        silently bypassed on this pinned stack (trl 1.8.0 / transformers 5.13.1 / accelerate 1.14.0) and
        was the cause of the v6 token-throughput=0.0 gap. The observation is a pure read that forwards
        every training object unchanged; when there is no accumulator it is byte-identical to
        ``SFTTrainer``; any counting fault degrades to no token evidence and never disturbs training."""

        def training_step(self, *args: Any, **kwargs: Any) -> Any:
            if token_accumulator is not None:
                # inputs is the collated, device-placed batch: positionally args[1], else kwargs.
                inputs = args[1] if len(args) > 1 else kwargs.get("inputs")
                if isinstance(inputs, Mapping):
                    token_accumulator.observe(inputs)
            return super().training_step(*args, **kwargs)

    trainer = _TokenObservingSFTTrainer(**trainer_kwargs)
    evidence_model = getattr(trainer, "model", model)
    if gradient_tracker is not None:
        restored_trainable = reassert_trainable_precision(
            evidence_model,
            torch,
            config,
            gradient_tracker,
        )
        # SFTTrainer initialization is part of the semantic execution boundary: it may not replace,
        # move, or silently recast sealed adapter/base state before the first backward pass.
        verify_model_state_execution(evidence_model, torch, config, quantize=quantize)
        _stage(
            "precision_verified",
            "reasserted and reverified sealed trainable precision after trainer "
            f"initialization; restored {len(restored_trainable)} tensor(s)",
        )
    before_trainable_state = (
        capture_trainable_state(
            evidence_model,
            torch,
            stage=StageMarker.adapter_attached,
        )
        if execution_tracker is not None
        else None
    )
    before_export_state = (
        capture_adapter_export_state(
            get_peft_model_state_dict(evidence_model),
            torch,
            stage=StageMarker.adapter_attached,
        )
        if execution_tracker is not None
        else None
    )
    # Hybrid RESUME (#440/#486): verify OUR sealed checkpoint (integrity + the exact pinned identity),
    # then materialize an HF-layout checkpoint from the sealed files and let SFTTrainer's proven resume
    # (optimizer / scheduler / RNG / data-cursor skip / step count) consume it. Verify-before-materialize:
    # a tampered / incompatible checkpoint fails closed and is never deserialized.
    resume_from_checkpoint: str | None = None
    if resume is not None:
        from corpus_studio.platform.checkpoint import (  # noqa: PLC0415
            verify_checkpoint_integrity,
            verify_matches_request,
        )
        from corpus_studio.training.checkpoint_io import (  # noqa: PLC0415
            materialize_hf_checkpoint,
        )

        resume_manifest = verify_checkpoint_integrity(resume.checkpoint_dir)
        verify_matches_request(resume_manifest, resume)
        # Verify the RESUMING worker's bytes against the checkpoint: a managed checkpoint records the
        # sealed wheel sha256 it was produced by, so a resume under a different wheel (or a shadowing
        # checkout) fails closed here rather than silently continuing under unsealed worker bytes. The
        # hybrid path does not call restore_checkpoint (HF owns the restore), so this is the one place
        # the worker-identity gate fires on resume.
        sealed_wheel = resume_manifest.bound.worker_wheel_sha256
        managed_checkpoint = resume_manifest.bound.environment_lock_hash is not None
        if managed_checkpoint and (sealed_wheel is None or worker_wheel_sha256 is None):
            # A managed checkpoint that does not carry BOTH worker identities cannot be proven exact
            # lineage down to the worker bytes: a pre-hardening checkpoint may have run repo-shadowed
            # source. Fail closed rather than admit it as exact lineage. (The two-sided check below
            # then guards a present-but-mismatched pair.)
            raise TrainerError(
                "a managed checkpoint resume requires both the checkpoint's bound worker wheel and the "
                "resuming worker's wheel identity, but one is absent; the worker bytes cannot be verified "
                "as exact lineage"
            )
        if (
            sealed_wheel is not None
            and worker_wheel_sha256 is not None
            and sealed_wheel != worker_wheel_sha256
        ):
            raise TrainerError(
                "the checkpoint was produced by a different worker wheel than this worker; resume is "
                "incompatible (exact-lineage worker-byte mismatch)"
            )
        if execution_tracker is not None:
            # A resumed run's evidence counts from the resumed-from optimizer step: HF continues its
            # global_step from the restored checkpoint, so the tracker's step-sequence + loss-coverage
            # checks must expect [resumed_from+1 .. schedule], not [1 .. schedule].
            execution_tracker.resumed_from_step = resume_manifest.state.global_optimizer_step
        # A per-resume-unique translation dir: config.output_dir is already run-scoped, but a fixed name
        # could still collide with a partial left by a crashed prior attempt under the same run scope, so
        # isolate each attempt (uuid) - a tampered/incomplete one is rmtree'd on failure below.
        from uuid import uuid4  # noqa: PLC0415

        materialized_resume_dir = (
            Path(config.output_dir).parent / f"_resume_hf_{uuid4().hex}"
        )
        try:
            resume_from_checkpoint = str(
                materialize_hf_checkpoint(
                    torch_module=torch,
                    sealed_dir=resume.checkpoint_dir,
                    hf_dir=materialized_resume_dir,
                    peft_model=evidence_model,
                )
            )
        except Exception:
            # materialize_hf_checkpoint may create _resume_hf and copy the (large) optimizer state before
            # rejecting an incomplete checkpoint (e.g. a missing scheduler). Do not leave that partial
            # translation behind on the persistent run dir.
            import shutil  # noqa: PLC0415

            shutil.rmtree(materialized_resume_dir, ignore_errors=True)
            raise

    # Training frameworks print metrics/tqdm to STDOUT — and transformers can log to stdout during
    # SAVE too — so redirect the whole train+save block to stderr. Only the CLI's final JSON echo then
    # writes to stdout, keeping it the pure JSON result the desktop/WBG parses. Progress reaches stderr.
    with contextlib.redirect_stdout(sys.stderr), enforced_attention_training_kernel(
        torch,
        config,
    ):
        train_output = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        steps = int(getattr(trainer.state, "global_step", 0) or 0)
        verify_completed_step_count(config, steps)
        execution_evidence = None
        if execution_tracker is not None:
            if (
                before_trainable_state is None or before_export_state is None
            ):  # pragma: no cover - constructed together above.
                raise TrainingEvidenceError(
                    "missing pre-training adapter/export state snapshot",
                    taxonomy=FailureTaxonomy.UPDATE_FAILURE,
                    stage=StageMarker.adapter_attached,
                )
            trained_model = getattr(trainer, "model", evidence_model)
            after_export_state = capture_adapter_export_state(
                get_peft_model_state_dict(trained_model),
                torch,
                stage=StageMarker.optimizer_step,
            )
            # A resumed run measures the adapter-change gate over the RESUMED interval: use the
            # post-restore baseline captured in on_train_begin, never the pre-train (pre-restore) one,
            # so the checkpoint restore cannot by itself satisfy the change gate. Fail closed if the
            # baseline is missing rather than silently falling back to the pre-restore state.
            resumed_before_trainable = before_trainable_state
            resumed_before_export = before_export_state
            if resume is not None:
                if "trainable" not in post_restore_baseline or "export" not in post_restore_baseline:
                    raise TrainingEvidenceError(
                        "a resumed run did not capture a post-restore adapter baseline; the "
                        "canonical-adapter-change gate must measure the resumed interval, not the restore",
                        taxonomy=FailureTaxonomy.UPDATE_FAILURE,
                        stage=StageMarker.adapter_attached,
                    )
                resumed_before_trainable = post_restore_baseline["trainable"]
                resumed_before_export = post_restore_baseline["export"]
            execution_evidence = execution_tracker.finalize(
                steps=steps,
                before=resumed_before_trainable,
                before_export=resumed_before_export,
                after_export=after_export_state,
                adapter_config_semantic_sha256=expected_saved_adapter_config_sha256(
                    trained_model,
                    config,
                ),
                model=trained_model,
            )

        output_dir = Path(config.output_dir)
        _stage("export", "serializing the final adapter and tokenizer")
        try:
            trainer.save_model(str(output_dir))  # saves the LoRA adapter
            tokenizer.save_pretrained(str(output_dir))
            # The CheckpointCoordinator (not HF's saver) owns exact-lineage writing, so record ITS written
            # step-* directories; _list_checkpoints only ever sees HF's checkpoint-* dirs, which stay empty.
            checkpoints = (
                checkpoint_coordinator.written_checkpoints
                if checkpoint_coordinator is not None
                else _list_checkpoints(output_dir)
            )
        except Exception as exc:  # noqa: BLE001 - normalize framework/filesystem export failures.
            raise TrainingEvidenceError(
                f"final adapter serialization failed: {exc}",
                taxonomy=FailureTaxonomy.ARTIFACT_FAILURE,
                stage=StageMarker.export,
                remediation="preserve the run directory and inspect storage and serializer errors",
            ) from exc

        metrics = getattr(train_output, "metrics", {}) or {}

        # Self-documenting run: write a model card next to the adapter (recipe + honesty + base-model
        # license reminder). Best-effort — the card is a convenience and must NEVER fail a completed run.
        try:
            from corpus_studio.training.model_card import build_model_card, write_model_card  # noqa: PLC0415

            write_model_card(
                output_dir,
                build_model_card(
                    output_dir,
                    base_model=config.base_model,
                    training_config={
                        "format": config.dataset_format,
                        "sequence_len": config.sequence_len,
                        "learning_rate": config.learning_rate,
                        "seed": config.seed,
                    },
                    train_result={"steps": steps, "final_loss": metrics.get("train_loss"), "cpu_toy": config.cpu_toy},
                ),
            )
        except Exception:  # noqa: BLE001 - never let card-writing break a finished training run.
            pass

    return TrainResult(
        output_dir=str(output_dir),
        adapter_path=str(output_dir),
        base_model=config.base_model,
        cpu_toy=config.cpu_toy,
        steps=steps,
        final_loss=(
            execution_evidence.step_losses[-1].loss
            if execution_evidence is not None
            else metrics.get("train_loss")
        ),
        checkpoints=checkpoints,
        execution_evidence=execution_evidence,
    )
