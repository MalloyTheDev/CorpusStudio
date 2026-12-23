"""Offline-DPO (preference) config-consuming worker: lower a sealed
:class:`ResolvedPreferenceExecutionConfiguration` to the #781 ``run_dpo_training`` primitive, capture the
formal :class:`PreferenceExecutionEvidence` via the #814 tracker, save the PEFT adapter, and seal a proposed
:class:`PreferenceSuccessEvidence`. The DPO sibling of ``pretraining_trainer.run_pretraining`` - it consumes
the sealed config DIRECTLY (no lossy mirror), and the ``PreferenceRunner`` + supervisor independently
re-verify before the evidence is admitted.

The preference pairs are the rows the ``PreferenceRunner`` parsed from its single verified read of the
sealed dataset (``training.sealed_inputs``: one stable read, sha256 compared with the seal, the same bytes
parsed); the worker accepts only rows bound to its own sealed binding and never reopens the dataset path.

The model and tokenizer are loaded through ``training.sealed_loader``: the tokenizer from its OWN sealed
binding and revision, the nf4 base with the sealed revision, safetensors-only policy, dequantization
dtype, root device and attention API; the SDPA toggles and isolated kernel probe run before allocation,
placement/attention are observed after load, the sealed master dtype and nf4/dequantization state are
observed after PEFT attachment, and DPO training runs inside the exclusive sealed-kernel context. A sealed
loader value this worker cannot lower is refused before anything is imported or loaded.

``torch`` is lazy-imported inside ``run_preference``; the training path is ``# pragma: no cover`` (proven by
a GPU run). Only the small pure helpers are base-gate tested."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from corpus_studio.platform.contracts import (
    PreferenceSuccessEvidence,
    ResolvedPreferenceExecutionConfiguration,
)

if TYPE_CHECKING:
    from corpus_studio.training.sealed_inputs import VerifiedDataset
    from corpus_studio.training.sealed_loader import StageFn


class PreferenceWorkerError(RuntimeError):
    """A DPO worker run that cannot proceed or produce honest evidence (fail-closed)."""


@dataclass
class PreferenceRunResult:
    """What the DPO worker returns to the runner: the run-scoped adapter directory + the proposed success
    evidence the supervisor independently re-verifies before admission."""

    output_dir: str
    success_evidence: PreferenceSuccessEvidence


def score_response_eos_for(objective: Any) -> bool:
    """Whether the appended response EOS is a loss-bearing label, derived from the SEALED objective's
    primary mask - never hardcoded. The ``dpo_qlora`` primary mask sets ``include_special_tokens=False``,
    so the EOS is well-formed in the input but labeled ``-100`` (the worker passes ``score_eos=False``)."""
    ref = getattr(objective, "primary_mask_ref", None) or "primary_mask"
    masks = getattr(objective, "token_masks", None) or getattr(objective, "loss_masks", None) or []
    for mask in masks:
        if ref in (getattr(mask, "mask_id", None), getattr(mask, "mask_ref", None)):
            return bool(getattr(mask, "include_special_tokens", False))
    return False


def concrete_max_steps(execution: ResolvedPreferenceExecutionConfiguration, pair_count: int) -> int:
    """The sealed schedule as a CONCRETE optimizer-step count. ``max_steps`` is used verbatim; an
    epoch-scheduled plan is converted here (the worker knows the dataset size - this primitive processes
    one pair per microbatch, so an epoch is ``ceil(pairs / grad_accum)`` steps)."""
    if execution.schedule.max_steps is not None:
        return execution.schedule.max_steps
    grad_accum = execution.batching.fallback_grad_accumulation_steps or 1
    epochs = execution.schedule.num_train_epochs or 1.0
    steps_per_epoch = max(1, -(-pair_count // grad_accum))  # ceil
    return max(1, int(steps_per_epoch * epochs))


def run_preference(  # pragma: no cover - optional training-stack integration; proven by a GPU run
    execution: ResolvedPreferenceExecutionConfiguration,
    *,
    dataset: VerifiedDataset,
    output_dir: str | None = None,
    stage_callback: StageFn | None = None,
    coverage_callback: Callable[[Any], None] | None = None,
    step_callback: Callable[[int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> PreferenceRunResult:
    """Load the sealed nf4 base + LoRA adapter, tokenize the sealed preference pairs, train via
    ``run_dpo_training``, assemble the formal execution evidence, save the adapter, and seal the proposed
    success evidence. Refuses ``cpu_toy`` (nf4 requires CUDA; a CPU DPO smoke path is a follow-up) and any
    other sealed loader value it cannot lower. ``stage_callback(name, message)`` receives the loader and
    verification stages."""
    # Rows come only from the runner's single verified read of the sealed dataset (the bytes whose sha256
    # matched the seal). The mutable dataset path is never reopened here, and the binding is checked
    # before anything heavy is imported or loaded.
    from corpus_studio.training.sealed_inputs import (  # noqa: PLC0415
        SealedInputError,
        require_verified_dataset,
    )

    try:
        rows = list(require_verified_dataset(dataset, execution.inputs.dataset).rows)
    except SealedInputError as exc:
        raise PreferenceWorkerError(str(exc)) from exc
    if not rows:
        raise PreferenceWorkerError("the sealed preference dataset is empty")
    # The same loader-policy refusal the planner and runner apply, repeated for a direct caller.
    from corpus_studio.platform.execution_config import (  # noqa: PLC0415
        ExecutionConfigurationError,
        verify_loader_policy_supported,
        verify_sealed_formatter,
    )

    try:
        verify_loader_policy_supported(execution, lane="preference")
        verify_sealed_formatter(execution)
    except ExecutionConfigurationError as exc:
        raise PreferenceWorkerError(str(exc)) from exc

    import types
    from pathlib import Path

    import torch
    from peft import (  # noqa: PLC0415
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
    )
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    from corpus_studio.platform.enums import StageMarker  # noqa: PLC0415
    from corpus_studio.platform.objectives import get_objective  # noqa: PLC0415
    from corpus_studio.training.pretraining_evidence import (  # noqa: PLC0415
        register_full_model_gradient_hooks,
    )
    from corpus_studio.training.optimizer_config import build_torch_optimizer  # noqa: PLC0415
    from corpus_studio.training.preference_evidence import (  # noqa: PLC0415
        PreferenceExecutionTracker,
        build_preference_success_evidence,
    )
    from corpus_studio.training.sealed_loader import (  # noqa: PLC0415
        load_sealed_model,
        load_sealed_tokenizer,
        no_stage,
        prepare_sealed_attention,
        sealed_loader_view,
        verify_sealed_adapter_precision,
    )
    from corpus_studio.training.trainer import (  # noqa: PLC0415
        SealedLaneDataRefusal,
        TrainerError,
        capture_adapter_export_state,
        capture_trainable_state,
        enforced_attention_training_kernel,
        expected_saved_adapter_config_sha256,
        format_preference_pair,
        preflight_preference_dataset,
        run_dpo_training,
    )

    _stage = stage_callback or no_stage
    view = sealed_loader_view(execution)
    objective = get_objective(execution.objective_ref.id)
    if objective is None:
        raise PreferenceWorkerError(f"unknown sealed preference objective {execution.objective_ref.id!r}")
    out = Path(output_dir or execution.output_dir)

    # --- data: preference pairs from the sealed PreferenceDataPolicy dataset binding (verified rows) ---
    base_model = execution.inputs.model.location
    # The sealed TOKENIZER binding (its own location + immutable revision or directory digest), with the
    # sealed trust_remote_code (Literal[False]) passed explicitly - never the model location or HEAD.
    tokenizer = load_sealed_tokenizer(AutoTokenizer, view, stage=_stage)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    _stage("dataset_formatting", f"formatting {len(rows)} sealed preference pairs")
    try:
        pairs = [format_preference_pair(row, tokenizer) for row in rows]
    except TrainerError as exc:
        raise SealedLaneDataRefusal(str(exc), policy_refusal=False) from exc
    effective_seq_len = min(execution.sequence.max_sequence_len, execution.data.max_length)
    coverage = preflight_preference_dataset(
        pairs,
        tokenizer=tokenizer,
        max_length=effective_seq_len,
        max_prompt_length=execution.data.max_prompt_length,
        truncation_allowed=view.truncation_allowed,
        configuration_hash=execution.configuration_hash,
        stage_callback=_stage,
    )
    if coverage_callback is not None:
        coverage_callback(coverage)

    # --- model: nf4 base + LoRA adapter from the sealed adapter spec (bias-free reference; frozen head) ---
    # Every sealed loader field is lowered by the shared SFT helpers (revision, safetensors-only, nf4 with
    # the sealed dequantization dtype, the explicit root device, the sealed attention API), after the SDPA
    # toggles are applied and the sealed kernel is probed; attention API and placement are observed after
    # the load and local inputs are re-hashed.
    prepare_sealed_attention(torch, view, stage=_stage)
    model = load_sealed_model(
        AutoModelForCausalLM,
        torch,
        view,
        stage=_stage,
        bitsandbytes_config_cls=BitsAndBytesConfig,
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=execution.gradient_checkpointing
    )
    adapter = execution.adapter
    # PEFT reads the "all-linear" sentinel only as a STRING; the sealed config carries it as ["all-linear"]
    # (a list), which PEFT would treat as a literal module name. Lower it exactly as the SFT trainer does.
    target_modules: Any = (
        adapter.target_modules[0]
        if adapter.target_modules == ["all-linear"]
        else adapter.target_modules
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=adapter.lora_r,
            lora_alpha=adapter.lora_alpha,
            lora_dropout=adapter.lora_dropout,
            bias=adapter.bias,
            task_type=execution.adapter_task_type,
            target_modules=target_modules,
        ),
    )
    model.train()

    # --- evidence capture: register post-accumulation gradient hooks + snapshot BEFORE training ---
    gradient_tracker = register_full_model_gradient_hooks(model, torch)
    # Lower the sealed master dtype on the identity-bound trainable parameters, then observe post-adapter
    # placement, nf4 storage, dequantization dtype and trainable dtypes before the first backward pass.
    verify_sealed_adapter_precision(model, torch, view, gradient_tracker, stage=_stage)
    before_trainable = capture_trainable_state(model, torch, stage=StageMarker.adapter_attached)
    before_export = capture_adapter_export_state(
        get_peft_model_state_dict(model), torch, stage=StageMarker.adapter_attached
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    # Build the optimizer the SEAL specifies (impl / betas / eps / weight_decay) from the ONE shared lowering
    # - not a plain lr-only AdamW: paged 8-bit is what keeps 4B DPO inside 12 GB at seq 4096, and dropping any
    # sealed field is the "no silent trainer-field filtering" invariant.
    opt = execution.optimizer
    try:
        optimizer = build_torch_optimizer(opt, trainable)
    except ValueError as exc:
        raise PreferenceWorkerError(str(exc)) from exc
    max_steps = concrete_max_steps(execution, len(pairs))
    tracker = PreferenceExecutionTracker(expected_steps=max_steps, gradients=gradient_tracker)
    tracker.on_train_begin(optimizer)
    _stage("optimizer_created", f"optimizer initialized ({type(optimizer).__name__})")

    # --- train via the #781 primitive (it OWNS stdout-safe training; the runner wraps the protocol) ---
    # A TrainerError is a fail-closed data/finiteness refusal from the primitive; surface it as the worker's
    # typed error so the PreferenceRunner maps it to a classified RunnerFailure, not the generic catch-all.
    # The sealed SDPA kernel stays exclusive for the whole call (policy and frozen-reference forwards); a
    # failure to enter, keep or restore that context is an environment error and propagates unwrapped.
    with enforced_attention_training_kernel(torch, view):
        try:
            result = run_dpo_training(
                model,
                tokenizer,
                pairs,
                seq_len=effective_seq_len,
                chunk_size=execution.preference.sequence_chunk_size,
                beta=execution.preference.beta,
                label_smoothing=execution.preference.label_smoothing,
                average_log_prob=execution.preference.average_log_prob,
                learning_rate=opt.learning_rate,
                max_steps=max_steps,
                gradient_accumulation_steps=execution.batching.fallback_grad_accumulation_steps or 1,
                max_prompt_length=execution.data.max_prompt_length,
                score_response_eos=score_response_eos_for(objective),
                gradient_checkpointing=execution.gradient_checkpointing,
                max_grad_norm=opt.max_grad_norm,
                optimizer=optimizer,
                stage_callback=_stage,
                step_callback=step_callback,
                should_cancel=should_cancel,
                truncation_allowed=view.truncation_allowed,
            )
        except TrainerError as exc:
            raise PreferenceWorkerError(
                f"the DPO training primitive refused the run: {exc}"
            ) from exc

    # --- replay the per-step evidence into the tracker, snapshot AFTER, and seal the execution evidence ---
    losses = result["losses"]
    margins = result["reward_margins"]
    chosen = result["chosen_rewards"]
    rejected = result["rejected_rewards"]
    for index in range(len(losses)):
        tracker.record_step(
            index + 1,
            loss=losses[index],
            chosen_reward=chosen[index],
            rejected_reward=rejected[index],
            margin=margins[index],
        )
    after_trainable = capture_trainable_state(model, torch, stage=StageMarker.optimizer_step)
    after_export = capture_adapter_export_state(
        get_peft_model_state_dict(model), torch, stage=StageMarker.optimizer_step
    )
    execution_evidence = tracker.finalize(
        steps=len(losses),
        before=before_trainable,
        after=after_trainable,
        before_export=before_export,
        after_export=after_export,
        # The SFT helper only reads config.base_model (as a fallback when the PEFT config omits it), so a
        # tiny shim reuses its fail-closed one-adapter validation + canonical hash without a full config.
        adapter_config_semantic_sha256=expected_saved_adapter_config_sha256(
            model, cast(Any, types.SimpleNamespace(base_model=base_model))
        ),
        preference_pairs_consumed=len(pairs),
    )

    # --- save the PEFT adapter + tokenizer, then seal the proposed success evidence ---
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    return PreferenceRunResult(
        output_dir=str(out),
        success_evidence=build_preference_success_evidence(str(out), execution_evidence),
    )
