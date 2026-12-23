"""On-policy RL (GRPO) config-consuming worker: lower a sealed
:class:`ResolvedRolloutExecutionConfiguration` to the :func:`run_rollout_training` primitive, capture the
formal :class:`RolloutExecutionEvidence` via the S5b tracker, save the trained POLICY adapter, measure the
held-out mean-reward LIFT under a bounded KL (the PROMOTION GATE), and seal a proposed
:class:`RolloutSuccessEvidence`. The on-policy sibling of ``reward_worker.run_reward``.

Unlike the other workers this loads TWO models: the nf4 CAUSAL_LM policy (+ LoRA) that trains, and the
provenance-bound nf4 SEQ_CLS reward model (served, inference-only) that scores each rollout. The KL
reference is the frozen policy base via ``disable_adapter`` (no third model).

Both models and the tokenizer are loaded through ``training.sealed_loader``: the tokenizer from its OWN
sealed binding and revision, each model with the sealed revision, safetensors-only policy, nf4
dequantization dtype, root device and attention API, after the SDPA toggles are applied and the sealed
kernel is probed; placement and attention are observed after each load and the policy's master dtype and
nf4 state after PEFT attachment. ``RewardSourceRef`` names the served reward base only by location, so it
is loaded only when it is the policy's own pinned base (the planner additionally requires the reward
run's bindings to equal the policy's); any other reward base is refused rather than loaded at an unpinned
identity. Training and the held-out promotion measurements run inside the exclusive sealed-kernel context.

The prompts are the rows the ``RolloutRunner`` parsed from its single verified read of the sealed dataset
(``training.sealed_inputs``: one stable read, sha256 compared with the seal, the same bytes parsed); the
worker accepts only rows bound to its own sealed binding and never reopens the dataset path.

``torch`` is lazy-imported inside ``run_rollout``; the training path is ``# pragma: no cover`` (proven by a
GPU run). Only the small pure helper is base-gate tested."""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from corpus_studio.platform.contracts import (
    ResolvedRolloutExecutionConfiguration,
    RolloutSuccessEvidence,
)

if TYPE_CHECKING:
    from corpus_studio.training.sealed_inputs import VerifiedDataset
    from corpus_studio.training.sealed_loader import StageFn


class RolloutWorkerError(RuntimeError):
    """An on-policy RL worker run that cannot proceed or produce honest evidence (fail-closed)."""


@dataclass
class RolloutRunResult:
    """What the rollout worker returns to the runner: the run-scoped policy-adapter directory + the proposed
    success evidence the supervisor independently re-verifies before admission."""

    output_dir: str
    success_evidence: RolloutSuccessEvidence


def concrete_rollout_max_steps(
    execution: ResolvedRolloutExecutionConfiguration, train_prompt_count: int
) -> int:
    """The sealed schedule as a CONCRETE optimizer-step count over the TRAINING prompts (post held-out
    split). ``max_steps`` is used verbatim; an epoch-scheduled plan is converted here (one prompt per
    optimizer step by default, so an epoch is ``ceil(train_prompts / grad_accum)`` steps)."""
    if execution.schedule.max_steps is not None:
        return execution.schedule.max_steps
    grad_accum = execution.batching.fallback_grad_accumulation_steps or 1
    epochs = execution.schedule.num_train_epochs or 1.0
    steps_per_epoch = max(1, -(-train_prompt_count // grad_accum))  # ceil
    return max(1, int(steps_per_epoch * epochs))


def run_rollout(  # pragma: no cover - optional training-stack integration; proven by a GPU run
    execution: ResolvedRolloutExecutionConfiguration,
    *,
    dataset: VerifiedDataset,
    output_dir: str | None = None,
    stage_callback: StageFn | None = None,
) -> RolloutRunResult:
    """Load the sealed nf4 policy (+ LoRA) and the provenance-bound served reward model, format the sealed
    chat prompts, hold out a deterministic seeded split, train via ``run_rollout_training`` (GRPO), assemble
    the formal execution evidence, save the policy adapter, measure the held-out mean-reward LIFT + max KL,
    and seal the proposed success evidence. Refuses ``cpu_toy`` (nf4 requires CUDA), a served reward base
    that is not the pinned policy base, and any other sealed loader value it cannot lower.
    ``stage_callback(name, message)`` receives the loader and verification stages."""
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
        raise RolloutWorkerError(str(exc)) from exc
    if not rows:
        raise RolloutWorkerError("the sealed rollout prompt dataset is empty")
    # The same loader-policy refusal the planner and runner apply, repeated for a direct caller. It covers
    # nf4-only storage for BOTH models and the served reward base identity.
    from corpus_studio.platform.execution_config import (  # noqa: PLC0415
        ExecutionConfigurationError,
        verify_loader_policy_supported,
        verify_sealed_formatter,
    )

    try:
        verify_loader_policy_supported(execution, lane="rollout")
        verify_sealed_formatter(execution)
    except ExecutionConfigurationError as exc:
        raise RolloutWorkerError(str(exc)) from exc

    from pathlib import Path

    import torch
    from peft import (  # noqa: PLC0415
        LoraConfig,
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
    )
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    from corpus_studio.platform.enums import StageMarker  # noqa: PLC0415
    from corpus_studio.platform.objectives import get_objective  # noqa: PLC0415
    from corpus_studio.training.optimizer_config import build_torch_optimizer  # noqa: PLC0415
    from corpus_studio.training.pretraining_evidence import (  # noqa: PLC0415
        register_full_model_gradient_hooks,
    )
    from corpus_studio.training.rollout_evidence import (  # noqa: PLC0415
        RolloutExecutionTracker,
        build_rollout_success_evidence,
    )
    from corpus_studio.training.sealed_loader import (  # noqa: PLC0415
        load_sealed_model,
        load_sealed_tokenizer,
        no_stage,
        prepare_sealed_attention,
        sealed_loader_view,
        sealed_reward_loader_view,
        verify_sealed_adapter_precision,
        verify_sealed_eval_quantized_storage,
    )
    from corpus_studio.training.trainer import (  # noqa: PLC0415
        TrainerError,
        _score_reward_branch,
        _seqcls_backbone_and_score_head,
        capture_adapter_export_state,
        capture_trainable_state,
        enforced_attention_training_kernel,
        evaluate_rollout_kl,
        evaluate_rollout_reward,
        expected_saved_adapter_config_sha256,
        format_rollout_prompt,
        reward_heldout_split,
        run_rollout_training,
    )

    _stage = stage_callback or no_stage
    view = sealed_loader_view(execution)
    objective = get_objective(execution.objective_ref.id)
    if objective is None:
        raise RolloutWorkerError(f"unknown sealed rollout objective {execution.objective_ref.id!r}")
    # The rollout loop processes ONE prompt per microbatch (a group of rollouts already fills memory); a
    # larger per-device batch must be expressed via gradient accumulation, not silently ignored.
    if execution.batching.micro_batch_size != 1:
        raise RolloutWorkerError(
            f"the rollout worker processes one prompt per microbatch (got micro_batch_size="
            f"{execution.batching.micro_batch_size}); express a bigger effective batch via "
            f"fallback_grad_accumulation_steps."
        )
    out = Path(output_dir or execution.output_dir)
    seq_len = execution.sequence.max_sequence_len
    max_prompt_length = execution.experience.max_prompt_length

    # --- data: chat prompts from the sealed ExperienceSource dataset binding (verified rows) ---
    base_model = execution.inputs.model.location
    # The sealed TOKENIZER binding (its own location + immutable revision or directory digest), with the
    # sealed trust_remote_code (Literal[False]) passed explicitly - never the model location or HEAD.
    tokenizer = load_sealed_tokenizer(AutoTokenizer, view, stage=_stage)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Format each prompt through the SEALED rollout formatter (format_rollout_prompt, whose source is hashed
    # into experience.formatter_sha256) - never an inline copy - so the prompt bytes match the seal and the
    # run is reproducible from its sealed configuration.
    try:
        prompts = [format_rollout_prompt(row, tokenizer) for row in rows]
    except TrainerError as exc:
        raise RolloutWorkerError(str(exc)) from exc
    try:
        train_idx, heldout_idx = reward_heldout_split(len(prompts), data_seed=execution.data_seed)
    except TrainerError as exc:
        raise RolloutWorkerError(str(exc)) from exc
    train_prompts = [prompts[index] for index in train_idx]
    heldout_prompts = [prompts[index] for index in heldout_idx]

    # --- served reward model: the provenance-bound nf4 SEQ_CLS reward model (inference-only scorer) ---
    reward_source = execution.reward_source
    # The contract requires these for a served_reward_model; guard defensively (+ narrow for the worker).
    if reward_source.reward_adapter_location is None:
        raise RolloutWorkerError(
            "the served reward source must seal reward_adapter_location"
        )
    reward_adapter_location = reward_source.reward_adapter_location
    reward_view = sealed_reward_loader_view(execution)
    # Load the served reward tokenizer and base at their own pinned bindings with the lane's sealed
    # loader policy. The SDPA toggles and kernel probe run once, before the first model allocation.
    reward_tokenizer = load_sealed_tokenizer(AutoTokenizer, reward_view, stage=_stage)
    if reward_tokenizer.pad_token_id is None:
        reward_tokenizer.pad_token = reward_tokenizer.eos_token
    prepare_sealed_attention(torch, view, stage=_stage)
    reward_base = load_sealed_model(
        AutoModelForSequenceClassification,
        torch,
        reward_view,
        stage=_stage,
        bitsandbytes_config_cls=BitsAndBytesConfig,
        label="served reward base",
        num_labels=1,
    )
    reward_base.config.pad_token_id = reward_tokenizer.pad_token_id
    # Provenance integrity: read adapter_model.safetensors (and adapter_config.json) once, verify
    # their SHA-256 digests against the seal, and load PeftModel from a clean staging directory
    # containing only those verified bytes so no TOCTOU swap can happen between hash and load.
    import hashlib as _hashlib  # noqa: PLC0415
    import tempfile as _tempfile  # noqa: PLC0415

    adapter_dir = Path(reward_adapter_location)
    adapter_bytes_path = adapter_dir / "adapter_model.safetensors"
    if not adapter_bytes_path.is_file():
        raise RolloutWorkerError(
            f"the served reward adapter has no adapter_model.safetensors at "
            f"{reward_adapter_location!r}"
        )
    adapter_weights_bytes = adapter_bytes_path.read_bytes()
    observed_sha = _hashlib.sha256(adapter_weights_bytes).hexdigest()
    expected_sha = (
        reward_source.reward_ref.hash.value if reward_source.reward_ref.hash is not None else None
    )
    if observed_sha != expected_sha:
        raise RolloutWorkerError(
            "the served reward adapter bytes do not match the provenance-pinned reward_ref hash - refusing "
            "to score rollouts with an unverified reward model."
        )
    adapter_config_path = adapter_dir / "adapter_config.json"
    adapter_config_bytes: bytes | None = None
    if adapter_config_path.is_file():
        adapter_config_bytes = adapter_config_path.read_bytes()
    if reward_source.reward_adapter_config_sha256 is not None:
        if adapter_config_bytes is None:
            raise RolloutWorkerError(
                f"the served reward adapter has no adapter_config.json at "
                f"{reward_adapter_location!r}"
            )
        observed_cfg_sha = _hashlib.sha256(adapter_config_bytes).hexdigest()
        if observed_cfg_sha != reward_source.reward_adapter_config_sha256:
            raise RolloutWorkerError(
                "the served reward adapter_config.json does not match the provenance-pinned "
                "reward_adapter_config_sha256 - refusing to score rollouts with an unverified reward model."
            )
    with _tempfile.TemporaryDirectory(prefix="cs-verified-reward-adapter-") as staged_dir:
        staged_root = Path(staged_dir)
        (staged_root / "adapter_model.safetensors").write_bytes(adapter_weights_bytes)
        if adapter_config_bytes is not None:
            (staged_root / "adapter_config.json").write_bytes(adapter_config_bytes)
        reward_model = PeftModel.from_pretrained(reward_base, str(staged_root))
    reward_model.eval()
    verify_sealed_eval_quantized_storage(
        reward_model,
        torch,
        reward_view,
        stage=_stage,
        label="served reward model",
    )
    reward_backbone, reward_score_head = _seqcls_backbone_and_score_head(reward_model)
    reward_device = next(reward_model.parameters()).device

    truncation_allowed = view.truncation_allowed

    def _reward_scorer(prompt: str, completion: str) -> float:
        ids = reward_tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]
        # The served reward model may use a DIFFERENT tokenizer than the policy, so prompt+completion can
        # exceed the policy's seq_len. Silently slicing to [:seq_len] would score a partial (or prompt-only)
        # rollout while the evidence claims the full completion was scored - refuse unless truncation is sealed.
        if len(ids) > seq_len:
            if not truncation_allowed:
                raise RolloutWorkerError(
                    f"the reward tokenizer encodes prompt+completion to {len(ids)} tokens, beyond the sealed "
                    f"seq_len={seq_len}, and the plan seals truncation_allowed=False; refusing to score a "
                    f"silently-truncated rollout (raise the sequence window or seal a truncation policy)."
                )
            ids = ids[:seq_len]
        if not ids:
            return 0.0
        with torch.no_grad():
            score = _score_reward_branch(reward_backbone, reward_score_head, ids, len(ids), reward_device)
        return float(score)

    # --- policy: nf4 CAUSAL_LM base + LoRA adapter from the sealed adapter spec (bias-free reference) ---
    policy = load_sealed_model(
        AutoModelForCausalLM,
        torch,
        view,
        stage=_stage,
        bitsandbytes_config_cls=BitsAndBytesConfig,
        label="policy",
    )
    policy = prepare_model_for_kbit_training(
        policy, use_gradient_checkpointing=execution.gradient_checkpointing
    )
    # Seed BEFORE constructing the LoRA adapter: get_peft_model randomly initializes the LoRA A matrix, so
    # the sealed seed must be applied here (not only before the sampling loop in run_rollout_training) for a
    # fresh worker process to reproduce the same adapter init and subsequent gradients.
    torch.manual_seed(execution.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(execution.seed)
    adapter = execution.adapter
    target_modules: Any = (
        adapter.target_modules[0]
        if adapter.target_modules == ["all-linear"]
        else adapter.target_modules
    )
    policy = get_peft_model(
        policy,
        LoraConfig(
            r=adapter.lora_r, lora_alpha=adapter.lora_alpha, lora_dropout=adapter.lora_dropout,
            bias=adapter.bias, task_type=execution.adapter_task_type, target_modules=target_modules,
        ),
    )
    policy.train()

    # --- evidence capture: register gradient hooks + snapshot BEFORE training ---
    gradient_tracker = register_full_model_gradient_hooks(policy, torch)
    # Lower the sealed master dtype on the identity-bound trainable parameters, then observe post-adapter
    # placement, nf4 storage, dequantization dtype and trainable dtypes before the first backward pass.
    verify_sealed_adapter_precision(policy, torch, view, gradient_tracker, stage=_stage)
    before_trainable = capture_trainable_state(policy, torch, stage=StageMarker.adapter_attached)
    before_export = capture_adapter_export_state(
        get_peft_model_state_dict(policy), torch, stage=StageMarker.adapter_attached
    )
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    opt = execution.optimizer
    try:
        optimizer = build_torch_optimizer(opt, trainable)
    except ValueError as exc:
        raise RolloutWorkerError(str(exc)) from exc
    max_steps = concrete_rollout_max_steps(execution, len(train_prompts))
    tracker = RolloutExecutionTracker(expected_steps=max_steps, gradients=gradient_tracker)
    tracker.on_train_begin(optimizer)

    # --- train via the GRPO primitive (generation, reward scoring and updates all under the sealed kernel;
    # a context failure propagates unwrapped) ---
    with enforced_attention_training_kernel(torch, view):
        try:
            result = run_rollout_training(
                policy,
                tokenizer,
                train_prompts,
                _reward_scorer,
                seq_len=seq_len,
                max_new_tokens=execution.rollout.max_new_tokens,
                group_size=execution.rollout.rollouts_per_prompt,
                max_steps=max_steps,
                sampling_temperature=execution.rollout.sampling_temperature,
                sampling_top_p=execution.rollout.sampling_top_p,
                kl_coefficient=execution.stability.kl_coefficient,
                clip_range=execution.stability.clip_range,
                entropy_bonus=execution.stability.entropy_bonus,
                advantage_normalization=execution.stability.advantage_normalization,
                max_prompt_length=max_prompt_length,
                truncation_allowed=view.truncation_allowed,
                seed=execution.seed,
                learning_rate=opt.learning_rate,
                lr_scheduler=opt.lr_scheduler or "linear",
                warmup_ratio=opt.warmup_ratio if opt.warmup_ratio is not None else 0.0,
                gradient_accumulation_steps=execution.batching.fallback_grad_accumulation_steps or 1,
                max_grad_norm=opt.max_grad_norm,
                optimizer=optimizer,
            )
        except TrainerError as exc:
            raise RolloutWorkerError(
                f"the GRPO training primitive refused the run: {exc}"
            ) from exc

    # --- replay the per-step evidence into the tracker, snapshot AFTER, seal the execution evidence ---
    for index in range(len(result["losses"])):
        tracker.record_step(
            index + 1,
            loss=result["losses"][index],
            rollouts_sampled=result["rollouts_per_step"][index],
            mean_reward=result["mean_rewards"][index],
            kl_to_reference=result["kls"][index],
            entropy=result["entropies"][index],
            mean_advantage=result["mean_advantages"][index],
        )
    after_trainable = capture_trainable_state(policy, torch, stage=StageMarker.optimizer_step)
    after_export = capture_adapter_export_state(
        get_peft_model_state_dict(policy), torch, stage=StageMarker.optimizer_step
    )
    execution_evidence = tracker.finalize(
        steps=len(result["losses"]),
        before=before_trainable,
        after=after_trainable,
        before_export=before_export,
        after_export=after_export,
        adapter_config_semantic_sha256=expected_saved_adapter_config_sha256(
            policy, cast(Any, types.SimpleNamespace(base_model=base_model))
        ),
    )

    # --- save the trained POLICY adapter + tokenizer ---
    out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))

    # --- PROMOTION GATE: held-out mean-reward LIFT (policy vs the frozen reference) under a bounded KL ---
    max_new_tokens = execution.rollout.max_new_tokens
    temperature = execution.rollout.sampling_temperature
    top_p = execution.rollout.sampling_top_p
    truncation_allowed = view.truncation_allowed
    # The promotion gate is measured with the same sealed kernel the policy was trained with.
    with enforced_attention_training_kernel(torch, view):
        try:
            policy_reward = evaluate_rollout_reward(
                policy, tokenizer, heldout_prompts, _reward_scorer, max_new_tokens=max_new_tokens,
                sampling_temperature=temperature, sampling_top_p=top_p,
                max_prompt_length=max_prompt_length, truncation_allowed=truncation_allowed,
                use_reference=False)
            baseline_reward = evaluate_rollout_reward(
                policy, tokenizer, heldout_prompts, _reward_scorer, max_new_tokens=max_new_tokens,
                sampling_temperature=temperature, sampling_top_p=top_p,
                max_prompt_length=max_prompt_length, truncation_allowed=truncation_allowed,
                use_reference=True)
            max_kl = evaluate_rollout_kl(
                policy, tokenizer, heldout_prompts, max_new_tokens=max_new_tokens,
                max_prompt_length=max_prompt_length, truncation_allowed=truncation_allowed,
                seed=execution.seed)
        except TrainerError as exc:
            raise RolloutWorkerError(
                f"the held-out rollout evaluation refused the prompts: {exc}"
            ) from exc

    # PROMOTION GATE: a non-improving RL bring-up is not a success - refuse a non-positive held-out lift.
    lift = policy_reward["mean_reward"] - baseline_reward["mean_reward"]
    if lift <= 0.0:
        raise RolloutWorkerError(
            f"the on-policy run did not improve held-out reward (policy {policy_reward['mean_reward']:.4f} "
            f"vs reference {baseline_reward['mean_reward']:.4f}, lift {lift:.4f} <= 0); a non-improving "
            f"rollout bring-up is not an admissible success."
        )

    # The KL bound is the sealed adaptive target when set, else the sealed penalty coefficient's implied
    # ceiling; a success that exceeds it is refused by the RolloutSuccessEvidence validator (reward-hacking).
    kl_bound = execution.stability.kl_target or max(execution.stability.kl_coefficient, 1e-3)
    return RolloutRunResult(
        output_dir=str(out),
        success_evidence=build_rollout_success_evidence(
            str(out),
            execution_evidence,
            heldout_prompts_evaluated=policy_reward["n"],
            heldout_baseline_mean_reward=baseline_reward["mean_reward"],
            heldout_policy_mean_reward=policy_reward["mean_reward"],
            heldout_max_kl_to_reference=max_kl,
            kl_bound=kl_bound,
        ),
    )
