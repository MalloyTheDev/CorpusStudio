"""The platform CLI JSON contracts — the exact stdout the Tauri shell / apps/web live flow parses.
`platform-plan` runs the real profiler+probes, so on a torch-less CI host it would refuse (not_ready);
we inject a synthetic READY host to exercise the resolve→fit→bundle path, and prove the --backend
selection flows through the CLI (incl. the honest Unsloth-on-Blackwell refusal)."""

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.platform.common import PackageLock, Ref
from corpus_studio.platform.contracts import (
    CapabilityReport,
    EffectiveCapabilities,
    EnvironmentProfile,
    EnvHost,
    ExecutionCapabilityCombination,
    GpuDevice,
    ParameterAccountingReport,
    ParameterEvidenceGap,
    ParameterScope,
    ParameterWindow,
    ProbeResult,
)
from corpus_studio.platform.parameter_accounting import parameter_accounting_hash_for

runner = CliRunner()
_SIG = "b" * 64
_MODEL_REVISION = "1" * 40


def _platform_plan_args(tmp_path, *, base_model: str = "m") -> list[str]:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps({"instruction": "Say hello.", "output": "Hello."}) + "\n",
        encoding="utf-8",
    )
    return [
        "platform-plan",
        "--base-model",
        base_model,
        "--model-revision",
        _MODEL_REVISION,
        "--dataset",
        str(dataset),
    ]


def _ready_profile(cc_major: int = 8, os_name: str = "linux") -> EnvironmentProfile:
    return EnvironmentProfile(
        environment_signature=_SIG,
        host=EnvHost(os=os_name),
        gpus=[
            GpuDevice(
                index=0, kind="cuda", name="Synthetic", vram_total_bytes=12_000_000_000,
                compute_capability=f"{cc_major}.0", compute_capability_major=cc_major,
            )
        ],
    )


def _ready_report(attn: str = "sdpa", *, backend_id: str = "corpus_studio") -> CapabilityReport:
    from corpus_studio.platform.backends import get_backend

    first_party = get_backend("corpus_studio")
    assert first_party is not None
    kernel = {
        "eager": "eager",
        "math": "torch_sdpa_math",
        "sdpa": "torch_sdpa_flash",
    }[attn]
    selected_backend = get_backend(backend_id)
    combination = ExecutionCapabilityCombination.model_validate(
        {
            "runtime_mode": "training",
            "device": "cuda",
            "precision": "bf16",
            "quantization": "nf4",
            "adapter_method": "qlora",
            "attention_impl": attn,
            "attention_kernel": kernel,
            "optimizer": "adamw_torch",
            "loss_impl": "cross_entropy",
            "checkpoint_impl": "adapter_only",
            "export_format": "adapter_peft",
            "execution_contract_version": "1.0.0",
            "probe": "synthetic_execution",
        }
    )
    probe_results = [
        ProbeResult(
            probe="synthetic_axes",
            outcome="PASS",
            proves={
                "adapter": ["qlora"],
                "attention": [attn],
                "attention_kernel": [kernel],
                "checkpoint": ["adapter_only"],
                "loss": ["cross_entropy", "liger_fused_ce"],
                "optimizer": ["adamw_torch", "paged_adamw_8bit"],
                "precision": ["bf16"],
            },
        ),
        ProbeResult(
            probe="bnb_4bit_load",
            outcome="PASS",
            proves={"quantization": ["nf4"]},
        ),
        ProbeResult(
            probe="trainer_contract",
            outcome="PASS",
            proves={
                "trainer_field": first_party.trainer_fields,
                "trainer_init_field": first_party.trainer_init_fields,
            },
        ),
        ProbeResult(
            probe="synthetic_execution",
            outcome="PASS",
            execution_combinations=[combination],
        ),
    ]
    return CapabilityReport(
        backend_id=backend_id,
        backend_version=selected_backend.backend_version if selected_backend is not None else None,
        environment_ref=Ref(id=_SIG), readiness="ready",
        bitsandbytes_ok=True,
        probe_results=probe_results,
        installed_packages=[
            PackageLock(name=name, version="1.0")
            for name in [
                "accelerate",
                "bitsandbytes",
                "datasets",
                "liger-kernel",
                "peft",
                "torch",
                "transformers",
                "trl",
            ]
        ],
        effective_capabilities=EffectiveCapabilities(
            precision_modes=["bf16"], quantization_modes=["nf4"], attention_impls=[attn],
            attention_kernels=[kernel],
            adapter_methods=["qlora"],
            optimizers=["adamw_torch", "paged_adamw_8bit"],
            loss_impls=["cross_entropy", "liger_fused_ce"],
            checkpoint_impls=["adapter_only"],
            execution_contract_versions=["1.0.0"],
            execution_combinations=[combination],
            trainer_fields=first_party.trainer_fields,
            trainer_init_fields=first_party.trainer_init_fields,
        ),
    )


def _ready_host(
    monkeypatch,
    *,
    cc_major: int = 8,
    attn: str = "sdpa",
    os_name: str = "linux",
    backend_id: str = "corpus_studio",
) -> None:
    """Inject a synthetic ready host so the planner produces a plan without torch/a GPU present.
    ``os_name`` matters on Blackwell: only native Windows forces the math mandate (WSL/Linux keep sdpa)."""
    monkeypatch.setattr(
        "corpus_studio.platform.profiler.build_environment_profile",
        lambda: _ready_profile(cc_major, os_name),
    )
    monkeypatch.setattr(
        "corpus_studio.platform.probes.run_capability_probes",
        lambda _profile: _ready_report(attn, backend_id=backend_id),
    )


def _accounting_report():
    model_ref = Ref(id="model", hash={"value": "c" * 64})
    scope = ParameterScope(
        scope_id="model",
        kind="model",
        model_ref=model_ref,
        coordinate_universe_id="model-coordinates",
        coordinate_universe_sha256="c" * 64,
        definition="One model coordinate universe.",
    )
    draft = ParameterAccountingReport(
        report_id="parameter-report",
        report_hash="0" * 64,
        generated_at="2026-07-13T00:00:00Z",
        profile="model_static",
        status="incomplete",
        model_ref=model_ref,
        gaps=[
            ParameterEvidenceGap(
                gap_id="logical-gap",
                kind="logical",
                scope=scope,
                window=ParameterWindow(
                    window_id="static-model",
                    kind="static_snapshot",
                    definition="One static snapshot.",
                ),
                reason="missing_observation",
                explanation="Logical evidence is absent.",
                resolution="Supply measured evidence.",
            )
        ],
    )
    return draft.model_copy(update={"report_hash": parameter_accounting_hash_for(draft)})


# ---- platform-backends -------------------------------------------------------


def test_platform_backends_json_lists_the_registry():
    result = runner.invoke(app, ["platform-backends", "--json"])
    assert result.exit_code == 0
    ids = [b["backend_id"] for b in json.loads(result.stdout)]
    assert ids == ["corpus_studio", "unsloth"]


# ---- platform-probe (works torch-less: readiness present) --------------------


def test_platform_probe_json_bundles_profile_and_report():
    result = runner.invoke(app, ["platform-probe", "--json"])
    assert result.exit_code == 0
    bundle = json.loads(result.stdout)
    assert "environment_profile" in bundle
    assert "capability_report" in bundle
    assert bundle["capability_report"]["readiness"] in {"ready", "cpu_toy_only", "not_ready"}


# ---- platform-plan --json (the live-flow bundle) -----------------------------


def test_platform_plan_json_bundles_plan_and_fit(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [*_platform_plan_args(tmp_path, base_model="Qwen/Qwen2.5-7B"), "--json"],
    )
    assert result.exit_code == 0
    bundle = json.loads(result.stdout)
    assert len(bundle["run_plan"]["plan_hash"]) == 64
    assert bundle["run_plan"]["backend_ref"]["id"] == "corpus_studio"
    resolved = bundle["run_plan"]["resolved_execution"]
    assert len(resolved["configuration_hash"]) == 64
    assert resolved["inputs"]["model"]["resolved_revision"] == _MODEL_REVISION
    assert resolved["inputs"]["dataset"]["location"].endswith("dataset.jsonl")
    assert bundle["run_plan"]["training_config_snapshot"] == {}
    physical = bundle["run_plan"]["physical_execution"]
    assert physical["evidence_status"] == "planned_not_measured"
    assert physical["parallelism"]["world_size"] == 1
    assert physical["offload_rules"] == []
    # a predicted fit rides along — and it is never the measured-only NATIVE_SAFE
    assert bundle["fit_classification"]["classification"] != "NATIVE_SAFE"


def test_platform_plan_dataset_format_flows_through_the_cli(monkeypatch, tmp_path):
    # A chat dataset (messages) planned as chat: the resolved execution data policy is the exact
    # formatter contract consumed by the worker. The dataset MUST be structurally chat (the new
    # conformance preflight refuses a chat plan over an instruction-shaped dataset).
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            "platform-plan",
            "--base-model",
            "m",
            "--model-revision",
            _MODEL_REVISION,
            "--dataset",
            str(_chat_dataset(tmp_path)),
            "--dataset-format",
            "chat",
            "--chat-template-sha256",
            "c" * 64,
            "--json",
        ],
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)["run_plan"]["resolved_execution"]["data"]
    assert data["dataset_format"] == "chat"
    assert data["chat_template_sha256"] == "c" * 64
    assert "format" not in data


def test_platform_plan_objective_flows_through_the_cli_for_a_preference_plan(monkeypatch, tmp_path):
    # Reachability: a preference plan is requestable from the SHIPPING CLI via --objective, and lowers to
    # a sealed preference execution config (admit-at-planning), not the SFT resolved_execution. Without the
    # option, --task-type preference would always refuse as "no executable variant".
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--task-type",
            "preference",
            "--objective",
            "dpo_qlora",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    plan = json.loads(result.stdout)["run_plan"]
    assert plan["resolved_preference_execution"] is not None
    assert plan["resolved_execution"] is None
    assert plan["resolved_preference_execution"]["objective_ref"]["id"] == "dpo_qlora"


def test_platform_plan_full_finetune_flows_through_the_cli(monkeypatch, tmp_path):
    # Reachability: a full-parameter SFT plan is requestable from the SHIPPING CLI via --adapter-method
    # full_finetune (+ --export-format merged_safetensors), and lowers to a sealed full-model
    # ResolvedFullFinetuneExecutionConfiguration - NOT the adapter resolved_execution. Without the option a
    # user could not request a full fine-tune at all (workload_verified but unreachable via the CLI).
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--adapter-method",
            "full_finetune",
            "--export-format",
            "merged_safetensors",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    plan = json.loads(result.stdout)["run_plan"]
    ff = plan["resolved_full_finetune_execution"]
    assert ff is not None and plan["resolved_execution"] is None
    assert ff["adapter"]["method"] == "full_finetune"
    assert ff["export_format"] == "merged_safetensors"


def test_platform_plan_preference_dataset_format_is_reachable_from_the_cli(monkeypatch, tmp_path):
    # A REAL DPO plan's data is prompt/chosen/rejected pairs. --dataset-format preference now passes the
    # conformance preflight (a first-class format) AND the preference resolver seals its own
    # PreferenceDataPolicy - the SFT TrainingDataPolicy is NOT built for a preference plan, so 'preference'
    # no longer breaks it. Previously the CLI refused with "unknown dataset_format 'preference'".
    _ready_host(monkeypatch)
    pref = tmp_path / "pref.jsonl"
    pref.write_text(
        json.dumps({"prompt": "Q?", "chosen": "right", "rejected": "wrong"}) + "\n", encoding="utf-8"
    )
    result = runner.invoke(
        app,
        [
            "platform-plan", "--base-model", "m", "--model-revision", _MODEL_REVISION,
            "--dataset", str(pref), "--task-type", "preference", "--objective", "dpo_qlora",
            "--dataset-format", "preference", "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    plan = json.loads(result.stdout)["run_plan"]
    pref_ex = plan["resolved_preference_execution"]
    assert pref_ex is not None and plan["resolved_execution"] is None
    assert pref_ex["data"]["schema_id"] == "preference"


def test_platform_plan_dpo_knobs_flow_to_the_sealed_preference_config(monkeypatch, tmp_path):
    # --dpo-beta / --dpo-label-smoothing / --max-prompt-length are the operator's DPO knobs; they seal
    # into the preference config instead of the resolver's fixed defaults.
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--task-type",
            "preference",
            "--objective",
            "dpo_qlora",
            "--dpo-beta",
            "0.25",
            "--dpo-label-smoothing",
            "0.1",
            "--max-prompt-length",
            "1000",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    pref = json.loads(result.stdout)["run_plan"]["resolved_preference_execution"]
    assert pref["preference"]["beta"] == 0.25
    assert pref["preference"]["label_smoothing"] == 0.1
    assert pref["data"]["max_prompt_length"] == 1000


def test_platform_plan_allocator_policy_flows_through_the_cli(monkeypatch, tmp_path):
    # --allocator-policy + --max-split-size-mb seal the CUDA allocator config into the plan (so the
    # seq-4096 paged config no longer smuggles it via the dispatch env).
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--allocator-policy",
            "max_split_size",
            "--max-split-size-mb",
            "128",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    plan = json.loads(result.stdout)["run_plan"]
    assert plan["allocator_policy"] == "max_split_size"
    assert plan["allocator_max_split_size_mb"] == 128


def test_platform_plan_lora_rank_flows_through_the_cli(monkeypatch, tmp_path):
    # --lora-r / --lora-alpha seal into the plan's adapter - the lever for long-sequence runs at the
    # card's memory edge (a smaller rank halves the adapter's weight/grad/optimizer VRAM).
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    adapter = json.loads(result.stdout)["run_plan"]["adapter"]
    assert adapter["lora_r"] == 8
    assert adapter["lora_alpha"] == 16


def test_platform_plan_output_dir_flows_into_resolved_execution(monkeypatch, tmp_path):
    # --output-dir controls where the trainer saves the adapter (so a run can target a project dir,
    # not the CWD). It must reach the sealed worker configuration as the user's own root, modulo the
    # one canonicalisation the product documents (expanduser + realpath). Asserting a hardcoded
    # POSIX string would be wrong on Windows, where realpath anchors a drive-relative absolute path
    # to the current drive; assert the documented canonicalisation instead.
    _ready_host(monkeypatch)
    requested = "/some/project/adapters/wbg"
    expected = str(Path(os.path.realpath(os.path.expanduser(requested))))
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--output-dir",
            requested,
            "--json",
        ],
    )
    assert result.exit_code == 0
    resolved = json.loads(result.stdout)["run_plan"]["resolved_execution"]
    assert resolved["output_dir"] == expected
    # Not a default root and not CWD-relative: the requested tail survives canonicalisation
    # unchanged, and the root is absolute.
    canonical = Path(resolved["output_dir"])
    assert canonical.is_absolute()
    assert canonical.parts[-3:] == ("project", "adapters", "wbg")


def test_platform_plan_memory_efficient_requires_an_exact_combination_probe(monkeypatch, tmp_path):
    # Independent paged-optimizer and Liger evidence cannot be combined into an executable claim.
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [*_platform_plan_args(tmp_path), "--memory-efficient", "--json"],
    )
    assert result.exit_code == 2
    assert "complete requested execution tuple" in result.output


def test_platform_plan_refuses_unsloth_without_execution_contract(monkeypatch, tmp_path):
    # Host capability evidence cannot upgrade a backend whose manifest does not implement the sealed
    # execution contract. Unsloth remains unavailable until its worker consumes contract 1.0.0.
    _ready_host(monkeypatch, cc_major=8, attn="sdpa", backend_id="unsloth")
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--backend",
            "unsloth",
            "--json",
        ],
    )
    assert result.exit_code == 2
    assert "resolved execution contract '1.0.0' not supported" in result.output


def test_platform_plan_rejects_unsloth_on_a_native_windows_blackwell_math_plan(
    monkeypatch, tmp_path
):
    # NATIVE WINDOWS + Blackwell forces math (WDDM flash deadlock); Unsloth declares no math, and it
    # also lacks the resolved execution contract, so the planner refuses through the CLI.
    _ready_host(
        monkeypatch,
        cc_major=12,
        attn="math",
        os_name="windows",
        backend_id="unsloth",
    )
    result = runner.invoke(
        app,
        [
                *_platform_plan_args(tmp_path),
                "--backend",
                "unsloth",
            ],
    )
    assert result.exit_code == 2
    assert "can't run this plan" in result.stderr or "can't run this plan" in result.output
    assert "attention 'math' not supported" in result.output
    assert "resolved execution contract '1.0.0' not supported" in result.output


def test_platform_plan_refuses_unsloth_on_wsl_without_execution_contract(monkeypatch, tmp_path):
    # The WDDM-only math mandate does not apply to a WSL profile, so attention resolves to proven SDPA.
    # The plan is still refused because Unsloth does not implement the resolved execution contract.
    _ready_host(
        monkeypatch, cc_major=12, attn="sdpa", os_name="wsl", backend_id="unsloth"
    )
    result = runner.invoke(
        app,
        [
                *_platform_plan_args(tmp_path),
                "--backend",
                "unsloth",
                "--json",
        ],
    )
    assert result.exit_code == 2
    assert "resolved execution contract '1.0.0' not supported" in result.output
    assert "attention 'sdpa' not supported" not in result.output


def test_platform_plan_json_survives_stdout_noise_from_a_probe(monkeypatch, tmp_path):
    # A probe/import that prints a banner to STDOUT (historically older bitsandbytes) must not corrupt
    # the JSON bundle the Tauri shell parses — the CLI redirects probe-time stdout to stderr.
    def _noisy_profile() -> EnvironmentProfile:
        print("=== Welcome to bitsandbytes! (BUG REPORT banner) ===")  # noqa: T201 - simulates the lib
        return _ready_profile()

    monkeypatch.setattr("corpus_studio.platform.profiler.build_environment_profile", _noisy_profile)
    monkeypatch.setattr(
        "corpus_studio.platform.probes.run_capability_probes", lambda _p: _ready_report()
    )
    result = runner.invoke(
        app, [*_platform_plan_args(tmp_path), "--json"]
    )
    assert result.exit_code == 0
    bundle = json.loads(result.stdout)  # pure JSON despite the banner
    assert len(bundle["run_plan"]["plan_hash"]) == 64
    assert "bitsandbytes" in result.stderr  # the banner was redirected off stdout, onto stderr


def test_platform_plan_loads_and_copies_a_hash_sealed_parameter_report(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    plan_args = _platform_plan_args(tmp_path)
    report = _accounting_report()
    report_path = tmp_path / "ParameterAccountingReport.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    out = tmp_path / "plan"
    result = runner.invoke(
        app,
        [
            *plan_args,
            "--parameter-accounting-report",
            str(report_path),
            "--out",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    bundle = json.loads(result.stdout)
    pinned = bundle["run_plan"]["parameter_accounting_ref"]
    assert pinned["id"] == report.report_id
    assert pinned["hash"]["value"] == report.report_hash
    assert (out / "ParameterAccountingReport.json").exists()


def test_platform_plan_refuses_a_tampered_parameter_report(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    plan_args = _platform_plan_args(tmp_path)
    report = _accounting_report().model_copy(update={"report_hash": "0" * 64})
    path = tmp_path / "tampered.json"
    path.write_text(report.model_dump_json(), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            *plan_args,
            "--parameter-accounting-report",
            str(path),
        ],
    )
    assert result.exit_code == 2
    assert "hash mismatch" in result.output


def test_platform_plan_refuses_unverified_nontrivial_physical_spec(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    plan_args = _platform_plan_args(tmp_path)
    spec = {
        "resources": [
            {
                "resource_id": "compute-0",
                "tier": "gpu",
                "device_kind": "cuda",
                "device_id": "cuda:0",
            },
            {
                "resource_id": "host-ram",
                "tier": "pageable_ram",
                "device_kind": "cpu",
                "device_id": "cpu:0",
            },
        ],
        "placements": [
            {
                "placement_id": "parameters-authoritative",
                "state": "parameters",
                "selector": {"whole_model": True},
                "resource_id": "compute-0",
                "role": "authoritative",
            }
        ],
        "offload_rules": [
            {
                "rule_id": "parameter-offload",
                "state": "parameters",
                "selector": {"whole_model": True},
                "source_resource_id": "compute-0",
                "target_resource_id": "host-ram",
                "mechanism": "cpu_copy",
                "trigger": "after_use",
            }
        ],
        "parallelism": {
            "world_size": 1,
            "ranks": [{"rank": 0, "resource_id": "compute-0"}],
        },
    }
    path = tmp_path / "physical.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            *plan_args,
            "--physical-spec",
            str(path),
        ],
    )
    assert result.exit_code == 2
    assert "can't run the physical plan" in result.output


def test_platform_run_refuses_a_tampered_plan_hash(tmp_path):
    from corpus_studio.platform.supervisor import demo_run_plan

    body = demo_run_plan().model_dump(mode="json")
    body["seed"] += 1
    path = tmp_path / "RunPlan.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    result = runner.invoke(app, ["platform-run", str(path)])
    assert result.exit_code == 2
    assert "plan_hash does not match" in result.output


def test_platform_run_help_exposes_the_bounded_preflight_deadline():
    from typer.main import get_command

    root = get_command(app)
    platform_run_command = root.commands["platform-run"]
    option = next(
        parameter
        for parameter in platform_run_command.params
        if "--preflight-timeout" in parameter.opts
    )
    assert option.default == 1800.0
    assert "Non-extendable deadline" in (option.help or "")


# ---- batching flags: --micro-batch-size / --gradient-accumulation-steps -------
# The planner defaults (micro_batch_size=1, gradient_accumulation_steps=8) are product-wide behavior;
# these opt-in flags let a caller seal an EXACT batching tuple (e.g. a preregistered research cell that
# mandates gradient accumulation 1) without changing what omitting the flags produces. The sealed value
# is consumed verbatim by the worker (train_config_from_resolved), so it must survive plan -> resolved
# execution -> trainer config with no post-seal override.


def _resolved_batching(run_plan: dict) -> tuple[int, int]:
    from corpus_studio.platform.contracts import ResolvedExecutionConfiguration
    from corpus_studio.training.trainer import train_config_from_resolved

    resolved = run_plan["resolved_execution"]
    execution = ResolvedExecutionConfiguration.model_validate(resolved)
    cfg = train_config_from_resolved(execution)
    return cfg.micro_batch_size, cfg.gradient_accumulation_steps


def _option_lower_bound(option: object) -> object:
    """Return the numeric lower bound (min) a typer option enforces, on either typer generation.

    Newer typer (0.29.3 in CI) ships its own vendored click and stores the range on the option
    itself as ``option.min``. Older click-based typer stores it on the parameter type, a
    ``click.IntRange``, as ``option.type.min``. Returns None when no bound is declared.
    """
    if hasattr(option, "min"):
        return getattr(option, "min", None)
    return getattr(getattr(option, "type", None), "min", None)


@pytest.mark.parametrize("flag", ["--micro-batch-size", "--gradient-accumulation-steps"])
def test_platform_plan_batching_flags_appear_in_help(flag):
    from typer.main import get_command

    root = get_command(app)
    platform_plan_command = root.commands["platform-plan"]
    option = next(
        parameter for parameter in platform_plan_command.params if flag in parameter.opts
    )
    # the option is exposed with help text and a positivity floor (range min=1)
    assert (option.help or "").strip()
    assert _option_lower_bound(option) == 1


@pytest.mark.parametrize("flag", ["--micro-batch-size", "--gradient-accumulation-steps"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_platform_plan_rejects_nonpositive_batching(tmp_path, flag, value):
    # Range validation happens at the click layer, before host profiling, so no ready host is needed:
    # a zero or negative microstep count can never seal a plan.
    result = runner.invoke(app, [*_platform_plan_args(tmp_path), flag, value, "--json"])
    assert result.exit_code != 0


def test_platform_plan_sealed_batching_flows_to_plan_resolved_and_trainer(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    result = runner.invoke(
        app,
        [
            *_platform_plan_args(tmp_path),
            "--micro-batch-size",
            "1",
            "--gradient-accumulation-steps",
            "1",
            "--json",
        ],
    )
    assert result.exit_code == 0
    run_plan = json.loads(result.stdout)["run_plan"]
    # micro-batch=1 and grad-accum=1 reach the sealed RunPlan (top-level batching)
    assert run_plan["batching"]["micro_batch_size"] == 1
    assert run_plan["batching"]["fallback_grad_accumulation_steps"] == 1
    # both values reach the ResolvedExecutionConfiguration
    resolved = run_plan["resolved_execution"]["batching"]
    assert resolved["micro_batch_size"] == 1
    assert resolved["fallback_grad_accumulation_steps"] == 1
    # and the trainer receives the exact sealed values (no post-seal override)
    assert _resolved_batching(run_plan) == (1, 1)


def test_platform_plan_omitted_batching_flags_preserve_existing_defaults(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    result = runner.invoke(app, [*_platform_plan_args(tmp_path), "--json"])
    assert result.exit_code == 0
    run_plan = json.loads(result.stdout)["run_plan"]
    # omitting the flags preserves the product-wide defaults: micro_batch_size=1, grad-accum=8
    assert run_plan["batching"]["micro_batch_size"] == 1
    assert run_plan["batching"]["fallback_grad_accumulation_steps"] == 8
    resolved = run_plan["resolved_execution"]["batching"]
    assert resolved["micro_batch_size"] == 1
    assert resolved["fallback_grad_accumulation_steps"] == 8
    assert _resolved_batching(run_plan) == (1, 8)


# ---- dataset-format structural conformance (refuse before sealing a plan) -----
# Regression for the observed UNSUPPORTED_CONFIGURATION / "no usable training rows" failure: a chat
# dataset planned as instruction rendered zero rows and only failed AFTER GPU model allocation. The
# planner must now refuse such a plan on the CPU, before any plan id/hash is minted.


def _chat_dataset(tmp_path):
    # mirrors pipeline_smoke_fixture_v2.jsonl: a messages list of system/user/assistant turns
    ds = tmp_path / "chat.jsonl"
    ds.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Write the lowercase form of ALPHA."},
                    {"role": "assistant", "content": "alpha"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return ds


def test_platform_plan_refuses_chat_dataset_planned_as_instruction(monkeypatch, tmp_path):
    from corpus_studio.platform.execution_config import stable_file_sha256

    _ready_host(monkeypatch)
    ds = _chat_dataset(tmp_path)
    digest_before = stable_file_sha256(str(ds))
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "platform-plan",
            "--base-model",
            "m",
            "--model-revision",
            _MODEL_REVISION,
            "--dataset",
            str(ds),
            "--dataset-format",
            "instruction",
            "--out",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 2
    assert "structurally incompatible" in result.output
    # no plan id or plan hash is minted for a refused plan
    assert not out.exists() or not list(out.rglob("RunPlan.json"))
    # the dataset bytes are unchanged (read-only preflight, no auto-switch/repair)
    assert stable_file_sha256(str(ds)) == digest_before


def test_platform_plan_accepts_chat_dataset_planned_as_chat(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    ds = _chat_dataset(tmp_path)
    result = runner.invoke(
        app,
        [
            "platform-plan",
            "--base-model",
            "m",
            "--model-revision",
            _MODEL_REVISION,
            "--dataset",
            str(ds),
            "--dataset-format",
            "chat",
            "--chat-template-sha256",
            "c" * 64,
            "--json",
        ],
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)["run_plan"]["resolved_execution"]["data"]
    assert data["dataset_format"] == "chat"


def test_platform_plan_instruction_dataset_remains_compatible(monkeypatch, tmp_path):
    # existing instruction callers + the instruction default keep passing the new preflight
    _ready_host(monkeypatch)
    result = runner.invoke(app, [*_platform_plan_args(tmp_path), "--json"])
    assert result.exit_code == 0


def _partial_chat_dataset(tmp_path):
    # Two structurally-valid chat rows plus one that cannot render (no messages list). The set is
    # is_conformant (>=1 compatible) so the zero-row gate passes; the partial gate is what must fire.
    ds = tmp_path / "partial_chat.jsonl"
    good = {
        "messages": [
            {"role": "user", "content": "Write the lowercase form of ALPHA."},
            {"role": "assistant", "content": "alpha"},
        ]
    }
    ds.write_text(
        "\n".join(json.dumps(r) for r in (good, good, {"note": "not chat-shaped"})) + "\n",
        encoding="utf-8",
    )
    return ds


def test_platform_plan_refuses_partially_unrenderable_dataset(monkeypatch, tmp_path):
    # A plan must not silently seal claiming the whole dataset when only some rows render. Default is
    # fail closed: 2 of 3 chat rows render, 1 does not -> refuse with the exact counts, mint no plan.
    from corpus_studio.platform.execution_config import stable_file_sha256

    _ready_host(monkeypatch)
    ds = _partial_chat_dataset(tmp_path)
    digest_before = stable_file_sha256(str(ds))
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "platform-plan",
            "--base-model", "m",
            "--model-revision", _MODEL_REVISION,
            "--dataset", str(ds),
            "--dataset-format", "chat",
            "--chat-template-sha256", "c" * 64,
            "--out", str(out),
            "--json",
        ],
    )
    assert result.exit_code == 2
    assert "1 of 3 row(s)" in result.output
    assert "over-claim the trained row count" in result.output
    assert "--allow-unrenderable-rows" in result.output
    # no plan id, plan hash, or sealed conformance is minted for a refused plan
    assert not out.exists() or not list(out.rglob("RunPlan.json"))
    assert not out.exists() or not list(out.rglob("DatasetConformance.json"))
    # read-only preflight: the dataset bytes are unchanged
    assert stable_file_sha256(str(ds)) == digest_before


def test_platform_plan_allow_unrenderable_rows_seals_and_records_conformance(monkeypatch, tmp_path):
    # With the explicit opt-in, the plan seals but is HONEST: it warns, and the sealed evidence +
    # --json bundle record exactly how many rows the dataset_format renders vs drops.
    _ready_host(monkeypatch)
    ds = _partial_chat_dataset(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "platform-plan",
            "--base-model", "m",
            "--model-revision", _MODEL_REVISION,
            "--dataset", str(ds),
            "--dataset-format", "chat",
            "--chat-template-sha256", "c" * 64,
            "--allow-unrenderable-rows",
            "--out", str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0
    # the operator is warned on stderr (never silent) about the dropped rows
    assert "WARNING" in result.stderr and "1 of 3 row(s)" in result.stderr
    # the sealed conformance verdict is written next to the plan
    sealed = json.loads((out / "DatasetConformance.json").read_text(encoding="utf-8"))
    assert sealed == {
        "dataset_format": "chat",
        "total_rows": 3,
        "compatible_rows": 2,
        "rejected_rows": 1,
        "representative_rejections": [{"index": 2, "reason": "no non-empty 'messages' list"}],
    }
    # and the live-flow bundle carries the same verdict for the client
    bundle = json.loads(result.stdout)
    assert bundle["dataset_conformance"]["compatible_rows"] == 2
    assert bundle["dataset_conformance"]["rejected_rows"] == 1


def test_platform_plan_bundle_records_full_conformance_for_a_clean_dataset(monkeypatch, tmp_path):
    # A fully compatible dataset seals with rejected_rows == 0 recorded, so a downstream reader can
    # always trust the sealed row accounting rather than inferring "all rows" from silence.
    _ready_host(monkeypatch)
    result = runner.invoke(app, [*_platform_plan_args(tmp_path), "--json"])
    assert result.exit_code == 0
    conformance = json.loads(result.stdout)["dataset_conformance"]
    assert conformance["rejected_rows"] == 0
    assert conformance["compatible_rows"] == conformance["total_rows"] >= 1


def test_platform_plan_pretraining_from_scratch_through_the_cli(monkeypatch, tmp_path):
    # Reachability: a from-scratch pretraining plan is requestable from the SHIPPING CLI. Its corpus is a
    # PretrainingDataPolicy manifest (NOT an instruction/chat dataset, so the row-conformance preflight is
    # skipped), and it lowers to a sealed resolved_pretraining_execution (admit-at-planning; the runner
    # refuses it at execution until the pretraining worker + wheel land).
    _ready_host(monkeypatch)
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "shard_id": "s0",
                        "location": "corpus/s0.jsonl",
                        "source": "web",
                        "row_count": 100,
                        "token_count": 100000,
                        "content_sha256": "d" * 64,
                    }
                ],
                "data_seed": 42,
                "global_batch_size": 8,
                "token_budget": 1000000,
            }
        ),
        encoding="utf-8",
    )
    arch = tmp_path / "config.json"
    arch.write_text(json.dumps({"model_type": "llama", "hidden_size": 256}), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "platform-plan",
            "--base-model",
            "arch:demo-small",
            "--dataset",
            str(manifest),
            "--task-type",
            "pretraining",
            "--init-mode",
            "random",
            "--architecture-config",
            str(arch),
            "--init-vocab-size",
            "32000",
            "--tokenizer-source",
            "train",
            "--tokenizer-algorithm",
            "bpe",
            "--tokenizer-vocab-size",
            "32000",
            "--tokenizer-special-tokens",
            "<bos>,<eos>,<pad>,<unk>",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)["run_plan"]
    assert plan["task_type"] == "pretraining"
    assert plan["resolved_execution"] is None
    cfg = plan["resolved_pretraining_execution"]
    assert cfg is not None
    assert cfg["init"]["mode"] == "random"
    assert cfg["objective_ref"]["id"] == "pretraining"
    assert cfg["tokenizer_source"]["mode"] == "train"
    assert cfg["tokenizer_source"]["vocab_size"] == 32000


def _pretraining_cli_args(tmp_path):
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "shard_id": "s0",
                        "location": "corpus/s0.jsonl",
                        "source": "web",
                        "row_count": 100,
                        "token_count": 100000,
                        "content_sha256": "d" * 64,
                    }
                ],
                "data_seed": 42,
                "global_batch_size": 8,
                "token_budget": 1000000,
            }
        ),
        encoding="utf-8",
    )
    arch = tmp_path / "config.json"
    arch.write_text(
        json.dumps({"model_type": "llama", "hidden_size": 256, "vocab_size": 32000}),
        encoding="utf-8",
    )
    return [
        "platform-plan",
        "--base-model", "arch:demo",
        "--dataset", str(manifest),
        "--task-type", "pretraining",
        "--init-mode", "random",
        "--architecture-config", str(arch),
        "--tokenizer-source", "train",
        "--tokenizer-algorithm", "bpe",
        "--tokenizer-vocab-size", "32000",
        "--tokenizer-special-tokens", "<eos>",
    ]


def test_platform_plan_pretraining_defaults_model_vocab_to_the_arch_config(monkeypatch, tmp_path):
    # AUDIT fix: the architecture config's vocab_size is the model's embedding size - default the model
    # vocab to it (the operator need not re-type it), and it flows into the sealed init spec.
    _ready_host(monkeypatch)
    result = runner.invoke(app, [*_pretraining_cli_args(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    cfg = json.loads(result.stdout)["run_plan"]["resolved_pretraining_execution"]
    assert cfg["init"]["vocab_size"] == 32000


def test_platform_plan_pretraining_refuses_a_vocab_that_contradicts_the_arch_config(monkeypatch, tmp_path):
    # AUDIT fix: an explicit --init-vocab-size that disagrees with the architecture config is refused
    # fail-closed (a silent mismatch would seal a broken model).
    _ready_host(monkeypatch)
    result = runner.invoke(
        app, [*_pretraining_cli_args(tmp_path), "--init-vocab-size", "50000", "--json"]
    )
    assert result.exit_code == 2
    assert "contradicts the architecture config" in result.output


def _admitted_custom_decoder(tmp_path):
    """A custom_decoder arch config + an admitted vetting report for a clean bundle. Returns
    (pretraining args, bundle path, vetting path)."""
    from corpus_studio.platform.custom_code_vetting import build_report

    args = _pretraining_cli_args(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "custom_decoder", "corpus_studio_needs_custom_code": True, "vocab_size": 32000}
        ),
        encoding="utf-8",
    )
    bundle = tmp_path / "block.py"
    bundle.write_text(
        "import torch\n\nclass MyBlock(torch.nn.Module):\n"
        "    def forward(self, input_ids):\n        return input_ids\n",
        encoding="utf-8",
    )
    report = build_report(bundle.read_bytes(), entry_symbol="MyBlock")
    vetting = tmp_path / "vetting.json"
    vetting.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    return args, bundle, vetting


def test_platform_plan_refuses_a_custom_decoder_without_admission(monkeypatch, tmp_path):
    # The mode-3 gate: a custom_decoder plan is refused WITHOUT an admitted custom-block bundle. Execution
    # stays gated at the worker regardless of admission.
    _ready_host(monkeypatch)
    args, _bundle, _vetting = _admitted_custom_decoder(tmp_path)
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 2, result.output
    assert "custom_decoder architecture requires" in result.output


def test_platform_plan_refuses_a_needs_custom_code_marker(monkeypatch, tmp_path):
    # The durable marker triggers the same admission gate even if model_type is renamed - defense in depth.
    _ready_host(monkeypatch)
    args = _pretraining_cli_args(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "llama", "corpus_studio_needs_custom_code": True, "vocab_size": 32000}
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 2, result.output


def test_platform_plan_seals_an_admitted_custom_decoder(monkeypatch, tmp_path):
    # The valid mode-3 path: an admitted, hash-matching bundle seals a CustomModelCodeSpec into the init.
    _ready_host(monkeypatch)
    args, bundle, vetting = _admitted_custom_decoder(tmp_path)
    result = runner.invoke(
        app,
        [*args, "--custom-code-bundle", str(bundle), "--custom-code-vetting", str(vetting), "--json"],
    )
    assert result.exit_code == 0, result.output
    cc = json.loads(result.stdout)["run_plan"]["resolved_pretraining_execution"]["init"]["custom_code"]
    assert cc is not None
    assert cc["entry_symbol"] == "MyBlock" and cc["vetting_verdict"] == "admitted"
    assert cc["trust_remote_code"] is False
    assert cc["code_bundle_ref"]["hash"]["value"] == cc["code_bundle_ref"]["hash"]["value"]


def test_platform_plan_refuses_a_rejected_vetting(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    from corpus_studio.platform.custom_code_vetting import build_report

    args, bundle, vetting = _admitted_custom_decoder(tmp_path)
    rejected = build_report(b"import os\nclass MyBlock:\n    pass\n", entry_symbol="MyBlock")
    vetting.write_text(json.dumps(rejected.model_dump(mode="json")), encoding="utf-8")
    result = runner.invoke(
        app,
        [*args, "--custom-code-bundle", str(bundle), "--custom-code-vetting", str(vetting), "--json"],
    )
    assert result.exit_code == 2, result.output


def test_platform_plan_refuses_a_vetting_that_does_not_match_the_bundle(monkeypatch, tmp_path):
    # An admitted report for DIFFERENT bytes must not admit a tampered bundle (the hash binds admission).
    _ready_host(monkeypatch)
    args, bundle, vetting = _admitted_custom_decoder(tmp_path)
    bundle.write_text(
        "import torch\n\nclass MyBlock(torch.nn.Module):\n"
        "    def forward(self, input_ids):\n        return input_ids + 1\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [*args, "--custom-code-bundle", str(bundle), "--custom-code-vetting", str(vetting), "--json"],
    )
    assert result.exit_code == 2, result.output
    assert "does not match the bundle bytes" in result.output


def test_platform_plan_refuses_a_stale_analyzer_version(monkeypatch, tmp_path):
    # A report from an older analyzer (looser rules) must not admit code the current rules would reject.
    _ready_host(monkeypatch)
    args, bundle, vetting = _admitted_custom_decoder(tmp_path)
    report = json.loads(vetting.read_text(encoding="utf-8"))
    report["analyzer_version"] = "0.9.0"  # pretend an older analyzer produced it
    vetting.write_text(json.dumps(report), encoding="utf-8")
    result = runner.invoke(
        app,
        [*args, "--custom-code-bundle", str(bundle), "--custom-code-vetting", str(vetting), "--json"],
    )
    assert result.exit_code == 2, result.output
    assert "different analyzer version" in result.output


def test_platform_plan_refuses_custom_code_flags_on_a_standard_arch(monkeypatch, tmp_path):
    # A family / composed-on-standard-blocks design needs no custom code; flags there are refused.
    _ready_host(monkeypatch)
    args = _pretraining_cli_args(tmp_path)  # a llama arch config
    bundle = tmp_path / "b.py"
    bundle.write_text("class C:\n    pass\n", encoding="utf-8")
    vetting = tmp_path / "v.json"
    vetting.write_text("{}", encoding="utf-8")
    result = runner.invoke(
        app,
        [*args, "--custom-code-bundle", str(bundle), "--custom-code-vetting", str(vetting), "--json"],
    )
    assert result.exit_code == 2, result.output
    assert "custom_decoder" in result.output


# ---- provenance preflight: Claude, OpenAI and Google output never trains -------------------------


def _tagged_dataset(tmp_path, teachers):
    dataset = tmp_path / "tagged.jsonl"
    rows = []
    for index, teacher in enumerate(teachers):
        row = {"instruction": f"Say hello {index}.", "output": "Hello."}
        if teacher is not None:
            row["meta"] = {"teacher": teacher}
        rows.append(json.dumps(row))
    dataset.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dataset


def _plan_args_for(dataset) -> list[str]:
    return [
        "platform-plan",
        "--base-model",
        "m",
        "--model-revision",
        _MODEL_REVISION,
        "--dataset",
        str(dataset),
    ]


def test_platform_plan_refuses_to_seal_a_claude_tagged_row(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    dataset = _tagged_dataset(tmp_path, ["claude-opus-4-8", "ollama/llama3", None])
    out = tmp_path / "out"
    result = runner.invoke(app, [*_plan_args_for(dataset), "--out", str(out), "--json"])
    assert result.exit_code == 1, result.output
    assert "Refusing to seal the plan: 1 training row(s)" in result.output
    assert "'claude-opus-4-8' (1 row(s))" in result.output
    assert "run_plan" not in result.stdout
    assert not out.exists() or not list(out.rglob("RunPlan.json"))


def test_platform_plan_refusal_names_the_first_few_teachers(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    dataset = _tagged_dataset(
        tmp_path,
        ["gpt-4o", "gpt-4o", "us.anthropic.claude-sonnet-4", "gemini-2.5-pro", "o3-mini"],
    )
    result = runner.invoke(app, [*_plan_args_for(dataset), "--json"])
    assert result.exit_code == 1, result.output
    assert "5 training row(s)" in result.output
    assert "'gpt-4o' (2 row(s))" in result.output
    # Only the first three teachers (most rows first, then by name) are listed.
    assert "'gemini-2.5-pro' (1 row(s))" in result.output
    assert "'o3-mini' (1 row(s))" in result.output
    assert "us.anthropic.claude-sonnet-4" not in result.output


def test_platform_plan_allowlist_file_cannot_clear_a_frontier_teacher(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    dataset = _tagged_dataset(tmp_path, ["claude-opus-4-8"])
    (tmp_path / "provenance_allowlist.json").write_text(
        json.dumps({"claude-opus-4-8": "old approval", "anthropic": "old"}), encoding="utf-8"
    )
    result = runner.invoke(app, [*_plan_args_for(dataset), "--json"])
    assert result.exit_code == 1, result.output


def test_platform_plan_warns_but_seals_with_untagged_rows(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    result = runner.invoke(app, [*_platform_plan_args(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert "provenance warning: 1 training row(s) have no teacher tag" in result.output
    assert len(json.loads(result.stdout)["run_plan"]["plan_hash"]) == 64


def test_platform_plan_seals_clean_tagged_rows_without_a_warning(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    dataset = _tagged_dataset(tmp_path, ["ollama/llama3", "openai_compatible/qwen2.5-7b"])
    result = runner.invoke(app, [*_plan_args_for(dataset), "--json"])
    assert result.exit_code == 0, result.output
    assert "provenance warning" not in result.output


def test_platform_plan_refuses_a_frontier_tagged_pretraining_shard(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    shard = tmp_path / "corpus" / "s0.jsonl"
    shard.parent.mkdir()
    shard.write_text(
        json.dumps({"text": "Some corpus text.", "meta": {"teacher": "models/gemini-2.5"}}) + "\n",
        encoding="utf-8",
    )
    args = _pretraining_cli_args(tmp_path)
    _reseal_shard_digest(tmp_path / "corpus.json", shard)
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 1, result.output
    assert "1 corpus row(s)" in result.output
    assert "'models/gemini-2.5'" in result.output


def _reseal_shard_digest(manifest_path, shard_path):
    import hashlib

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shards"][0]["content_sha256"] = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_platform_plan_refuses_a_shard_whose_bytes_differ_from_its_sealed_digest(
    monkeypatch, tmp_path
):
    _ready_host(monkeypatch)
    shard = tmp_path / "corpus" / "s0.jsonl"
    shard.parent.mkdir()
    shard.write_text(json.dumps({"text": "Some corpus text."}) + "\n", encoding="utf-8")
    result = runner.invoke(app, [*_pretraining_cli_args(tmp_path), "--json"])
    assert result.exit_code == 2, result.output
    assert "provenance preflight failed" in result.output


def test_platform_plan_warns_when_a_pretraining_shard_is_missing(monkeypatch, tmp_path):
    _ready_host(monkeypatch)
    result = runner.invoke(app, [*_pretraining_cli_args(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert "1 corpus shard(s) were not found at plan time" in result.output
