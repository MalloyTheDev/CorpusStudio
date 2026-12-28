from pathlib import Path
import contextlib
import json
import math
import os
import sqlite3
import sys
import tempfile
from collections.abc import Iterable, Iterator
from typing import Any, Callable, Optional

import typer
from pydantic import ValidationError

from corpus_studio.ai_assist.assistant import run_ai_assist
from corpus_studio.arena.judge import judge_arena
from corpus_studio.arena.runner import load_prompt_suite, run_arena
from corpus_studio.arena.storage import save_arena_report
from corpus_studio.gates.runner import (
    run_chat_gates,
    run_dataset_gates,
    run_export_gates,
    save_gate_report,
)
from corpus_studio.providers.overrides import (
    approve_generation,
    load_overrides,
    revoke_generation,
)
from corpus_studio.providers.policy import (
    DEFAULT_PROVIDER_POLICIES,
    ProviderPolicyError,
    ProviderRole,
    authorize_action,
    infer_provider_id,
    resolve_policy,
)
from corpus_studio.evaluation.benchmark import build_benchmark_report
from corpus_studio.evaluation.evaluator import (
    EvaluationRunConfig,
    extract_evaluation_examples,
    run_evaluation,
    should_report_progress,
)
from corpus_studio.evaluation.scorers import (
    ContentFidelityScorer,
    LlmJudgeScorer,
    SchemaConformanceScorer,
    Scorer,
)
from corpus_studio.exporters.cleaning import clean_rows
from corpus_studio.exporters.redaction import redact_rows
from corpus_studio.exporters.jsonl_exporter import export_jsonl, write_jsonl
from corpus_studio.exporters.tabular_exporter import (
    schema_is_csv_exportable,
    write_tabular,
)
from corpus_studio.exporters.preference_exporter import (
    analyze_preference_pairs,
    drop_degenerate_pairs,
    export_preference,
)
from corpus_studio.importers.hf_hub import (
    MAX_IMPORT_ROWS,
    HfImportResult,
    fetch_rows,
    inspect_dataset,
    map_rows,
    suggest_mapping,
)
from corpus_studio.importers.jsonl_importer import iter_jsonl, parse_json_value, read_jsonl
from corpus_studio.importers.jsonl_preview import preview_jsonl_import
from corpus_studio.importers.tabular_importer import convert_tabular_to_jsonl
from corpus_studio.model_backends.base import BackendHealthReport, BackendModelListReport
from corpus_studio.model_backends.ollama import OllamaBackend, default_ollama_config
from corpus_studio.model_backends.openai_compatible import (
    OpenAICompatibleBackend,
    default_openai_compatible_config,
)
from corpus_studio.quality.basic_quality import build_basic_quality_report
from corpus_studio.reporting.dataset_card import (
    DatasetCardEvaluation,
    DatasetCardSplits,
    build_dataset_card,
    render_dataset_card_markdown,
)
from corpus_studio.evaluation.reports import EvaluationReport
from corpus_studio.suites.models import SuiteCase
from corpus_studio.platform.app_paths import corpusstudio_data_home
from corpus_studio.schemas.base import DatasetSchema, SchemaField
from corpus_studio.schemas.registry import list_builtin_schemas, load_builtin_schema, repository_root
from corpus_studio.splitters.leakage import detect_split_leakage
from corpus_studio.splitters.random_splitter import random_split
from corpus_studio.storage.index import (
    default_index_path,
    index_single_project,
    list_projects_from_root,
    rebuild_index,
)
from corpus_studio.storage.project import DatasetProject, create_project
from corpus_studio.training.compatibility import training_compatibility_warnings
from corpus_studio.training.estimators import (
    build_training_token_budget,
    build_vram_estimate,
    parse_parameter_count,
    recommend_lora,
)
from corpus_studio.training.launch import (
    build_launch_plan,
    find_checkpoints,
    latest_checkpoint,
)
from corpus_studio.training.config_templates import (
    build_lora_config_template,
    normalize_training_config_target,
    render_training_config,
)
from corpus_studio.validators.basic_validator import PATH_FIELD_TYPES, validate_jsonl_file
from corpus_studio.validators.results import ValidationReport

app = typer.Typer(help="Corpus Studio dataset engine CLI.")


def _repo_relative_path(env_name: str, fallback: Path) -> Path:
    configured = os.environ.get(env_name)
    path = Path(configured) if configured else repository_root() / fallback
    if not path.is_absolute():
        path = repository_root() / path
    return path


class OutputContainmentError(ValueError):
    """A requested output root resolves inside the repository checkout (containment finding F5)."""


def _default_output_root() -> str:
    """Sealed output root used when --output-dir is omitted: application-data, never the checkout.

    Derives from the shared CorpusStudio application-data base (LOCALAPPDATA on Windows, XDG_DATA_HOME
    otherwise), the same base as the Environment Manager root, so runtime run trees + adapters land
    under a stable per-user location OUTSIDE any source tree (containment finding F5)."""

    return os.path.abspath(corpusstudio_data_home() / "runs")


def _resolve_sealed_output_root(output_dir: Optional[str]) -> str:
    """Resolve, canonicalize, and CONTAIN the sealed output root (containment finding F5).

    Absolutizing alone is not containment: ``os.path.abspath("output")`` invoked from the checkout still
    yields ``<repo>/output``. So this instead:
    - defaults to the CorpusStudio application-data runs root (OUTSIDE any checkout) when --output-dir
      is omitted, so a plan dispatched from the repository never writes into the tree;
    - expands ``~`` and canonicalizes with ``realpath`` so the sealed root is absolute and
      CWD-independent, collapsing ``..`` traversal and resolving symlinks to their real target;
    - refuses any root that resolves INTO the repository checkout - the repo root itself or any
      descendant (``.git``, ``engine``, ``apps``, ``docs``, ``research``, ``examples``, ``tests``, ...).
      A single "is the repo root an ancestor" test covers all of them, and because realpath ran first it
      also catches ``..`` re-entry and symlinks whose real target is in the repo.
    External absolute roots (a user ``/mnt/...`` path, the v7 runs root) are not repo descendants and
    pass through canonicalized unchanged."""

    raw = output_dir if output_dir is not None else _default_output_root()
    resolved = Path(os.path.realpath(os.path.expanduser(raw)))
    repo = Path(os.path.realpath(repository_root()))
    if resolved == repo or repo in resolved.parents:
        raise OutputContainmentError(
            f"output root resolves inside the repository checkout: {resolved} is within {repo}. "
            "Runtime output must live outside the source tree; omit --output-dir to use the "
            "CorpusStudio application-data directory, or pass an external absolute path."
        )
    return str(resolved)


def _index_enabled() -> bool:
    """Whether the optional SQLite project index should be kept in sync on writes."""
    return os.environ.get("CORPUS_STUDIO_USE_INDEX", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _write_deliverable_jsonl(rows: Iterable[dict[str, Any]], output_path: Path) -> None:
    """Write ``rows`` as deterministic JSONL without writing through a multiply linked file.

    Same bytes as :func:`write_jsonl`. When the output already has more than one hard
    link it may be an alias of a project's ``examples.jsonl`` kept in another directory,
    which no name check can tie back to the project (#873). Such an output is written to
    a unique temp file beside it and swapped in with ``os.replace``, which replaces only
    that directory entry and leaves the other links untouched. Any other output keeps the
    plain write, so an output symlink still receives the rows in its target as before.
    """
    try:
        multiply_linked = output_path.is_file() and output_path.stat().st_nlink > 1
    except OSError:
        multiply_linked = False
    if not multiply_linked:
        write_jsonl(rows, output_path)
        return

    from corpus_studio.storage.examples_writer import atomic_write_lines

    atomic_write_lines(
        output_path,
        [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows],
    )


def _exit_if_invalid(report: ValidationReport) -> None:
    if not report.valid:
        typer.echo(report.model_dump_json(indent=2))
        raise typer.Exit(code=1)


def _build_split_warnings(validation_count: int, test_count: int) -> list[str]:
    warnings: list[str] = []
    for split_name, count in (
        ("Validation", validation_count),
        ("Test", test_count),
    ):
        if count == 0:
            warnings.append(
                f"{split_name} split has no rows. Add examples or adjust split ratios before using it."
            )
        elif count == 1:
            warnings.append(
                f"{split_name} split has only 1 row. Add examples or adjust split ratios before relying on scores."
            )

    return warnings


def _build_preference_warnings(issues, drop_degenerate: bool, dropped_count: int) -> list[str]:
    warnings: list[str] = []
    if issues.identical:
        warnings.append(
            f"{issues.identical} pair(s) have identical chosen and rejected text "
            "(zero training signal)."
        )
    empty = issues.empty_chosen + issues.empty_rejected
    if empty:
        warnings.append(f"{empty} pair(s) have an empty chosen or rejected side.")
    if issues.low_contrast:
        warnings.append(
            f"{issues.low_contrast} pair(s) are low-contrast (chosen and rejected "
            "are very similar)."
        )
    if drop_degenerate and dropped_count:
        warnings.append(
            f"Dropped {dropped_count} degenerate pair(s) before export (--drop-degenerate)."
        )
    elif issues.degenerate and not drop_degenerate:
        warnings.append(
            f"{issues.degenerate} degenerate pair(s) were exported; re-run with "
            "--drop-degenerate to exclude them."
        )
    return warnings


@app.command("schemas")
def schemas():
    """List built-in dataset schemas."""
    schema_rows = [schema.model_dump() for schema in list_builtin_schemas()]
    typer.echo(json.dumps(schema_rows, indent=2))


@app.command("platform-schemas")
def platform_schemas(
    out_dir: Optional[Path] = typer.Option(
        None, "--out", help="Write each contract's JSON Schema to this directory (+ index.json)."
    ),
):
    """Emit the language-neutral platform contract JSON Schemas (RunPlan, RunEvent, BackendManifest,
    EnvironmentProfile, FailureRecord, FitClassification, WorkerMessage, ...) - the boundary the
    Rust core / Avalonia / Tauri clients consume. With --out, writes <Name>.schema.json files;
    otherwise prints the whole schema set to stdout."""
    from corpus_studio.platform import CONTRACT_VERSION, contract_schemas, export_json_schemas

    if out_dir is not None:
        written = export_json_schemas(out_dir)
        typer.echo(
            json.dumps(
                {"contract_version": CONTRACT_VERSION, "written": [str(p) for p in written]},
                indent=2,
            )
        )
        return
    typer.echo(
        json.dumps({"contract_version": CONTRACT_VERSION, "contracts": contract_schemas()}, indent=2)
    )


@app.command("platform-probe")
def platform_probe(
    json_out: bool = typer.Option(False, "--json", help="Emit the full EnvironmentProfile + CapabilityReport JSON."),
    out_dir: Optional[Path] = typer.Option(
        None, "--out", help="Write EnvironmentProfile.json + CapabilityReport.json to this directory."
    ),
    cache: bool = typer.Option(
        False, "--cache", help="Reuse a cached CapabilityReport when the host signature is unchanged (skips the probes)."
    ),
    store: Optional[Path] = typer.Option(
        None, "--store", help="Profile cache directory (default: ~/.corpus_studio/profiles)."
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Re-run the probes and update the cache even on a signature hit."
    ),
):
    """Profile the current host and run the functional capability probes - 'readiness = a kernel
    actually ran', not 'the package imports'. Emits an EnvironmentProfile (OS/residency/GPUs/package
    locks + signature) and a CapabilityReport (per-probe PASS/KERNEL_STALL/... + effective
    capabilities + ready/cpu_toy_only/not_ready). With --cache, an unchanged host reuses the stored
    report instead of re-running the (torch-loading) probes."""
    from corpus_studio.platform.profiler import build_environment_profile
    from corpus_studio.platform.probes import run_capability_probes

    # Redirect probe-time stdout to stderr so a library banner printed at import (historically older
    # bitsandbytes) can't corrupt the JSON a client parses off stdout; the human/JSON output is below.
    with contextlib.redirect_stdout(sys.stderr):
        if cache:
            from corpus_studio.platform.profile_store import default_store_dir, resolve_capabilities

            resolved = resolve_capabilities(
                store or default_store_dir(),
                build_profile=build_environment_profile,
                run_probes=run_capability_probes,
                refresh=refresh,
            )
            profile, report = resolved.profile, resolved.report
            typer.echo(
                f"capabilities: {'cached' if resolved.cached else 'freshly probed'} "
                f"(signature {profile.environment_signature[:12]}...)",
                err=True,
            )
        else:
            profile = build_environment_profile()
            report = run_capability_probes(profile)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "EnvironmentProfile.json").write_text(
            profile.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_dir / "CapabilityReport.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "environment_profile": profile.model_dump(mode="json"),
                    "capability_report": report.model_dump(mode="json"),
                },
                indent=2,
            )
        )
        return

    gpu = profile.gpus[0].name if profile.gpus else "none detected"
    lines = [
        "Platform probe",
        f"  OS: {profile.host.os.value} ({profile.host.memory_residency_model.value})",
        f"  GPU: {gpu}",
        f"  env signature: {profile.environment_signature[:12]}...",
        f"  READINESS: {report.readiness}",
    ]
    for result in report.probe_results:
        lines.append(f"    {result.outcome.value:<12} {result.probe}"
                     + (f"  - {result.detail}" if result.detail else ""))
    if report.effective_capabilities is not None:
        eff = report.effective_capabilities
        proven = (
            [m.value for m in eff.precision_modes]
            + [m.value for m in eff.quantization_modes]
            + [m.value for m in eff.attention_impls]
        )
        lines.append(f"  proven on this host: {', '.join(proven) if proven else '(none)'}")
    typer.echo("\n".join(lines))


@app.command("platform-storage")
def platform_storage(
    path: Optional[Path] = typer.Option(
        None, "--path", help="A candidate directory to judge for a run role (e.g. an offload/checkpoint dir)."
    ),
    role: Optional[str] = typer.Option(
        None,
        "--role",
        help="The role to assess --path for (e.g. optimizer_offload, checkpoints, scratch, model_cache). "
        "Omit to assess it across the offload + checkpoint roles.",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the full StorageProfile JSON."),
    out_dir: Optional[Path] = typer.Option(
        None, "--out", help="Write StorageProfile.json to this directory."
    ),
    diagnose: Optional[str] = typer.Option(
        None, "--diagnose", help="Triage a training-failure message: is STORAGE implicated (I/O error, "
        "dropped drive, full disk) or is it a VRAM/kernel failure the disk can't explain? Prints a verdict."
    ),
    recommend: bool = typer.Option(
        False, "--recommend", help="Print the recommended storage tier per run role (a recommendation, "
        "never enforced)."
    ),
):
    """Characterize the host's storage topology and judge whether a path is SAFE for a run role.

    Detection is dependency-light and NON-destructive (mount + capacity + cheaply-discoverable device
    attributes - no benchmark, no SMART read), so throughput/endurance stay honestly absent. With
    --path it returns the per-role suitability verdict - the safe-spill guardrail that refuses offload
    onto a USB bridge, a cloud-sync folder, a nearly-full disk, inside the source repo, small-file
    roles (repo/venv) on a WSL /mnt mount, or (marginal) a rotational/USB device. --diagnose triages a
    failure message (storage vs VRAM/kernel); --recommend prints the recommended per-role storage tier."""
    from corpus_studio.platform.enums import StorageRole
    from corpus_studio.platform.storage_profiler import (
        build_storage_profile,
        classify_storage_failure,
        recommended_role_placement,
    )

    if diagnose is not None:
        verdict, signals = classify_storage_failure(diagnose)
        if json_out:
            typer.echo(json.dumps({"verdict": verdict, "matched_signals": signals}, indent=2))
        else:
            typer.echo(f"storage-failure diagnosis: {verdict.upper()}")
            typer.echo(f"  matched signals: {', '.join(signals) if signals else '(none)'}")
        return

    if recommend:
        placement = recommended_role_placement()
        if json_out:
            typer.echo(json.dumps({r.value: tier for r, tier in placement.items()}, indent=2))
        else:
            typer.echo("Recommended storage tier per role:")
            for storage_role, tier in placement.items():
                typer.echo(f"  {storage_role.value:<20} {tier}")
        return

    role_paths: dict = {}
    if path is not None:
        if role is not None:
            if role not in {r.value for r in StorageRole}:
                valid = ", ".join(r.value for r in StorageRole)
                typer.echo(f"Unknown role '{role}'; expected one of: {valid}", err=True)
                raise typer.Exit(2)
            roles_to_check = [StorageRole(role)]
        else:
            roles_to_check = [
                StorageRole.optimizer_offload,
                StorageRole.parameter_offload,
                StorageRole.checkpoints,
                StorageRole.scratch,
            ]
        role_paths = {r: str(path) for r in roles_to_check}

    profile = build_storage_profile(role_paths or None)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "StorageProfile.json").write_text(
            profile.model_dump_json(indent=2), encoding="utf-8"
        )

    if json_out:
        typer.echo(json.dumps(profile.model_dump(mode="json"), indent=2))
        return

    def _gb(value: Optional[int]) -> str:
        return f"{value / 1_000_000_000:.1f} GB" if value is not None else "?"

    lines = ["Platform storage", "  devices:"]
    for device in profile.devices:
        tag = "  (cloud-synced)" if device.cloud_synced else ""
        note = f"  - {device.notes[0]}" if device.notes else ""
        lines.append(
            f"    {device.mount_point:<16} {device.filesystem:<8} {device.interface.value:<11} "
            f"free {_gb(device.free_bytes)} / {_gb(device.total_bytes)}{tag}{note}"
        )
    if not profile.devices:
        lines.append("    (none characterized)")
    if profile.assessments:
        lines.append("  assessments:")
        for a in profile.assessments:
            reason = f" - {a.reasons[0]}" if a.reasons else ""
            lines.append(f"    {a.role.value:<20} {a.suitability.value.upper()}{reason}")
    typer.echo("\n".join(lines))


@app.command("platform-profiles")
def platform_profiles(
    store: Optional[Path] = typer.Option(
        None, "--store", help="Profile cache directory (default: ~/.corpus_studio/profiles)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the cached signatures as JSON."),
):
    """List the cached host profiles (from `platform-probe --cache`): one line per environment
    signature with its GPU + readiness verdict, so a re-probe is only needed when the host changed."""
    from corpus_studio.platform.profile_store import (
        default_store_dir,
        list_signatures,
        load_profile,
        load_report,
    )

    store_dir = store or default_store_dir()
    signatures = list_signatures(store_dir)
    if json_out:
        typer.echo(json.dumps({"store": str(store_dir), "signatures": signatures}, indent=2))
        return
    if not signatures:
        typer.echo(f"No cached profiles in {store_dir}.")
        return
    typer.echo(f"Cached profiles in {store_dir}:")
    for signature in signatures:
        profile = load_profile(signature, store_dir)
        report = load_report(signature, store_dir)
        gpu = profile.gpus[0].name if profile and profile.gpus else "no GPU"
        readiness = report.readiness if report else "?"
        typer.echo(f"  {signature[:12]}...  {gpu:<24}  {readiness}")


def _refuse_max_steps_override(plan: Any, out_dir: Optional[Path]) -> None:
    """Refuse a --max-steps value that is not the sealed schedule, then exit 1.

    The subprocess parent already refuses this before spawn. The default path is
    in-process, and build_lane_runner forwards the flag only to the adapter SFT
    runner, so the same refusal has to happen here, before either path dispatches,
    for every sealed variant. Echo plans have no sealed schedule and never reach
    this function.
    """
    from datetime import datetime, timezone

    from corpus_studio.platform.common import new_uuid7_id
    from corpus_studio.platform.enums import FailureTaxonomy
    from corpus_studio.platform.subprocess_supervisor import (  # noqa: PLC0415
        MAX_STEPS_OVERRIDE_MESSAGE,
        MAX_STEPS_OVERRIDE_REMEDIATION,
        _failed_manifest,
    )
    from corpus_studio.platform.supervisor import run_record_directory, write_run_manifest

    now = datetime.now(timezone.utc).isoformat()
    run_id = new_uuid7_id("run")
    manifest = _failed_manifest(
        plan,
        run_id,
        taxonomy=FailureTaxonomy.UNSUPPORTED_CONFIGURATION,
        message=MAX_STEPS_OVERRIDE_MESSAGE,
        target=plan.backend_ref.id,
        started=now,
        finished=now,
        out_dir=None if out_dir is None else str(out_dir),
        remediation=MAX_STEPS_OVERRIDE_REMEDIATION,
    )
    if out_dir is not None:
        write_run_manifest(manifest, run_record_directory(out_dir, run_id))
    typer.echo(manifest.model_dump_json(indent=2))
    raise typer.Exit(1)


@app.command("platform-run")
def platform_run(
    plan_path: Optional[Path] = typer.Argument(
        None, help="Path to a RunPlan JSON. Omit and pass --demo to run the built-in echo plan."
    ),
    demo: bool = typer.Option(
        False, "--demo", help="Execute a built-in minimal plan (echo needs nothing; cpu_toy needs [train])."
    ),
    runner_name: str = typer.Option(
        "auto",
        "--runner",
        help="Runner: auto | echo | cpu_toy | training. Auto selects the only lane permitted by a "
        "sealed plan.",
    ),
    max_steps: Optional[int] = typer.Option(
        None,
        "--max-steps",
        help="Compatibility assertion only; must equal the schedule already sealed in the RunPlan.",
    ),
    corpus_root: str = typer.Option(
        ".",
        "--corpus-root",
        help="Directory a from-scratch / continued pretraining plan's RELATIVE shard locations resolve "
        "against (default: the current directory). Absolute shard paths and non-pretraining lanes "
        "ignore it.",
    ),
    out_dir: Optional[Path] = typer.Option(
        None, "--out", help="Write the terminal RunManifest.json to this directory (atomic)."
    ),
    resume_from: Optional[Path] = typer.Option(
        None,
        "--resume-from",
        help="Resume this plan from a sealed intermediate checkpoint directory (exact-lineage). The "
        "checkpoint is fully integrity-verified AND proven a compatible resume source for the plan "
        "BEFORE anything is restored; an incompatible or tampered checkpoint fails closed.",
    ),
    subprocess_mode: bool = typer.Option(
        False,
        "--subprocess",
        help="Run in a supervised CHILD process - the parent can KILL a hung run (a stall becomes a "
        "real KERNEL_STALL) and a backend crash is isolated from the core.",
    ),
    silence_timeout: float = typer.Option(
        600.0, "--timeout", help="[--subprocess] Kill the worker after this many seconds of silence."
    ),
    preflight_timeout: float = typer.Option(
        1800.0,
        "--preflight-timeout",
        help="[--subprocess] Non-extendable deadline for sealed dataset, tokenizer, and model setup.",
    ),
    manager_root: Optional[Path] = typer.Option(
        None,
        "--manager-root",
        help="Environment Manager state root for a plan pinned to a managed lock.",
    ),
    telemetry: bool = typer.Option(
        False,
        "--telemetry",
        help="Sample raw GPU/host telemetry into the run directory and derive a RunTelemetrySummary "
        "from the durable raw records (requires --out).",
    ),
    telemetry_interval_ms: float = typer.Option(
        200.0,
        "--telemetry-interval-ms",
        help="[--telemetry] Requested sampler cadence in milliseconds (observed cadence is measured).",
    ),
):
    """Execute a RunPlan through the headless run supervisor: stream RunEvents to stderr and produce
    a RunManifest on stdout. 'echo' is a dependency-light no-op that proves the supervisor without a
    GPU or the [train] extra; 'cpu_toy' / 'training' run the real trainer from the plan's independently
    sealed ResolvedExecutionConfiguration. Training dispatches only to a backend that declares and
    enforces that exact contract (currently the first-party corpus_studio backend).
    --subprocess runs it in a supervised child process the parent can time out + KILL (a hung run
    becomes a real KERNEL_STALL; a crash is isolated). The RunManifest classifies the terminal state
    (succeeded / failed / cancelled) with a FailureRecord taxonomy on abnormal termination."""
    from corpus_studio.platform.contracts import RunPlan
    from corpus_studio.platform.supervisor import Runner, demo_run_plan, execute_run

    if runner_name not in (
        "auto",
        "echo",
        "cpu_toy",
        "training",
        "pretraining",
        "pretraining_cpu_toy",
    ):
        typer.echo(
            f"Unknown runner '{runner_name}' (auto | echo | cpu_toy | training | pretraining | "
            "pretraining_cpu_toy).",
            err=True,
        )
        raise typer.Exit(2)

    if demo:
        if runner_name in ("auto", "echo"):
            plan = demo_run_plan()
            runner_name = "echo"
        else:
            from corpus_studio.platform.runners import demo_training_plan

            plan = demo_training_plan(plan_id=f"demo-{runner_name}")
    elif plan_path is not None:
        from corpus_studio.platform.planner import verify_run_plan_hash

        try:
            plan = RunPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Invalid RunPlan: {exc}", err=True)
            raise typer.Exit(2) from exc
        if not verify_run_plan_hash(plan):
            typer.echo("Invalid RunPlan: plan_hash does not match the canonical plan body.", err=True)
            raise typer.Exit(2)
    else:
        typer.echo("Provide a RunPlan path argument, or pass --demo.", err=True)
        raise typer.Exit(2)

    # Before lane selection, so a lane that is not yet executable (on-policy RL) still
    # refuses an unequal cap instead of dropping it on the way to a different refusal.
    # A plan with more than one execution authority falls through: the supervisor
    # already classifies that, and this check has no single schedule to compare.
    if max_steps is not None:
        from corpus_studio.platform.execution_config import (  # noqa: PLC0415
            ExecutionConfigurationError,
            resolved_execution_binding,
        )

        try:
            binding = resolved_execution_binding(plan)
        except ExecutionConfigurationError:
            binding = None
        else:
            if binding is not None and max_steps != binding.config.schedule.max_steps:
                _refuse_max_steps_override(plan, out_dir)

    if runner_name == "auto":
        from corpus_studio.platform.execution_config import (  # noqa: PLC0415
            ExecutionConfigurationError,
            required_runner_lane,
        )

        try:
            runner_name = required_runner_lane(plan)
        except ExecutionConfigurationError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(2) from exc

    managed_worker_argv = None
    managed_worker_wheel_sha256: Optional[str] = None
    telemetry_identity_overlay = None
    managed_lease = contextlib.ExitStack()
    managed_environment = (
        plan.resolved_execution.environment_binding == "managed_lock"
        if plan.resolved_execution is not None
        else plan.environment_ref.hash is not None
    )
    if managed_environment:
        from corpus_studio.platform.environment_manager import (
            EnvironmentManager,
            EnvironmentManagerError,
            verify_run_plan_environment,
        )
        from corpus_studio.platform.enums import EnvironmentState

        try:
            manager = EnvironmentManager(manager_root)
            managed_lease.enter_context(
                manager.environment_lease(
                    plan.environment_ref.id,
                    operation="managed platform run",
                )
            )
            # A live health check catches package/source/CUDA drift before dispatch or resume.
            health = manager.health(plan.environment_ref.id)
            descriptor = manager.load_descriptor(plan.environment_ref.id)
            lock = manager.load_lock(plan.environment_ref.id)
            # The wheel sha256 + worker source commit are lineage the plan cannot carry; thread them
            # into the telemetry summary so a managed run is scientifically complete on identity.
            if lock.worker_artifact is not None:
                from corpus_studio.platform.telemetry import worker_identity_overlay

                telemetry_identity_overlay = worker_identity_overlay(lock.worker_artifact)
            blockers = verify_run_plan_environment(plan, descriptor, lock)
            if health.state not in {
                EnvironmentState.functional_probe_passed,
                EnvironmentState.hardware_verified,
            }:
                blockers.append(
                    f"live environment state {health.state.value} is not functionally verified"
                )
            if health.drift_detected:
                blockers.append("live environment health reports drift")
            if blockers:
                raise EnvironmentManagerError(
                    "managed environment is incompatible with this plan: " + "; ".join(blockers)
                )
            if not subprocess_mode:
                raise EnvironmentManagerError(
                    "a managed environment plan must run with --subprocess so the isolated "
                    "interpreter, not the control plane, owns training"
                )
            managed_worker_argv = [
                descriptor.python_executable,
                # -P (PYTHONSAFEPATH): never prepend the launch CWD to sys.path, so the worker imports
                # corpus_studio from the SEALED environment's site-packages (the pinned wheel), never a
                # repository checkout that happens to be the current directory. Without this, a managed
                # run launched from a repo CWD silently shadows the sealed wheel with local source.
                "-P",
                "-m",
                "corpus_studio.platform.worker",
                "--runner",
                runner_name,
            ]
            from corpus_studio.platform.subprocess_supervisor import worker_identity_argv

            managed_worker_argv += worker_identity_argv(plan)
            # Bind the executing worker wheel sha256 (from the sealed environment lock) so an
            # intermediate checkpoint records the exact worker BYTES it was produced by and a resume
            # verifies them - exact lineage down to the wheel, not only the plan + environment lock.
            # Delivered via an ENVIRONMENT VARIABLE (below), not an argv option, so a pre-hardening
            # pinned worker wheel (whose arg parser has no such option) is not broken by an upgraded
            # control plane - it simply ignores the unknown variable.
            managed_worker_wheel_sha256 = (
                lock.worker_artifact.content_hash.value
                if lock.worker_artifact is not None
                and lock.worker_artifact.content_hash is not None
                else None
            )
            # A non-default corpus root anchors a managed pretraining plan's relative shard locations
            # inside the isolated interpreter; the default is left off so ordinary argv is unchanged.
            if corpus_root != ".":
                managed_worker_argv += ["--corpus-root", corpus_root]
        except EnvironmentManagerError as exc:
            managed_lease.close()
            typer.echo(exc.failure.model_dump_json(indent=2), err=True)
            raise typer.Exit(2) from exc
        except Exception:
            managed_lease.close()
            raise

    sampler = None
    run_identity: Optional[str] = None
    record_dir = None
    overhead = None
    if telemetry:
        if out_dir is None:
            managed_lease.close()
            typer.echo(
                "--telemetry requires --out: raw telemetry is written into the run directory.",
                err=True,
            )
            raise typer.Exit(2)
        from corpus_studio.platform.common import new_uuid7_id
        from corpus_studio.platform.supervisor import run_record_directory
        from corpus_studio.platform.telemetry import TelemetrySampler

        run_identity = new_uuid7_id("run")
        record_dir = run_record_directory(out_dir, run_identity)
        sampler = TelemetrySampler(
            run_identity, record_dir, interval_ms=telemetry_interval_ms
        )
        sampler.start()

    try:
        # Fully verify the checkpoint AND prove it a compatible resume source for THIS plan before
        # anything is dispatched - exact-lineage or nothing, identically on the in-process and the
        # subprocess (managed) paths. A resume mints this fresh run id and reads the parent checkpoint
        # read-only; the worker independently re-verifies the restored bytes against the sealed
        # manifest hash before continuing (defense in depth).
        resume_request = None
        if resume_from is not None:
            from corpus_studio.platform.checkpoint import (
                verify_checkpoint_integrity,
                verify_resumable_into,
            )
            from corpus_studio.platform.contracts import CheckpointResumeRequest

            resume_manifest = verify_checkpoint_integrity(str(resume_from))
            verify_resumable_into(resume_manifest, plan)
            # Parent-side worker-identity gate: a MANAGED checkpoint that does not carry its worker wheel
            # sha256 cannot be proven exact lineage down to the worker BYTES (it may have been produced by
            # pre-hardening, possibly repo-shadowed, source). Refuse it here, before dispatch - this fires
            # even when the target environment still pins a legacy worker that would silently skip the
            # in-worker gate. The worker re-checks a present pair (defense in depth).
            if (
                resume_manifest.bound.environment_lock_hash is not None
                and resume_manifest.bound.worker_wheel_sha256 is None
            ):
                raise EnvironmentManagerError(
                    "this managed checkpoint does not record the worker wheel it was produced by, so its "
                    "worker bytes cannot be verified as exact lineage; refusing the resume (regenerate the "
                    "checkpoint under a worker that seals its wheel identity)"
                )
            resume_request = CheckpointResumeRequest(
                checkpoint_id=resume_manifest.checkpoint_id,
                checkpoint_manifest_hash=resume_manifest.checkpoint_manifest_hash,
                checkpoint_dir=str(resume_from),
            )
        if subprocess_mode:
            from corpus_studio.platform.subprocess_supervisor import execute_run_subprocess

            result = execute_run_subprocess(
                plan,
                run_id=run_identity,
                runner_name=runner_name,
                corpus_root=corpus_root,
                max_steps=max_steps,
                silence_timeout_s=silence_timeout,
                preflight_timeout_s=preflight_timeout,
                out_dir=out_dir,
                worker_argv=managed_worker_argv,
                telemetry=sampler,
                resume=resume_request,
                worker_wheel_sha256=managed_worker_wheel_sha256,
            )
        else:
            # The SAME lane factory the subprocess worker uses, so the in-process path can't drift (it
            # once lacked the pretraining lanes while the worker had them). A workload_verified
            # pretraining plan gets the full-parameter runner, never the SFT/DPO adapter runner (which
            # execute_run's runner-type gate would reject).
            from corpus_studio.platform.runners import build_lane_runner

            runner: Runner = build_lane_runner(
                runner_name, max_steps=max_steps, corpus_root=corpus_root
            )
            result = execute_run(
                plan,
                runner,
                run_id=run_identity,
                out_dir=out_dir,
                telemetry=sampler,
                resume=resume_request,
            )
    finally:
        managed_lease.close()
        if sampler is not None:
            overhead = sampler.stop()
    for event in result.events:
        typer.echo(event.model_dump_json(), err=True)
    if out_dir is not None and result.artifacts:
        typer.echo(
            f"wrote {len(result.artifacts)} artifact manifest(s) to {out_dir}/artifacts/", err=True
        )
    if telemetry and record_dir is not None:
        from corpus_studio.platform.telemetry import summarize_run_telemetry, write_summary

        summary = summarize_run_telemetry(
            record_dir,
            plan=plan,
            identity_overlay=telemetry_identity_overlay,
            requested_interval_ms=telemetry_interval_ms,
            overhead=overhead,
        )
        summary_path = write_summary(summary, record_dir)
        typer.echo(
            f"wrote telemetry summary to {summary_path} "
            f"(scientifically_complete={summary.completeness.scientifically_complete})",
            err=True,
        )
    typer.echo(result.manifest.model_dump_json(indent=2))
    if result.manifest.state != "succeeded":
        raise typer.Exit(1)


@app.command("telemetry-summarize")
def telemetry_summarize(
    run_dir: Path = typer.Argument(
        ...,
        help="A run record directory containing RunManifest.json (and, when present, "
        "RunEvents.jsonl / TelemetrySamples.jsonl).",
    ),
    plan_path: Optional[Path] = typer.Option(
        None, "--plan", help="The RunPlan JSON, to fill lineage identity in the summary."
    ),
    as_csv: bool = typer.Option(
        False, "--csv", help="Print the flat, full-precision metric CSV to stdout."
    ),
    as_table: bool = typer.Option(
        False, "--table", help="Print the rounded Markdown table to stdout."
    ),
    write: bool = typer.Option(
        True,
        "--write/--no-write",
        help="Write RunTelemetrySummary.json into the run directory (atomic).",
    ),
):
    """Derive the RunTelemetrySummary for a completed run purely from its durable raw records
    (RunManifest + RunEvents + TelemetrySamples). CSV, table, and JSON all render from that one
    derived object, so they cannot disagree with each other or with the raw source. A run can be a
    workload success yet not scientifically complete for the paper; that is reported, never hidden."""
    from corpus_studio.platform.contracts import RunPlan
    from corpus_studio.platform.telemetry import (
        summarize_run_telemetry,
        summary_to_csv,
        summary_to_table,
        write_summary,
    )

    if not (run_dir / "RunManifest.json").is_file():
        typer.echo(f"No RunManifest.json under {run_dir}.", err=True)
        raise typer.Exit(2)
    plan = None
    if plan_path is not None:
        try:
            plan = RunPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Invalid RunPlan: {exc}", err=True)
            raise typer.Exit(2) from exc
    try:
        summary = summarize_run_telemetry(run_dir, plan=plan)
    except (OSError, ValueError, ValidationError) as exc:
        typer.echo(f"Could not derive telemetry summary: {exc}", err=True)
        raise typer.Exit(2) from exc
    if write:
        summary_path = write_summary(summary, run_dir)
        typer.echo(f"wrote {summary_path}", err=True)
    if as_csv:
        typer.echo(summary_to_csv(summary))
    elif as_table:
        typer.echo(summary_to_table(summary))
    else:
        typer.echo(summary.model_dump_json(indent=2))
    if not summary.completeness.scientifically_complete:
        typer.echo(
            "NOTE: run is not scientifically complete for the paper - " + summary.completeness.reason,
            err=True,
        )


@app.command("checkpoint-verify")
def checkpoint_verify(
    checkpoint_dir: Path = typer.Argument(
        ..., help="A checkpoint directory containing CheckpointManifest.json."
    ),
    plan_path: Optional[Path] = typer.Option(
        None,
        "--plan",
        help="A target RunPlan JSON; also verify the checkpoint is a compatible resume source for it.",
    ),
):
    """Verify a checkpoint's completion marker and per-file byte integrity, and (with --plan) that it
    is a compatible resume source. Fails closed: any partial, corrupt, incomplete, externally-changed,
    or incompatible checkpoint exits non-zero. This never resumes or executes anything - resume stays
    blocked until a separately reviewed trainer change consumes it (#440)."""
    from corpus_studio.platform.checkpoint import (
        CheckpointError,
        verify_checkpoint_integrity,
        verify_resumable_into,
    )
    from corpus_studio.platform.contracts import RunPlan

    try:
        manifest = verify_checkpoint_integrity(checkpoint_dir)
    except CheckpointError as exc:
        typer.echo(f"checkpoint integrity FAILED ({exc.reason}): {exc}", err=True)
        raise typer.Exit(1) from exc
    if plan_path is not None:
        try:
            plan = RunPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Invalid RunPlan: {exc}", err=True)
            raise typer.Exit(2) from exc
        try:
            verify_resumable_into(manifest, plan)
        except CheckpointError as exc:
            typer.echo(
                f"checkpoint is NOT a compatible resume source ({exc.reason}): {exc}", err=True
            )
            raise typer.Exit(1) from exc
        typer.echo(
            f"checkpoint {manifest.checkpoint_id} verified and compatible with the target plan "
            f"(resume from optimizer step {manifest.state.global_optimizer_step})."
        )
    else:
        typer.echo(
            f"checkpoint {manifest.checkpoint_id} verified: complete, {len(manifest.files)} files "
            f"byte-intact, sealed hash {manifest.checkpoint_manifest_hash[:12]} "
            f"(resume from optimizer step {manifest.state.global_optimizer_step})."
        )


def _project_dir_for_dataset(dataset_path: str) -> Optional[Path]:
    """The nearest project root (a directory containing ``project.json``) at or above the dataset, or None.
    A preference plan resolves its dataset schema against this root, so a project-local schema that shadows
    the builtin governs the sealed digest (rather than silently sealing the builtin)."""
    try:
        start = Path(dataset_path).resolve().parent
    except (OSError, ValueError):
        return None
    for candidate in (start, *start.parents):
        if (candidate / "project.json").is_file():
            return candidate
    return None


def _ascii_label(value: str, limit: int = 80) -> str:
    """An ASCII-only, length-capped rendering of a data-supplied string for CLI output."""
    text = value.encode("ascii", "backslashreplace").decode("ascii")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _plan_provenance_preflight(
    sources: list[tuple[Path, Optional[str]]], allowlist_dir: Path, *, what: str
) -> None:
    """Refuse to seal a plan whose training data declares a frontier teacher.

    Each source is (file, digest the plan seals or None). Every row's declared teacher (meta.teacher,
    or a TraceRecord's producer identity) goes through the provenance gate. Any QUARANTINED row
    (Claude, OpenAI or Google output) refuses the plan with exit 1. Rows with no teacher tag or an
    unrecognized teacher only warn, with a count: most datasets carry no tag, and the check reads
    declared metadata only, so it cannot prove where untagged text came from."""
    from corpus_studio.gates.provenance_gate import (
        ProvenanceScanError,
        TeacherStatus,
        load_provenance_allowlist,
        scan_jsonl_file_provenance,
    )

    allowlist = load_provenance_allowlist(allowlist_dir)
    quarantined_rows = 0
    unknown_rows = 0
    offenders: dict[str, int] = {}
    for path, expected_sha256 in sources:
        try:
            report, _ = scan_jsonl_file_provenance(
                path, expected_sha256=expected_sha256, allowlist=allowlist
            )
        except ProvenanceScanError as exc:
            typer.echo(f"provenance preflight failed: {_ascii_label(str(exc), 400)}", err=True)
            raise typer.Exit(2) from exc
        quarantined_rows += report.quarantined_rows
        unknown_rows += report.unknown_rows
        for bucket in report.buckets:
            if bucket.status == TeacherStatus.QUARANTINED:
                offenders[bucket.teacher] = offenders.get(bucket.teacher, 0) + bucket.row_count
    if quarantined_rows:
        first = sorted(offenders.items(), key=lambda item: (-item[1], item[0]))[:3]
        listed = ", ".join(f"'{_ascii_label(name)}' ({count} row(s))" for name, count in first)
        typer.echo(
            f"Refusing to seal the plan: {quarantined_rows} {what} row(s) were generated by a model "
            f"whose output can never be used for training (Claude, OpenAI or Google). "
            f"Teacher(s): {listed}. Remove those rows and plan again.",
            err=True,
        )
        raise typer.Exit(1)
    if unknown_rows:
        typer.echo(
            f"provenance warning: {unknown_rows} {what} row(s) have no teacher tag or an "
            "unrecognized teacher; their origin is unverified (this check reads the declared "
            "meta.teacher only).",
            err=True,
        )


def _resolve_plan_shard(location: str, manifest_path: Path) -> Optional[Path]:
    """Locate a pretraining shard at plan time: an absolute path as-is, a relative one against the
    manifest's directory, then the current directory (the run-time default corpus root)."""
    candidate = Path(location)
    options = [candidate] if candidate.is_absolute() else [manifest_path.parent / candidate, candidate]
    for option in options:
        if option.is_file():
            return option
    return None


@app.command("platform-plan")
def platform_plan(
    base_model: str = typer.Option(..., "--base-model", help="The base model to fine-tune."),
    model_revision: Optional[str] = typer.Option(
        None,
        "--model-revision",
        help="Immutable Hugging Face commit. Required unless --base-model is a local directory.",
    ),
    tokenizer_revision: Optional[str] = typer.Option(
        None,
        "--tokenizer-revision",
        help="Immutable tokenizer commit when it differs from --model-revision.",
    ),
    dataset_path: str = typer.Option(..., "--dataset", help="Path to the training JSONL."),
    dataset_ref: str = typer.Option("dataset", "--dataset-ref", help="Stable id for the dataset the plan references."),
    task_type: str = typer.Option("sft", "--task-type", help="Training task type (sft / preference / ...)."),
    objective: Optional[str] = typer.Option(
        None,
        "--objective",
        help="Training objective id (REQUIRED for --task-type preference, e.g. dpo_qlora; "
        "see 'training-objectives'). Ignored for sft/pretraining, which resolve by task.",
    ),
    dpo_beta: float = typer.Option(
        0.1, "--dpo-beta", help="DPO KL strength (preference plans only)."
    ),
    dpo_label_smoothing: float = typer.Option(
        0.0, "--dpo-label-smoothing", help="cDPO label smoothing for noisy preferences (0 <= x < 0.5)."
    ),
    max_prompt_length: Optional[int] = typer.Option(
        None,
        "--max-prompt-length",
        help="DPO prompt token cap (preference plans only). Defaults to half the sequence window; "
        "must be below --sequence-len so the response has room.",
    ),
    reward_source_manifest: Optional[Path] = typer.Option(
        None,
        "--reward-source-manifest",
        help="On-policy RL (--task-type grpo): the reward run's RunManifest JSON (the admitted-run proof "
        "whose reward_success_evidence binds the reward source by provenance). Required with --task-type grpo.",
    ),
    reward_source_plan: Optional[Path] = typer.Option(
        None,
        "--reward-source-plan",
        help="On-policy RL (--task-type grpo): the reward run's RunPlan JSON (supplies the reward base "
        "model + adapter location, cross-checked against the manifest). Required with --task-type grpo.",
    ),
    corpus_manifest: Optional[Path] = typer.Option(
        None,
        "--corpus-manifest",
        help="Pretraining corpus: a JSON PretrainingDataPolicy (content-hashed shards + token budget / "
        "mixture). Defaults to --dataset. Required for --task-type pretraining.",
    ),
    init_mode: Optional[str] = typer.Option(
        None, "--init-mode", help="Pretraining init: 'random' (from-scratch) or 'continued'."
    ),
    architecture_config: Optional[Path] = typer.Option(
        None,
        "--architecture-config",
        help="Random-init: the model architecture config file (hashed into the sealed init spec).",
    ),
    custom_code_bundle: Optional[Path] = typer.Option(
        None,
        "--custom-code-bundle",
        help="Mode-3 custom_decoder: the local custom-block bundle (.py); its bytes are pinned into the seal.",
    ),
    custom_code_vetting: Optional[Path] = typer.Option(
        None,
        "--custom-code-vetting",
        help="Mode-3 custom_decoder: the ADMITTED vetting report (from vet-model-code) for that bundle.",
    ),
    init_vocab_size: Optional[int] = typer.Option(
        None, "--init-vocab-size", help="Random-init vocabulary size."
    ),
    init_seed: Optional[int] = typer.Option(
        None, "--init-seed", help="Random-init seed (defaults to --seed)."
    ),
    source_checkpoint_sha256: Optional[str] = typer.Option(
        None,
        "--source-checkpoint-sha256",
        help="Continued init: the base checkpoint content digest (its id is --base-model).",
    ),
    tokenizer_source: Optional[str] = typer.Option(
        None,
        "--tokenizer-source",
        help="Pretraining tokenizer: 'train' (from the corpus), 'import', or 'freeze'.",
    ),
    tokenizer_algorithm: Optional[str] = typer.Option(
        None, "--tokenizer-algorithm", help="Train-tokenizer algorithm: bpe / unigram / wordpiece."
    ),
    tokenizer_vocab_size: Optional[int] = typer.Option(
        None, "--tokenizer-vocab-size", help="Train-tokenizer vocabulary size."
    ),
    tokenizer_special_tokens: Optional[str] = typer.Option(
        None,
        "--tokenizer-special-tokens",
        help="Comma-separated special tokens for a trained tokenizer (e.g. '<bos>,<eos>,<pad>,<unk>').",
    ),
    tokenizer_location: Optional[str] = typer.Option(
        None,
        "--tokenizer-location",
        help="Import/freeze tokenizer: the local path the worker loads the pinned tokenizer from.",
    ),
    tokenizer_digest: Optional[str] = typer.Option(
        None,
        "--tokenizer-content-sha256",
        help="Import/freeze pretraining tokenizer: the exact tokenizer content digest.",
    ),
    dataset_format: str = typer.Option("instruction", "--dataset-format", help="Row format: instruction (Alpaca) or chat (messages)."),
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help=(
            "Sealed output root; each execution writes beneath "
            "<root>/runs/<run-id>/artifacts/adapter. Omit to use the CorpusStudio "
            "application-data directory (outside the source tree). A path that resolves "
            "inside the repository checkout is refused."
        ),
    ),
    sequence_len: int = typer.Option(4096, "--sequence-len", help="Max sequence length (flows into the plan verbatim)."),
    max_steps: Optional[int] = typer.Option(
        None, "--max-steps", help="Seal an optimizer-step stop condition into the plan."
    ),
    num_train_epochs: float = typer.Option(
        1.0, "--epochs", help="Sealed epoch stop condition when --max-steps is absent."
    ),
    micro_batch_size: int = typer.Option(
        1,
        "--micro-batch-size",
        min=1,
        help="Per-device microbatch size sealed into the plan (must be positive).",
    ),
    lora_r: int = typer.Option(
        16,
        "--lora-r",
        min=1,
        help="LoRA rank sealed into the plan. A smaller rank (e.g. 8) halves the adapter's "
        "weight/gradient/optimizer-state VRAM - the lever for long-sequence runs that are at the "
        "card's memory edge.",
    ),
    lora_alpha: int = typer.Option(
        32, "--lora-alpha", min=1, help="LoRA alpha sealed into the plan (convention: 2*r)."
    ),
    adapter_method: Optional[str] = typer.Option(
        None,
        "--adapter-method",
        help="Adaptation method sealed into the plan. Default: qlora (4-bit) / lora. Pass "
        "'full_finetune' to train ALL parameters (a full model, not an adapter) - requires "
        "--export-format merged_safetensors.",
    ),
    export_format: Optional[str] = typer.Option(
        None,
        "--export-format",
        help="Artifact export format: 'adapter_peft' (default, the LoRA/QLoRA adapter) or "
        "'merged_safetensors' (a full model - required for --adapter-method full_finetune).",
    ),
    quantization: Optional[str] = typer.Option(
        None,
        "--quantization",
        help="Precision/quantization of the frozen base: 'nf4'/'fp4' (4-bit) or 'int8' (8-bit) for a "
        "quantized base, or 'none' (16-/32-bit on an unquantized base). Default: auto (nf4 when a GPU "
        "with bitsandbytes proves it, else none). A quantized mode must be proven on this host or the "
        "plan fails closed.",
    ),
    checkpoint_cadence: Optional[int] = typer.Option(
        None,
        "--checkpoint-cadence",
        min=1,
        help="Write a sealed, exact-lineage intermediate checkpoint every N optimizer steps (the "
        "adapter SFT lane). Default: none (checkpoint-free). A checkpointed run is a distinct sealed "
        "config; a later 'training-run-resume-prepare' can resume from one of these checkpoints.",
    ),
    checkpoint_keep_last: Optional[int] = typer.Option(
        None,
        "--checkpoint-keep-last",
        min=1,
        help="Keep only the most recent N intermediate checkpoints (prune older ones). Requires "
        "--checkpoint-cadence.",
    ),
    gradient_accumulation_steps: int = typer.Option(
        8,
        "--gradient-accumulation-steps",
        min=1,
        help="Fixed gradient-accumulation microstep count sealed into the plan (must be positive).",
    ),
    allow_truncation: bool = typer.Option(
        False,
        "--allow-truncation",
        help="Explicitly permit examples longer than --sequence-len; default is fail closed.",
    ),
    allow_unrenderable_rows: bool = typer.Option(
        False,
        "--allow-unrenderable-rows",
        help="Permit sealing a plan when some dataset rows are structurally unrenderable for the "
        "selected --dataset-format; only the compatible rows train. Default is fail closed so a plan "
        "cannot silently claim more rows than it will train.",
    ),
    chat_template_sha256: Optional[str] = typer.Option(
        None,
        "--chat-template-sha256",
        help="Required exact tokenizer chat-template digest for --dataset-format chat.",
    ),
    backend: str = typer.Option("corpus_studio", "--backend", help="Training framework to run on (see platform-backends)."),
    optim: Optional[str] = typer.Option(None, "--optim", help="Request an optimizer (e.g. adamw_torch | paged_adamw_8bit). Planning requires a passing complete execution tuple for the exact optimizer."),
    use_liger: bool = typer.Option(False, "--use-liger", help="Request fused Liger cross-entropy. Package/field presence is insufficient; planning requires a passing complete execution tuple."),
    memory_efficient: bool = typer.Option(False, "--memory-efficient", help="Request paged_adamw_8bit + Liger together. Refused unless that exact complete execution tuple passed in the selected environment."),
    allocator_policy: str = typer.Option("default", "--allocator-policy", help="Sealed CUDA allocator policy: default | expandable_segments | max_split_size | garbage_collection. A paged optimizer must use max_split_size (expandable_segments collides with it)."),
    max_split_size_mb: Optional[int] = typer.Option(None, "--max-split-size-mb", min=1, help="max_split_size_mb sealed for --allocator-policy max_split_size (e.g. 128 for the paged seq-4096 config)."),
    gc_threshold: Optional[float] = typer.Option(None, "--gc-threshold", help="garbage_collection_threshold (0<t<=1) sealed for --allocator-policy garbage_collection."),
    allow_cpu_toy: bool = typer.Option(False, "--allow-cpu-toy", help="Permit a cpu-toy plan when the host is cpu-toy-only."),
    environment_id: Optional[str] = typer.Option(
        None,
        "--environment",
        help="Pin the plan to this managed environment's immutable lock hash.",
    ),
    manager_root: Optional[Path] = typer.Option(
        None, "--manager-root", help="Environment Manager state root for --environment."
    ),
    physical_spec_path: Optional[Path] = typer.Option(
        None,
        "--physical-spec",
        help="PhysicalExecutionSpec JSON. Non-trivial plans require declared and proven backend support.",
    ),
    parameter_accounting_path: Optional[Path] = typer.Option(
        None,
        "--parameter-accounting-report",
        help="Hash-sealed ParameterAccountingReport JSON to pin and use for stable scope IDs.",
    ),
    storage_profile_path: Optional[Path] = typer.Option(
        None,
        "--storage-profile",
        help="Exact StorageProfile JSON referenced by a storage-backed physical spec.",
    ),
    allow_marginal_storage: bool = typer.Option(
        False,
        "--allow-marginal-storage",
        help="Explicitly accept a marginal storage assessment already recorded in the physical spec.",
    ),
    allow_unknown_storage: bool = typer.Option(
        False,
        "--allow-unknown-storage",
        help="Explicitly accept an unknown storage assessment already recorded in the physical spec.",
    ),
    out_dir: Optional[Path] = typer.Option(None, "--out", help="Write the sealed RunPlan.json to this directory."),
    json_out: bool = typer.Option(
        False, "--json", help="Emit {run_plan, fit_classification} as one JSON bundle to stdout."
    ),
):
    """Profile the host, prove its capabilities, and RESOLVE an immutable, hash-sealed RunPlan - the
    goal+data+hardware -> runnable-plan step. Every ambiguous field (precision / quantization /
    attention / adapter) is resolved against what PROVED to work on THIS host: bf16 only when proven,
    nf4 only when bitsandbytes passed, and math attention on Blackwell (sm_120). An unready host is a
    clean PlannerError, never a silent downgrade."""
    from corpus_studio.platform.common import HashRef, Ref, new_uuid7_id
    from corpus_studio.platform.contracts import (
        ParameterAccountingReport,
        PhysicalExecutionSpec,
        PretrainingDataPolicy,
        StorageProfile,
    )
    from corpus_studio.platform.planner import (
        PlannerConstraints,
        PlannerError,
        build_run_plan,
        storage_profile_ref_for,
    )
    # --memory-efficient is a shortcut; explicit --optim / --use-liger win.
    resolved_optim = optim or ("paged_adamw_8bit" if memory_efficient else "adamw_torch")
    from corpus_studio.platform.execution_config import (
        ExecutionConfigurationError,
        stable_directory_sha256,
        stable_file_sha256,
    )

    try:
        dataset_digest = stable_file_sha256(dataset_path)
        base_path = Path(base_model)
        model_digest = stable_directory_sha256(base_path) if base_path.is_dir() else None
    except ExecutionConfigurationError as exc:
        typer.echo(f"invalid immutable execution input: {exc}", err=True)
        raise typer.Exit(2) from exc
    # Structural dataset-format conformance: refuse to seal a plan whose selected dataset_format cannot
    # render a single usable row from the immutable dataset. Without this, a chat dataset planned as
    # instruction (or vice versa) renders zero rows and only fails AFTER GPU model allocation. This is a
    # torch-free CPU preflight run before any plan id is minted; it never mutates or reinterprets data.
    from corpus_studio.platform.dataset_conformance import (
        DatasetConformanceError,
        assess_dataset_file_conformance,
    )

    # On-policy RL (grpo) draws chat PROMPTS: _resolve_rollout_execution seals the 'chat' schema +
    # generation-prompt formatter UNCONDITIONALLY, so the conformance preflight (and the sealed
    # dataset_format) must be 'chat' too. Leaving the default 'instruction' would validate instruction rows
    # while the worker expects 'messages' - a plan that only fails deep in the worker. Force 'chat' so the
    # preflight matches exactly what the resolver seals (a non-chat prompt dataset then fails closed here).
    if task_type == "grpo":
        dataset_format = "chat"
    # Pretraining consumes a sharded corpus (a PretrainingDataPolicy), NOT an instruction/chat dataset,
    # so the SFT/DPO row-conformance preflight does not apply to it (it stays None for a pretraining plan).
    dataset_conformance = None
    if task_type != "pretraining":
        try:
            dataset_conformance = assess_dataset_file_conformance(dataset_path, dataset_format)
        except DatasetConformanceError as exc:
            typer.echo(f"dataset conformance preflight failed: {exc}", err=True)
            raise typer.Exit(2) from exc
        if not dataset_conformance.is_conformant:
            typer.echo(dataset_conformance.describe_refusal(dataset_path), err=True)
            raise typer.Exit(2)
        # Partial conformance: some rows render, some do not. Sealing silently would over-claim the
        # trained row count (the plan implies the whole dataset trains, but only the compatible rows do).
        # Fail closed unless the caller explicitly accepts training only the compatible rows.
        if dataset_conformance.rejected_rows > 0:
            if not allow_unrenderable_rows:
                typer.echo(dataset_conformance.describe_partial_refusal(dataset_path), err=True)
                raise typer.Exit(2)
            typer.echo(dataset_conformance.describe_partial_warning(dataset_path), err=True)
        # Provenance preflight at the sealed digest: Claude, OpenAI and Google output never trains.
        # The SFT, preference, reward and trace datasets and the GRPO prompt dataset all come in
        # through --dataset; pretraining shards are checked below once the manifest is read.
        _plan_provenance_preflight(
            [(Path(dataset_path), dataset_digest)],
            Path(dataset_path).parent,
            what="training",
        )
    # Resolve, canonicalize, and CONTAIN the sealed output root so a plan's write location is
    # CWD-independent and can never land inside the checkout (containment finding F5). Omission defaults
    # to the application-data runs root; an in-repo path is refused fail-closed before any plan id mints.
    try:
        output_dir = _resolve_sealed_output_root(output_dir)
    except OutputContainmentError as exc:
        typer.echo(f"invalid output root: {exc}", err=True)
        raise typer.Exit(2) from exc
    # Pretraining (S3a-2): read the corpus policy + derive the sealed architecture ref. The tokenizer
    # digest overrides the model digest for an imported/frozen pretraining tokenizer.
    pretraining_data = None
    pretraining_arch_ref_id = None
    pretraining_arch_ref_sha256 = None
    custom_code_bundle_ref_id = None
    custom_code_bundle_ref_sha256 = None
    custom_code_entry_symbol = None
    custom_code_interface_version = None
    custom_code_vetting_ref_id = None
    custom_code_vetting_ref_sha256 = None
    resolved_tokenizer_digest = model_digest
    # Custom-code flags are meaningful ONLY for a pretraining run with a custom_decoder architecture; a
    # non-pretraining task or a missing --architecture-config would silently ignore them, so refuse.
    if (custom_code_bundle is not None or custom_code_vetting is not None) and (
        task_type != "pretraining" or architecture_config is None
    ):
        typer.echo(
            "--custom-code-bundle / --custom-code-vetting apply only to a pretraining run with a "
            "custom_decoder --architecture-config.",
            err=True,
        )
        raise typer.Exit(2)
    if task_type == "pretraining":
        manifest_path = corpus_manifest or Path(dataset_path)
        try:
            pretraining_data = PretrainingDataPolicy.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"invalid corpus manifest: {exc}", err=True)
            raise typer.Exit(2) from exc
        shard_sources: list[tuple[Path, Optional[str]]] = []
        missing_shards: list[str] = []
        for shard in pretraining_data.shards:
            resolved_shard = _resolve_plan_shard(shard.location, manifest_path)
            if resolved_shard is None:
                missing_shards.append(shard.location)
            else:
                shard_sources.append((resolved_shard, shard.content_sha256))
        _plan_provenance_preflight(shard_sources, manifest_path.parent, what="corpus")
        if missing_shards:
            # A corpus can live under a different root at run time (platform-run --corpus-root), so a
            # shard missing here does not refuse the plan; it is reported as unchecked instead.
            shown = ", ".join(_ascii_label(location) for location in missing_shards[:3])
            typer.echo(
                f"provenance warning: {len(missing_shards)} corpus shard(s) were not found at plan "
                f"time and were not provenance-checked: {shown}",
                err=True,
            )
        if tokenizer_digest is not None:
            resolved_tokenizer_digest = tokenizer_digest
        if architecture_config is not None:
            import hashlib  # noqa: PLC0415

            try:
                arch_bytes = architecture_config.read_bytes()
                arch_config_json = json.loads(arch_bytes)
            except (OSError, ValueError) as exc:
                typer.echo(f"cannot read --architecture-config: {exc}", err=True)
                raise typer.Exit(2) from exc
            pretraining_arch_ref_id = str(architecture_config)
            pretraining_arch_ref_sha256 = hashlib.sha256(arch_bytes).hexdigest()
            # A design no reference implementation builds is emitted with model_type "custom_decoder" (and
            # a corpus_studio_needs_custom_code marker): the mode-3 custom-block path. It may be sealed ONLY
            # with an ADMITTED, hash-matching vetting report for the EXACT bundle bytes; without that it is
            # refused fail-closed. Execution stays gated at the worker regardless of admission.
            is_custom_decoder = isinstance(arch_config_json, dict) and (
                arch_config_json.get("model_type") == "custom_decoder"
                or arch_config_json.get("corpus_studio_needs_custom_code") is True
            )
            if is_custom_decoder:
                if custom_code_bundle is None or custom_code_vetting is None:
                    typer.echo(
                        "a custom_decoder architecture requires --custom-code-bundle and "
                        "--custom-code-vetting (an admitted vetting report from vet-model-code).",
                        err=True,
                    )
                    raise typer.Exit(2)
                from corpus_studio.platform.contracts import ModelCodeVettingReport  # noqa: PLC0415

                try:
                    bundle_bytes = custom_code_bundle.read_bytes()
                    vetting_bytes = custom_code_vetting.read_bytes()
                    vetting_report = ModelCodeVettingReport.model_validate_json(vetting_bytes)
                except (OSError, ValueError, ValidationError) as exc:
                    typer.echo(f"cannot read the custom-code inputs: {exc}", err=True)
                    raise typer.Exit(2) from exc
                from corpus_studio.platform.custom_code_vetting import (  # noqa: PLC0415
                    ANALYZER_VERSION,
                )

                # Bind admission to the CURRENT screening rules: a report from an older analyzer may have
                # admitted code the current rules reject, so refuse it rather than let it bypass them.
                if vetting_report.analyzer_version != ANALYZER_VERSION:
                    typer.echo(
                        f"the vetting report was produced by a different analyzer version "
                        f"({vetting_report.analyzer_version} != {ANALYZER_VERSION}); re-run vet-model-code.",
                        err=True,
                    )
                    raise typer.Exit(2)
                if vetting_report.verdict != "admitted":
                    typer.echo(
                        "the vetting report did not admit this bundle; resolve its findings and re-run "
                        "vet-model-code before planning.",
                        err=True,
                    )
                    raise typer.Exit(2)
                if vetting_report.bundle_sha256 != hashlib.sha256(bundle_bytes).hexdigest():
                    typer.echo(
                        "the vetting report does not match the bundle bytes (it screened different code); "
                        "re-run vet-model-code on this exact bundle.",
                        err=True,
                    )
                    raise typer.Exit(2)
                custom_code_bundle_ref_id = str(custom_code_bundle)
                custom_code_bundle_ref_sha256 = vetting_report.bundle_sha256
                custom_code_entry_symbol = vetting_report.entry_symbol
                custom_code_interface_version = vetting_report.interface_version
                custom_code_vetting_ref_id = str(custom_code_vetting)
                custom_code_vetting_ref_sha256 = hashlib.sha256(vetting_bytes).hexdigest()
            elif custom_code_bundle is not None or custom_code_vetting is not None:
                typer.echo(
                    "--custom-code-bundle / --custom-code-vetting apply only to a custom_decoder "
                    "architecture (a family or composed-on-standard-blocks design needs no custom code).",
                    err=True,
                )
                raise typer.Exit(2)
            # The architecture config's vocab_size IS the model's embedding size: default --init-vocab-size
            # to it, and refuse an explicit value that contradicts it (a silent mismatch = a broken model).
            arch_vocab = (
                arch_config_json.get("vocab_size") if isinstance(arch_config_json, dict) else None
            )
            if isinstance(arch_vocab, int) and not isinstance(arch_vocab, bool) and arch_vocab > 0:
                if init_vocab_size is None:
                    init_vocab_size = arch_vocab
                elif init_vocab_size != arch_vocab:
                    typer.echo(
                        f"--init-vocab-size {init_vocab_size} contradicts the architecture config's "
                        f"vocab_size {arch_vocab}",
                        err=True,
                    )
                    raise typer.Exit(2)
    constraints = PlannerConstraints(
        base_model=base_model,
        model_revision=model_revision,
        tokenizer_revision=tokenizer_revision,
        model_content_sha256=model_digest,
        tokenizer_content_sha256=resolved_tokenizer_digest,
        dataset_path=dataset_path,
        dataset_content_sha256=dataset_digest,
        task_type=task_type,
        objective_id=objective,
        preference_beta=dpo_beta,
        preference_label_smoothing=dpo_label_smoothing,
        preference_max_prompt_length=max_prompt_length,
        reward_source_manifest=(
            str(reward_source_manifest) if reward_source_manifest is not None else None
        ),
        reward_source_plan=(str(reward_source_plan) if reward_source_plan is not None else None),
        dataset_format=dataset_format,
        output_dir=output_dir,
        sequence_len=sequence_len,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        micro_batch_size=micro_batch_size,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        adapter_method=adapter_method,
        quantization=quantization,
        checkpoint_steps=checkpoint_cadence,
        checkpoint_keep_last=checkpoint_keep_last,
        export_format=export_format or "adapter_peft",
        gradient_accumulation_steps=gradient_accumulation_steps,
        truncation_allowed=allow_truncation,
        chat_template_sha256=chat_template_sha256,
        backend=backend,
        optim=resolved_optim,
        use_liger=use_liger or memory_efficient,
        allocator_policy=allocator_policy,
        allocator_max_split_size_mb=max_split_size_mb,
        allocator_gc_threshold=gc_threshold,
        allow_cpu_toy=allow_cpu_toy,
        init_mode=init_mode,
        architecture_ref_id=pretraining_arch_ref_id,
        architecture_ref_sha256=pretraining_arch_ref_sha256,
        custom_code_bundle_ref_id=custom_code_bundle_ref_id,
        custom_code_bundle_ref_sha256=custom_code_bundle_ref_sha256,
        custom_code_entry_symbol=custom_code_entry_symbol,
        custom_code_interface_version=custom_code_interface_version,
        custom_code_vetting_ref_id=custom_code_vetting_ref_id,
        custom_code_vetting_ref_sha256=custom_code_vetting_ref_sha256,
        init_vocab_size=init_vocab_size,
        init_seed=init_seed,
        source_checkpoint_ref_id=(base_model if init_mode == "continued" else None),
        source_checkpoint_ref_sha256=source_checkpoint_sha256,
        tokenizer_source_mode=tokenizer_source,
        tokenizer_algorithm=tokenizer_algorithm,
        tokenizer_vocab_size=tokenizer_vocab_size,
        tokenizer_special_tokens=(
            tuple(token.strip() for token in tokenizer_special_tokens.split(",") if token.strip())
            if tokenizer_special_tokens
            else None
        ),
        tokenizer_location=tokenizer_location,
    )
    parameter_accounting = None
    storage_profile = None
    physical_execution = None
    try:
        if parameter_accounting_path is not None:
            parameter_accounting = ParameterAccountingReport.model_validate_json(
                parameter_accounting_path.read_text(encoding="utf-8")
            )
        if storage_profile_path is not None:
            storage_profile = StorageProfile.model_validate_json(
                storage_profile_path.read_text(encoding="utf-8")
            )
        if physical_spec_path is not None:
            physical_payload = json.loads(physical_spec_path.read_text(encoding="utf-8"))
            if not isinstance(physical_payload, dict):
                raise ValueError("physical spec root must be a JSON object")
            if storage_profile is not None and "storage_profile_ref" not in physical_payload:
                physical_payload["storage_profile_ref"] = storage_profile_ref_for(
                    storage_profile
                ).model_dump(mode="json")
            physical_execution = PhysicalExecutionSpec.model_validate(physical_payload)
    except (OSError, ValueError, ValidationError) as exc:
        typer.echo(f"invalid planning evidence: {exc}", err=True)
        raise typer.Exit(2) from exc
    managed_environment_ref = None
    if environment_id is not None:
        from corpus_studio.platform.environment_manager import (
            EnvironmentManager,
            EnvironmentManagerError,
            locked_environment_ref,
        )

        try:
            manager = EnvironmentManager(manager_root)
            with manager.environment_lease(
                environment_id,
                operation="managed platform planning",
            ):
                profile, report = manager.capability_snapshot(environment_id)
                descriptor = manager.load_descriptor(environment_id)
                lock = manager.load_lock(environment_id)
            from corpus_studio.platform.environments import get_recipe

            managed_recipe = get_recipe(descriptor.recipe_ref.id)
            if (
                backend != "corpus_studio"
                or managed_recipe is None
                or managed_recipe.target != "corpus_studio"
            ):
                raise EnvironmentManagerError(
                    "the selected managed environment belongs to the corpus_studio backend"
                )
            managed_environment_ref = locked_environment_ref(descriptor, lock)
        except EnvironmentManagerError as exc:
            typer.echo(exc.failure.model_dump_json(indent=2), err=True)
            raise typer.Exit(2) from exc
    else:
        from corpus_studio.platform.probes import run_capability_probes
        from corpus_studio.platform.profiler import build_environment_profile

        # Harden the JSON contract: a probe that lazily imports a library which prints a banner to
        # stdout (historically older bitsandbytes) would prepend non-JSON bytes and break the client.
        with contextlib.redirect_stdout(sys.stderr):
            profile = build_environment_profile()
            report = run_capability_probes(profile)
    try:
        plan = build_run_plan(
            profile=profile,
            capabilities=report,
            dataset_ref=Ref(id=dataset_ref, hash=HashRef(value=dataset_digest)),
            constraints=constraints,
            plan_id=new_uuid7_id("plan"),
            environment_ref=managed_environment_ref,
            parameter_accounting=parameter_accounting,
            physical_execution=physical_execution,
            storage_profile=storage_profile,
            allow_marginal_storage=allow_marginal_storage,
            allow_unknown_storage=allow_unknown_storage,
            project_dir=_project_dir_for_dataset(dataset_path),
            pretraining_data=pretraining_data,
        )
    except PlannerError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    from corpus_studio.platform.calibrator import classify_fit

    fit = classify_fit(plan, profile)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "RunPlan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "FitClassification.json").write_text(fit.model_dump_json(indent=2), encoding="utf-8")
        # Seal the structural-conformance verdict alongside the plan so the sealed evidence records
        # exactly how many rows the plan's dataset_format renders (compatible) vs drops (rejected).
        # A pretraining plan has no row-conformance verdict (its corpus is a sharded PretrainingDataPolicy).
        if dataset_conformance is not None:
            (out_dir / "DatasetConformance.json").write_text(
                json.dumps(dataset_conformance.as_dict(), indent=2), encoding="utf-8"
            )
        if parameter_accounting is not None:
            (out_dir / "ParameterAccountingReport.json").write_text(
                parameter_accounting.model_dump_json(indent=2), encoding="utf-8"
            )
        if storage_profile is not None:
            (out_dir / "StorageProfile.json").write_text(
                storage_profile.model_dump_json(indent=2), encoding="utf-8"
            )
    if json_out:
        # One bundle for a client (the Tauri shell / apps/web live flow): the sealed plan + the
        # predicted, not-measured fit. stdout stays pure JSON; the human line is stderr-only above.
        typer.echo(
            json.dumps(
                {
                    "run_plan": plan.model_dump(mode="json"),
                    "fit_classification": fit.model_dump(mode="json"),
                    "dataset_conformance": (
                        dataset_conformance.as_dict() if dataset_conformance is not None else None
                    ),
                },
                indent=2,
            )
        )
        return
    typer.echo(f"predicted fit: {fit.classification.value} - {fit.rationale}", err=True)
    typer.echo(plan.model_dump_json(indent=2))


@app.command("build-worker-wheel")
def build_worker_wheel(
    dest_dir: Path = typer.Option(
        ..., "--dest-dir", help="Directory to write the sealed worker wheel + provenance into."
    ),
    required_ancestor: str = typer.Option(
        ...,
        "--required-ancestor",
        help=(
            "REQUIRED research floor: a canonical 40-char lowercase-hex commit that MUST be an "
            "ancestor of the build source commit. Embedded into the wheel provenance."
        ),
    ),
    external_copy: bool = typer.Option(
        True,
        "--external-copy/--no-external-copy",
        help="Also write an external BUILD_PROVENANCE.json next to the wheel (must match the embedded copy).",
    ),
):
    """Build the first-party CorpusStudio worker wheel FROM THE CLEAN SOURCE CHECKOUT and EMBED canonical
    build provenance.

    This is the authoritative sealed-wheel builder, so it makes no false source claim possible:
    - it always builds from the repository's own HEAD - there is NO path to stamp arbitrary pre-built
      wheel bytes as if they came from source (a fixture-stamping path is not authentic provenance);
    - it always refuses ANY worktree change, tracked or untracked (``git status --porcelain``) - there
      is no dirty/dev override, so a non-clean build is always inadmissible;
    - it requires ``--required-ancestor`` (the research floor) and refuses a missing or non-canonical
      value; it embeds BOTH ``source_commit`` and ``required_git_ancestor`` and enforces that the floor
      is an ancestor of the source commit.
    The canonical BUILD_PROVENANCE.json is embedded under the wheel's .dist-info sealed in RECORD (hence
    inside the wheel sha256 identity that flows through the artifact/environment/lock/plan/execution/
    telemetry contracts), and the result is re-verified against sealed admission before it returns.
    Every launch is an argv list, never a shell string.
    """
    import shutil
    import subprocess
    import tempfile

    from corpus_studio.platform.build_provenance import (
        BuildProvenanceError,
        build_provenance_document,
        stamp_wheel_with_provenance,
        validate_source_commit_against_repo,
        validate_wheel_provenance_for_sealed_admission,
    )

    repo_root = repository_root()
    head = subprocess.run(  # noqa: S603 - fixed git argv, no shell, repository-owned args.
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if head.returncode != 0:
        typer.echo(f"cannot resolve repository HEAD: {head.stderr.strip()}", err=True)
        raise typer.Exit(2)
    source_commit = head.stdout.strip()

    try:
        # Always require a clean worktree (tracked AND untracked) and enforce the mandatory research
        # floor (canonical + ancestor of source). No dirty override exists.
        validate_source_commit_against_repo(
            source_commit,
            repo_root,
            require_clean_worktree=True,
            required_git_ancestor=required_ancestor,
        )
    except BuildProvenanceError as exc:
        typer.echo(f"refusing to build: {exc}", err=True)
        raise typer.Exit(2) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)

    # git operations use the repository root (the source commit and the clean-worktree check are
    # repository-wide), but pip must target the exact directory that carries the build config: the
    # worker project (pyproject.toml/setup.py) lives under engine/ in the real repository and at the
    # root in the minimal test fixture. Prefer engine/, fall back to the root.
    project_dir = next(
        (
            candidate
            for candidate in (repo_root / "engine", repo_root)
            if (candidate / "pyproject.toml").exists() or (candidate / "setup.py").exists()
        ),
        None,
    )
    if project_dir is None:
        typer.echo(
            "no buildable worker project (pyproject.toml/setup.py) under "
            f"{repo_root / 'engine'} or {repo_root}",
            err=True,
        )
        raise typer.Exit(2)

    # Refuse a destination that already holds a corpus_studio_engine wheel: the builder stamps and admits
    # exactly the wheel IT produces, so a pre-existing (stale or planted) wheel must never be able to
    # sit in the output and be picked up. A fresh, empty --dest-dir keeps provenance unambiguous.
    preexisting = sorted(dest_dir.glob("corpus_studio_engine-*.whl"))
    if preexisting:
        typer.echo(
            "refusing to build: --dest-dir already contains a corpus_studio_engine wheel "
            f"({preexisting[0].name}); use a fresh empty destination so only the built wheel is stamped",
            err=True,
        )
        raise typer.Exit(2)

    committer_date = subprocess.run(  # noqa: S603 - fixed git argv, no shell, repo-owned args.
        ["git", "-C", str(repo_root), "show", "-s", "--format=%ct", source_commit],
        check=False,
        capture_output=True,
        text=True,
    )
    build_env = dict(os.environ)
    if committer_date.returncode == 0 and committer_date.stdout.strip().isdigit():
        # Pin the source date so the setuptools build normalizes archive timestamps (reproducibility).
        build_env["SOURCE_DATE_EPOCH"] = committer_date.stdout.strip()
    # Build into a private temporary wheel-dir and take EXACTLY the wheel this build produced, then move
    # it into dest_dir. This makes wheel selection unambiguous: the stamped/admitted wheel is the one pip
    # just built, never a lexicographically-later file that happened to share the output directory.
    # --no-build-isolation deliberately reuses THIS interpreter rather than letting pip provision a
    # throwaway build env, so the build is reproducible against the pinned control plane. The cost is
    # that the PEP 517 backend must already be importable here, and a Python 3.12 venv no longer
    # seeds setuptools. Check it up front: otherwise pip fails with a BackendUnavailable buried at
    # the bottom of a hundred-line traceback that says nothing about the actual prerequisite.
    import importlib.util  # noqa: PLC0415 - only the wheel-build path needs it

    if importlib.util.find_spec("setuptools") is None:
        typer.echo(
            "wheel build needs setuptools in this interpreter, because --no-build-isolation reuses "
            "it as the PEP 517 build backend. Python 3.12 venvs no longer seed it. "
            "Install it with: pip install 'setuptools>=64' wheel",
            err=True,
        )
        raise typer.Exit(2)

    with tempfile.TemporaryDirectory(prefix="cs-worker-wheel-build-") as tmp_build:
        build = subprocess.run(  # noqa: S603 - control-plane python + fixed build argv, no shell.
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                str(project_dir),
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                tmp_build,
            ],
            check=False,
            capture_output=True,
            text=True,
            env=build_env,
        )
        if build.returncode != 0:
            typer.echo(f"wheel build failed:\n{build.stderr.strip()}", err=True)
            raise typer.Exit(2)
        produced = sorted(Path(tmp_build).glob("corpus_studio_engine-*.whl"))
        if len(produced) != 1:
            typer.echo(
                "build did not produce exactly one corpus_studio_engine wheel "
                f"(got {len(produced)}: {[p.name for p in produced]})",
                err=True,
            )
            raise typer.Exit(2)
        # The source worktree must still be clean of TRACKED changes after the build: a tracked write
        # landing between the initial clean check and the build would otherwise be baked into the wheel
        # while provenance asserts a clean HEAD. (Build byproducts are untracked/ignored, so restrict to
        # tracked changes to avoid false positives.)
        post = subprocess.run(  # noqa: S603 - fixed git argv, no shell, repo-owned args.
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            check=False,
            capture_output=True,
            text=True,
        )
        if post.returncode != 0 or post.stdout.strip():
            typer.echo(
                "refusing ambiguous provenance: the source worktree gained tracked changes during the "
                "build",
                err=True,
            )
            raise typer.Exit(2)
        wheel = dest_dir / produced[0].name
        shutil.move(str(produced[0]), str(wheel))

    document = build_provenance_document(
        source_commit=source_commit,
        extra={"required_git_ancestor": required_ancestor},
    )
    try:
        stamp = stamp_wheel_with_provenance(wheel, document, external_copy=external_copy)
        admission_commit = validate_wheel_provenance_for_sealed_admission(str(wheel))
    except BuildProvenanceError as exc:
        typer.echo(f"provenance stamping/verification failed: {exc}", err=True)
        raise typer.Exit(2) from exc

    typer.echo(
        json.dumps(
            {
                "wheel": str(wheel),
                "source_commit": stamp.source_commit,
                "admission_source_commit": admission_commit,
                "worker_wheel_sha256": stamp.wheel_sha256,
                "embedded_provenance": stamp.embedded_arcname,
                "external_copy": str(stamp.external_path) if stamp.external_path else None,
                "required_git_ancestor": required_ancestor,
            },
            indent=2,
        )
    )


@app.command("platform-backends")
def platform_backends(
    json_out: bool = typer.Option(False, "--json", help="Emit the full BackendManifests as JSON."),
):
    """List registered backend manifests. Registration is not execution support: the planner admits a
    backend only when its declared execution contract intersects exact passing host evidence."""
    from corpus_studio.platform.backends import builtin_backends

    backends = builtin_backends()
    if json_out:
        typer.echo(json.dumps([b.model_dump(mode="json") for b in backends], indent=2))
        return
    for backend in backends:
        typer.echo(f"{backend.backend_id}  -  {backend.display_name}")
        typer.echo(
            f"    devices: {', '.join(d.value for d in backend.supported_devices)}"
            f"  |  precision: {', '.join(p.value for p in backend.precision_modes)}"
            f"  |  quant: {', '.join(q.value for q in backend.quantization_modes)}"
        )
        typer.echo(
            f"    adapters: {', '.join(a.value for a in backend.adapter_methods)}"
            f"  |  attention: {', '.join(a.value for a in backend.attention_impls)}"
        )


def _parse_param_count(text: str) -> int:
    """Parse a friendly parameter target ('125M', '1B', '350000000') into an int (fail-closed)."""
    cleaned = text.strip().upper()
    multiplier = 1
    if cleaned.endswith("K"):
        multiplier, cleaned = 1_000, cleaned[:-1]
    elif cleaned.endswith("M"):
        multiplier, cleaned = 1_000_000, cleaned[:-1]
    elif cleaned.endswith("B"):
        multiplier, cleaned = 1_000_000_000, cleaned[:-1]
    value = float(cleaned) * multiplier
    # Reject NaN / inf (e.g. '1e999' overflows to inf): int(inf) would raise an uncaught OverflowError.
    if not math.isfinite(value) or value <= 0:
        raise ValueError("must be a finite positive parameter count (e.g. 125M, 1B)")
    return int(value)


@app.command("create-model")
def create_model(
    ctx: typer.Context,
    from_family: Optional[str] = typer.Option(
        None,
        "--from-family",
        help="BASE ON a known architecture (llama / mistral / qwen2 / qwen3 / gemma / gemma2 / phi / "
        "phi3 / starcoder2 / stablelm / gpt2 / gpt_neox). The result is BASED ON that family - not your "
        "own design. Use --compose to design your own.",
    ),
    compose: bool = typer.Option(
        False,
        "--compose",
        help="COMPOSE your OWN architecture from building blocks (--positions / --mlp / --norm / ...) "
        "+ your --name. Your design; realized on the matching reference block implementation.",
    ),
    name: Optional[str] = typer.Option(
        None, "--name", help="Your model's name (required for --compose; defaults to the family name)."
    ),
    positions: str = typer.Option(
        "rope", "--positions", help="Compose: position scheme - rope or learned."
    ),
    mlp: str = typer.Option("gated", "--mlp", help="Compose: MLP shape - gated (SwiGLU) or standard."),
    activation: str = typer.Option("silu", "--activation", help="Compose: MLP activation."),
    norm: str = typer.Option("rmsnorm", "--norm", help="Compose: normalization - rmsnorm or layernorm."),
    attention_bias: bool = typer.Option(
        False, "--attention-bias/--no-attention-bias", help="Compose: bias on attention projections."
    ),
    mlp_bias: bool = typer.Option(
        False, "--mlp-bias/--no-mlp-bias", help="Compose: bias on MLP projections."
    ),
    intermediate_ratio: Optional[float] = typer.Option(
        None,
        "--intermediate-ratio",
        help="Compose: MLP intermediate / hidden ratio (default: gated 8/3, standard 4).",
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Size: tiny / small / base / large."
    ),
    params: Optional[str] = typer.Option(
        None, "--params", help="Size: target parameter count (e.g. 125M, 1B) - solved to the nearest config."
    ),
    hidden_size: Optional[int] = typer.Option(None, "--hidden-size", help="Size: explicit hidden size."),
    num_layers: Optional[int] = typer.Option(None, "--num-layers", help="Explicit layer count."),
    num_heads: Optional[int] = typer.Option(None, "--num-heads", help="Explicit attention heads."),
    num_kv_heads: Optional[int] = typer.Option(
        None, "--num-kv-heads", help="Grouped-query KV heads (defaults to --num-heads)."
    ),
    intermediate_size: Optional[int] = typer.Option(
        None, "--intermediate-size", help="Explicit MLP intermediate size."
    ),
    vocab_size: int = typer.Option(
        32000, "--vocab-size", help="Vocabulary size (match your tokenizer)."
    ),
    context_length: int = typer.Option(4096, "--context-length", help="Maximum sequence length."),
    tie_embeddings: Optional[bool] = typer.Option(
        None, "--tie-embeddings/--no-tie-embeddings", help="Tie input/output embeddings."
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Write the architecture config JSON here (feeds 'platform-plan --architecture-config').",
    ),
    json_out: bool = typer.Option(
        False, "--json", help="Emit the build result (config + estimate + provenance) as JSON."
    ),
):
    """Create a from-scratch model architecture config. Two HONEST modes:
    --from-family <name> configures a KNOWN architecture (based on that family, NOT your own); --compose
    designs YOUR OWN from building blocks (--positions / --mlp / --norm / ...) + --name. Torch-free: no
    model is instantiated here (that is the pretraining worker). A composed design no reference
    implementation builds is flagged 'needs custom code' (the custom-block path)."""
    from corpus_studio.platform.architecture_builder import (  # noqa: PLC0415
        ArchitectureBuilderError,
        build_composed,
        build_from_family,
    )

    if (from_family is not None) == compose:
        typer.echo("specify exactly one of --from-family <name> or --compose", err=True)
        raise typer.Exit(2)
    # Block-shape flags DESIGN a composed architecture; a family's shape is fixed. Refuse them in family
    # mode rather than silently ignoring what the user typed (an ignored flag is a broken control).
    if from_family is not None:
        block_params = (
            "positions", "mlp", "activation", "norm", "attention_bias", "mlp_bias", "intermediate_ratio",
        )
        # Compare the ParameterSource by NAME, not identity: click re-exports the enum such that the
        # imported member is not the same object the Context returns, so `== COMMANDLINE` is False.
        supplied_names = [
            p for p in block_params
            if getattr(ctx.get_parameter_source(p), "name", "") == "COMMANDLINE"
        ]
        if supplied_names:
            # Derive each flag's spelling from the command's own parameters - no hand-maintained mapping
            # to drift if an option is renamed.
            flag_by_name = {
                p.name: (p.opts[0] if p.opts else f"--{p.name}") for p in ctx.command.params
            }
            supplied = [flag_by_name.get(n, f"--{n}") for n in supplied_names]
            typer.echo(
                f"{', '.join(supplied)} only apply to --compose (a family's architecture is fixed); "
                "use --compose to design your own block shape.",
                err=True,
            )
            raise typer.Exit(2)
    target_parameters = None
    if params is not None:
        try:
            target_parameters = _parse_param_count(params)
        except ValueError as exc:
            typer.echo(f"invalid --params: {exc}", err=True)
            raise typer.Exit(2) from exc
    sizing: dict[str, Any] = dict(
        preset=preset,
        target_parameters=target_parameters,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        max_position_embeddings=context_length,
    )
    try:
        if compose:
            if name is None:
                typer.echo("--compose requires --name (name your own model)", err=True)
                raise typer.Exit(2)
            if mlp not in {"gated", "standard"}:
                typer.echo("--mlp must be 'gated' or 'standard'", err=True)
                raise typer.Exit(2)
            built = build_composed(
                name=name,
                positions=positions,
                gated_mlp=(mlp == "gated"),
                activation=activation,
                norm=norm,
                attention_bias=attention_bias,
                mlp_bias=mlp_bias,
                tie_embeddings=bool(tie_embeddings),
                intermediate_ratio=intermediate_ratio,
                **sizing,
            )
        else:
            built = build_from_family(
                from_family,  # type: ignore[arg-type]
                name=name,
                tie_word_embeddings=tie_embeddings,
                **sizing,
            )
    except ArchitectureBuilderError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    # No silent truncation of a --params ask.
    if target_parameters is not None:
        drift = abs(built.estimated_parameters - target_parameters) / target_parameters
        if drift > 0.25:
            typer.echo(
                f"note: the nearest valid config is ~{built.estimated_parameters / 1e6:.1f}M, "
                f"{drift * 100:.0f}% from the {target_parameters / 1e6:.0f}M target.",
                err=True,
            )
    if out is not None:
        try:
            out.write_text(json.dumps(built.config, indent=2), encoding="utf-8")
        except OSError as exc:
            typer.echo(f"cannot write --out: {exc}", err=True)
            raise typer.Exit(2) from exc
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "name": built.name,
                    "design_source": built.design_source,
                    "realizing_family": built.realizing_family,
                    "needs_custom_code": built.needs_custom_code,
                    "config": built.config,
                    "estimated_parameters": built.estimated_parameters,
                    "hidden_size": built.hidden_size,
                    "num_hidden_layers": built.num_hidden_layers,
                    "num_attention_heads": built.num_attention_heads,
                    "num_key_value_heads": built.num_key_value_heads,
                    "intermediate_size": built.intermediate_size,
                    "vocab_size": built.vocab_size,
                },
                indent=2,
            )
        )
        return
    if built.design_source.startswith("family:"):
        provenance = f"based on the {built.design_source.split(':', 1)[1]} architecture (not your own design)"
    elif built.needs_custom_code:
        provenance = (
            "YOUR OWN design - NOVEL: no reference implementation builds this block combination, so "
            "training it needs the custom-block path (custom model code)."
        )
    else:
        provenance = f"YOUR OWN design - realized on the '{built.realizing_family}' block implementation."
    typer.echo(
        f"{built.name}: hidden={built.hidden_size} layers={built.num_hidden_layers} "
        f"heads={built.num_attention_heads} kv_heads={built.num_key_value_heads} "
        f"intermediate={built.intermediate_size} vocab={built.vocab_size} -> "
        f"~{built.estimated_parameters / 1e6:.1f}M parameters (estimate)"
    )
    typer.echo(provenance, err=True)
    if out is not None:
        typer.echo(f"wrote architecture config to {out}")


@app.command("vet-model-code")
def vet_model_code(
    bundle: Path = typer.Argument(
        ..., help="Local single-file custom-block bundle (.py) to statically screen."
    ),
    entry_symbol: str = typer.Option(
        ...,
        "--entry-symbol",
        help="The custom model class defined in the bundle (e.g. MyDecoderForCausalLM).",
    ),
    interface_version: str = typer.Option(
        "custom_decoder_v1", "--interface-version", help="The custom-block ABI the code claims."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Write the vetting report JSON here (a content-addressed admission token)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the vetting report as JSON."),
):
    """Statically screen a LOCAL custom-block bundle (mode-3 'your own model code') and record a
    ModelCodeVettingReport. The screen executes NOTHING and does not prove the code safe - it rejects the
    obvious dangerous surface fail-closed and pins the exact bytes it looked at, so a later plan can bind
    admission to them. Admission and execution stay gated. Exits 2 if the bundle is rejected."""
    from corpus_studio.platform.custom_code_vetting import build_report  # noqa: PLC0415

    try:
        raw = bundle.read_bytes()
    except OSError as exc:
        typer.echo(f"cannot read bundle: {exc}", err=True)
        raise typer.Exit(2) from exc
    try:
        report = build_report(raw, entry_symbol=entry_symbol, interface_version=interface_version)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    payload = report.model_dump(mode="json")
    if out is not None:
        try:
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            typer.echo(f"cannot write --out: {exc}", err=True)
            raise typer.Exit(2) from exc
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"{bundle.name}: {report.verdict} (sha256={report.bundle_sha256[:12]}..., "
            f"{len(report.findings)} finding(s))"
        )
        for finding in report.findings:
            loc = f":{finding.lineno}" if finding.lineno else ""
            typer.echo(f"  [{finding.severity}] {finding.code}{loc}: {finding.message}", err=True)
        if out is not None:
            typer.echo(f"wrote vetting report to {out}")
    # Fail closed: a rejected bundle is a non-zero exit so scripts and the (later) plan gate cannot admit
    # it by accident.
    if report.verdict == "rejected":
        raise typer.Exit(2)


@app.command("model-inspect")
def model_inspect(
    path: Path = typer.Argument(..., help="Local model snapshot directory (offline inspection)."),
    model_id: Optional[str] = typer.Option(
        None, "--model-id", help="Stable descriptor id. Default: snapshot directory name."
    ),
    tokenizer: Optional[Path] = typer.Option(
        None, "--tokenizer", help="Optional local tokenizer snapshot directory."
    ),
    tokenizer_id: Optional[str] = typer.Option(
        None, "--tokenizer-id", help="Tokenizer descriptor id. Default: <model-id>-tokenizer."
    ),
    repository: Optional[str] = typer.Option(
        None, "--repository", help="Repository identity, for example Qwen/Qwen2.5-7B."
    ),
    requested_revision: Optional[str] = typer.Option(
        None, "--requested-revision", help="Requested branch, tag, or revision (not proof of pinning)."
    ),
    resolved_commit: Optional[str] = typer.Option(
        None, "--resolved-commit", help="Immutable 7-64 character hexadecimal commit actually inspected."
    ),
    tokenizer_repository: Optional[str] = typer.Option(
        None,
        "--tokenizer-repository",
        help="Tokenizer repository identity when it differs from the model snapshot.",
    ),
    tokenizer_requested_revision: Optional[str] = typer.Option(
        None,
        "--tokenizer-requested-revision",
        help="Tokenizer branch, tag, or requested revision (not proof of pinning).",
    ),
    tokenizer_resolved_commit: Optional[str] = typer.Option(
        None,
        "--tokenizer-resolved-commit",
        help="Immutable tokenizer commit actually inspected.",
    ),
    hash_weights: bool = typer.Option(
        False,
        "--hash-weights",
        help="Stream-hash large weight files. Metadata and code files are always hashed.",
    ),
    parameter_accounting: bool = typer.Option(
        False,
        "--parameter-accounting",
        help="Also produce a hash-sealed static parameter-evidence report.",
    ),
    out_dir: Optional[Path] = typer.Option(
        None, "--out", help="Atomically write descriptor JSON files to this directory."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the complete inspection bundle as JSON."),
):
    """Statically inspect a local model and optional tokenizer without network access or model code.

    The command never imports torch/transformers, never follows links, and never authorizes
    trust_remote_code. Compatibility is metadata evidence, not proof the model loads or trains.
    """
    from corpus_studio.platform.model_inspector import (
        ModelInspectionError,
        inspect_model_bundle,
        write_inspection_bundle,
    )

    resolved_model_id = model_id or path.name
    resolved_tokenizer_id = tokenizer_id or (
        f"{resolved_model_id}-tokenizer" if tokenizer is not None else None
    )
    try:
        bundle = inspect_model_bundle(
            path,
            model_id=resolved_model_id,
            tokenizer_path=tokenizer,
            tokenizer_id=resolved_tokenizer_id,
            repository=repository,
            requested_revision=requested_revision,
            resolved_commit=resolved_commit,
            tokenizer_repository=tokenizer_repository,
            tokenizer_requested_revision=tokenizer_requested_revision,
            tokenizer_resolved_commit=tokenizer_resolved_commit,
            hash_weights=hash_weights,
            parameter_accounting=parameter_accounting,
        )
        written = write_inspection_bundle(bundle, out_dir) if out_dir is not None else []
    except (ModelInspectionError, ValidationError, OSError) as exc:
        typer.echo(
            json.dumps({"error": "MODEL_INSPECTION_FAILED", "message": str(exc)}, indent=2),
            err=True,
        )
        raise typer.Exit(2)

    if json_out:
        payload = bundle.model_dump(mode="json")
        payload["written_files"] = [str(item) for item in written]
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(f"Model: {bundle.model.model_id}")
    typer.echo(f"Source: {bundle.model.source.kind.value}")
    typer.echo(
        "Formats: " + (", ".join(item.value for item in bundle.model.formats) or "unknown")
    )
    typer.echo(f"Metadata: {bundle.model.verification.metadata.value}")
    typer.echo(f"Integrity: {bundle.model.verification.integrity.value}")
    topology = bundle.model.topology
    typer.echo(
        f"Topology: {topology.execution_kind.value} "
        f"({topology.inspection.status}; {topology.inspection.evidence_level})"
    )
    if topology.inspection.status == "detected" and topology.expert_counts is not None:
        counts = topology.expert_counts
        typer.echo(f"MoE family: {topology.inspection.family}")
        typer.echo(f"MoE layers: {counts.moe_layer_count}")
        typer.echo(
            "Expert instances: "
            f"logical={counts.logical_expert_instances}, "
            f"routed={counts.routed_expert_instances}, "
            f"shared={counts.shared_expert_instances}"
        )
        typer.echo(
            "Active expert instances/token: "
            f"total={counts.active_expert_instances_per_token}, "
            f"routed={counts.active_routed_expert_instances_per_token}, "
            f"shared={counts.active_shared_expert_instances_per_token}"
        )
        typer.echo("Resident experts: unknown - runtime measurement required")
        typer.echo("Execution support: not evaluated")
    custom_code = "required" if bundle.model.trust.custom_code_required else "not detected"
    typer.echo(f"Custom code: {custom_code} (trust_remote_code=false)")
    if bundle.tokenizer is not None:
        typer.echo(f"Tokenizer: {bundle.tokenizer.tokenizer_id}")
        typer.echo(f"Tokenizer format: {bundle.tokenizer.format.value}")
    if bundle.compatibility is not None:
        typer.echo(f"Compatibility: {bundle.compatibility.status.value}")
    if bundle.parameter_accounting is not None:
        accounting = bundle.parameter_accounting
        typer.echo(f"Parameter accounting: {accounting.status.value}")
        typer.echo(
            "Parameter evidence: "
            f"{len(accounting.observations)} observations, "
            f"{len(accounting.gaps)} gaps, {len(accounting.conflicts)} conflicts"
        )
    for warning in bundle.warnings:
        typer.echo(f"Warning: {warning}")
    for item in written:
        typer.echo(f"Wrote: {item}")


@app.command("parameter-account")
def parameter_account(
    input_path: Path = typer.Argument(
        ...,
        help="ModelDescriptor or ParameterAccountingReport JSON file.",
    ),
    snapshot: Optional[Path] = typer.Option(
        None,
        "--snapshot",
        help="Optional local model snapshot for bounded safetensors-header evidence.",
    ),
    events: Optional[Path] = typer.Option(
        None,
        "--events",
        help="Optional JSONL RunEvent stream containing typed parameter observations.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help=(
            "Reconciliation profile when --events is supplied: training_runtime, "
            "inference_runtime, checkpoint, or evaluation."
        ),
    ),
    report_id: Optional[str] = typer.Option(
        None,
        "--report-id",
        help="Stable id for a newly produced report.",
    ),
    artifact_ref: Optional[list[str]] = typer.Option(
        None,
        "--artifact-ref",
        help="Checkpoint artifact reference as ID or ID@SHA256 (repeatable).",
    ),
    evaluation_ref: Optional[list[str]] = typer.Option(
        None,
        "--evaluation-ref",
        help="Evaluation reference as ID or ID@SHA256 (repeatable).",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="Atomically write the resulting report JSON to this file.",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit the complete ParameterAccountingReport as JSON.",
    ),
):
    """Produce or reconcile parameter-count evidence without loading model weights."""
    from corpus_studio.platform.common import HashRef, Ref
    from corpus_studio.platform.contracts import ModelDescriptor, ParameterAccountingReport
    from corpus_studio.platform.enums import ParameterAccountingProfile
    from corpus_studio.platform.parameter_accounting import (
        ParameterAccountingError,
        build_model_parameter_accounting,
        load_parameter_events,
        reconcile_parameter_accounting_events,
        verify_parameter_accounting_hash,
        write_parameter_accounting_report,
    )

    def parse_ref(value: str) -> Ref:
        if "@" not in value:
            return Ref(id=value)
        ref_id, digest = value.rsplit("@", 1)
        if (
            not ref_id
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ParameterAccountingError(
                f"invalid pinned reference '{value}'; expected ID@64-char-lowercase-sha256"
            )
        return Ref(id=ref_id, hash=HashRef(algo="sha256", value=digest))

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ParameterAccountingError("input JSON must be an object")
        if "model_id" in payload:
            model = ModelDescriptor.model_validate(payload)
            base_report = build_model_parameter_accounting(
                model,
                snapshot_root=snapshot,
                report_id=None if events is not None else report_id,
            )
        elif "report_id" in payload:
            if snapshot is not None:
                raise ParameterAccountingError(
                    "--snapshot is only valid when the input is a ModelDescriptor"
                )
            if report_id is not None and events is None:
                raise ParameterAccountingError(
                    "--report-id requires new static evidence or --events reconciliation"
                )
            base_report = ParameterAccountingReport.model_validate(payload)
            if not verify_parameter_accounting_hash(base_report):
                raise ParameterAccountingError("input parameter-accounting report hash mismatch")
        else:
            raise ParameterAccountingError(
                "input is neither a ModelDescriptor nor a ParameterAccountingReport"
            )

        result = base_report
        artifact_refs = [parse_ref(value) for value in artifact_ref or []]
        evaluation_refs = [parse_ref(value) for value in evaluation_ref or []]
        if events is not None:
            resolved_profile = ParameterAccountingProfile(
                profile or ParameterAccountingProfile.training_runtime.value
            )
            result = reconcile_parameter_accounting_events(
                base_report,
                load_parameter_events(events),
                profile=resolved_profile,
                report_id=report_id,
                artifact_refs=artifact_refs,
                evaluation_refs=evaluation_refs,
            )
        elif profile is not None:
            raise ParameterAccountingError("--profile requires --events")
        elif artifact_refs or evaluation_refs:
            raise ParameterAccountingError(
                "--artifact-ref and --evaluation-ref require --events"
            )

        written = write_parameter_accounting_report(result, out) if out is not None else None
    except (
        ParameterAccountingError,
        ValidationError,
        OSError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        typer.echo(
            json.dumps({"error": "PARAMETER_ACCOUNTING_FAILED", "message": str(exc)}, indent=2),
            err=True,
        )
        raise typer.Exit(2)

    if json_out:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.echo(f"Parameter accounting: {result.report_id}")
    typer.echo(f"Profile: {result.profile.value}")
    typer.echo(f"Status: {result.status.value}")
    typer.echo(
        f"Evidence: {len(result.observations)} observations, "
        f"{len(result.gaps)} gaps, {len(result.conflicts)} conflicts"
    )
    if written is not None:
        typer.echo(f"Wrote: {written}")


@app.command("training-objectives")
def training_objectives(
    objective_id: Optional[str] = typer.Argument(
        None, help="Optional objective id to show; omit to list the registry."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit full objective contracts as JSON."),
):
    """List or inspect versioned training objectives independently from backend support."""
    from corpus_studio.platform.objectives import builtin_objectives, get_objective

    if objective_id is not None:
        objective = get_objective(objective_id)
        if objective is None:
            typer.echo(f"Unknown training objective: {objective_id}", err=True)
            raise typer.Exit(2)
        if json_out:
            typer.echo(objective.model_dump_json(indent=2))
            return
        typer.echo(f"{objective.objective_id} v{objective.objective_version} - {objective.display_name}")
        typer.echo(f"  kind: {objective.kind.value}")
        typer.echo(f"  execution: {objective.execution_kind.value}")
        typer.echo(f"  hash: {objective.objective_hash}")
        typer.echo(f"  definition: {objective.verification.definition.value}")
        typer.echo(f"  implementation: {objective.verification.implementation.value}")
        return

    objectives = builtin_objectives()
    if json_out:
        typer.echo(json.dumps([item.model_dump(mode="json") for item in objectives], indent=2))
        return
    for objective in objectives:
        typer.echo(
            f"{objective.objective_id}  [{objective.kind.value}]  - {objective.display_name}"
        )


@app.command("training-objective-check")
def training_objective_check(
    objective_id: str = typer.Argument(..., help="Objective id from training-objectives."),
    schema_id: Optional[str] = typer.Option(
        None, "--schema", help="Dataset schema id. Built-in fields are loaded automatically."
    ),
    schema_version: Optional[str] = typer.Option(
        None,
        "--schema-version",
        help="Dataset schema version. Built-in versions are loaded automatically.",
    ),
    fields: Optional[str] = typer.Option(
        None,
        "--fields",
        help="Override/provide declared fields as comma-separated name:type pairs.",
    ),
    model_descriptor: Optional[Path] = typer.Option(
        None, "--model-descriptor", help="ModelDescriptor JSON to check."
    ),
    backend_id: Optional[str] = typer.Option(
        None, "--backend", help="Registered backend manifest id to check."
    ),
    capability_report: Optional[Path] = typer.Option(
        None, "--capability-report", help="CapabilityReport JSON for functional evidence."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the full compatibility report."),
):
    """Check objective dataset, model, and backend evidence without predicting hardware fit."""
    from corpus_studio.platform.backends import get_backend
    from corpus_studio.platform.contracts import CapabilityReport, ModelDescriptor
    from corpus_studio.platform.objectives import (
        check_objective_compatibility,
        get_objective,
    )

    objective = get_objective(objective_id)
    if objective is None:
        typer.echo(f"Unknown training objective: {objective_id}", err=True)
        raise typer.Exit(2)

    declared_fields: dict[str, str] | None = None
    resolved_schema_version = schema_version
    builtin_schema = None
    if schema_id is not None:
        try:
            builtin_schema = load_builtin_schema(schema_id)
        except ValueError:
            pass
        else:
            if resolved_schema_version is None:
                resolved_schema_version = builtin_schema.version

    if fields is not None:
        declared_fields = {}
        try:
            for item in fields.split(","):
                name, field_type = (part.strip() for part in item.split(":", 1))
                if not name or not field_type or name in declared_fields:
                    raise ValueError
                declared_fields[name] = field_type
        except ValueError:
            typer.echo("--fields must be unique comma-separated name:type pairs", err=True)
            raise typer.Exit(2)
    elif builtin_schema is not None:
        declared_fields = {item.name: item.type for item in builtin_schema.fields}

    try:
        model = (
            ModelDescriptor.model_validate_json(model_descriptor.read_text(encoding="utf-8"))
            if model_descriptor is not None
            else None
        )
        report = (
            CapabilityReport.model_validate_json(capability_report.read_text(encoding="utf-8"))
            if capability_report is not None
            else None
        )
    except (OSError, ValidationError) as exc:
        typer.echo(f"Invalid compatibility evidence: {exc}", err=True)
        raise typer.Exit(2)

    selected_backend_id = backend_id or (report.backend_id if report is not None else None)
    backend = get_backend(selected_backend_id) if selected_backend_id is not None else None
    if selected_backend_id is not None and backend is None:
        typer.echo(f"Unknown training backend: {selected_backend_id}", err=True)
        raise typer.Exit(2)

    result = check_objective_compatibility(
        objective,
        dataset_schema_id=schema_id,
        dataset_schema_version=resolved_schema_version,
        dataset_fields=declared_fields,
        model_descriptor=model,
        backend_manifest=backend,
        capability_report=report,
    )
    if json_out:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.echo(f"Objective: {objective.objective_id} v{objective.objective_version}")
    typer.echo(f"Dataset: {result.dataset.status.value}")
    typer.echo(f"Model: {result.model.status.value}")
    typer.echo(f"Backend: {result.backend.status.value}")
    typer.echo(f"Overall: {result.overall_status.value}")
    for reason in sorted(result.dataset.reasons + result.model.reasons + result.backend.reasons):
        typer.echo(f"Reason: {reason}")


@app.command("env-recipes")
def env_recipes(
    layer: Optional[str] = typer.Option(
        None, "--layer", help="Filter by dependency layer: control_plane | capability | backend_worker."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the full EnvironmentRecipes as JSON."),
):
    """List the built-in environment recipes across the three dependency layers - the always-installable
    control plane, opt-in capability profiles, and isolated per-backend worker environments. A recipe is
    a DECLARATION of what to install; 'verification' says whether it has ever produced a working env."""
    from corpus_studio.platform.enums import DependencyLayer
    from corpus_studio.platform.environments import builtin_recipes, recipes_for_layer

    if layer is not None and layer not in {m.value for m in DependencyLayer}:
        valid = ", ".join(m.value for m in DependencyLayer)
        typer.echo(f"Unknown layer '{layer}'; expected one of: {valid}", err=True)
        raise typer.Exit(2)
    recipes = recipes_for_layer(DependencyLayer(layer)) if layer else builtin_recipes()

    if json_out:
        typer.echo(json.dumps([r.model_dump(mode="json") for r in recipes], indent=2))
        return
    for recipe in recipes:
        deps = ", ".join(d.name for d in recipe.dependency_requirements) or "(none)"
        typer.echo(f"{recipe.recipe_id}  [{recipe.layer.value}]  - {recipe.display_name}")
        typer.echo(f"    verification: {recipe.verification.value}  |  deps: {deps}")


@app.command("env-plan")
def env_plan(
    recipe_id: str = typer.Argument(..., help="Recipe id (see 'env-recipes')."),
    accelerator: Optional[str] = typer.Option(
        None, "--accelerator", help="PyTorch wheel tag override: cu128 | cu126 | cu121 | cu118 | cpu. "
        "Default: detected from the host GPU/CUDA."
    ),
    python_version: Optional[str] = typer.Option(
        None, "--python", help="Required runtime version prefix (e.g. 3.12). Default: selected runtime."
    ),
    env_id: Optional[str] = typer.Option(
        None, "--env-id", help="Managed environment id. Default: the recipe id."
    ),
    runtime: Optional[Path] = typer.Option(
        None, "--runtime", help="Python executable used to create the venv. Default: this interpreter."
    ),
    manager_root: Optional[Path] = typer.Option(
        None, "--manager-root", help="Environment Manager state root. Default: per-user local data."
    ),
    worker_wheel: Optional[Path] = typer.Option(
        None,
        "--worker-wheel",
        help="Exact CorpusStudio wheel required by readiness recipes; its bytes are hash-bound.",
    ),
    required_git_ancestor: Optional[str] = typer.Option(
        None,
        "--required-git-ancestor",
        help="Exact 40-char lowercase-hex reviewed source floor for this lineage (required by "
        "worker-wheel recipes). The worker wheel's embedded floor must equal this exact value.",
    ),
    worker_source_commit: Optional[str] = typer.Option(
        None,
        "--worker-source-commit",
        help="Optional exact 40-char lowercase-hex reviewed worker source commit. When given, the "
        "worker wheel's embedded source_commit must equal this exact value at env-create.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Write the canonical DependencyResolution JSON to this path."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the full DependencyResolution JSON."),
):
    """PREVIEW provisioning a recipe on this host - the exact argv install steps, the CUDA-aware wheel
    index, and rough disk/network cost - WITHOUT installing anything. This is the explicit-confirmation
    surface: nothing is created until a later 'env-create' acts on this plan."""
    try:
        _, resolution = _build_environment_resolution(
            recipe_id,
            env_id=env_id or recipe_id,
            runtime=runtime,
            accelerator=accelerator,
            manager_root=manager_root,
            python_version=python_version,
            worker_wheel=worker_wheel,
            required_git_ancestor=required_git_ancestor,
            worker_source_commit=worker_source_commit,
        )
    except Exception as exc:  # EnvironmentManagerError plus bounded runtime-probe failures
        _environment_cli_error(exc)

    rendered = json.dumps(resolution.model_dump(mode="json"), indent=2) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    if json_out:
        typer.echo(rendered, nl=False)
        raise typer.Exit(0 if resolution.resolvable else 1)

    def _gb(value: Optional[int]) -> str:
        return f"{value / 1_000_000_000:.2f} GB" if value is not None else "?"

    lines = [
        f"Install plan: {resolution.recipe_ref.id}",
        f"  host: {resolution.os.value}  |  accelerator: {resolution.accelerator_tag}  |  "
        f"python {resolution.python_version}",
        f"  environment: {resolution.environment_ref.id if resolution.environment_ref else '?'}",
        f"  root: {resolution.environment_root or '?'}",
        f"  runtime: {resolution.runtime.executable if resolution.runtime else '?'}",
        f"  resolution hash: {resolution.resolution_hash or '?'}",
        f"  resolvable: {resolution.resolvable}",
        f"  estimated download: {_gb(resolution.estimated_download_bytes)}  |  "
        f"on disk: {_gb(resolution.estimated_disk_bytes)}",
        f"  network indexes: {', '.join(resolution.resolved_index_urls) or '(none)'}",
    ]
    if resolution.worker_artifact is not None:
        lines.append(
            "  worker artifact: "
            f"{resolution.worker_artifact.filename} "
            f"({resolution.worker_artifact.content_hash.value})"
        )
    if resolution.required_git_ancestor is not None:
        lines.append(
            f"  required source floor (reviewed): {resolution.required_git_ancestor}"
        )
    if resolution.worker_source_commit is not None:
        lines.append(
            f"  reviewed worker source commit: {resolution.worker_source_commit}"
        )
    if out is not None:
        lines.append(f"  plan file: {out}")
    for reason in resolution.blocking_reasons:
        lines.append(f"  BLOCKED: {reason}")
    for warning in resolution.warnings:
        lines.append(f"  warning: {warning}")
    lines.append("  steps:")
    for step in resolution.install_steps:
        lines.append(
            f"    [{step.phase}] timeout={step.timeout_seconds}s network={step.network_required}"
        )
        lines.append(f"      cwd: {step.working_directory or '?'}")
        lines.append(f"      env: {json.dumps(step.environment, sort_keys=True)}")
        lines.append(f"      argv: {json.dumps(step.argv)}")
    typer.echo("\n".join(lines))
    if not resolution.resolvable:
        raise typer.Exit(1)


def _build_environment_resolution(
    recipe_id: str,
    *,
    env_id: str,
    runtime: Optional[Path],
    accelerator: Optional[str],
    manager_root: Optional[Path],
    python_version: Optional[str] = None,
    worker_wheel: Optional[Path] = None,
    required_git_ancestor: Optional[str] = None,
    worker_source_commit: Optional[str] = None,
):
    """Build the same concrete, sealed plan for env-plan/create/recreate."""
    from corpus_studio.platform.environment_manager import EnvironmentManager
    from corpus_studio.platform.environments import get_recipe, resolution_digest, select_accelerator_tag

    recipe = get_recipe(recipe_id)
    if recipe is None:
        raise ValueError(f"Unknown recipe '{recipe_id}' (see 'env-recipes').")
    tag = accelerator
    # host compute capability (major, minor) - known only when we auto-profile the host below
    host_cc_major: Optional[int] = None
    host_cc_minor: Optional[int] = None
    if tag is None:
        with contextlib.redirect_stdout(sys.stderr):
            from corpus_studio.platform.profiler import build_environment_profile

            profile = build_environment_profile()
        gpu = profile.gpus[0] if profile.gpus else None
        host_cc_major = gpu.compute_capability_major if gpu else None
        if gpu and gpu.compute_capability and "." in gpu.compute_capability:
            try:
                host_cc_minor = int(gpu.compute_capability.split(".")[1])
            except (ValueError, IndexError):
                host_cc_minor = None
        tag = select_accelerator_tag(
            cuda_runtime_version=profile.accelerator_runtime.cuda_runtime_version
            if profile.accelerator_runtime
            else None,
            compute_capability_major=gpu.compute_capability_major if gpu else None,
            has_gpu=gpu is not None,
        )
    manager = EnvironmentManager(manager_root)
    resolution = manager.preview(
        recipe_id,
        env_id=env_id,
        runtime_executable=runtime or Path(sys.executable),
        accelerator_tag=tag,
        host_compute_capability_major=host_cc_major,
        host_compute_capability_minor=host_cc_minor,
        worker_wheel=worker_wheel,
        required_git_ancestor=required_git_ancestor,
        worker_source_commit=worker_source_commit,
    )
    if python_version and not resolution.python_version.startswith(python_version):
        blocked = resolution.model_copy(
            update={
                "resolvable": False,
                "blocking_reasons": resolution.blocking_reasons
                + [
                    f"selected runtime Python {resolution.python_version} does not match "
                    f"--python {python_version}"
                ],
                "resolution_hash": None,
            }
        )
        resolution = blocked.model_copy(
            update={"resolution_hash": resolution_digest(blocked)}
        )
    return manager, resolution


def _environment_cli_error(exc: Exception) -> None:
    from corpus_studio.platform.environment_manager import EnvironmentManagerError

    if isinstance(exc, EnvironmentManagerError):
        typer.echo(exc.failure.model_dump_json(indent=2), err=True)
    else:
        typer.echo(str(exc), err=True)
    raise typer.Exit(2)


@app.command("env-runtimes")
def env_runtimes(
    recipe_id: str = typer.Option(
        "backend-corpus-studio", "--recipe", help="Recipe used for compatibility checks."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit PythonRuntime records as JSON."),
):
    """List compatible and incompatible Python runtimes without creating anything."""
    from corpus_studio.platform.environment_manager import discover_python_runtimes
    from corpus_studio.platform.environments import get_recipe

    recipe = get_recipe(recipe_id)
    if recipe is None:
        typer.echo(f"Unknown recipe '{recipe_id}' (see 'env-recipes').", err=True)
        raise typer.Exit(2)
    runtimes = discover_python_runtimes(python_requires=recipe.python_requires)
    if json_out:
        typer.echo(json.dumps([item.model_dump(mode="json") for item in runtimes], indent=2))
        return
    if not runtimes:
        typer.echo("No working Python runtimes were discovered.")
        raise typer.Exit(1)
    for runtime_record in runtimes:
        verdict = "compatible" if runtime_record.compatible else "incompatible"
        venv = "venv=yes" if runtime_record.venv_available else "venv=no"
        typer.echo(
            f"{runtime_record.runtime_id}  {verdict}  Python {runtime_record.version}  "
            f"{runtime_record.architecture}  {venv}"
        )
        typer.echo(f"    {runtime_record.executable}")
        for reason in runtime_record.incompatibility_reasons:
            typer.echo(f"    BLOCKED: {reason}")


def _creation_payload(result: Any) -> dict[str, Any]:
    return {
        "descriptor": result.descriptor.model_dump(mode="json"),
        "lock": result.lock.model_dump(mode="json") if result.lock is not None else None,
        "health": result.health.model_dump(mode="json"),
        "installation": result.installation.model_dump(mode="json"),
    }


@app.command("env-create")
def env_create(
    recipe_id: str = typer.Argument("backend-corpus-studio", help="Managed worker recipe id."),
    env_id: Optional[str] = typer.Option(None, "--env-id", help="Environment id. Default: recipe id."),
    runtime: Optional[Path] = typer.Option(None, "--runtime", help="Base Python executable."),
    accelerator: Optional[str] = typer.Option(None, "--accelerator", help="Wheel tag override."),
    manager_root: Optional[Path] = typer.Option(None, "--manager-root", help="Manager state root."),
    worker_wheel: Optional[Path] = typer.Option(
        None, "--worker-wheel", help="Exact worker wheel used when the reviewed plan was generated."
    ),
    required_git_ancestor: Optional[str] = typer.Option(
        None,
        "--required-git-ancestor",
        help="Exact reviewed source floor used when the plan was generated (must reproduce --confirm).",
    ),
    worker_source_commit: Optional[str] = typer.Option(
        None,
        "--worker-source-commit",
        help="Optional reviewed worker source commit used when the plan was generated (must reproduce "
        "--confirm).",
    ),
    confirmed_hash: str = typer.Option(
        ..., "--confirm", help="Exact resolution hash printed by env-plan."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit lifecycle records as JSON."),
):
    """Create a managed-worker environment after exact plan-hash confirmation."""
    try:
        manager, resolution = _build_environment_resolution(
            recipe_id,
            env_id=env_id or recipe_id,
            runtime=runtime,
            accelerator=accelerator,
            manager_root=manager_root,
            worker_wheel=worker_wheel,
            required_git_ancestor=required_git_ancestor,
            worker_source_commit=worker_source_commit,
        )
        result = manager.create(
            resolution, confirmed_resolution_hash=confirmed_hash
        )
    except Exception as exc:
        _environment_cli_error(exc)
    if json_out:
        typer.echo(json.dumps(_creation_payload(result), indent=2))
        if result.lock is None:
            raise typer.Exit(1)
        return
    typer.echo(f"Environment: {result.descriptor.env_id}")
    typer.echo(f"State: {result.descriptor.state.value}")
    typer.echo(
        f"Lock: {result.lock.lock_id} ({result.lock.lock_hash})"
        if result.lock is not None
        else "Lock: (not sealed - required probes did not pass)"
    )
    typer.echo(f"Installation journal: {result.installation.installation_id}")
    if result.lock is None:
        raise typer.Exit(1)


@app.command("env-status")
def env_status(
    env_id: Optional[str] = typer.Argument(None, help="Environment id; omit to list all."),
    manager_root: Optional[Path] = typer.Option(None, "--manager-root", help="Manager state root."),
    refresh: bool = typer.Option(False, "--refresh", help="Run live lock/import/functional probes."),
    json_out: bool = typer.Option(False, "--json", help="Emit records as JSON."),
):
    """Show durable environment status; --refresh performs live health and drift checks."""
    from corpus_studio.platform.environment_manager import EnvironmentManager

    manager = EnvironmentManager(manager_root)
    try:
        if env_id is None:
            descriptors = manager.list_descriptors()
            if json_out:
                typer.echo(json.dumps([item.model_dump(mode="json") for item in descriptors], indent=2))
                return
            if not descriptors:
                typer.echo("No CorpusStudio-managed environments.")
                return
            for descriptor in descriptors:
                typer.echo(
                    f"{descriptor.env_id}  {descriptor.state.value}  {descriptor.root_path}"
                )
            return
        with manager.environment_lease(env_id, operation="environment status"):
            descriptor = manager.load_descriptor(env_id)
            health = manager.health(env_id) if refresh else None
            if health is None:
                try:
                    health = manager.load_health(env_id)
                except Exception:
                    health = None
    except Exception as exc:
        _environment_cli_error(exc)
    payload = {
        "descriptor": descriptor.model_dump(mode="json"),
        "health": health.model_dump(mode="json") if health is not None else None,
    }
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(f"Environment: {descriptor.env_id}")
    typer.echo(f"State: {(health.state if health is not None else descriptor.state).value}")
    typer.echo(f"Root: {descriptor.root_path}")
    typer.echo(f"Lock: {descriptor.lock_ref.id if descriptor.lock_ref else '(none)'}")
    if health is not None:
        typer.echo(f"Drift detected: {health.drift_detected}")


@app.command("env-probe")
def env_probe(
    env_id: str = typer.Argument(..., help="Managed environment id."),
    manager_root: Optional[Path] = typer.Option(None, "--manager-root", help="Manager state root."),
    json_out: bool = typer.Option(False, "--json", help="Emit EnvironmentHealthReport JSON."),
):
    """Run live import, dependency, functional, hardware, and drift checks."""
    from corpus_studio.platform.environment_manager import EnvironmentManager

    try:
        report = EnvironmentManager(manager_root).health(env_id)
    except Exception as exc:
        _environment_cli_error(exc)
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    typer.echo(f"Environment: {env_id}")
    typer.echo(f"State: {report.state.value}")
    typer.echo(f"Drift detected: {report.drift_detected}")
    for result in report.probe_results:
        typer.echo(f"  {result.probe}: {result.outcome.value}")


@app.command("env-lock")
def env_lock(
    env_id: str = typer.Argument(..., help="Managed environment id."),
    manager_root: Optional[Path] = typer.Option(None, "--manager-root", help="Manager state root."),
):
    """Print the exact sealed EnvironmentLock for a managed environment."""
    from corpus_studio.platform.environment_manager import EnvironmentManager

    try:
        lock = EnvironmentManager(manager_root).load_lock(env_id)
    except Exception as exc:
        _environment_cli_error(exc)
    typer.echo(lock.model_dump_json(indent=2))


@app.command("env-remove")
def env_remove(
    env_id: str = typer.Argument(..., help="Managed environment id."),
    confirmed_env_id: str = typer.Option(
        ..., "--confirm", help="Repeat the exact environment id to authorize deletion."
    ),
    manager_root: Optional[Path] = typer.Option(None, "--manager-root", help="Manager state root."),
):
    """Remove only a path carrying this manager's ownership marker; retain audit records."""
    from corpus_studio.platform.environment_manager import EnvironmentManager

    try:
        descriptor = EnvironmentManager(manager_root).remove(
            env_id, confirmed_env_id=confirmed_env_id
        )
    except Exception as exc:
        _environment_cli_error(exc)
    typer.echo(f"Environment {descriptor.env_id}: {descriptor.state.value}")


@app.command("env-recreate")
def env_recreate(
    recipe_id: str = typer.Argument("backend-corpus-studio", help="Managed worker recipe id."),
    env_id: Optional[str] = typer.Option(None, "--env-id", help="Environment id. Default: recipe id."),
    runtime: Optional[Path] = typer.Option(None, "--runtime", help="Base Python executable."),
    accelerator: Optional[str] = typer.Option(None, "--accelerator", help="Wheel tag override."),
    manager_root: Optional[Path] = typer.Option(None, "--manager-root", help="Manager state root."),
    worker_wheel: Optional[Path] = typer.Option(
        None, "--worker-wheel", help="Exact worker wheel used when the reviewed plan was generated."
    ),
    required_git_ancestor: Optional[str] = typer.Option(
        None,
        "--required-git-ancestor",
        help="Exact reviewed source floor used when the plan was generated (must reproduce --confirm).",
    ),
    worker_source_commit: Optional[str] = typer.Option(
        None,
        "--worker-source-commit",
        help="Optional reviewed worker source commit used when the plan was generated (must reproduce "
        "--confirm).",
    ),
    confirmed_hash: str = typer.Option(..., "--confirm", help="Exact new env-plan resolution hash."),
    confirmed_remove_env_id: str = typer.Option(
        ..., "--confirm-remove", help="Exact existing environment id to remove first."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit lifecycle records as JSON."),
):
    """Recover an unsealed failed environment; sealed replacements require a new ID."""
    target_env_id = env_id or recipe_id
    try:
        manager, resolution = _build_environment_resolution(
            recipe_id,
            env_id=target_env_id,
            runtime=runtime,
            accelerator=accelerator,
            manager_root=manager_root,
            worker_wheel=worker_wheel,
            required_git_ancestor=required_git_ancestor,
            worker_source_commit=worker_source_commit,
        )
        result = manager.recreate(
            resolution,
            confirmed_resolution_hash=confirmed_hash,
            confirmed_remove_env_id=confirmed_remove_env_id,
        )
    except Exception as exc:
        _environment_cli_error(exc)
    if json_out:
        typer.echo(json.dumps(_creation_payload(result), indent=2))
        if result.lock is None:
            raise typer.Exit(1)
        return
    typer.echo(f"Environment {result.descriptor.env_id}: {result.descriptor.state.value}")
    typer.echo(
        f"Lock: {result.lock.lock_id} ({result.lock.lock_hash})"
        if result.lock is not None
        else "Lock: (not sealed - required probes did not pass)"
    )
    if result.lock is None:
        raise typer.Exit(1)


@app.command()
def validate(path: Path, schema: str):
    """Validate a JSONL file against a built-in schema."""
    result = validate_jsonl_file(path, schema)
    typer.echo(result.model_dump_json(indent=2))
    if not result.valid:
        raise typer.Exit(code=1)


@app.command("new-project")
def new_project(project_id: str, name: str, schema: str, root: Optional[Path] = None):
    """Create a local dataset project folder."""
    try:
        load_builtin_schema(schema)
    except (ValueError, ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    project_root = root or _repo_relative_path("CORPUS_STUDIO_DATA_DIR", Path("data") / "projects")
    try:
        project = DatasetProject(id=project_id, name=name, schema_id=schema)
        path = create_project(project_root, project)
    except FileExistsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except (ValueError, ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if _index_enabled():
        try:
            index_single_project(project_root, path)
        except (sqlite3.Error, OSError):
            pass  # the index is an optional cache; never fail project creation

    typer.echo(str(path))


@app.command("project-list")
def project_list(
    root: Optional[Path] = typer.Option(
        None, "--root", help="Projects root. Defaults to the data dir."
    ),
    schema: Optional[str] = typer.Option(None, "--schema", help="Filter by schema id."),
    name_contains: Optional[str] = typer.Option(
        None, "--name-contains", help="Filter by a case-insensitive name substring."
    ),
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Rebuild the index from disk before listing."
    ),
    index_path: Optional[Path] = typer.Option(
        None, "--index-path", help="Override the SQLite index path."
    ),
    rollup: bool = typer.Option(
        False,
        "--rollup",
        help="Add each project's debt grade (reads every project's examples.jsonl in one pass, so a "
        "dashboard needs one call instead of N per-project dataset-debt calls).",
    ),
):
    """List local dataset projects using the optional SQLite index.

    The index is built from project.json files on first use and rebuilt on
    demand; the JSON/JSONL files remain the source of truth. Each entry already
    carries example_count; --rollup adds a per-project debt grade.
    """
    projects_root = root or _repo_relative_path(
        "CORPUS_STUDIO_DATA_DIR", Path("data") / "projects"
    )
    entries = list_projects_from_root(
        projects_root,
        db_path=index_path,
        schema_id=schema,
        name_contains=name_contains,
        rebuild=rebuild,
    )
    projects_payload: list[dict[str, Any]] = []
    for entry in entries:
        item = entry.model_dump()
        if rollup:
            from corpus_studio.reporting.debt_report import build_debt_report
            from corpus_studio.schemas.project_schemas import SchemaError, resolve_schema

            project_path = projects_root / entry.id
            examples_file = project_path / "examples.jsonl"
            # Roll up against the project's OWN declared schema (project-local first), so the
            # grade knows which quality signals this shape supports. A project whose schema id no
            # longer resolves rolls up unmeasured rather than failing the listing.
            try:
                rollup_schema, _ = resolve_schema(project_path, entry.schema_id)
            except (SchemaError, ValueError):
                rollup_schema = None
            try:
                rows = list(read_jsonl(examples_file))
                debt = build_debt_report(build_basic_quality_report(rows, rollup_schema))
                item["debt_grade"] = debt.grade
                item["has_data"] = debt.has_data
            except (OSError, ValueError):
                # A project whose examples.jsonl is missing/unreadable rolls up as ungraded, never
                # crashing the whole listing; the reason stays visible (has_data False, and a null
                # grade, which is the one no-grade representation a DebtReport uses).
                item["debt_grade"] = None
                item["has_data"] = False
        projects_payload.append(item)
    typer.echo(
        json.dumps(
            {
                "projects_root": str(projects_root),
                "index_path": str(index_path or default_index_path(projects_root)),
                "count": len(entries),
                "rollup": rollup,
                "projects": projects_payload,
            },
            indent=2,
        )
    )


@app.command("project-index-rebuild")
def project_index_rebuild(
    root: Optional[Path] = typer.Option(
        None, "--root", help="Projects root. Defaults to the data dir."
    ),
    index_path: Optional[Path] = typer.Option(
        None, "--index-path", help="Override the SQLite index path."
    ),
):
    """Rebuild the optional SQLite project index from project.json files on disk."""
    projects_root = root or _repo_relative_path(
        "CORPUS_STUDIO_DATA_DIR", Path("data") / "projects"
    )
    resolved_index = index_path or default_index_path(projects_root)
    count = rebuild_index(projects_root, resolved_index)
    typer.echo(
        json.dumps(
            {
                "projects_root": str(projects_root),
                "index_path": str(resolved_index),
                "indexed": count,
            },
            indent=2,
        )
    )


def _resolve_project_dir(projects_root: Path, project_id: str) -> Path:
    """Validate ``project_id`` as a slug and resolve it to <root>/<id>, refusing (raising typer.Exit)
    if it is not a slug, is a symlink, or is not an actual project (no project.json). The slug rule is
    the creator's exact pattern, so the path is always contained in ``projects_root`` - no traversal;
    a symlink is refused so a destructive op never follows a link out of the projects root."""
    from corpus_studio.storage.project import _PROJECT_ID_PATTERN

    if not _PROJECT_ID_PATTERN.fullmatch(project_id or ""):
        typer.echo(
            f"Invalid project id '{project_id}': lowercase letters/digits then _-/ only.", err=True
        )
        raise typer.Exit(code=1)
    project_dir = projects_root / project_id
    if project_dir.is_symlink():
        typer.echo(
            f"Refusing '{project_id}': it is a symlink, not a real project directory.", err=True
        )
        raise typer.Exit(code=1)
    if not project_dir.is_dir() or not (project_dir / "project.json").exists():
        typer.echo(
            f"No project '{project_id}' under {projects_root} (no project.json there).", err=True
        )
        raise typer.Exit(code=1)
    return project_dir


def _reindex_after_lifecycle(projects_root: Path, index_path: Optional[Path]) -> None:
    """Keep the project index truthful after a delete/rename. Rebuilds from disk ONLY if an index
    already exists - so it can never hold a stale/partial view, and it never fabricates a one-entry
    index that would make project-list hide the other on-disk projects. If no index exists, do nothing
    (project-list rebuilds from disk on demand). The index is a cache; never fail the op on it."""
    resolved_index = index_path or default_index_path(projects_root)
    if not resolved_index.exists():
        return
    try:
        rebuild_index(projects_root, resolved_index)
    except (sqlite3.Error, OSError):
        pass


@app.command("project-delete")
def project_delete(
    project_id: str,
    root: Optional[Path] = typer.Option(
        None, "--root", help="Projects root. Defaults to the data dir."
    ),
    yes: bool = typer.Option(
        False, "--yes", help="Confirm deletion; required because it permanently removes the project."
    ),
    index_path: Optional[Path] = typer.Option(
        None, "--index-path", help="Override the SQLite index path."
    ),
):
    """Delete a local dataset project - its folder and all its data. IRREVERSIBLE.

    Refuses unless the target is an actual project (has project.json) and --yes is given. The id must
    be a valid slug, so deletion is contained to <root>/<id> and can never traverse out.
    """
    import shutil

    projects_root = root or _repo_relative_path("CORPUS_STUDIO_DATA_DIR", Path("data") / "projects")
    project_dir = _resolve_project_dir(projects_root, project_id)
    if not yes:
        typer.echo(
            f"Refusing to delete '{project_id}' without --yes; this permanently removes "
            f"{project_dir} and all its data.",
            err=True,
        )
        raise typer.Exit(code=1)

    shutil.rmtree(project_dir)
    _reindex_after_lifecycle(projects_root, index_path)
    typer.echo(json.dumps({"deleted": project_id, "path": str(project_dir)}, indent=2))


@app.command("project-rename")
def project_rename(
    project_id: str,
    new_id: Optional[str] = typer.Option(
        None, "--to", help="New project id (renames the folder); must be an unused slug."
    ),
    new_name: Optional[str] = typer.Option(None, "--name", help="New human display name."),
    root: Optional[Path] = typer.Option(
        None, "--root", help="Projects root. Defaults to the data dir."
    ),
    index_path: Optional[Path] = typer.Option(
        None, "--index-path", help="Override the SQLite index path."
    ),
):
    """Rename a project's id (its folder) and/or its display name.

    Refuses if neither --to nor --name is given, if the source is not a project, or if --to names an
    id that already exists. project.json (id/name/updated_at) is updated; an EXISTING project index is
    then rebuilt from disk so it stays truthful (a missing index is left for project-list to rebuild).
    """
    from datetime import datetime, timezone

    from corpus_studio.storage.project import _PROJECT_ID_PATTERN

    projects_root = root or _repo_relative_path("CORPUS_STUDIO_DATA_DIR", Path("data") / "projects")
    if new_id is None and new_name is None:
        typer.echo("Nothing to rename: provide --to <new_id> and/or --name <new_name>.", err=True)
        raise typer.Exit(code=1)
    project_dir = _resolve_project_dir(projects_root, project_id)

    final_id = project_id
    target_dir = project_dir
    if new_id is not None and new_id != project_id:
        if not _PROJECT_ID_PATTERN.fullmatch(new_id):
            typer.echo(f"Invalid new project id '{new_id}'.", err=True)
            raise typer.Exit(code=1)
        target_dir = projects_root / new_id
        if target_dir.exists():
            typer.echo(f"A project '{new_id}' already exists at {target_dir}.", err=True)
            raise typer.Exit(code=1)
        final_id = new_id

    try:
        project = DatasetProject.model_validate_json(
            (project_dir / "project.json").read_text(encoding="utf-8")
        )
    except (OSError, ValidationError, ValueError) as exc:
        typer.echo(f"Cannot read project.json: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    updated = project.model_copy(
        update={
            "id": final_id,
            "name": new_name if new_name is not None else project.name,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    # Move the folder first (atomic same-filesystem rename), then write the updated project.json in
    # its final location, so id and folder name never disagree in the success path.
    if target_dir != project_dir:
        os.rename(project_dir, target_dir)
    (target_dir / "project.json").write_text(updated.model_dump_json(indent=2), encoding="utf-8")

    _reindex_after_lifecycle(projects_root, index_path)
    typer.echo(
        json.dumps(
            {"renamed": project_id, "id": final_id, "name": updated.name, "path": str(target_dir)},
            indent=2,
        )
    )


def _resolve_report_schema(
    schema_id: Optional[str],
    project_dir: Optional[Path],
) -> Optional[DatasetSchema]:
    """Resolve the schema the quality/debt reports assess applicability against, or None.

    None means the applicability is UNMEASURED, not that every signal applies: whether a string
    field holds prose or an identifier is something a schema declares and the values cannot tell
    us, so the reports say so rather than guessing. Exits 1 on an unresolved id.
    """
    if schema_id is None:
        return None
    from corpus_studio.schemas.project_schemas import SchemaError, resolve_schema

    try:
        resolved, _ = resolve_schema(project_dir, schema_id)
    except (SchemaError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    return resolved


@app.command()
def quality(
    path: Path,
    schema: Optional[str] = typer.Option(
        None,
        "--schema",
        help="Schema id to assess signal applicability against (project-local first, then "
        "builtin). Without it the applicability is reported unmeasured.",
    ),
    project_dir: Optional[Path] = typer.Option(
        None, "--project-dir", help="Resolve --schema project-local first."
    ),
):
    """Build a basic quality report for a JSONL file.

    The signals are TEXT signals (duplicates, low-information, templating, token length). With
    --schema the report says which of them this data SHAPE supports: a signal that could not run
    is listed under applicability.not_applicable_signals and is NOT computed, so its zero can
    never be read as a pass. Without --schema the applicability is reported unmeasured.
    """
    try:
        rows = list(read_jsonl(path))
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    report = build_basic_quality_report(rows, _resolve_report_schema(schema, project_dir))
    typer.echo(report.model_dump_json(indent=2))


@app.command("dataset-debt")
def dataset_debt(
    path: Path,
    schema: Optional[str] = typer.Option(
        None,
        "--schema",
        help="Schema id to assess signal applicability against (project-local first, then "
        "builtin). The grade is withheld when this shape does not support the text signals.",
    ),
    project_dir: Optional[Path] = typer.Option(
        None, "--project-dir", help="Resolve --schema project-local first."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the DebtReport as JSON."),
):
    """Summarize a dataset's outstanding quality debt as a prioritized, graded ledger.

    Reuses the quality report (no new detection): it normalizes each signal by
    dataset size, ranks the debts, and grades the dataset so you know what to fix
    first. Secrets/PII are graded by presence, never by rate.

    With --schema the grade is WITHHELD (grade null, grade_reason saying why) when the dataset's
    shape does not support the text signals the grade rests on - an object-detection corpus of
    normalized boxes gets no letter rather than an A that would read as clean. The signals that
    ran no check are named in not_assessed.
    """

    from corpus_studio.reporting.debt_report import build_debt_report, render_debt_report_markdown

    try:
        rows = list(read_jsonl(path))
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    report = build_debt_report(
        build_basic_quality_report(rows, _resolve_report_schema(schema, project_dir))
    )
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(render_debt_report_markdown(report))


@app.command("import-preview")
def import_preview(path: Path, schema: str):
    """Preview a JSONL import and report accepted/rejected rows.

    This is a path-based preview: it validates against the BUILTIN schema named by <schema>. It is
    not project-aware, so a project's derived (project-local) schema does NOT apply here - the
    authoritative gate is the commit (import-commit / examples-append), which validates against the
    project's own schema. Preview against a derived schema is a planned follow-up.
    """
    try:
        load_builtin_schema(schema)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    report = preview_jsonl_import(path, schema)
    typer.echo(report.model_dump_json(indent=2))


@app.command("run-provenance")
def run_provenance(project_dir: Path, config_path: Path):
    """Build a training run's reproducibility manifest: the dataset fingerprint +
    row count, the config SHA-256, and the engine version / platform. Best-effort -
    a missing dataset/config leaves that field null rather than failing."""
    from corpus_studio.training.provenance import build_run_provenance

    provenance = build_run_provenance(project_dir, config_path)
    typer.echo(provenance.model_dump_json(indent=2))


@app.command("import-convert")
def import_convert(path: Path, output_path: Path):
    """Convert a CSV/TSV/Parquet file to a JSONL staging file for import.

    Routed by extension: ``.parquet`` uses the typed columnar reader (values keep
    their type); ``.csv``/``.tsv``/other use the tabular reader (the header defines
    the keys; every cell is text). Either way this only reshapes the source ->
    JSONL - schema validation is the import-preview's job, so a value that violates
    the target schema quarantines the same as any JSONL/Hugging Face import.
    Parquet needs the optional ``[parquet]`` extra (a clear message if it's missing).
    """
    from corpus_studio.parquet_support import ParquetSupportError
    from corpus_studio.storage.examples_writer import targets_examples_dataset

    # Single-writer invariant (#873): import-convert writes a staging file at an arbitrary
    # output path, so it must never target a project's examples.jsonl, whatever spelling or
    # link the path uses. Only the sanctioned writers (examples-append, import-commit, ...)
    # change examples.jsonl, under the writer lock, with validation and an undo version.
    if targets_examples_dataset(output_path):
        typer.echo(
            "Refusing to write examples.jsonl: import-convert writes a staging file, not the "
            "project's dataset. Choose a different output path (commit accepted rows with "
            "import-commit or examples-append).",
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        if path.suffix.lower() == ".parquet":
            from corpus_studio.importers.parquet_importer import convert_parquet_to_jsonl

            parquet_result = convert_parquet_to_jsonl(path, output_path)
            columns = parquet_result.columns
            rows_converted = parquet_result.rows_converted
            resolved_output = parquet_result.output_path
        else:
            result = convert_tabular_to_jsonl(path, output_path)
            columns = result.columns
            rows_converted = result.rows_converted
            resolved_output = result.output_path
    except ParquetSupportError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError, UnicodeError) as exc:
        typer.echo(f"Could not convert '{path}': {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "output_path": resolved_output,
                "rows_converted": rows_converted,
                "columns": columns,
            },
            indent=2,
        )
    )


@app.command("examples-append")
def examples_append(
    project_dir: Path,
    from_file: Path = typer.Option(
        ..., "--from", help="JSONL file whose rows to append to the project's examples.jsonl."
    ),
    schema: Optional[str] = typer.Option(
        None, "--schema", help="Schema id to validate against (default: the project's schema_id)."
    ),
    skip_invalid: bool = typer.Option(
        False,
        "--skip-invalid",
        help="Skip rows that fail schema validation (each reported) instead of refusing the whole append.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Append validated rows to a project's examples.jsonl - the sanctioned single writer.

    Rows are validated against the project schema (or --schema). By default an
    invalid row refuses the whole append (nothing written) and every failure is
    reported - no silent truncation; with --skip-invalid, invalid rows are skipped
    (and reported) and only the valid rows are appended. The write is atomic (a
    reader never sees a partial file) and single-writer (an advisory lock).
    """

    from corpus_studio.storage.examples_writer import (
        ExamplesDecodeError,
        ExamplesLockedError,
        append_examples,
        examples_path,
    )
    from corpus_studio.validators.basic_validator import validate_jsonl_row_against

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)

    # Validate against the project's OWN schema: a project-local (derived) schema shadows the builtin
    # of that id, so the sanctioned single writer enforces what the project actually declared.
    try:
        schema_id, resolved_schema, schema_source = _resolve_project_schema(project_dir, schema)
    except _ExamplesMutationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    try:
        rows = list(read_jsonl(from_file))
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    valid_rows: list[Any] = []
    invalid: list[dict[str, Any]] = []
    for number, row in enumerate(rows, start=1):
        issues = validate_jsonl_row_against(row, resolved_schema, number)
        if issues:
            invalid.append({"row_number": number, "issues": [issue.message for issue in issues]})
        else:
            valid_rows.append(row)

    if invalid and not skip_invalid:
        typer.echo(
            f"Refusing to append: {len(invalid)} of {len(rows)} row(s) fail the '{schema_id}' "
            "schema (nothing written). Fix them, or pass --skip-invalid to append the valid rows.",
            err=True,
        )
        for entry in invalid[:20]:
            typer.echo(f"  row {entry['row_number']}: {'; '.join(entry['issues'])}", err=True)
        raise typer.Exit(code=1)

    try:
        appended = append_examples(project_dir, valid_rows) if valid_rows else 0
    except (ExamplesDecodeError, ExamplesLockedError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    result = {
        "examples_path": str(examples_path(project_dir)),
        "appended": appended,
        "skipped_invalid": len(invalid),
        # Every skipped row, uncapped (the stderr note below stops at 20). row_number counts
        # non-blank lines from 1, because read_jsonl skips blank ones.
        "skipped": invalid,
        "schema_id": schema_id,
        "schema_source": schema_source,
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        message = f"Appended {appended} row(s) to {result['examples_path']}"
        if invalid:
            message += f" (skipped {len(invalid)} invalid)"
        if schema_source == "project":
            message += f"; validated against the project-local schema '{schema_id}'"
        typer.echo(message)
    for entry in invalid[:20]:
        typer.echo(f"  skipped row {entry['row_number']}: {'; '.join(entry['issues'])}", err=True)


@app.command("examples-list")
def examples_list(
    project_dir: Path,
    offset: int = typer.Option(0, "--offset", min=0, help="0-based row index to start the page at."),
    limit: int = typer.Option(50, "--limit", min=1, help="Maximum number of rows to return."),
    as_json: bool = typer.Option(False, "--json", help="Emit the page as JSON."),
):
    """List a project's examples.jsonl rows, paged - the read side of the single writer.

    The thin client must not parse examples.jsonl itself (row identity/canonicalization is engine
    logic); this returns one page of rows plus the file's total row count. Each row carries its
    1-based row_number - its stable address for examples-edit / examples-delete. A line that is not
    valid JSON is surfaced with a parse_error (never silently skipped). Read-only.
    """

    from corpus_studio.storage.examples_writer import (
        ExamplesDecodeError,
        examples_path,
        read_examples_page,
    )

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)

    try:
        total, rows = read_examples_page(project_dir, offset=offset, limit=limit)
    except ExamplesDecodeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    result = {
        "examples_path": str(examples_path(project_dir)),
        "total": total,
        "offset": offset,
        "limit": limit,
        "count": len(rows),
        "rows": rows,
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    if total == 0:
        typer.echo(f"No rows in {result['examples_path']}.")
        return
    typer.echo(f"Showing {len(rows)} row(s) from offset {offset} of {total} total:")
    for entry in rows:
        if "parse_error" in entry:
            typer.echo(f"  {entry['row_number']}: <unparseable: {entry['parse_error']}>")
            continue
        preview = json.dumps(entry["example"], ensure_ascii=False)
        if len(preview) > 160:
            preview = preview[:157] + "..."
        typer.echo(f"  {entry['row_number']}: {preview}")


class _ExamplesMutationError(Exception):
    """A sanctioned examples.jsonl mutation was refused (bad address, unreadable dataset, no safe
    undo, or a locked file). Carries the exact ASCII operator message; the command maps it to exit 1."""


def _resolve_project_schema(project_dir: Path, schema: Optional[str]) -> tuple[str, Any, str]:
    """Resolve ``(schema_id, schema, source)`` for a project-writing command: the id from --schema or
    the project's schema_id, then the ``DatasetSchema`` itself - preferring a PROJECT-LOCAL schema
    over the builtin of that id. This is what lets the sanctioned single writer validate against a
    project's own (possibly derived) schema, not only the builtin. Raises :class:`_ExamplesMutationError`
    if no schema is available or the id is unknown (neither project-local nor builtin)."""
    schema_id = schema
    if schema_id is None:
        project_json = project_dir / "project.json"
        if project_json.exists():
            try:
                schema_id = json.loads(project_json.read_text(encoding="utf-8")).get("schema_id")
            except (OSError, ValueError):
                schema_id = None
    if not isinstance(schema_id, str) or not schema_id:
        raise _ExamplesMutationError(
            "No schema: pass --schema, or run in a project whose project.json has a schema_id."
        )
    from corpus_studio.schemas.project_schemas import SchemaError, resolve_schema

    try:
        resolved, source = resolve_schema(project_dir, schema_id)
    except (SchemaError, ValueError) as exc:
        raise _ExamplesMutationError(str(exc)) from exc
    return schema_id, resolved, source


def _apply_examples_mutation(
    project_dir: Path,
    transform: Callable[[list[str]], list[str]],
    *,
    undo_label: str,
    undo_trigger: str,
) -> tuple[int, Optional[str]]:
    """Apply ``transform(existing_lines) -> new_lines`` to examples.jsonl atomically under the
    single-writer lock, capturing a VERIFIED undo version first. Returns ``(new_row_count, undo_id)``.

    Mirrors dataset-version-restore --in-place safety and runs as ONE lock scope so no concurrent
    writer can interleave between the undo snapshot and the swap. Refuses (writing nothing) if there
    is no dataset, if the current dataset is unreadable, if a restorable undo cannot be captured or
    verified, or if ``transform`` rejects the address (it raises :class:`_ExamplesMutationError`)."""
    from corpus_studio.storage.examples_writer import (
        ExamplesDecodeError,
        ExamplesLockedError,
        examples_path,
        read_existing_lines,
        replace_examples_lines_locked,
        single_writer_lock,
    )
    from corpus_studio.versions.store_lock import VersionStoreLockError
    from corpus_studio.versions.version_registry import create_dataset_version
    from corpus_studio.versions.version_restore import reconstruct_version_lines

    if not examples_path(project_dir).exists():
        raise _ExamplesMutationError(
            "the project has no examples.jsonl yet - nothing to edit or delete."
        )
    try:
        with single_writer_lock(project_dir):
            try:
                existing = read_existing_lines(project_dir)
            except ExamplesDecodeError as exc:
                raise _ExamplesMutationError(str(exc)) from exc
            # Compute the result FIRST so a bad address refuses before any undo/version churn.
            new_lines = transform(existing)
            # Lock order: the writer lock (held) BEFORE the version-store lock taken inside.
            try:
                undo = create_dataset_version(
                    project_dir, label=undo_label, trigger=undo_trigger, store_rows=True
                )
            except VersionStoreLockError as exc:
                raise _ExamplesMutationError(
                    f"could not capture an undo version ({exc}); nothing changed."
                ) from exc
            # A current dataset that yields NO fingerprint is UNREADABLE (a torn line), not empty -
            # refuse rather than mutate it behind a dead undo.
            if undo.content_fingerprint is None:
                raise _ExamplesMutationError(
                    "the current examples.jsonl is unreadable (a malformed row?); no safe undo "
                    "could be captured, nothing changed."
                )
            # A stored-row FLAG is not proof the rows reached disk: prove the undo is actually
            # restorable (reconstruct + fingerprint verify) BEFORE overwriting.
            if undo.row_count > 0:
                if not undo.rows_stored:
                    raise _ExamplesMutationError(
                        "could not store the current dataset as a restorable undo; nothing changed."
                    )
                try:
                    reconstruct_version_lines(project_dir, undo.version_id)
                except (FileNotFoundError, ValueError) as exc:
                    raise _ExamplesMutationError(
                        f"the undo version did not verify ({exc}); nothing changed."
                    ) from exc
            replace_examples_lines_locked(project_dir, new_lines)
            return len(new_lines), undo.version_id
    except ExamplesLockedError as exc:
        raise _ExamplesMutationError(
            f"examples.jsonl is locked by another writer: {exc}"
        ) from exc


@app.command("examples-delete")
def examples_delete(
    project_dir: Path,
    rows: list[int] = typer.Option(
        ..., "--row", help="1-based row number to delete (from examples-list); repeatable."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Delete row(s) from examples.jsonl by 1-based row number - the sanctioned single writer.

    Captures a verified undo version FIRST (mirrors dataset-version-restore --in-place), then writes
    atomically under the single-writer lock. Refuses if any row number is out of range (nothing
    changed) or if a safe undo cannot be captured. Get row numbers from examples-list; the returned
    undo_version_id restores the prior dataset via dataset-version-restore --in-place.
    """
    from corpus_studio.storage.examples_writer import examples_path

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    targets = set(rows)

    def _transform(existing: list[str]) -> list[str]:
        total = len(existing)
        out_of_range = sorted(number for number in targets if number < 1 or number > total)
        if out_of_range:
            raise _ExamplesMutationError(
                f"row number(s) {out_of_range} out of range; the dataset has {total} row(s), "
                "nothing changed."
            )
        return [line for number, line in enumerate(existing, start=1) if number not in targets]

    try:
        remaining, undo_id = _apply_examples_mutation(
            project_dir,
            _transform,
            undo_label=f"undo before deleting {len(targets)} row(s)",
            undo_trigger="delete_undo",
        )
    except _ExamplesMutationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    result = {
        "examples_path": str(examples_path(project_dir)),
        "deleted": len(targets),
        "remaining": remaining,
        "undo_version_id": undo_id,
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(f"Deleted {len(targets)} row(s); {remaining} remain. Undo version: {undo_id}")


@app.command("examples-edit")
def examples_edit(
    project_dir: Path,
    row: int = typer.Option(
        ..., "--row", min=1, help="1-based row number to replace (from examples-list)."
    ),
    to_value: Optional[str] = typer.Option(
        None, "--to", help="Replacement row as an inline JSON object."
    ),
    from_file: Optional[Path] = typer.Option(
        None, "--from", help="File holding the replacement row as one JSON object."
    ),
    schema: Optional[str] = typer.Option(
        None, "--schema", help="Schema id to validate against (default: the project's schema_id)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Replace one row of examples.jsonl (by 1-based row number) with a new, schema-valid row - the
    sanctioned single writer.

    Provide the replacement with --to '<json>' or --from <file>. It is validated against the project
    schema (or --schema); an invalid row is refused. A verified undo version is captured FIRST, then
    the write is atomic under the single-writer lock. Refuses an out-of-range row number or if a safe
    undo cannot be captured - nothing changed.
    """
    from corpus_studio.storage.examples_writer import examples_path
    from corpus_studio.validators.basic_validator import validate_jsonl_row_against

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    if (to_value is None) == (from_file is None):
        typer.echo("Provide exactly one of --to '<json>' or --from <file>.", err=True)
        raise typer.Exit(code=1)

    raw = to_value
    if from_file is not None:
        try:
            raw = from_file.read_text(encoding="utf-8")
        except OSError as exc:
            typer.echo(f"Cannot read --from '{from_file}': {exc}", err=True)
            raise typer.Exit(code=1) from exc
    assert raw is not None
    try:
        new_row = parse_json_value(raw)
    except ValueError as exc:
        typer.echo(f"The replacement row is not valid JSON: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        schema_id, resolved_schema, _schema_source = _resolve_project_schema(project_dir, schema)
    except _ExamplesMutationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    issues = validate_jsonl_row_against(new_row, resolved_schema, row)
    if issues:
        typer.echo(
            f"Refusing to edit: the replacement row fails the '{schema_id}' schema "
            f"({'; '.join(issue.message for issue in issues)}); nothing changed.",
            err=True,
        )
        raise typer.Exit(code=1)

    new_line = json.dumps(new_row, ensure_ascii=False, allow_nan=False)

    def _transform(existing: list[str]) -> list[str]:
        total = len(existing)
        if row > total:
            raise _ExamplesMutationError(
                f"row {row} out of range; the dataset has {total} row(s), nothing changed."
            )
        updated = list(existing)
        updated[row - 1] = new_line
        return updated

    try:
        total_rows, undo_id = _apply_examples_mutation(
            project_dir,
            _transform,
            undo_label=f"undo before editing row {row}",
            undo_trigger="edit_undo",
        )
    except _ExamplesMutationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    result = {
        "examples_path": str(examples_path(project_dir)),
        "edited_row": row,
        "total": total_rows,
        "schema_id": schema_id,
        "undo_version_id": undo_id,
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(f"Edited row {row}; {total_rows} row(s) total. Undo version: {undo_id}")


def _parse_example_lines(lines: list[str]) -> list[dict[str, Any]]:
    """Parse verbatim examples.jsonl lines into row objects for cleaning. Refuses (fail closed) on a
    malformed line or a non-object row rather than silently dropping it - a dataset we cannot fully
    read is a dataset we must not clean. Raises :class:`_ExamplesMutationError`."""
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _ExamplesMutationError(
                f"row {number} is not valid JSON ({exc}); refusing to clean, nothing changed."
            ) from exc
        if not isinstance(row, dict):
            raise _ExamplesMutationError(
                f"row {number} is not a JSON object; refusing to clean, nothing changed."
            )
        rows.append(row)
    return rows


@app.command("examples-clean")
def examples_clean(
    project_dir: Path,
    dedupe: bool = typer.Option(
        False, "--dedupe", help="Remove exact and normalized-duplicate rows (keeps the first)."
    ),
    drop_low_information: bool = typer.Option(
        False,
        "--drop-low-information",
        help="Also drop low-information rows (fewer than the token threshold).",
    ),
    in_place: bool = typer.Option(
        False,
        "--in-place",
        help="Apply the clean to examples.jsonl (captures an undo version first). Default is a "
        "read-only preview of what would be removed.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the clean result as JSON."),
):
    """Dedupe / drop low-information rows from examples.jsonl - the sanctioned single writer.

    Uses the SAME cleaning the export path uses (exact + NFKC-normalized duplicates, low-information
    rows), so a project can clean its dataset in place instead of only on export. Default is a
    read-only PREVIEW of exactly what would be removed. With --in-place it captures a verified undo
    version FIRST, then writes the kept rows atomically under the single-writer lock; the returned
    undo_version_id restores the prior dataset. Refuses if the dataset is unreadable (nothing changed).
    """
    from corpus_studio.exporters.cleaning import CleanResult, clean_rows
    from corpus_studio.storage.examples_writer import (
        ExamplesDecodeError,
        examples_path,
        read_existing_lines,
    )

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    if not (dedupe or drop_low_information):
        typer.echo("Choose at least one of --dedupe or --drop-low-information.", err=True)
        raise typer.Exit(code=1)
    if not examples_path(project_dir).exists():
        typer.echo("The project has no examples.jsonl yet - nothing to clean.", err=True)
        raise typer.Exit(code=1)

    # Preview on the current dataset (read-only). A malformed row refuses here, before any mutation.
    try:
        current_rows = _parse_example_lines(read_existing_lines(project_dir))
    except (_ExamplesMutationError, ExamplesDecodeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    _, preview = clean_rows(
        current_rows, dedupe=dedupe, drop_low_information=drop_low_information
    )

    def _emit(mode: str, result: CleanResult, undo_version_id: Optional[str]) -> None:
        payload = {
            "examples_path": str(examples_path(project_dir)),
            "mode": mode,
            **result.model_dump(),
            "undo_version_id": undo_version_id,
        }
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
            return
        breakdown = (
            f"{result.removed_exact_duplicates} exact dup, "
            f"{result.removed_normalized_duplicates} normalized dup, "
            f"{result.removed_low_information} low-info"
        )
        if mode == "preview":
            typer.echo(
                f"Would remove {result.removed_rows} of {result.input_rows} row(s) ({breakdown}); "
                f"{result.kept_rows} would remain. Run with --in-place to apply."
            )
        else:
            typer.echo(
                f"Removed {result.removed_rows} of {result.input_rows} row(s) ({breakdown}); "
                f"{result.kept_rows} remain. Undo version: {undo_version_id}"
            )

    if not in_place:
        _emit("preview", preview, None)
        return
    if preview.removed_rows == 0:
        typer.echo(
            json.dumps(
                {
                    "examples_path": str(examples_path(project_dir)),
                    "mode": "in_place",
                    **preview.model_dump(),
                    "undo_version_id": None,
                },
                indent=2,
            )
            if as_json
            else f"Dataset is already clean ({preview.input_rows} row(s)); nothing changed."
        )
        return

    # Apply in-place through the shared undo-first, single-lock helper. The transform re-cleans the
    # locked rows (authoritative) and captures that CleanResult for the report.
    captured: dict[str, CleanResult] = {}

    def _transform(existing: list[str]) -> list[str]:
        rows = _parse_example_lines(existing)
        kept_rows, result = clean_rows(
            rows, dedupe=dedupe, drop_low_information=drop_low_information
        )
        captured["result"] = result
        return [json.dumps(row, ensure_ascii=False) for row in kept_rows]

    try:
        _, undo_id = _apply_examples_mutation(
            project_dir,
            _transform,
            undo_label="undo before examples-clean",
            undo_trigger="clean_undo",
        )
    except _ExamplesMutationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    _emit("in_place", captured["result"], undo_id)


@app.command("import-commit")
def import_commit(
    project_dir: Path,
    from_file: Path = typer.Option(
        ..., "--from", help="Staging JSONL file whose schema-valid rows to commit to examples.jsonl."
    ),
    schema: Optional[str] = typer.Option(
        None, "--schema", help="Schema id to validate against (default: the project's schema_id)."
    ),
    capture_version: bool = typer.Option(
        True, "--version/--no-version", help="Capture a dataset version after committing (default: on)."
    ),
    quarantine: bool = typer.Option(
        False,
        "--quarantine",
        help="Persist rejected rows (their original content + rejection reasons) to "
        "import_quarantine/ so they survive the session for repair and re-import.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Commit a staging file's schema-valid rows into examples.jsonl and capture a version.

    The import endpoint of the sanctioned single writer: rows that pass the project
    schema are atomically appended to examples.jsonl; rows that fail are reported and
    left out, never silently dropped. With --quarantine the rejected rows (original
    content + reasons) are written to import_quarantine/ so they survive the session for
    repair. Unless --no-version, a dataset version (trigger import_commit) is captured so
    the import is an undoable point in the lineage. Nothing is committed if no row passes.
    """

    from corpus_studio.storage.examples_writer import (
        ExamplesDecodeError,
        ExamplesLockedError,
        append_examples_locked,
        examples_path,
        single_writer_lock,
    )
    from corpus_studio.validators.basic_validator import validate_jsonl_row_against

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)

    # Commit against the project's OWN schema (a project-local/derived schema shadows the builtin id).
    try:
        schema_id, resolved_schema, schema_source = _resolve_project_schema(project_dir, schema)
    except _ExamplesMutationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    accepted: list[Any] = []
    rejected: list[dict[str, Any]] = []
    try:
        for parsed in iter_jsonl(from_file):
            number = parsed.line_number
            if parsed.error is not None:
                # Preserve the full line for repair, without embedding invalid JSON in quarantine.
                rejected.append(
                    {
                        "row_number": number,
                        "issues": [parsed.error],
                        "raw": parsed.raw.removesuffix("\n"),
                    }
                )
                continue
            issues = validate_jsonl_row_against(parsed.value, resolved_schema, number)
            if issues:
                rejected.append(
                    {
                        "row_number": number,
                        "issues": [issue.message for issue in issues],
                        "row": parsed.value,
                    }
                )
            else:
                accepted.append(parsed.value)
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    version_id: Optional[str] = None
    if accepted:
        from contextlib import AbstractContextManager, nullcontext

        from corpus_studio.versions.store_lock import VersionStoreLockError, version_store_lock

        # Hold the single-writer lock across BOTH the append and the version capture, so
        # the captured undo point reflects exactly this commit - no concurrent writer can
        # slip in between (create_dataset_version only reads examples.jsonl + writes under
        # dataset_versions/, so it runs safely inside the held lock). The version-store lock
        # is taken next (lock order: writer lock first, never the reverse) and BEFORE the
        # append, so a busy version store refuses the whole commit instead of committing
        # rows without their undo point; the capture inside re-enters it.
        try:
            with single_writer_lock(project_dir):
                store_guard: AbstractContextManager[None] = (
                    version_store_lock(project_dir, operation="import commit")
                    if capture_version
                    else nullcontext()
                )
                with store_guard:
                    append_examples_locked(project_dir, accepted)
                    if capture_version:
                        from corpus_studio.versions.version_registry import create_dataset_version

                        record = create_dataset_version(
                            project_dir,
                            label="import commit",
                            trigger="import_commit",
                            store_rows=True,
                        )
                        version_id = record.version_id
        except (ExamplesDecodeError, ExamplesLockedError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        except VersionStoreLockError as exc:
            typer.echo(f"Refusing to commit, nothing committed: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    # Persist the rejects (original content + reasons) so they survive for repair. Written to a
    # uniquely-named file UNDER the project's import_quarantine/ (from_file.stem carries no path
    # separators, so the name cannot escape the directory). Independent of whether anything committed.
    quarantine_path: Optional[str] = None
    if quarantine and rejected:
        from datetime import datetime, timezone

        quarantine_dir = project_dir / "import_quarantine"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%f")
        target = quarantine_dir / f"{from_file.stem}-{stamp}.jsonl"
        content = "\n".join(
            json.dumps(entry, ensure_ascii=False, allow_nan=False) for entry in rejected
        )
        target.write_text(content + "\n", encoding="utf-8", newline="\n")
        quarantine_path = str(target)

    result = {
        "examples_path": str(examples_path(project_dir)),
        "committed": len(accepted),
        "rejected": len(rejected),
        "version_id": version_id,
        "schema_id": schema_id,
        "schema_source": schema_source,
        "quarantine_path": quarantine_path,
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        version_note = f"; captured version {version_id}" if version_id else ""
        schema_note = (
            f" (project schema '{schema_id}')" if schema_source == "project" else ""
        )
        typer.echo(
            f"Committed {len(accepted)} row(s) to {result['examples_path']} "
            f"({len(rejected)} rejected){version_note}{schema_note}."
        )
        if quarantine_path:
            typer.echo(f"Quarantined {len(rejected)} rejected row(s) to {quarantine_path}.")
    # stderr notes (fire in both modes, so --json stdout stays pure JSON): the reject reasons, and -
    # when rejects were NOT saved - a hint to persist them for repair.
    if rejected and not quarantine_path:
        typer.echo(
            f"Pass --quarantine to save the {len(rejected)} rejected row(s) for repair.", err=True
        )
    for entry in rejected[:20]:
        typer.echo(f"  rejected row {entry['row_number']}: {'; '.join(entry['issues'])}", err=True)


@app.command("hf-inspect")
def hf_inspect(dataset_id: str):
    """Inspect a public Hugging Face dataset: configs/splits, columns, and license.

    Read-only and public-only (no auth, no upload). Surfaces the license so you
    can decide whether the data may be used for training BEFORE importing.
    """
    try:
        inspection = inspect_dataset(dataset_id)
    except (OSError, ValueError) as exc:
        typer.echo(f"Could not inspect '{dataset_id}': {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(inspection.model_dump_json(indent=2))


@app.command("hf-import")
def hf_import(
    dataset_id: str,
    out: Path = typer.Option(..., "--out", help="Staging JSONL path (NEVER examples.jsonl)."),
    schema: str = typer.Option(..., "--schema", help="Target built-in schema id."),
    config: str = typer.Option("default", "--config", help="Dataset config name."),
    split: str = typer.Option("train", "--split", help="Dataset split name."),
    limit: int = typer.Option(100, "--limit", help="Maximum rows to fetch."),
    map_: list[str] = typer.Option(
        [],
        "--map",
        help="Column mapping as schema_field=hf_column (repeatable); overrides auto-detect.",
    ),
):
    """Import rows from a public Hugging Face dataset into a STAGING JSONL file.

    Read-only and public-only: no auth, no upload. The staging file flows through the
    normal import-preview / quarantine path; commit accepted rows with `import-commit`
    or `examples-append` (the engine's sanctioned single writer). Imported data is NOT
    assumed to be training-licensed; the dataset license is reported.

    The staging file is UNTRUSTED until preview: rows are fetched from a third party
    and written without semantic validation, then vetted (schema/quality/PII) at the
    preview/quarantine step before any commit. --limit is capped (the page is buffered
    in memory) and nested column values are flattened to JSON strings so a staging row
    is always a flat, inspectable object.
    """
    # The engine must never write the dataset's single source of truth. Compare the basename
    # case-insensitively (casefold, NOT os.path.normcase - which only case-folds on Windows, so
    # it was a no-op on the Linux CI) so `--out Examples.jsonl` cannot slip past the guard on a
    # case-insensitive filesystem (Windows/macOS). Refusing the name on a case-sensitive OS too
    # is safe and conservative.
    if out.name.casefold() == "examples.jsonl":
        typer.echo(
            "Refusing to write examples.jsonl: HF import writes a staging file; commit accepted "
            "rows with import-commit or examples-append.",
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        dataset_schema = load_builtin_schema(schema)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if limit < 1:
        typer.echo("--limit must be at least 1.", err=True)
        raise typer.Exit(code=1)
    if limit > MAX_IMPORT_ROWS:
        typer.echo(
            f"--limit {limit} exceeds the import cap of {MAX_IMPORT_ROWS} rows; the staging file "
            "is buffered in memory. Import in smaller batches.",
            err=True,
        )
        raise typer.Exit(code=1)

    # Refuse gated datasets up front (slice 1 is public-only, no auth).
    try:
        inspection = inspect_dataset(dataset_id)
        if inspection.gated:
            typer.echo(
                f"'{dataset_id}' is gated (requires access approval); public import only.",
                err=True,
            )
            raise typer.Exit(code=2)
        page = fetch_rows(dataset_id, config, split, limit)
    except (OSError, ValueError) as exc:
        typer.echo(f"Could not fetch '{dataset_id}': {exc}", err=True)
        raise typer.Exit(code=1) from exc

    mapping = suggest_mapping(page.columns, dataset_schema)
    for pair in map_:
        field_name, _, column = pair.partition("=")
        field_name, column = field_name.strip(), column.strip()
        if not field_name or not column:
            typer.echo(f"Invalid --map '{pair}'; expected schema_field=hf_column.", err=True)
            raise typer.Exit(code=1)
        mapping[field_name] = column

    staged = map_rows(page.rows, mapping)
    write_jsonl(staged, out)

    schema_field_names = [field.name for field in dataset_schema.fields]
    result = HfImportResult(
        dataset_id=dataset_id,
        config=config,
        split=split,
        schema_id=schema,
        fetched_rows=len(staged),
        mapping=mapping,
        unmapped_schema_fields=[name for name in schema_field_names if name not in mapping],
        unused_columns=[c for c in page.columns if c not in mapping.values()],
        license=inspection.license,
        license_note=inspection.license_note,
        out_path=str(out),
    )
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def split(
    input_path: Path,
    output_dir: Path,
    schema: str,
    train_ratio: float = 0.9,
    validation_ratio: float = 0.05,
    seed: int = 42,
):
    """Validate and split JSONL into train, validation, and test files."""
    if train_ratio <= 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1:
        typer.echo("Split ratios must leave room for a test split.", err=True)
        raise typer.Exit(code=1)

    test_ratio = 1 - train_ratio - validation_ratio
    report = validate_jsonl_file(input_path, schema)
    _exit_if_invalid(report)

    rows = list(read_jsonl(input_path))
    split_result = random_split(
        rows,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
    )

    write_jsonl(split_result.train, output_dir / "train.jsonl")
    write_jsonl(split_result.validation, output_dir / "validation.jsonl")
    write_jsonl(split_result.test, output_dir / "test.jsonl")

    leakage = detect_split_leakage(
        split_result.train,
        split_result.validation,
        split_result.test,
    )
    warnings = _build_split_warnings(
        len(split_result.validation),
        len(split_result.test),
    )
    if leakage.leaked_group_count > 0:
        warnings.append(
            f"{leakage.rows_shared_across_splits} row(s) in "
            f"{leakage.leaked_group_count} duplicate group(s) are shared across "
            "splits (train/test leakage); dedupe before training to avoid "
            "inflated evaluation scores."
        )

    typer.echo(
        json.dumps(
            {
                "train": len(split_result.train),
                "validation": len(split_result.validation),
                "test": len(split_result.test),
                "output_dir": str(output_dir),
                "train_ratio": train_ratio,
                "validation_ratio": validation_ratio,
                "test_ratio": test_ratio,
                "seed": seed,
                "rows_shared_across_splits": leakage.rows_shared_across_splits,
                "leakage": leakage.model_dump(),
                "warnings": warnings,
            },
            indent=2,
        )
    )


@app.command("eval-run")
def eval_run(
    input_path: Path,
    schema: str,
    model: str = typer.Option(..., "--model", help="Model name to run."),
    backend: str = typer.Option("ollama", "--backend", help="ollama, openai-compatible, or in-process (a trained adapter loaded in 4-bit nf4; needs --adapter and the [train] extra)."),
    adapter: Optional[str] = typer.Option(None, "--adapter", help="Trained LoRA adapter dir to evaluate in-process (--backend in-process). Its base is read from adapter_config.json; --model is the fallback base."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Override provider base URL."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="Optional API key (or set CORPUS_STUDIO_API_KEY to keep it out of shell history / ps).",
    ),
    output_path: Optional[Path] = typer.Option(None, "--output-path", help="Write report JSON."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum examples to run."),
    score_threshold: float = typer.Option(70.0, "--score-threshold"),
    timeout_seconds: int = typer.Option(120, "--timeout-seconds"),
    seed: int = typer.Option(0, "--seed", help="Sampler seed for reproducible decoding (best-effort on OpenAI-compatible servers; recorded in the report)."),
    temperature: float = typer.Option(0.0, "--temperature", min=0.0, help="Decode temperature; 0 is greedy (the reproducible default)."),
    max_output_tokens: int = typer.Option(2048, "--max-output-tokens", min=1, help="Max generated tokens; default 2048 so a long structured output is not truncated by the backend's small default."),
    reasoning: bool = typer.Option(
        False,
        "--reasoning",
        help="Trace-aware: strip the model's <think>...</think> and score only the ANSWER (so a "
        "reasoning model's thinking doesn't corrupt the score). Flags answers with no reasoning.",
    ),
    output_schema: Optional[str] = typer.Option(
        None,
        "--output-schema",
        help="Score STRUCTURED-OUTPUT conformance (metric=schema_conformance): each answer must be one "
        "JSON object carrying every required key of this builtin schema (e.g. airesult); average_score is "
        "the conformance rate. Mutually exclusive with --content-fidelity / --judge-model.",
    ),
    content_fidelity: bool = typer.Option(
        False,
        "--content-fidelity",
        help="Score STRUCTURED-OUTPUT content fidelity (metric=content_fidelity): per reference key, "
        "does the model output agree with the reference on empty vs non-empty? average_score is the "
        "field-level match rate. A SEPARATE, complementary pass to schema_conformance (one scorer per "
        "run - run each as its own eval), it surfaces a structurally complete but all-empty-optional "
        "output that schema_conformance alone scores 100. Mutually exclusive with --output-schema / "
        "--judge-model.",
    ),
    judge_model: Optional[str] = typer.Option(
        None,
        "--judge-model",
        help="Evaluator model that scores each answer 0-100 (metric=llm_judge). "
        "Omit to use the offline keyword-overlap score.",
    ),
    judge_backend: str = typer.Option("ollama", "--judge-backend", help="Judge backend."),
    judge_base_url: Optional[str] = typer.Option(None, "--judge-base-url", help="Judge provider base URL."),
    judge_api_key: Optional[str] = typer.Option(
        None,
        "--judge-api-key",
        envvar="CORPUS_STUDIO_JUDGE_API_KEY",
        help="Judge API key (or set CORPUS_STUDIO_JUDGE_API_KEY).",
    ),
    progress: bool = typer.Option(
        False,
        "--progress",
        help="Stream per-example progress ('[k/N] evaluated') to stderr during a long run. "
        "The report JSON still prints to stdout unchanged.",
    ),
):
    """Run an Evaluation Studio pass against a local model backend.

    The automatic score is keyword-overlap recall (a lexical proxy, not a quality
    judgment) unless ``--judge-model`` selects an evaluator model to score 0-100 with a
    rationale. The judge provider must be evaluator-authorized by provider policy.
    """

    validation_report = validate_jsonl_file(input_path, schema)
    _exit_if_invalid(validation_report)

    rows = list(read_jsonl(input_path))
    try:
        examples = extract_evaluation_examples(rows, schema)
        backend_client = _build_backend(
            backend=backend,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            adapter=adapter,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    scorer: Scorer | None = None
    if [output_schema is not None, content_fidelity, judge_model is not None].count(True) > 1:
        typer.echo(
            "--output-schema, --content-fidelity, and --judge-model are mutually exclusive "
            "(one scorer per run).",
            err=True,
        )
        raise typer.Exit(code=1)
    if output_schema is not None:
        try:
            scorer = SchemaConformanceScorer(load_builtin_schema(output_schema))
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
    elif content_fidelity:
        scorer = ContentFidelityScorer()
    elif judge_model is not None:
        judge_provider = infer_provider_id(judge_backend, judge_base_url)
        judge_route = judge_model if judge_provider == "openrouter" else None
        judge_policy = resolve_policy(
            judge_provider,
            model_id=judge_model,
            route_id=judge_route,
            overrides=load_overrides(input_path.parent),
        )
        try:
            judge_client = _build_backend(
                backend=judge_backend,
                model=judge_model,
                base_url=judge_base_url,
                api_key=judge_api_key,
                timeout_seconds=timeout_seconds,
            )
            # Constructing the scorer authorizes the judge for evaluation (fail fast).
            scorer = LlmJudgeScorer(judge_client, judge_model, policy=judge_policy)
        except ProviderPolicyError as exc:
            typer.echo(f"Provider policy blocked judging: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc

    def _emit_progress(completed: int, total: int) -> None:
        # Progress goes to stderr so stdout stays the pure report JSON (mirrors suite-run's
        # "Running N case(s)" note). Throttled to ~100 updates so a large run doesn't flood
        # stderr with one line per example (a raising sink is swallowed by run_evaluation).
        if should_report_progress(completed, total):
            typer.echo(f"[{completed}/{total}] evaluated", err=True)

    report = run_evaluation(
        EvaluationRunConfig(
            dataset=input_path.stem,
            model=model,
            schema_id=schema,
            dataset_path=str(input_path),
            backend=backend,
            base_url=base_url,
            limit=limit,
            score_threshold=score_threshold,
            timeout_seconds=timeout_seconds,
            reasoning=reasoning,
            seed=seed,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            output_schema_id=output_schema,
        ),
        examples,
        backend_client,
        limit=limit,
        scorer=scorer,
        progress_callback=_emit_progress if progress else None,
    )
    payload = report.model_dump_json(indent=2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")

    typer.echo(payload)


def _evaluate_suite_case(case: "SuiteCase", project_dir: "Optional[Path]" = None) -> "EvaluationReport":
    """Run one suite case. A path case evaluates its dataset_path directly; a version-pinned
    case reconstructs + VERIFIES that dataset version to a temp file first (needs project_dir),
    then evaluates that. Raises on any failure; the suite runner isolates it into ERROR."""

    if case.version_id:
        if project_dir is None:
            raise ValueError(f"Case '{case.name}' pins a version but no --project-dir was given.")
        from corpus_studio.versions.version_restore import reconstruct_version_lines

        lines = reconstruct_version_lines(project_dir, case.version_id)  # raises on missing/verify-fail
        handle, tmp_name = tempfile.mkstemp(suffix=".jsonl", prefix=f"suite-{case.name}-")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write("\n".join(lines) + "\n")
            # Judge overrides come from the suite's PROJECT, not the temp reconstruction dir.
            return _evaluate_suite_dataset(case, tmp_path, project_dir)
        finally:
            tmp_path.unlink(missing_ok=True)

    dataset_path = Path(case.dataset_path or "")
    # Provider-policy overrides live in the suite's project; fall back to the dataset's dir
    # only when the suite was run by a bare file path with no --project-dir.
    overrides_dir = project_dir if project_dir is not None else dataset_path.parent
    return _evaluate_suite_dataset(case, dataset_path, overrides_dir)


def _evaluate_suite_dataset(case: "SuiteCase", dataset_path: Path, overrides_dir: Path) -> "EvaluationReport":
    """Evaluate a case against a concrete dataset file - the SAME policy-enforced eval path as
    ``eval-run`` (backend + optional evaluator-only judge scorer). ``overrides_dir`` is where
    project-local provider-policy overrides are read from (the suite's project)."""

    validation = validate_jsonl_file(dataset_path, case.schema_id)
    if not validation.valid:
        raise ValueError(f"Case '{case.name}': dataset failed {case.schema_id} validation.")

    rows = list(read_jsonl(dataset_path))
    examples = extract_evaluation_examples(rows, case.schema_id)
    backend_client = _build_backend(
        backend=case.backend,
        model=case.model,
        base_url=case.base_url,
        api_key=None,
        timeout_seconds=120,
    )

    scorer = None
    if case.metric == "llm_judge":
        judge_provider = infer_provider_id(case.judge_backend, case.judge_base_url)
        judge_route = case.judge_model if judge_provider == "openrouter" else None
        judge_policy = resolve_policy(
            judge_provider,
            model_id=case.judge_model,
            route_id=judge_route,
            overrides=load_overrides(overrides_dir),
        )
        judge_client = _build_backend(
            backend=case.judge_backend,
            model=case.judge_model or "",
            base_url=case.judge_base_url,
            api_key=None,
            timeout_seconds=120,
        )
        scorer = LlmJudgeScorer(judge_client, case.judge_model or "", policy=judge_policy)

    return run_evaluation(
        EvaluationRunConfig(
            dataset=dataset_path.stem,
            model=case.model,
            schema_id=case.schema_id,
            dataset_path=str(dataset_path),
            backend=case.backend,
            base_url=case.base_url,
            limit=case.limit,
            score_threshold=case.min_score if case.min_score is not None else 70.0,
            timeout_seconds=120,
        ),
        examples,
        backend_client,
        limit=case.limit,
        scorer=scorer,
    )


@app.command("suite-init")
def suite_init(
    name: str,
    project_dir: Path = typer.Option(Path("."), "--project-dir", help="Project directory (registry is evaluation_suites/)."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing suite of this name."),
):
    """Scaffold an example evaluation suite at evaluation_suites/<name>.json for you to edit."""

    from corpus_studio.suites.registry import scaffold_suite

    try:
        path = scaffold_suite(project_dir, name, force=force)
    except (ValueError, FileExistsError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Created suite '{name}' at {path}. Edit its cases, then run: suite-run {name} --project-dir <dir>")


@app.command("suite-list")
def suite_list(
    project_dir: Path = typer.Option(Path("."), "--project-dir", help="Project directory (registry is evaluation_suites/)."),
    as_json: bool = typer.Option(False, "--json", help="Emit the suite list as JSON."),
):
    """List the evaluation suites registered under evaluation_suites/."""

    from corpus_studio.suites.registry import list_suite_definitions

    summaries = list_suite_definitions(project_dir)
    if as_json:
        typer.echo(json.dumps([summary.model_dump() for summary in summaries], indent=2))
        return
    if not summaries:
        typer.echo("No suites defined. Create one with: suite-init <name>")
        return
    for summary in summaries:
        if summary.valid:
            typer.echo(f"{summary.name} - {summary.case_count} case(s)")
        else:
            typer.echo(f"{summary.name} - invalid: {summary.error}")


@app.command("suite-run")
def suite_run(
    suite: str,
    project_dir: Optional[Path] = typer.Option(None, "--project-dir", help="Registry + report dir (evaluation_suites/, suite_reports/)."),
    strict: bool = typer.Option(False, "--strict", help="Exit 2 when the suite verdict is block (CI/release gating)."),
):
    """Run an evaluation suite by file path OR by registered name. If SUITE is an existing file
    it is loaded as a path; otherwise it is a registered suite name resolved under
    evaluation_suites/ (requires --project-dir). Each case runs the existing eval + evaluation
    gate and the report rolls up PER METRIC. Advisory by default; --strict exits 2 on a block.
    Each case is a LIVE backend evaluation."""

    from corpus_studio.gates.models import GateStatus
    from corpus_studio.suites.registry import load_suite_by_name
    from corpus_studio.suites.runner import (
        append_suite_history,
        load_suite_definition,
        run_suite,
        save_suite_report,
    )

    suite_file = Path(suite)
    try:
        if suite_file.is_file():
            definition = load_suite_definition(suite_file)
        elif project_dir is None:
            typer.echo(
                f"'{suite}' is not a file. Pass --project-dir to run a registered suite by name, "
                "or give a suite file path.",
                err=True,
            )
            raise typer.Exit(code=1)
        else:
            definition = load_suite_by_name(project_dir, suite)
    except (ValueError, FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        typer.echo(f"Cannot load suite: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Running {len(definition.cases)} case(s) - each is a live backend evaluation.",
        err=True,
    )
    report = run_suite(
        definition,
        lambda case: _evaluate_suite_case(case, project_dir),
        generated_at=_utc_now_iso(),
    )

    if project_dir is not None:
        save_suite_report(project_dir, report)
        append_suite_history(project_dir, report)

    typer.echo(report.model_dump_json(indent=2))

    if strict and report.overall_status == GateStatus.BLOCK:
        raise typer.Exit(code=2)


@app.command("suite-history")
def suite_history(
    name: str,
    project_dir: Path = typer.Option(..., "--project-dir", help="Project holding suite_reports/history/."),
    as_json: bool = typer.Option(False, "--json", help="Emit the history as JSON."),
):
    """Show a registered suite's run history (oldest -> newest) for trending pass/warn/block over time.

    Each point is the run time, the aggregate verdict, and per-status case counts - a count, never a
    folded quality score.
    """
    from corpus_studio.suites.runner import load_suite_history

    entries = load_suite_history(project_dir, name)
    if as_json:
        typer.echo(json.dumps([entry.model_dump() for entry in entries], indent=2))
        return

    if not entries:
        typer.echo(f"No run history for suite '{name}' yet.")
        return
    typer.echo(f"Suite '{name}' - {len(entries)} run(s):")
    for entry in entries:
        typer.echo(
            f"  {entry.generated_at or '?'}  {entry.overall_status.value.upper():5}  "
            f"{entry.passed}/{entry.total} passed"
            + (f", {entry.blocked} blocked" if entry.blocked else "")
            + (f", {entry.errored} errored" if entry.errored else "")
        )


@app.command("benchmark")
def benchmark(
    input_path: Path,
    schema: str,
    models: list[str] = typer.Option(..., "--model", help="Model to benchmark (repeatable)."),
    backend: str = typer.Option("ollama", "--backend", help="ollama or openai-compatible."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Override provider base URL."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="Optional API key (or set CORPUS_STUDIO_API_KEY to keep it out of shell history / ps).",
    ),
    output_path: Optional[Path] = typer.Option(None, "--output-path", help="Write report JSON."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum examples per model."),
    score_threshold: float = typer.Option(70.0, "--score-threshold"),
    timeout_seconds: int = typer.Option(120, "--timeout-seconds"),
):
    """Benchmark one dataset across several models and compare/rank them."""

    validation_report = validate_jsonl_file(input_path, schema)
    _exit_if_invalid(validation_report)

    unique_models = list(dict.fromkeys(name.strip() for name in models if name.strip()))
    if not unique_models:
        typer.echo("Provide at least one --model.", err=True)
        raise typer.Exit(code=1)

    rows = list(read_jsonl(input_path))
    try:
        examples = extract_evaluation_examples(rows, schema)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    reports = []
    for model in unique_models:
        try:
            backend_client = _build_backend(
                backend=backend,
                model=model,
                base_url=base_url,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
            )
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc

        reports.append(
            run_evaluation(
                EvaluationRunConfig(
                    dataset=input_path.stem,
                    model=model,
                    schema_id=schema,
                    dataset_path=str(input_path),
                    backend=backend,
                    base_url=base_url,
                    limit=limit,
                    score_threshold=score_threshold,
                    timeout_seconds=timeout_seconds,
                ),
                examples,
                backend_client,
                limit=limit,
            )
        )

    benchmark_report = build_benchmark_report(input_path.stem, reports)
    payload = json.dumps(
        {
            "benchmark": benchmark_report.model_dump(),
            "model_reports": [report.model_dump() for report in reports],
        },
        indent=2,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")

    typer.echo(payload)


@app.command("ai-assist")
def ai_assist(
    input_path: Path,
    schema: str,
    action: str = typer.Option("review", "--action", help="AI Assist action to run."),
    model: str = typer.Option(..., "--model", help="Model name to run."),
    backend: str = typer.Option("ollama", "--backend", help="ollama or openai-compatible."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Override provider base URL."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="Optional API key (or set CORPUS_STUDIO_API_KEY to keep it out of shell history / ps).",
    ),
    output_path: Optional[Path] = typer.Option(None, "--output-path", help="Write result JSON."),
    user_instruction: Optional[str] = typer.Option(None, "--instruction", help="Reviewer guidance."),
    timeout_seconds: int = typer.Option(120, "--timeout-seconds"),
):
    """Run AI Assist on draft rows and return review-only suggestions."""

    provider_id = infer_provider_id(backend, base_url)
    route_id = model if provider_id == "openrouter" else None
    policy = resolve_policy(
        provider_id,
        model_id=model,
        route_id=route_id,
        overrides=load_overrides(input_path.parent),
    )

    try:
        load_builtin_schema(schema)
        rows = list(read_jsonl(input_path))
        backend_client = _build_backend(
            backend=backend,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
        )
        result = run_ai_assist(
            schema_id=schema,
            action=action,
            rows=rows,
            backend=backend_client,
            model=model,
            user_instruction=user_instruction,
            policy=policy,
        )
    except ProviderPolicyError as exc:
        typer.echo(f"Provider policy blocked this action: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload = result.model_dump_json(indent=2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")

    typer.echo(payload)


@app.command("backend-health")
def backend_health(
    model: str = typer.Option(..., "--model", help="Model name to check."),
    backend: str = typer.Option("ollama", "--backend", help="ollama or openai-compatible."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Override provider base URL."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="Optional API key (or set CORPUS_STUDIO_API_KEY to keep it out of shell history / ps).",
    ),
    timeout_seconds: int = typer.Option(10, "--timeout-seconds"),
):
    """Check whether a configured model backend is reachable."""

    try:
        backend_client = _build_backend(
            backend=backend,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    report = _build_backend_health_report(backend_client)
    typer.echo(report.model_dump_json(indent=2))
    if not report.reachable:
        raise typer.Exit(code=1)


@app.command("model-list")
def model_list(
    backend: str = typer.Option("ollama", "--backend", help="ollama or openai-compatible."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Override provider base URL."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="Optional API key (or set CORPUS_STUDIO_API_KEY to keep it out of shell history / ps).",
    ),
    timeout_seconds: int = typer.Option(10, "--timeout-seconds"),
):
    """List models available from a configured local model backend."""

    try:
        backend_client = _build_backend(
            backend=backend,
            model="",
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    report = _build_backend_model_list_report(backend_client)
    typer.echo(report.model_dump_json(indent=2))
    if not report.reachable:
        raise typer.Exit(code=1)


@app.command("training-config")
def training_config(
    input_path: Path,
    schema: str,
    output_path: Path = typer.Option(..., "--output-path", help="Write rendered config file."),
    base_model: str = typer.Option(..., "--base-model", help="Base model identifier."),
    target: str = typer.Option("axolotl_yaml", "--target", help="Training config target."),
    dataset_format: Optional[str] = typer.Option(
        None,
        "--format",
        help="Training data format label. Defaults to the schema id.",
    ),
    eval_dataset_path: Optional[Path] = typer.Option(
        None,
        "--eval-dataset-path",
        help="Optional validation/eval JSONL path.",
    ),
    sequence_len: int = typer.Option(4096, "--sequence-len"),
    lora_r: int = typer.Option(16, "--lora-r"),
    lora_alpha: int = typer.Option(32, "--lora-alpha"),
    micro_batch_size: int = typer.Option(1, "--micro-batch-size"),
    gradient_accumulation_steps: int = typer.Option(8, "--gradient-accumulation-steps"),
    learning_rate: float = typer.Option(0.0002, "--learning-rate"),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Training seed emitted into the config for reproducible weight init / shuffling. "
        "A fixed default keeps runs reproducible; the run's provenance manifest pins it via the config hash.",
    ),
    training_output_dir: str = typer.Option(
        "output",
        "--training-output-dir",
        help="Where the trainer writes checkpoints (relative paths resolve against the config's directory).",
    ),
):
    """Generate an inspectable Training Studio config without launching training."""

    validation_report = validate_jsonl_file(input_path, schema)
    _exit_if_invalid(validation_report)

    if eval_dataset_path is not None:
        eval_report = validate_jsonl_file(eval_dataset_path, schema)
        _exit_if_invalid(eval_report)

    try:
        normalized_target = normalize_training_config_target(target)
        template = build_lora_config_template(
            base_model=base_model,
            dataset_path=str(input_path),
            eval_dataset_path=str(eval_dataset_path) if eval_dataset_path is not None else None,
            dataset_format=dataset_format or schema,
            target=normalized_target,
            output_dir=training_output_dir,
            sequence_len=sequence_len,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            micro_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            seed=seed,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    config_text = render_training_config(template)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(config_text, encoding="utf-8")

    # Use the target model's own tokenizer for the budget when it's available (optional
    # `tokenizers` extra); otherwise this falls back to tiktoken / the heuristic, and the
    # budget's `method` field reports which ran so the count is never overstated as exact.
    token_budget = build_training_token_budget(
        list(read_jsonl(input_path)), sequence_len, model_id=base_model
    )
    launch_plan = build_launch_plan(normalized_target, str(output_path))

    # Relative output dirs resolve against the config's directory (the launch CWD).
    resolved_output_dir = Path(training_output_dir)
    if not resolved_output_dir.is_absolute():
        resolved_output_dir = output_path.parent / resolved_output_dir

    vram_estimate = build_vram_estimate(
        base_model,
        lora_r=lora_r,
        sequence_len=sequence_len,
        micro_batch_size=micro_batch_size,
    )
    # Higher math-attention estimate used by preflight on native-Windows/WDDM Blackwell, where the
    # measured fused-flash deadlock forces the safe path. Other platforms remain probe-gated.
    vram_estimate_math = build_vram_estimate(
        base_model,
        lora_r=lora_r,
        sequence_len=sequence_len,
        micro_batch_size=micro_batch_size,
        math_attention=True,
    )
    lora_recommendation = recommend_lora(
        parse_parameter_count(base_model), lora_r, lora_alpha
    )

    compatibility_warnings = training_compatibility_warnings(
        schema_id=schema,
        dataset_format=dataset_format or schema,
        target=normalized_target,
    )

    warnings = [
        (
            "This first-party config is inspectable input only; create a sealed RunPlan with "
            "platform-plan and dispatch it with platform-run. No UI client executes this "
            "mutable config directly."
            if normalized_target == "corpus_studio"
            else "This command exports the config only; launch it with the emitted command."
        ),
        "Review dataset rights, eval readiness, compute budget, and target tool docs before training.",
    ]
    if eval_dataset_path is None:
        warnings.append("No validation dataset path was provided; generate splits before training.")
    if token_budget.examples_over_sequence_len > 0:
        warnings.append(
            f"{token_budget.examples_over_sequence_len} example(s) exceed sequence_len="
            f"{sequence_len} (est. {token_budget.method}) and will be truncated."
        )
    if vram_estimate.parameter_count_billions is None:
        warnings.append(
            "No VRAM estimate: could not parse a parameter count from the base model name."
        )
    warnings.extend(lora_recommendation.warnings)
    warnings.extend(compatibility_warnings)

    # Pre-flight: cheap fail-fast checks so a bad run is caught here, not hours in.
    from corpus_studio.training.preflight import run_training_preflight

    data_paths = [input_path]
    if eval_dataset_path is not None:
        data_paths.append(eval_dataset_path)
    preflight = run_training_preflight(
        config_path=output_path,
        launch_argv=launch_plan.argv,
        dependencies=launch_plan.dependencies,
        data_paths=data_paths,
        dataset_row_count=token_budget.example_count,
        examples_over_sequence_len=token_budget.examples_over_sequence_len,
        sequence_len=sequence_len,
        vram_min_gb=vram_estimate.total_gb_int4,
        vram_min_gb_math=vram_estimate_math.total_gb_int4,
    )

    typer.echo(
        json.dumps(
            {
                "target": normalized_target,
                "output_path": str(output_path),
                "training_launcher_implemented": normalized_target != "corpus_studio",
                "config": template.to_training_dict(),
                "config_text": config_text,
                "token_budget": token_budget.model_dump(),
                "launch": launch_plan.model_dump(),
                "training_output_dir": str(resolved_output_dir),
                "vram_estimate": vram_estimate.model_dump(),
                "lora_recommendation": lora_recommendation.model_dump(),
                "preflight": preflight.model_dump(),
                "warnings": warnings,
                "compatibility_warnings": compatibility_warnings,
            },
            indent=2,
        )
    )


@app.command("training-run-list")
def training_run_list(
    project_dir: Path,
):
    """List durable training run records for a project (newest first).

    Reconciles any ``running`` record whose process is gone to ``interrupted``
    (best-effort pid liveness) and persists the change, so the headless view
    honors the same 'reconcile on load' invariant the desktop enforces.
    """

    from corpus_studio.training.run_registry import (
        list_run_records,
        pid_alive,
        reconcile_running_records,
        save_run_record,
    )

    records = list_run_records(project_dir)
    prior = {record.run_id: record.status for record in records}
    reconciled = reconcile_running_records(records, pid_alive, _utc_now_iso())
    for record in reconciled:
        if prior.get(record.run_id) != record.status:
            save_run_record(project_dir, record)

    typer.echo(json.dumps({"runs": [record.model_dump() for record in reconciled]}, indent=2))


@app.command("training-run-update")
def training_run_update(
    project_dir: Path,
    run_id: str = typer.Option(..., "--run-id", help="Run to update."),
    status: Optional[str] = typer.Option(None, "--status", help="New status."),
    exit_code: Optional[int] = typer.Option(None, "--exit-code"),
    before_eval_path: Optional[str] = typer.Option(None, "--before-eval-path"),
    after_eval_path: Optional[str] = typer.Option(None, "--after-eval-path"),
    after_eval_model: Optional[str] = typer.Option(None, "--after-eval-model"),
):
    """Headless status/eval-link update with light transition validation."""

    from corpus_studio.training.run_registry import (
        load_run_record,
        record_path,
        save_run_record,
        validate_transition,
    )

    path = record_path(project_dir, run_id)
    if not path.exists():
        typer.echo(f"No run record for '{run_id}'.", err=True)
        raise typer.Exit(code=1)

    record = load_run_record(path)
    updates: dict[str, object] = {"updated_at": _utc_now_iso()}
    if status is not None:
        try:
            validate_transition(record.status, status)
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        updates["status"] = status
    if exit_code is not None:
        updates["exit_code"] = exit_code
    if before_eval_path is not None:
        updates["before_eval_path"] = before_eval_path
    if after_eval_path is not None:
        updates["after_eval_path"] = after_eval_path
    if after_eval_model is not None:
        updates["after_eval_model"] = after_eval_model

    saved = record.model_copy(update=updates)
    save_run_record(project_dir, saved)
    typer.echo(saved.model_dump_json(indent=2))


@app.command("training-run-resume-prepare")
def training_run_resume_prepare(
    project_dir: Path,
    plan_path: Path = typer.Option(..., "--plan", help="Target RunPlan JSON to resume into."),
    checkpoint_dir: Path = typer.Option(
        ..., "--checkpoint-dir", help="Parent checkpoint directory to resume from."
    ),
):
    """Verify a checkpoint is a compatible resume source for the target plan, mint a fresh resumed run,
    and record its ResumeLineage (status 'prepared'). This never executes training - the worker
    consuming the resume request is a separate, gated slice. Fails closed on any partial, corrupt, or
    incompatible checkpoint (non-zero exit; no run record written)."""

    from datetime import datetime, timezone  # noqa: PLC0415

    from corpus_studio.platform.checkpoint import CheckpointError  # noqa: PLC0415
    from corpus_studio.platform.contracts import RunPlan  # noqa: PLC0415
    from corpus_studio.training.run_registry import (  # noqa: PLC0415
        mint_run_id,
        prepare_resumed_run,
    )

    try:
        plan = RunPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        typer.echo(f"invalid RunPlan JSON: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    resumed_run_id = mint_run_id(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%f"), "resume")
    try:
        record = prepare_resumed_run(
            project_dir, plan, checkpoint_dir, resumed_run_id=resumed_run_id, now=_utc_now_iso()
        )
    except CheckpointError as exc:
        typer.echo(f"checkpoint is NOT a compatible resume source ({exc.reason}): {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(record.model_dump_json(indent=2))


@app.command("artifact-register")
def artifact_register(
    project_dir: Path,
    run_id: str = typer.Option(..., "--run-id", help="Source training run."),
    path: str = typer.Option(..., "--path", help="Path to the adapter/checkpoint (referenced, never moved)."),
    kind: str = typer.Option("adapter", "--kind", help="User label (e.g. adapter, checkpoint)."),
    notes: str = typer.Option("", "--notes"),
):
    """Register (idempotently) a model artifact produced by a training run."""

    from corpus_studio.training.artifact_registry import register_artifact

    try:
        record = register_artifact(project_dir, run_id, path, kind=kind, notes=notes, now=_utc_now_iso())
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(record.model_dump_json(indent=2))


@app.command("artifact-list")
def artifact_list(project_dir: Path):
    """List model artifacts (newest first) with computed path integrity."""

    from corpus_studio.training.artifact_registry import artifact_integrity, list_artifacts

    _ = artifact_integrity  # (kept for clarity; integrity is returned by list_artifacts)
    artifacts = [
        {**record.model_dump(), "integrity": integrity}
        for record, integrity in list_artifacts(project_dir)
    ]
    typer.echo(json.dumps({"artifacts": artifacts}, indent=2))


@app.command("artifact-update")
def artifact_update(
    project_dir: Path,
    artifact_id: str = typer.Option(..., "--artifact-id"),
    status: str = typer.Option(..., "--status", help="candidate | kept | rejected."),
):
    """Update an artifact's keep/reject status.

    A transition to ``kept`` is PROMOTE-GATED in the engine (integrity + source-run
    regression), so no caller - CLI, desktop, or script - can promote a modified/missing or
    regressed artifact by bypassing the UI. ``candidate``/``rejected`` are ungated.
    """

    from corpus_studio.training.artifact_registry import update_artifact_status

    if status == "kept":
        from corpus_studio.gates.models import GateStatus, load_gate_thresholds
        from corpus_studio.gates.runner import PromoteBlockedError, promote_artifact

        try:
            record, _report = promote_artifact(
                project_dir,
                artifact_id,
                now=_utc_now_iso(),
                thresholds=load_gate_thresholds(project_dir),
            )
        except PromoteBlockedError as exc:
            typer.echo("Promote gate blocked keeping this artifact:", err=True)
            for result in exc.report.results:
                if result.status == GateStatus.BLOCK:
                    typer.echo(f"  [{result.name}] {result.message}", err=True)
            raise typer.Exit(code=2) from exc
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc

        typer.echo(record.model_dump_json(indent=2))
        return

    try:
        record = update_artifact_status(project_dir, artifact_id, status, now=_utc_now_iso())
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(record.model_dump_json(indent=2))


def _load_artifact_context(project_dir: Path, artifact_id: str):
    """Load an artifact + its integrity + source run + an eval-report loader."""

    from corpus_studio.evaluation.reports import EvaluationReport
    from corpus_studio.training.artifact_registry import (
        artifact_content_integrity,
        artifact_path,
        load_artifact_record,
    )
    from corpus_studio.training.run_registry import load_run_record, record_path

    path = artifact_path(project_dir, artifact_id)
    if not path.exists():
        raise FileNotFoundError(f"No artifact '{artifact_id}'.")
    artifact = load_artifact_record(path)
    # Byte-exact integrity here: the weight card and the promote gate are the decision points,
    # so they read the weight bytes. The artifact LIST stays on the cheap size+mtime check.
    integrity = artifact_content_integrity(artifact)

    run = None
    run_path = record_path(project_dir, artifact.run_id)
    if run_path.exists():
        try:
            run = load_run_record(run_path)
        except Exception:  # noqa: BLE001
            run = None

    def load_report(report_path: str):
        try:
            return EvaluationReport.model_validate_json(
                Path(report_path).read_text(encoding="utf-8")
            )
        except (ValidationError, json.JSONDecodeError, OSError):
            return None

    return artifact, integrity, run, load_report


@app.command("artifact-card")
def artifact_card(
    project_dir: Path,
    artifact_id: str = typer.Option(..., "--artifact-id"),
):
    """Render a weight card for an artifact (live projection; nothing stored)."""

    from corpus_studio.reporting.weight_card import (
        build_weight_card,
        render_weight_card_markdown,
    )

    try:
        artifact, integrity, run, load_report = _load_artifact_context(project_dir, artifact_id)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    before = load_report(run.before_eval_path) if run and run.before_eval_path else None
    after = load_report(run.after_eval_path) if run and run.after_eval_path else None
    card = build_weight_card(artifact, run, before, after, integrity)
    typer.echo(render_weight_card_markdown(card))


@app.command("artifact-gate")
def artifact_gate(
    project_dir: Path,
    artifact_id: str = typer.Option(..., "--artifact-id"),
):
    """Promote-gate an artifact (integrity + source-run regression) and save it."""

    from corpus_studio.gates.models import load_gate_thresholds
    from corpus_studio.gates.runner import run_artifact_gate, save_gate_report

    try:
        artifact, integrity, run, load_report = _load_artifact_context(project_dir, artifact_id)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    report = run_artifact_gate(
        artifact, integrity, run, load_report,
        thresholds=load_gate_thresholds(project_dir), generated_at=_utc_now_iso(),
    )
    save_gate_report(project_dir, report)
    typer.echo(report.model_dump_json(indent=2))


@app.command("training-run-gate")
def training_run_gate_command(
    project_dir: Path,
    run_id: str = typer.Option(..., "--run-id", help="Run to regression-gate."),
):
    """Regression-gate a training run using its linked before/after eval reports."""

    from corpus_studio.evaluation.reports import EvaluationReport
    from corpus_studio.gates.runner import run_training_run_gate, save_gate_report
    from corpus_studio.training.run_registry import load_run_record, record_path

    path = record_path(project_dir, run_id)
    if not path.exists():
        typer.echo(f"No run record for '{run_id}'.", err=True)
        raise typer.Exit(code=1)

    record = load_run_record(path)

    def load_report(report_path: str) -> Optional[EvaluationReport]:
        try:
            return EvaluationReport.model_validate_json(
                Path(report_path).read_text(encoding="utf-8")
            )
        except (ValidationError, json.JSONDecodeError, OSError):
            return None

    from corpus_studio.gates.models import load_gate_thresholds

    report = run_training_run_gate(
        record, load_report, thresholds=load_gate_thresholds(project_dir), generated_at=_utc_now_iso()
    )
    save_gate_report(project_dir, report)
    typer.echo(report.model_dump_json(indent=2))


@app.command("training-eval-plan")
def training_eval_plan(
    project_dir: Path,
    run_id: str = typer.Option(..., "--run-id", help="Finished run to evaluate."),
    eval_dataset: Optional[str] = typer.Option(
        None, "--eval-dataset", help="Held-out set to evaluate (defaults to the baseline's)."
    ),
    schema: Optional[str] = typer.Option(None, "--schema", help="Schema id (defaults to the baseline's)."),
    backend: str = typer.Option("ollama", "--backend", help="ollama or openai-compatible."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Serving endpoint (for openai-compatible)."),
    served_model: Optional[str] = typer.Option(
        None, "--served-model", help="Name the trained model is served under."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the plan as JSON."),
):
    """Close the train->eval loop: print the ordered steps to evaluate a finished run's model.

    The serve step is external (Ollama/vLLM/TGI); the eval/link/gate commands are exact. When
    ``--eval-dataset`` / ``--schema`` are omitted they are pre-filled from the run's baseline
    (before-eval) report so the after-eval compares like with like.
    """

    from corpus_studio.evaluation.reports import EvaluationReport
    from corpus_studio.training.eval_handoff import build_eval_handoff
    from corpus_studio.training.run_registry import load_run_record, record_path

    path = record_path(project_dir, run_id)
    if not path.exists():
        typer.echo(f"No run record for '{run_id}'.", err=True)
        raise typer.Exit(code=1)

    record = load_run_record(path)

    # Best-effort: pre-fill the held-out set + schema from the baseline eval so the
    # after-eval is comparable. A missing/unreadable baseline just leaves placeholders.
    dataset_default = eval_dataset
    schema_default = schema
    if (dataset_default is None or schema_default is None) and record.before_eval_path:
        try:
            before = EvaluationReport.model_validate_json(
                Path(record.before_eval_path).read_text(encoding="utf-8")
            )
        except (ValidationError, json.JSONDecodeError, OSError):
            before = None
        if before is not None and before.run_settings is not None:
            if dataset_default is None:
                dataset_default = before.run_settings.dataset_path or None
            if schema_default is None:
                schema_default = before.run_settings.schema_id or None

    plan = build_eval_handoff(
        record,
        project_dir=str(project_dir),
        eval_dataset_path=dataset_default or "",
        schema_id=schema_default or "",
        backend=backend,
        base_url=base_url,
        served_model=served_model or "",
    )

    if as_json:
        typer.echo(plan.model_dump_json(indent=2))
        return

    typer.echo(f"Evaluate the model from run {plan.run_id} (status: {plan.status})")
    if plan.note:
        typer.echo(plan.note)
    if not plan.ready:
        return
    for index, step in enumerate(plan.steps, start=1):
        typer.echo("")
        typer.echo(f"{index}. {step.title}")
        typer.echo(f"   {step.detail}")
        if step.command:
            typer.echo(f"   $ {step.command}")


@app.command("training-checkpoints")
def training_checkpoints(
    output_dir: Path,
    target: str = typer.Option("axolotl_yaml", "--target", help="Training config target."),
    config_path: Optional[Path] = typer.Option(
        None, "--config-path", help="Rendered config to build a resume command for."
    ),
):
    """List training checkpoints in an output directory and build a resume command."""

    normalized_target = normalize_training_config_target(target)
    checkpoints = find_checkpoints(output_dir)
    latest = latest_checkpoint(output_dir)

    resume_command = None
    resume_argv: list[str] | None = None
    resume_supported = None
    if config_path is not None:
        plan = build_launch_plan(
            normalized_target,
            str(config_path),
            resume_checkpoint=str(output_dir / latest) if latest else None,
        )
        resume_command = plan.resume_command
        resume_argv = plan.resume_argv
        resume_supported = plan.resume_supported

    typer.echo(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "checkpoints": checkpoints,
                "latest_checkpoint": latest,
                "resume_command": resume_command,
                "resume_argv": resume_argv,
                "resume_supported": resume_supported,
            },
            indent=2,
        )
    )


@app.command("train-check")
def train_check(
    json_output: bool = typer.Option(False, "--json", help="Emit the machine-readable report instead of the table."),
):
    """Preflight the FIRST-PARTY training runtime (the opt-in [train] extra): which deps are present,
    whether a CUDA GPU is available, and whether a real 4-bit QLoRA run - or only the CPU toy path -
    is possible. Reads only the Python environment (no project needed); safe with none of the training
    deps installed. Exit stays 0 (the verdict is in the report)."""

    from corpus_studio.training.environment import (
        probe_training_runtime,
        render_training_runtime_text,
    )

    report = probe_training_runtime()
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(render_training_runtime_text(report))


@app.command("dataset-tokens")
def dataset_tokens(
    dataset_path: Path,
    base_model: str = typer.Option(..., "--base-model", help="Tokenizer to measure with (the model you'll train)."),
    dataset_format: str = typer.Option("chat", "--dataset-format", help="Row format: instruction | chat."),
    seq_len: int = typer.Option(4096, "--seq-len", help="The sequence_len to check truncation against."),
    sample: int = typer.Option(0, "--sample", help="Tokenize only the first N rows (0 = all)."),
    json_out: bool = typer.Option(False, "--json", help="Emit the TruncationReport as JSON."),
):
    """Measure a dataset's token-length distribution and how many examples a given sequence_len would
    TRUNCATE - the guardrail to run BEFORE training so you never silently train on cut-off outputs
    (the failure that taught the WBG model to emit incomplete JSON). Exit 3 when it truncates."""
    from corpus_studio.importers.jsonl_importer import read_jsonl
    from corpus_studio.training.trainer import (
        analyze_truncation,
        format_example_text,
        truncation_warning,
    )

    try:
        from transformers import AutoTokenizer  # noqa: PLC0415 - the [train] extra (heavy).
    except ImportError:
        typer.echo("dataset-tokens needs the [train] extra (transformers) - install it first.", err=True)
        raise typer.Exit(code=2) from None

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    rows = list(read_jsonl(dataset_path))
    if sample > 0:
        rows = rows[:sample]
    lengths: list[int] = []
    for row in rows:
        text = format_example_text(row, dataset_format, tokenizer)
        if text:
            lengths.append(len(tokenizer(text)["input_ids"]))
    # Rows that render to "" are excluded from the token stats. Surface that on stderr (stdout stays
    # pure JSON) so the distribution below is never silently read as covering the whole dataset.
    unrenderable = len(rows) - len(lengths)
    if unrenderable > 0:
        typer.echo(
            f"NOTE: {unrenderable} of {len(rows)} row(s) produced no renderable text for "
            f"dataset_format '{dataset_format}' and are excluded from the token stats below.",
            err=True,
        )
    report = analyze_truncation(lengths, seq_len)
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(
            f"{report.n_examples} examples | median {report.median_tokens} | max {report.max_tokens} tokens"
        )
        warning = truncation_warning(report)
        typer.echo(
            warning
            if warning
            else f"OK: sequence_len={seq_len} keeps every example whole (max {report.max_tokens} tokens)."
        )
    if report.truncates:
        raise typer.Exit(code=3)


@app.command("trace-validate")
def trace_validate(
    dataset_path: Path,
    json_out: bool = typer.Option(False, "--json", help="Emit the validation summary as JSON."),
    show: int = typer.Option(5, "--show", help="Show up to N invalid rows."),
    require_approved: bool = typer.Option(
        False,
        "--require-approved",
        help="Also require every versioned record to be approved and supported by the current trace trainer.",
    ),
    project_dir: Optional[Path] = typer.Option(
        None,
        "--project-dir",
        help="Project holding external provider-policy authority (default: dataset parent).",
    ),
):
    """Validate legacy traces and hash-sealed TraceRecords; optionally enforce training approval."""
    from corpus_studio.importers.jsonl_importer import iter_jsonl
    from corpus_studio.platform.trace_records import (
        check_trace_dataset_for_training,
        is_trace_record_row,
        legacy_trace_from_record,
        parse_trace_record,
        trace_record_training_issues,
        trace_validation_evidence_issues,
    )
    from corpus_studio.training.traces import trace_from_row, trace_quality, validate_trace

    total = 0
    record_rows = 0
    legacy_rows = 0
    with_thinking = 0
    quality = {"pass": 0, "warn": 0, "fail": 0}
    reviews = {"pending": 0, "approved": 0, "rejected": 0}
    invalid: list[tuple[int, list[str]]] = []
    provider_overrides = load_overrides(project_dir or dataset_path.parent)
    try:
        parsed_rows = list(iter_jsonl(dataset_path))
    except OSError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    for parsed in parsed_rows:
        total += 1
        if parsed.error is not None or not isinstance(parsed.value, dict):
            problem = parsed.error or f"expected a JSON object, got {type(parsed.value).__name__}"
            invalid.append((parsed.line_number, [problem]))
            continue
        row = parsed.value
        problems: list[str] = []
        try:
            if is_trace_record_row(row):
                record_rows += 1
                record = parse_trace_record(row)
                trace = legacy_trace_from_record(record)
                reviews[record.review.status] += 1
                problems.extend(trace_validation_evidence_issues(record))
                if record.validation.status == "block":
                    problems.extend(f"stored:{item.message}" for item in record.validation.findings)
                if require_approved:
                    problems.extend(trace_record_training_issues(record, provider_overrides))
            else:
                legacy_rows += 1
                trace = trace_from_row(row)
                if require_approved:
                    training_check = check_trace_dataset_for_training(
                        [row], provider_overrides=provider_overrides
                    )
                    problems.extend(
                        problem.partition(": ")[2] or problem
                        for problem in training_check.blocked
                    )
        except (TypeError, ValueError, RecursionError) as exc:
            invalid.append((parsed.line_number, [str(exc)]))
            continue
        verdict = validate_trace(trace)
        gate = trace_quality(trace)
        with_thinking += int(verdict.has_thinking)
        quality[gate.status] += 1
        problems.extend(verdict.errors)
        if gate.status == "fail":
            problems.extend(f"quality:{issue}" for issue in gate.issues)
        if problems:
            invalid.append((parsed.line_number, sorted(set(problems))))
    pct_think = round(100 * with_thinking / total) if total else 0
    payload = {
        "total": total,
        "record_rows": record_rows,
        "legacy_rows": legacy_rows,
        "with_thinking": with_thinking,
        "quality": quality,
        "reviews": reviews,
        "require_approved": require_approved,
        "blocked": len(invalid),
        "issues": [{"row": i, "problems": e} for i, e in invalid[:50]],
    }
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"{total} traces (records={record_rows}, legacy={legacy_rows}) | "
            f"{with_thinking} with thinking ({pct_think}%) | "
            f"quality pass={quality['pass']} warn={quality['warn']} fail={quality['fail']} | "
            f"review pending={reviews['pending']} approved={reviews['approved']} "
            f"rejected={reviews['rejected']} | "
            f"{len(invalid)} blocked"
        )
        for index, problems in invalid[:show]:
            typer.echo(f"  row {index}: {', '.join(problems)}")
    if invalid:
        raise typer.Exit(code=3)


@app.command("trace-migrate")
def trace_migrate(
    input_path: Path,
    out: Path = typer.Option(..., "--out", help="Write hash-sealed TraceRecord JSONL here."),
    source_ref: Optional[str] = typer.Option(
        None,
        "--source-ref",
        help="Portable source artifact label (default: input filename).",
    ),
):
    """Explicitly migrate legacy prompt/thinking/answer rows to pending TraceRecords."""
    from corpus_studio.importers.jsonl_importer import read_jsonl
    from corpus_studio.platform.trace_records import (
        artifact_trace_source,
        is_trace_record_row,
        parse_trace_record,
        sha256_file,
        trace_record_from_legacy_row,
        utc_now_iso,
        write_trace_records,
    )

    try:
        if input_path.resolve() == out.resolve():
            raise ValueError("trace-migrate requires a distinct --out path")
        rows = list(read_jsonl(input_path))
        artifact_hash = sha256_file(input_path)
        stamp = utc_now_iso()
        records = []
        migrated = 0
        retained = 0
        for index, row in enumerate(rows, start=1):
            if is_trace_record_row(row):
                records.append(parse_trace_record(row))
                retained += 1
                continue
            source = artifact_trace_source(
                artifact_ref=source_ref or input_path.name,
                artifact_sha256=artifact_hash,
                row=row,
                row_index=index,
            )
            records.append(
                trace_record_from_legacy_row(row, source=source, created_at=stamp)
            )
            migrated += 1
        write_trace_records(records, out)
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    blocked = sum(record.validation.status == "block" for record in records)
    typer.echo(
        f"rows {len(records)} | migrated {migrated} | retained {retained} | "
        f"pending {len(records)} | validation-blocked {blocked} -> {out}",
        err=True,
    )
    typer.echo(str(out))
    if blocked:
        raise typer.Exit(code=3)


@app.command("trace-review")
def trace_review(
    input_path: Path,
    out: Path = typer.Option(..., "--out", help="Write reviewed successor records here."),
    reviewer: str = typer.Option(..., "--reviewer", help="Human reviewer identity."),
    decision: str = typer.Option(..., "--decision", help="approved or rejected."),
    trace_ids: list[str] = typer.Option([], "--trace-id", help="Review one trace id; repeatable."),
    all_records: bool = typer.Option(False, "--all", help="Apply the decision to every record."),
    notes: list[str] = typer.Option([], "--note", help="Review note; repeatable."),
    project_dir: Optional[Path] = typer.Option(
        None,
        "--project-dir",
        help="Project holding external provider-policy authority (default: input parent).",
    ),
):
    """Write immutable reviewed successors; approval remains distinct from validation or truth."""
    from corpus_studio.importers.jsonl_importer import read_jsonl
    from corpus_studio.platform.trace_records import (
        parse_trace_record,
        review_trace_record,
        utc_now_iso,
        write_trace_records,
    )

    try:
        normalized = decision.strip().lower()
        if normalized not in {"approved", "rejected"}:
            raise ValueError("--decision must be approved or rejected")
        if not reviewer.strip():
            raise ValueError("--reviewer cannot be blank")
        if all_records == bool(trace_ids):
            raise ValueError("choose exactly one of --all or one or more --trace-id options")
        if input_path.resolve() == out.resolve():
            raise ValueError("trace-review requires a distinct --out path to preserve predecessors")
        rows = list(read_jsonl(input_path))
        records = [parse_trace_record(row) for row in rows]
        selected = {record.trace_id for record in records} if all_records else set(trace_ids)
        missing = selected - {record.trace_id for record in records}
        if missing:
            raise ValueError("unknown trace ids: " + ", ".join(sorted(missing)))
        stamp = utc_now_iso()
        provider_overrides = load_overrides(project_dir or input_path.parent)
        reviewed = [
            review_trace_record(
                record,
                decision=normalized,  # type: ignore[arg-type]
                reviewer=reviewer,
                reviewed_at=stamp,
                notes=notes,
                provider_overrides=provider_overrides,
            )
            if record.trace_id in selected
            else record
            for record in records
        ]
        write_trace_records(reviewed, out)
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(
        f"records {len(records)} | {normalized} {len(selected)} | unchanged "
        f"{len(records) - len(selected)} -> {out}",
        err=True,
    )
    typer.echo(str(out))


@app.command("trace-generate")
def trace_generate(
    prompts_path: Path,
    out: Path = typer.Option(..., "--out", help="Write accepted pending TraceRecord JSONL here."),
    backend: str = typer.Option("ollama", "--backend", help="Model backend: ollama | openai-compatible."),
    model: str = typer.Option(..., "--model", help="The approved model that generates the candidate reasoning."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Backend base URL (default: the provider's local default)."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="API key for an openai-compatible teacher (or set CORPUS_STUDIO_API_KEY).",
    ),
    max_tokens: int = typer.Option(1024, "--max-tokens", help="Max tokens per generation (reasoning + answer)."),
    temperature: float = typer.Option(0.7, "--temperature"),
    system: Optional[str] = typer.Option(None, "--system", help="Override the reasoning system prompt."),
    timeout_seconds: int = typer.Option(180, "--timeout-seconds"),
    limit: int = typer.Option(0, "--limit", help="Only the first N prompts (0 = all)."),
    project_dir: Optional[Path] = typer.Option(
        None,
        "--project-dir",
        help="Project whose provider_overrides.json supplies generation approval (default: input parent).",
    ),
    report_path: Optional[Path] = typer.Option(
        None,
        "--report",
        help="Write the accepted/rejected attempt report here (default: <out>.report.json).",
    ),
    legacy_output: bool = typer.Option(
        False,
        "--legacy-output",
        help=(
            "Compatibility only: write non-trainable flat rows plus a reviewable "
            "<out>.trace-records.jsonl sidecar."
        ),
    ),
):
    """Generate pending, provenance-sealed trace candidates under fail-closed provider policy."""
    from corpus_studio.importers.jsonl_importer import read_jsonl
    from corpus_studio.platform.trace_records import (
        artifact_trace_source,
        build_reasoning_trace_record,
        canonical_sha256,
        model_trace_producer,
        sha256_file,
        source_row_id,
        text_sha256,
        utc_now_iso,
        write_json_atomic,
        write_jsonl_artifact,
        write_trace_records,
    )
    from corpus_studio.training.trace_generation import (
        DEFAULT_REASONING_SYSTEM,
        backend_generate_fn,
        context_from_row,
        generate_trace,
    )

    resolved_report = report_path or out.with_name(f"{out.stem}.report.json")
    trace_records_sidecar = (
        out.with_name(f"{out.stem}.trace-records.jsonl") if legacy_output else None
    )
    try:
        resolved_paths = [prompts_path.resolve(), out.resolve(), resolved_report.resolve()]
        if trace_records_sidecar is not None:
            resolved_paths.append(trace_records_sidecar.resolve())
    except OSError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    if len(set(resolved_paths)) != len(resolved_paths):
        typer.echo(
            "trace-generate requires distinct input, output, report, and sidecar paths",
            err=True,
        )
        raise typer.Exit(code=2)
    output_paths = [out, resolved_report]
    if trace_records_sidecar is not None:
        output_paths.append(trace_records_sidecar)
    if any(path.name.casefold() == "examples.jsonl" for path in output_paths):
        typer.echo(
            "the engine never writes examples.jsonl; choose separate trace artifacts",
            err=True,
        )
        raise typer.Exit(code=2)

    provider_id = infer_provider_id(backend, base_url)
    requested_route_id = model if provider_id == "openrouter" else None
    overrides = load_overrides(project_dir or prompts_path.parent)
    requested_policy = resolve_policy(
        provider_id,
        model_id=model,
        route_id=requested_route_id,
        overrides=overrides,
    )
    try:
        authorize_action(requested_policy, "generate-trace")
        client = _build_backend(backend, model, base_url, api_key, timeout_seconds)
    except ProviderPolicyError as exc:
        typer.echo(f"Provider policy blocked trace generation: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    try:
        rows = list(read_jsonl(prompts_path))
        artifact_hash = sha256_file(prompts_path)
    except (OSError, ValueError, RecursionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    selected_rows = rows[:limit] if limit > 0 else rows
    usable = [
        (index, row, context_from_row(row))
        for index, row in enumerate(selected_rows, start=1)
    ]
    if not any(context for _, _, context in usable):
        typer.echo("No usable prompts found (expected a prompt/instruction/question field or messages).", err=True)
        raise typer.Exit(code=2)

    generate_fn = backend_generate_fn(client, max_tokens=max_tokens, temperature=temperature)
    system_prompt = system or DEFAULT_REASONING_SYSTEM
    stamp = utc_now_iso()
    records = []
    attempts: list[dict[str, object]] = []
    for index, row, context in usable:
        row_id = source_row_id(row)
        if not context:
            attempts.append(
                {
                    "source_row_index": index,
                    "source_row_id": row_id,
                    "accepted": False,
                    "reason": "no usable prompt/context",
                }
            )
            continue
        result = generate_trace(context, generate_fn, system=system_prompt)
        trace_id = None
        reason = result.reason
        if result.accepted and result.trace is not None and result.response_sha256 is not None:
            try:
                resolved_model = (result.response_model or "").strip()
                if not resolved_model:
                    raise ProviderPolicyError(
                        "the backend did not report the model identity that produced the response"
                    )
                resolved_route_id = resolved_model if provider_id == "openrouter" else None
                resolved_policy = resolve_policy(
                    provider_id,
                    model_id=resolved_model,
                    route_id=resolved_route_id,
                    overrides=overrides,
                )
                authorize_action(resolved_policy, "generate-trace")
                policy_snapshot = resolved_policy.model_dump(mode="json")
                source = artifact_trace_source(
                    artifact_ref=prompts_path.name,
                    artifact_sha256=artifact_hash,
                    row=row,
                    row_index=index,
                )
                metadata = {**result.response_metadata}
                producer = model_trace_producer(
                    backend=backend.replace("_", "-").lower(),
                    provider_id=provider_id,
                    provider_kind=resolved_policy.provider_kind,
                    requested_model_id=model,
                    model_id=resolved_model,
                    route_id=resolved_route_id,
                    prompt_template_version="reasoning-system-v1",
                    prompt_template=system_prompt,
                    request={"messages": result.request_messages},
                    response_sha256=result.response_sha256,
                    response_metadata=metadata,
                    decoding={"max_tokens": max_tokens, "temperature": temperature},
                    seed=None,
                    policy_snapshot=policy_snapshot,
                    policy_source=resolved_policy.default_policy_source,
                    captured_at=stamp,
                )
                record = build_reasoning_trace_record(
                    trace=result.trace,
                    source=source,
                    producer=producer,
                    created_at=stamp,
                )
                records.append(record)
                trace_id = record.trace_id
            except (ProviderPolicyError, TypeError, ValueError, RecursionError) as exc:
                reason = f"record construction error: {exc}"
        attempts.append(
            {
                "source_row_index": index,
                "source_row_id": row_id,
                "prompt_sha256": text_sha256(result.prompt),
                "accepted": trace_id is not None,
                "trace_id": trace_id,
                "response_sha256": result.response_sha256,
                "response_model": result.response_model,
                "reason": "" if trace_id is not None else reason,
            }
        )

    try:
        if legacy_output:
            assert trace_records_sidecar is not None
            legacy_rows = []
            for record in records:
                reasoning = "\n\n".join(
                    segment.content or ""
                    for segment in record.segments
                    if segment.kind == "reasoning"
                ).strip()
                answer = next(
                    segment.content or ""
                    for segment in record.segments
                    if segment.kind == "final_answer"
                )
                prompt = "\n".join(message.content for message in record.context)
                legacy_rows.append(
                    {
                        "prompt": prompt,
                        "thinking": reasoning,
                        "answer": answer,
                        "meta": {
                            "teacher": record.producer.model_id,
                            "trace_record_hash": record.trace_hash,
                            "trace_record_ref": trace_records_sidecar.name,
                            "review_status": "pending",
                        },
                    }
                )
            write_trace_records(records, trace_records_sidecar)
            write_jsonl_artifact(legacy_rows, out)
        else:
            write_trace_records(records, out)
        write_json_atomic(
            {
                "report_version": "1.0.0",
                "created_at": stamp,
                "input_ref": prompts_path.name,
                "input_sha256": artifact_hash,
                "backend": backend,
                "provider_id": provider_id,
                "model_id": model,
                "requested_policy_sha256": canonical_sha256(
                    requested_policy.model_dump(mode="json")
                ),
                "output_format": "legacy" if legacy_output else "trace_record",
                "trace_records_ref": (
                    trace_records_sidecar.name if trace_records_sidecar is not None else out.name
                ),
                "total_rows": len(selected_rows),
                "accepted": len(records),
                "rejected": len(selected_rows) - len(records),
                "attempts": attempts,
            },
            resolved_report,
        )
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    if legacy_output:
        typer.echo(
            "WARNING: --legacy-output rows are unsealed and non-trainable; review the "
            f"pending TraceRecords in {trace_records_sidecar} instead.",
            err=True,
        )
    typer.echo(
        f"rows {len(selected_rows)} | accepted {len(records)} pending review | "
        f"rejected {len(selected_rows) - len(records)} | report {resolved_report} -> {out}",
        err=True,
    )
    typer.echo(str(out))


@app.command("train-run")
def train_run(
    config_path: Path,
    allow_unsealed_direct_execution: bool = typer.Option(
        False,
        "--allow-unsealed-direct-execution",
        help="Development-only escape hatch. This path has no sealed RunPlan, managed-worker "
        "lineage, or reproducibility guarantee.",
    ),
    dataset_path: Optional[Path] = typer.Option(None, "--dataset-path", help="Override the config's dataset_path (e.g. the train split)."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", help="Override where the adapter/checkpoints are written."),
    base_model: Optional[str] = typer.Option(None, "--base-model", help="Override the base model."),
    cpu_toy: bool = typer.Option(False, "--cpu-toy", help="Run the tiny CPU smoke path (a small model, a few steps, no GPU/bitsandbytes)."),
    max_steps: Optional[int] = typer.Option(None, "--max-steps", help="Cap the number of training steps."),
    attn_implementation: Optional[str] = typer.Option(None, "--attn-implementation", help="Attention backend (eager | sdpa | flash_attention_2). Default auto: on Blackwell/sm_120 the fused flash/mem-efficient SDPA is disabled (it deadlocks the first backward there) and the math SDPA path is used."),
    optim: Optional[str] = typer.Option(None, "--optim", help="Optimizer (e.g. adamw_torch | paged_adamw_8bit). 'paged_adamw_8bit' pages optimizer state to host RAM under pressure - spike-safe on a tight GPU."),
    use_liger: bool = typer.Option(False, "--use-liger", help="Fuse the cross-entropy loss (Liger) to drop the full-vocab logits memory spike at long sequence_len. Needs the 'liger-kernel' package; Blackwell support unverified."),
    memory_efficient: bool = typer.Option(False, "--memory-efficient", help="Shortcut for a tight GPU: enable the memory-saving levers (paged optimizer + fused Liger loss). Explicit --optim / --use-liger override it."),
    save_steps: Optional[int] = typer.Option(
        None,
        "--save-steps",
        help="Legacy option; currently refused because exact checkpoint resume is unsupported.",
    ),
    save_total_limit: Optional[int] = typer.Option(
        None,
        "--save-total-limit",
        help="Legacy option; currently refused because exact checkpoint resume is unsupported.",
    ),
):
    """Development-only direct trainer entry point (opt-in [train] extra): read a CorpusStudio
    training config + dataset, build a TRL SFTTrainer with peft LoRA (4-bit QLoRA on GPU), train, and
    save the final adapter + tokenizer. Intermediate checkpoints are refused until exact resume
    lineage is implemented. Preflighted by train-check - refuses with an install
    hint if the runtime is missing. Progress ('[step/total]') goes to stderr; the JSON result to stdout.

    A real GPU QLoRA cannot be run without a CUDA GPU + bitsandbytes; --cpu-toy proves the pipeline on
    CPU. Shipping clients use platform-plan -> platform-run; this command refuses unless the caller
    explicitly acknowledges its unsealed, non-reproducible status. Exit 2 on refusal or when the
    runtime cannot run the request."""

    if not allow_unsealed_direct_execution:
        typer.echo(
            "REFUSED: train-run is UNSEALED_DIRECT_EXECUTION / NON_REPRODUCIBLE / "
            "NO_PLATFORM_LINEAGE. Use platform-plan followed by platform-run. For isolated "
            "development only, pass --allow-unsealed-direct-execution.",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo(
        "WARNING: UNSEALED_DIRECT_EXECUTION | NON_REPRODUCIBLE | NO_PLATFORM_LINEAGE",
        err=True,
    )

    from corpus_studio.training.trainer import (
        TrainerError,
        load_run_config_from_file,
        run_training,
    )

    # --memory-efficient is a shortcut; explicit --optim / --use-liger win. None = fall back to the
    # config's value (a bool flag can't distinguish "unset" from "false", so pass None when unset).
    resolved_optim = optim or ("paged_adamw_8bit" if memory_efficient else None)
    resolved_liger = True if (use_liger or memory_efficient) else None
    try:
        run_config = load_run_config_from_file(
            config_path,
            dataset_path=str(dataset_path) if dataset_path else None,
            output_dir=str(output_dir) if output_dir else None,
            base_model=base_model,
            cpu_toy=cpu_toy,
            max_steps=max_steps,
            attn_implementation=attn_implementation,
            optim=resolved_optim,
            use_liger=resolved_liger,
        )
    except (TrainerError, ValueError, json.JSONDecodeError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    if save_steps is not None or save_total_limit is not None:
        typer.echo(
            "Intermediate checkpoints are unsupported until exact resume compatibility and "
            "checkpoint lineage are implemented.",
            err=True,
        )
        raise typer.Exit(code=2)

    def _progress(step: int, total: int, loss: Optional[float]) -> None:
        line = f"[{step}/{total}] step" + (f" loss={loss:.4f}" if loss is not None else "")
        typer.echo(line, err=True)

    try:
        result = run_training(run_config, progress_callback=_progress)
    except TrainerError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    payload = result.model_dump(mode="json")
    payload.update(
        {
            "execution_mode": "UNSEALED_DIRECT_EXECUTION",
            "reproducibility": "NON_REPRODUCIBLE",
            "platform_lineage": "NO_PLATFORM_LINEAGE",
        }
    )
    typer.echo(json.dumps(payload, indent=2))


@app.command("train-merge")
def train_merge(
    adapter_path: Path,
    base_model: Optional[str] = typer.Option(None, "--base-model", help="Base to merge into (default: the adapter's recorded base)."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", help="Where to write the merged model (default: <adapter>/../merged)."),
    strategy: str = typer.Option("auto", "--strategy", help="auto | gpu | cpu | adapter-only. auto = gpu->cpu->adapter-only."),
):
    """Merge a trained LoRA adapter into its base model, with a fallback for small-VRAM cards: a 7B
    fp16 merge (~14 GB) won't fit a 12 GB GPU, so `auto` tries GPU -> CPU-offload -> adapter-only (serve
    base+adapter unmerged). Progress -> stderr; the JSON result -> stdout. Exit 2 if every strategy fails."""

    from corpus_studio.training.merge import MergeError, merge_adapter

    def _progress(message: str) -> None:
        typer.echo(message, err=True)

    try:
        result = merge_adapter(
            adapter_path,
            base_model=base_model,
            output_dir=str(output_dir) if output_dir else None,
            strategy=strategy,
            progress=_progress,
        )
    except MergeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(result.model_dump_json(indent=2))


@app.command("model-card")
def model_card(
    adapter_path: Path,
    base_model: Optional[str] = typer.Option(None, "--base-model", help="Override the base model recorded in the adapter."),
    config_path: Optional[Path] = typer.Option(None, "--config", help="A CorpusStudio training config JSON to fold in (format / seq-len / lr / seed)."),
    eval_report: Optional[Path] = typer.Option(None, "--eval-report", help="An eval-run report JSON to attach as the card's Evaluation section (metric + score + the exact decode). Omit and the card honestly says 'not evaluated'."),
    output: Optional[Path] = typer.Option(None, "--output", help="Write the card here (default: print to stdout). train-run already writes <adapter>/MODEL_CARD.md."),
):
    """Render a Markdown model card for a trained LoRA adapter: the base model (+ the reminder that ITS
    license governs the result), the LoRA hyper-parameters (read from the adapter's adapter_config.json),
    the training settings, and honesty notes. train-run already writes MODEL_CARD.md next to the adapter;
    this regenerates it (e.g. with a training config or a base-model override). Reads only local files."""

    from corpus_studio.training.model_card import build_model_card

    training_config = None
    if config_path is not None:
        try:
            training_config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError) as exc:
            typer.echo(f"Could not read the training config {config_path}: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    evaluation = None
    if eval_report is not None:
        try:
            evaluation = json.loads(Path(eval_report).read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError) as exc:
            typer.echo(f"Could not read the eval report {eval_report}: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    card = build_model_card(
        adapter_path,
        base_model=base_model,
        training_config=training_config,
        evaluation=evaluation,
        generated_at=_utc_now_iso(),
    )

    if output is not None:
        try:
            Path(output).write_text(card, encoding="utf-8")
        except OSError as exc:
            typer.echo(f"Could not write the model card to {output}: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        typer.echo(str(output))
    else:
        typer.echo(card)


@app.command("model-fetch")
def model_fetch(
    repo_id: str,
    local_dir: Optional[Path] = typer.Option(None, "--local-dir", help="Download here (default: the HF cache, so `train-run --base-model <repo>` finds it offline)."),
    revision: Optional[str] = typer.Option(None, "--revision", help="Branch / tag / commit to fetch."),
    allow: Optional[list[str]] = typer.Option(None, "--allow", help="Restrict to these glob(s), e.g. --allow '*.safetensors' (the model card + *.json are always kept so it loads and its license is readable). Repeatable."),
):
    """Reliably download a base model from the Hugging Face Hub - RESUMABLE, so it survives dropped
    connections - and report its LICENSE. Prefer MIT/Apache/permissive base models: the base model's
    license governs what you can do with the trained result (data availability != permission). JSON
    result -> stdout, progress -> stderr; exit 2 if the fetch fails or the training runtime is missing."""

    from corpus_studio.training.model_fetch import fetch_model

    def _progress(message: str) -> None:
        typer.echo(message, err=True)

    try:
        result = fetch_model(
            repo_id,
            local_dir=str(local_dir) if local_dir else None,
            revision=revision,
            allow_patterns=list(allow) if allow else None,
            progress=_progress,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

    if not result.license_permissive:
        typer.echo(
            f"WARNING: License: {result.license or 'none declared'} - not clearly permissive; review before training.",
            err=True,
        )
    typer.echo(result.model_dump_json(indent=2))


@app.command("training-compat")
def training_compat(
    schema: str = typer.Option(..., "--schema", help="Dataset schema id."),
    target: str = typer.Option("axolotl_yaml", "--target", help="Training config target."),
    dataset_format: Optional[str] = typer.Option(
        None, "--format", help="Training data format label. Defaults to the schema id."
    ),
):
    """Report training-config compatibility warnings without generating a config."""
    try:
        load_builtin_schema(schema)
        normalized_target = normalize_training_config_target(target)
    except (ValueError, ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    warnings = training_compatibility_warnings(
        schema_id=schema,
        dataset_format=dataset_format or schema,
        target=normalized_target,
    )
    typer.echo(
        json.dumps(
            {
                "schema": schema,
                "target": normalized_target,
                "format": dataset_format or schema,
                "compatible": len(warnings) == 0,
                "warnings": warnings,
            },
            indent=2,
        )
    )


@app.command("preference-export")
def preference_export(
    input_path: Path,
    output_path: Path = typer.Option(..., "--output-path", help="Write the reshaped JSONL."),
    export_format: str = typer.Option("dpo", "--format", help="Target format: dpo, kto, or reward."),
    drop_degenerate: bool = typer.Option(
        False,
        "--drop-degenerate",
        help="Exclude empty or identical chosen/rejected pairs before export.",
    ),
):
    """Export preference rows into a trainer-ready format (DPO/KTO/reward)."""
    from corpus_studio.storage.examples_writer import targets_examples_dataset

    # Single-writer invariant (#873): preference-export writes a deliverable at an arbitrary
    # --output-path, so it must never target a project's examples.jsonl, whatever spelling
    # or link the path uses. Only the sanctioned writers (examples-append, import-commit,
    # ...) change examples.jsonl, under the writer lock, with validation and an undo version.
    if targets_examples_dataset(output_path):
        typer.echo(
            "Refusing to write examples.jsonl: preference-export writes a training "
            "deliverable, not the project's dataset. Choose a different --output-path "
            "(author examples.jsonl with examples-append).",
            err=True,
        )
        raise typer.Exit(code=2)

    report = validate_jsonl_file(input_path, "preference")
    _exit_if_invalid(report)

    rows = list(read_jsonl(input_path))

    # Enforce the export gate BEFORE writing the deliverable, exactly as `export` does:
    # block on high-severity PII/secrets (and empty input / schema). A private key in a
    # preference dataset must not be exported. Quality issues only warn.
    from corpus_studio.gates.models import GateStatus

    export_gate = run_export_gates(rows, "preference")
    if export_gate.overall_status == GateStatus.BLOCK:
        typer.echo("Export blocked by the export gate:", err=True)
        for gate_result in export_gate.results:
            if gate_result.status == GateStatus.BLOCK:
                typer.echo(f"  [{gate_result.name}] {gate_result.message}", err=True)
        raise typer.Exit(code=2)

    pair_issues = analyze_preference_pairs(rows)

    export_rows = drop_degenerate_pairs(rows) if drop_degenerate else rows
    dropped = len(rows) - len(export_rows)

    try:
        exported = export_preference(export_rows, export_format)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    _write_deliverable_jsonl(exported, output_path)
    typer.echo(
        json.dumps(
            {
                "format": export_format.strip().lower(),
                "input_rows": len(rows),
                "exported_source_rows": len(export_rows),
                "output_rows": len(exported),
                "dropped_degenerate": dropped,
                "pair_issues": pair_issues.model_dump(),
                "output_path": str(output_path),
                "warnings": _build_preference_warnings(pair_issues, drop_degenerate, dropped),
            },
            indent=2,
        )
    )


@app.command("dataset-card")
def dataset_card(
    project_dir: Path,
    output_path: Optional[Path] = typer.Option(
        None, "--output-path", help="Write the rendered Markdown card."
    ),
    schema: Optional[str] = typer.Option(
        None, "--schema", help="Schema id override. Defaults to the project schema."
    ),
    export_dir: Optional[Path] = typer.Option(
        None,
        "--export-dir",
        help="Export directory holding splits/ and evaluation/ for this project.",
    ),
):
    """Build an inspectable dataset card from a project's existing artifacts."""

    project_file = project_dir / "project.json"
    if not project_file.exists():
        typer.echo(f"Project metadata was not found: {project_file}", err=True)
        raise typer.Exit(code=1)

    try:
        metadata = json.loads(project_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        typer.echo(f"Project metadata is not valid JSON: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    schema_id = schema or metadata.get("schema_id")
    if not schema_id:
        typer.echo("Project metadata is missing a schema id.", err=True)
        raise typer.Exit(code=1)

    try:
        dataset_schema = load_builtin_schema(schema_id)
    except (ValueError, ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    examples_path = project_dir / "examples.jsonl"
    try:
        rows = list(read_jsonl(examples_path)) if examples_path.exists() else []
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    resolved_export_dir = export_dir or (
        _repo_relative_path("CORPUS_STUDIO_EXPORT_DIR", Path("exports")) / project_dir.name
    )
    splits = _load_split_counts(resolved_export_dir)
    evaluation = _load_latest_evaluation_summary(resolved_export_dir)

    card = build_dataset_card(
        project_id=metadata.get("id", project_dir.name),
        project_name=metadata.get("name", project_dir.name),
        schema=dataset_schema,
        rows=rows,
        created_at=metadata.get("created_at"),
        updated_at=metadata.get("updated_at"),
        splits=splits,
        evaluation=evaluation,
    )
    markdown = render_dataset_card_markdown(card)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")

    typer.echo(
        json.dumps(
            {
                "output_path": str(output_path) if output_path is not None else None,
                "markdown": markdown,
                "warnings": card.warnings,
                "card": card.model_dump(),
            },
            indent=2,
        )
    )


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0

    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _load_split_counts(export_dir: Path) -> Optional[DatasetCardSplits]:
    split_dir = export_dir / "splits"
    train_path = split_dir / "train.jsonl"
    validation_path = split_dir / "validation.jsonl"
    test_path = split_dir / "test.jsonl"
    if not any(path.exists() for path in (train_path, validation_path, test_path)):
        return None

    return DatasetCardSplits(
        train=_count_jsonl_rows(train_path),
        validation=_count_jsonl_rows(validation_path),
        test=_count_jsonl_rows(test_path),
    )


def _load_latest_evaluation_summary(export_dir: Path) -> Optional[DatasetCardEvaluation]:
    evaluation_dir = export_dir / "evaluation"
    if not evaluation_dir.is_dir():
        return None

    reports = sorted(
        evaluation_dir.glob("*_evaluation_report.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for report_path in reports:
        try:
            report = EvaluationReport.model_validate_json(
                report_path.read_text(encoding="utf-8")
            )
        except (ValidationError, json.JSONDecodeError, OSError):
            continue
        return DatasetCardEvaluation.from_report(report, source_report=report_path.name)

    return None


def _refuse_frontier_allow_teachers(entries: Optional[list[str]]) -> None:
    """Exit 1 when any --allow-teacher entry names a frontier model or provider (Claude, OpenAI,
    Google). Their output can never be declared trainable-clean, so the flag must not clear it."""
    from corpus_studio.gates.provenance_gate import (
        frontier_allowlist_keys,
        frontier_allowlist_refusal,
    )

    names = [entry.strip() for entry in entries or [] if entry.strip()]
    refused = frontier_allowlist_keys(names)
    if refused:
        typer.echo(frontier_allowlist_refusal(refused), err=True)
        raise typer.Exit(code=1)


@app.command()
def export(
    input_path: Path,
    output_path: Path,
    schema: str,
    dedupe: bool = typer.Option(
        False,
        "--dedupe",
        help="Drop exact and normalized-duplicate rows before export.",
    ),
    drop_low_information: bool = typer.Option(
        False,
        "--drop-low-information",
        help="Drop rows below the low-information token threshold.",
    ),
    redact_pii: bool = typer.Option(
        False,
        "--redact-pii",
        help="Mask detected PII/secrets (emails, SSNs, keys/tokens, cards) in the EXPORT with typed "
        "[REDACTED:kind] placeholders. Masks known high-precision patterns only - NOT a guarantee of "
        "de-identification. Writes a redaction manifest; never rewrites the input.",
    ),
    check_provenance: bool = typer.Option(
        False,
        "--check-provenance",
        help="Run the per-row provenance gate before writing: BLOCK the export (exit 2) if any row's "
        "declared meta.teacher is a provider you can't train on (e.g. Anthropic/OpenAI). Loads the "
        "project's provenance_allowlist.json (next to the input) and any --allow-teacher entries.",
    ),
    provenance_strict: bool = typer.Option(
        False,
        "--provenance-strict",
        help="With --check-provenance, also BLOCK on rows whose provenance is unknown (default: warn).",
    ),
    allow_teacher: Optional[list[str]] = typer.Option(
        None,
        "--allow-teacher",
        help="Declare a teacher/provider trainable-clean for --check-provenance (e.g. z-ai/glm-5.2). Repeatable.",
    ),
    export_format: str = typer.Option(
        "jsonl",
        "--format",
        help="Output format: jsonl (default, model-ready, all schemas), csv/tsv, or parquet. CSV/TSV is a "
        "flat-schema convenience - a schema with chat messages or nested objects is refused (use jsonl/parquet); "
        "scalar list fields (e.g. tags) are written as a '; '-joined cell. Parquet is columnar and supports "
        "every schema (chat/nested included) but needs the optional [parquet] extra.",
    ),
):
    """Validate and export a JSONL file, optionally cleaning it first."""
    _refuse_frontier_allow_teachers(allow_teacher)
    # Single-writer invariant: the engine must never write the dataset's source of truth
    # (examples.jsonl) -- the desktop is its only writer. `export` writes an arbitrary
    # --output, so refuse the canonical name here too (every other engine write path guards
    # it; see hf-import above). casefold (NOT normcase, a no-op on Linux) so `Examples.jsonl`
    # can't slip past on a case-insensitive filesystem; refusing it on Linux too is safe.
    if output_path.name.casefold() == "examples.jsonl":
        typer.echo(
            "Refusing to write examples.jsonl: export writes a training deliverable, not the "
            "project's dataset. Choose a different --output (author examples.jsonl with "
            "examples-append).",
            err=True,
        )
        raise typer.Exit(code=2)
    export_format = export_format.strip().lower()
    if export_format not in ("jsonl", "csv", "tsv", "parquet"):
        typer.echo(
            f"Unknown --format '{export_format}'; expected jsonl, csv, tsv, or parquet.", err=True
        )
        raise typer.Exit(code=1)

    # Parquet needs the optional pyarrow extra - fail fast with the install hint
    # before any validation/cleaning work so no partial output is written.
    if export_format == "parquet":
        from corpus_studio.parquet_support import PARQUET_INSTALL_HINT, parquet_available

        if not parquet_available():
            typer.echo(PARQUET_INSTALL_HINT, err=True)
            raise typer.Exit(code=1)

    report = validate_jsonl_file(input_path, schema)
    _exit_if_invalid(report)

    # Fail fast: a nested schema can't become flat columns. Check before any work so
    # the message is immediate and no partial output is written.
    tabular_schema = None
    if export_format in ("csv", "tsv"):
        tabular_schema = load_builtin_schema(schema)
        exportable, blocking = schema_is_csv_exportable(tabular_schema)
        if not exportable:
            typer.echo(
                f"Cannot export schema '{schema}' to {export_format}: field(s) {blocking} are nested "
                "(chat messages / objects / lists of objects) and can't become flat columns. "
                "Export as JSONL instead.",
                err=True,
            )
            raise typer.Exit(code=2)

    # Enforce the export gate BEFORE writing the deliverable: block on PII/secrets (and
    # empty input / schema). Quality issues (duplicates / low-information) only warn - the
    # optional cleaning pass handles those. This is what makes "export blocks on PII" true.
    from corpus_studio.gates.models import GateStatus

    rows = list(read_jsonl(input_path))

    # Opt-in redaction runs BEFORE the export gate so masking the known PII/secret patterns is what
    # lets a blocked-on-PII dataset export (with the secrets masked) rather than being refused. It is a
    # known-pattern safety net, not de-identification - the manifest records what was masked.
    redaction_result = None
    if redact_pii:
        rows, redaction_result = redact_rows(rows)

    export_gate = run_export_gates(rows, schema)
    if export_gate.overall_status == GateStatus.BLOCK:
        typer.echo("Export blocked by the export gate:", err=True)
        for gate_result in export_gate.results:
            if gate_result.status == GateStatus.BLOCK:
                typer.echo(f"  [{gate_result.name}] {gate_result.message}", err=True)
        raise typer.Exit(code=2)

    warnings: list[str] = []

    # Opt-in per-row provenance enforcement: refuse to write a training deliverable that contains
    # rows generated by a provider you can't train on (the licensing counterpart to the PII gate).
    # Runs on the same rows the deliverable is built from; BLOCK exits before any write.
    provenance_result = None
    if check_provenance:
        from corpus_studio.gates.provenance_gate import (
            load_provenance_allowlist,
            render_provenance_gate_text,
            run_provenance_gate,
        )

        provenance_allowlist = load_provenance_allowlist(input_path.parent)
        for teacher_entry in allow_teacher or []:
            teacher_name = teacher_entry.strip()
            if teacher_name:
                provenance_allowlist.setdefault(teacher_name, "allow-listed via --allow-teacher")

        provenance_result = run_provenance_gate(
            rows,
            allowlist=provenance_allowlist,
            strict=provenance_strict,
            target=str(input_path),
        )
        if provenance_result.overall_status == GateStatus.BLOCK:
            typer.echo("Export blocked by the provenance gate:", err=True)
            typer.echo(render_provenance_gate_text(provenance_result), err=True)
            raise typer.Exit(code=2)
        if provenance_result.overall_status == GateStatus.WARN:
            warnings.append(
                f"Provenance: {provenance_result.unknown_rows} row(s) have unknown provenance "
                "(quarantine-until-verified). Re-run with --provenance-strict to block them."
            )

    # csv/tsv/parquet share the entire validate/redact/gate/clean pipeline above; only
    # the writer differs. tabular_schema is set (and proven flat) for csv/tsv; parquet
    # is columnar and needs no flat-schema gate (it represents nested types natively).
    tabular_columns: list[str] | None = None
    delimiter = "\t" if export_format == "tsv" else ","
    is_parquet = export_format == "parquet"
    if is_parquet:
        from corpus_studio.exporters.parquet_exporter import write_parquet

    if dedupe or drop_low_information:
        kept, clean_result = clean_rows(
            rows,
            dedupe=dedupe,
            drop_low_information=drop_low_information,
        )
        if is_parquet:
            _, tabular_columns = write_parquet(kept, output_path)
        elif tabular_schema is not None:
            _, tabular_columns = write_tabular(kept, output_path, tabular_schema, delimiter)
        else:
            write_jsonl(kept, output_path)

        manifest_path = output_path.with_name(output_path.name + ".cleaning_manifest.json")
        manifest_path.write_text(
            clean_result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

        payload = {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "format": export_format,
            "cleaned": True,
            "input_rows": clean_result.input_rows,
            "output_rows": clean_result.kept_rows,
            "removed_rows": clean_result.removed_rows,
            "removed_exact_duplicates": clean_result.removed_exact_duplicates,
            "removed_normalized_duplicates": clean_result.removed_normalized_duplicates,
            "removed_low_information": clean_result.removed_low_information,
            "manifest_path": str(manifest_path),
            "warnings": warnings,
        }
    else:
        # Verbatim copy, but still surface remaining duplicates so the quality
        # surfaces are not purely advisory when the deliverable is produced.
        quality = build_basic_quality_report(rows)
        if is_parquet:
            _, tabular_columns = write_parquet(rows, output_path)
        elif tabular_schema is not None:
            _, tabular_columns = write_tabular(rows, output_path, tabular_schema, delimiter)
        elif redaction_result is not None:
            # Redaction changed the rows, so the deliverable is the redacted rows - not an input copy.
            write_jsonl(rows, output_path)
        else:
            export_jsonl(input_path, output_path)
        if quality.duplicate_exact_count or quality.duplicate_normalized_count:
            warnings.append(
                f"Exported without cleaning: {quality.duplicate_exact_count} exact and "
                f"{quality.duplicate_normalized_count} normalized duplicate row(s) remain. "
                "Re-run with --dedupe to remove them."
            )
        payload = {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "format": export_format,
            "cleaned": False,
            "input_rows": quality.example_count,
            "output_rows": quality.example_count,
            "removed_rows": 0,
            "warnings": warnings,
        }

    if tabular_columns is not None:
        payload["columns"] = tabular_columns

    if provenance_result is not None:
        # The export only reaches here when the verdict was not BLOCK (else it exited above),
        # so this records that the deliverable passed the provenance check (PASS or WARN).
        payload["provenance_checked"] = True
        payload["provenance_status"] = provenance_result.overall_status.value
        payload["quarantined_rows"] = provenance_result.quarantined_rows
        payload["unknown_provenance_rows"] = provenance_result.unknown_rows

    if redaction_result is not None:
        redaction_manifest_path = output_path.with_name(
            output_path.name + ".redaction_manifest.json"
        )
        redaction_manifest_path.write_text(
            redaction_result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        payload["redacted"] = True
        payload["redacted_spans"] = redaction_result.redacted_spans
        payload["redacted_rows"] = redaction_result.redacted_rows
        payload["redaction_manifest_path"] = str(redaction_manifest_path)
        if redaction_result.redacted_spans:
            warnings.append(
                f"Redacted {redaction_result.redacted_spans} PII/secret span(s) across "
                f"{redaction_result.redacted_rows} row(s) with [REDACTED:kind] placeholders. Known "
                "high-precision patterns only - NOT a guarantee of de-identification; review before publishing."
            )

    typer.echo(json.dumps(payload, indent=2))


@app.command("arena-run")
def arena_run(
    input_path: Path,
    models: list[str] = typer.Option(..., "--model", help="Model to run (repeatable)."),
    backend: str = typer.Option("ollama", "--backend", help="ollama or openai-compatible."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Override provider base URL."),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="CORPUS_STUDIO_API_KEY",
        help="Optional API key (or set CORPUS_STUDIO_API_KEY to keep it out of shell history / ps).",
    ),
    output_path: Optional[Path] = typer.Option(None, "--output-path", help="Write report JSON."),
    project_dir: Optional[Path] = typer.Option(None, "--project-dir", help="Save under arena_reports/."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum prompts to run."),
    timeout_seconds: int = typer.Option(120, "--timeout-seconds"),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Evaluator model that ranks responses."),
    judge_backend: str = typer.Option("ollama", "--judge-backend", help="Judge backend."),
    judge_base_url: Optional[str] = typer.Option(None, "--judge-base-url", help="Judge provider base URL."),
    judge_api_key: Optional[str] = typer.Option(
        None,
        "--judge-api-key",
        envvar="CORPUS_STUDIO_JUDGE_API_KEY",
        help="Judge API key (or set CORPUS_STUDIO_JUDGE_API_KEY).",
    ),
):
    """Run a prompt suite across several models and capture responses side by side.

    With ``--judge-model`` an evaluator model scores the responses and picks a
    winner. Judging is an evaluator activity, so evaluator-only providers
    (OpenAI/Anthropic) are permitted as the judge.
    """

    try:
        prompts = load_prompt_suite(input_path)
    except (ValueError, json.JSONDecodeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if not prompts:
        typer.echo("No prompts found in the suite (need rows with a non-empty 'prompt').", err=True)
        raise typer.Exit(code=1)

    unique_models = list(dict.fromkeys(name.strip() for name in models if name.strip()))
    if not unique_models:
        typer.echo("Provide at least one --model.", err=True)
        raise typer.Exit(code=1)

    try:
        model_backends = [
            (
                model,
                _build_backend(
                    backend=backend,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_seconds=timeout_seconds,
                ),
            )
            for model in unique_models
        ]
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    # Resolve a policy per generation model (arena responses are non-trainable, so this
    # authorizes each as an EVALUATION participant) and gate the run - a provider blocked from
    # the evaluator role cannot generate arena responses.
    gen_provider = infer_provider_id(backend, base_url)
    gen_overrides = load_overrides(input_path.parent)
    gen_policies: dict[str, Any] = {
        model: resolve_policy(
            gen_provider,
            model_id=model,
            route_id=(model if gen_provider == "openrouter" else None),
            overrides=gen_overrides,
        )
        for model in unique_models
    }
    try:
        report = run_arena(
            prompts, model_backends, limit=limit, generated_at=_utc_now_iso(), policies=gen_policies
        )
    except ProviderPolicyError as exc:
        typer.echo(f"Provider policy blocked arena generation: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if judge_model is not None:
        judge_provider = infer_provider_id(judge_backend, judge_base_url)
        judge_route = judge_model if judge_provider == "openrouter" else None
        judge_policy = resolve_policy(
            judge_provider,
            model_id=judge_model,
            route_id=judge_route,
            overrides=load_overrides(input_path.parent),
        )
        try:
            judge_client = _build_backend(
                backend=judge_backend,
                model=judge_model,
                base_url=judge_base_url,
                api_key=judge_api_key,
                timeout_seconds=timeout_seconds,
            )
            report = judge_arena(report, judge_client, judge_model, policy=judge_policy)
        except ProviderPolicyError as exc:
            typer.echo(f"Provider policy blocked judging: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc

    payload = report.model_dump_json(indent=2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")
    if project_dir is not None:
        save_arena_report(project_dir, report, input_path.stem)

    typer.echo(payload)


@app.command("provider-policy")
def provider_policy(
    provider: Optional[str] = typer.Option(None, "--provider", help="Show one provider's effective policy."),
    model: Optional[str] = typer.Option(None, "--model", help="Model id (for local approval scope)."),
    route: Optional[str] = typer.Option(None, "--route", help="OpenRouter route id."),
    project_dir: Optional[Path] = typer.Option(None, "--project-dir", help="Apply this project's overrides."),
):
    """Show effective provider role policies (with any project overrides applied)."""

    overrides = load_overrides(project_dir) if project_dir is not None else {}
    if provider is not None:
        route_id = route or (model if provider == "openrouter" else None)
        policy = resolve_policy(provider, model_id=model, route_id=route_id, overrides=overrides)
        typer.echo(policy.model_dump_json(indent=2))
        return

    policies = {
        provider_id: resolve_policy(provider_id, overrides=overrides).model_dump(mode="json")
        for provider_id in DEFAULT_PROVIDER_POLICIES
    }
    typer.echo(json.dumps({"providers": policies}, indent=2))


@app.command("provider-approve")
def provider_approve(
    provider: str = typer.Option(..., "--provider", help="Provider id (e.g. ollama, openrouter)."),
    project_dir: Path = typer.Option(..., "--project-dir", help="Where to write the approval override."),
    model: Optional[str] = typer.Option(None, "--model", help="Model id to approve."),
    route: Optional[str] = typer.Option(None, "--route", help="OpenRouter route id to approve."),
    revoke: bool = typer.Option(False, "--revoke", help="Remove the approval instead."),
):
    """Approve (or revoke) trainable generation for a specific local model/route."""

    route_id = route or (model if provider == "openrouter" else None)

    if revoke:
        removed = revoke_generation(project_dir, provider, model_id=model, route_id=route_id)
        typer.echo(json.dumps({"revoked": removed, "provider": provider, "model": model, "route": route_id}))
        return

    # A provider that is evaluator-only by role cannot be approved for generation.
    resolved = resolve_policy(provider, model_id=model, route_id=route_id)
    generator_allowed = (
        ProviderRole.TRAINABLE_OUTPUT_GENERATOR in resolved.allowed_roles
        and ProviderRole.TRAINABLE_OUTPUT_GENERATOR not in resolved.blocked_roles
    )
    if not generator_allowed:
        typer.echo(
            f"{provider} is evaluator-only and cannot be approved for trainable generation.",
            err=True,
        )
        raise typer.Exit(code=2)

    key = approve_generation(project_dir, provider, model_id=model, route_id=route_id)
    effective = resolve_policy(
        provider, model_id=model, route_id=route_id, overrides=load_overrides(project_dir)
    )
    typer.echo(
        json.dumps(
            {
                "approved_key": key,
                "can_generate_trainable": effective.can_generate_trainable(),
                "requires_human_review": effective.requires_human_review,
            }
        )
    )


@app.command("gate-thresholds")
def gate_thresholds(project_dir: Path):
    """Show the effective gate thresholds for a project.

    Defaults merged with any project-local gate_thresholds.json. Edit that file
    (create it with these keys) to customize how gates block/warn.
    """

    from corpus_studio.gates.models import load_gate_thresholds

    typer.echo(load_gate_thresholds(project_dir).model_dump_json(indent=2))


@app.command("gate-thresholds-set")
def gate_thresholds_set(
    project_dir: Path,
    values_json: str = typer.Option(
        ...,
        "--values-json",
        help="GateThresholds as a JSON object. Validated (ranges/finite) before writing; an invalid "
        "value is rejected rather than written.",
    ),
):
    """Validate and write a project's ``gate_thresholds.json`` from a JSON payload.

    The whole object is validated through the ``GateThresholds`` model, so an out-of-range or
    non-finite value is refused (exit 1) instead of producing a broken threshold file.
    """
    from pydantic import ValidationError

    from corpus_studio.gates.models import GateThresholds, save_gate_thresholds

    try:
        data = json.loads(values_json)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object of threshold values.")
        thresholds = GateThresholds(**data)
    except (json.JSONDecodeError, ValueError, ValidationError) as exc:
        typer.echo(f"Invalid gate thresholds: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    path = save_gate_thresholds(project_dir, thresholds)
    typer.echo(json.dumps({"path": str(path), "thresholds": thresholds.model_dump()}, indent=2))


@app.command("provenance-allowlist-set")
def provenance_allowlist_set(
    project_dir: Path,
    allow: list[str] = typer.Option(
        [],
        "--allow",
        help="Add/update an entry as 'teacher=note' (or just 'teacher'); repeatable.",
    ),
    remove: list[str] = typer.Option(
        [], "--remove", help="Remove a teacher from the allowlist; repeatable."
    ),
    values_json: Optional[str] = typer.Option(
        None,
        "--values-json",
        help="Replace the ENTIRE allowlist with this JSON object {teacher: note}. Mutually "
        "exclusive with --allow/--remove.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the resulting allowlist as JSON."),
):
    """Validate and write a project's provenance_allowlist.json - the setter counterpart to the
    provenance-gate reader.

    The allow-list maps a teacher/provider to a short license note; a LISTED teacher passes the
    provenance gate (the note is documentation, not the approval - presence is). Manage it
    incrementally with --allow 'teacher=note' / --remove 'teacher', or replace it wholesale with
    --values-json. Invalid input (an empty teacher, a non-string note) is refused (exit 1) rather than
    written, so the fail-closed provenance gate can never be weakened by a broken file. A teacher
    naming a Claude (Anthropic), OpenAI or Google model or provider is refused the same way: their
    output is evaluator-only and can never be allow-listed as training data.
    """
    from corpus_studio.gates.provenance_gate import (
        frontier_allowlist_keys,
        frontier_allowlist_refusal,
        load_provenance_allowlist,
        save_provenance_allowlist,
    )

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    if values_json is not None and (allow or remove):
        typer.echo("--values-json cannot be combined with --allow/--remove.", err=True)
        raise typer.Exit(code=1)
    if values_json is None and not (allow or remove):
        typer.echo("Nothing to do: provide --allow/--remove, or --values-json.", err=True)
        raise typer.Exit(code=1)

    before = load_provenance_allowlist(project_dir)
    attempted_removes: list[str] = []

    if values_json is not None:
        try:
            data = json.loads(values_json)
        except json.JSONDecodeError as exc:
            typer.echo(f"Invalid --values-json: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        if not isinstance(data, dict):
            typer.echo("--values-json must be a JSON object of {teacher: note}.", err=True)
            raise typer.Exit(code=1)
        allowlist: dict[str, str] = {}
        for key, value in data.items():
            teacher = key.strip() if isinstance(key, str) else ""
            if not teacher:
                typer.echo("Refusing an empty teacher name in --values-json.", err=True)
                raise typer.Exit(code=1)
            if value is not None and not isinstance(value, str):
                typer.echo(f"The note for '{teacher}' must be a string.", err=True)
                raise typer.Exit(code=1)
            allowlist[teacher] = value or ""
    else:
        allowlist = dict(before)
        for entry in remove:
            teacher = entry.strip()
            if not teacher:
                typer.echo("Refusing an empty teacher name in --remove.", err=True)
                raise typer.Exit(code=1)
            attempted_removes.append(teacher)
            allowlist.pop(teacher, None)
        for entry in allow:
            teacher, separator, note = entry.partition("=")
            teacher = teacher.strip()
            if not teacher:
                typer.echo(f"Refusing an empty teacher name in --allow '{entry}'.", err=True)
                raise typer.Exit(code=1)
            allowlist[teacher] = note if separator else "allow-listed via provenance-allowlist-set"

    # Report the NET before->after effect (a diff), not the raw operations, so a re-added or
    # unchanged teacher is never mislabeled as removed, --values-json honestly discloses which prior
    # approvals it dropped, and duplicate flags don't inflate the lists.
    added = sorted(teacher for teacher in allowlist if before.get(teacher) != allowlist[teacher])
    removed = sorted(teacher for teacher in before if teacher not in allowlist)
    not_found = sorted(
        {teacher for teacher in attempted_removes if teacher not in before and teacher not in allowlist}
    )

    # Claude, OpenAI and Google output is never trainable: refuse (exit 1, nothing written) any
    # entry that names a frontier model or provider instead of storing an approval for it.
    refused = frontier_allowlist_keys(allowlist)
    if refused:
        typer.echo(frontier_allowlist_refusal(refused), err=True)
        raise typer.Exit(code=1)
    path = save_provenance_allowlist(project_dir, allowlist)
    result = {
        "path": str(path),
        "count": len(allowlist),
        "allowlist": allowlist,
        "added": added,
        "removed": removed,
        "not_found": not_found,
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(
            f"Wrote {len(allowlist)} allow-list entr(y/ies) to {path} "
            f"(+{len(added)} set, -{len(removed)} removed)."
        )
    for teacher in not_found:
        typer.echo(f"  note: '{teacher}' was not in the allow-list (nothing to remove).", err=True)


@app.command("schema-derive")
def schema_derive(
    project_dir: Path,
    source: str = typer.Option(..., "--from", help="Builtin schema id to copy (e.g. 'chat')."),
    new_id: Optional[str] = typer.Option(
        None, "--id", help="Id for the project-local copy (default: same as --from)."
    ),
    name: Optional[str] = typer.Option(
        None, "--name", help="Human name for the copy (default: the source schema's name)."
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite an existing project-local schema with this id."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Copy a builtin schema into a project as an editable project-local schema.

    The copy lives at <project>/schemas/<id>.schema.json; tighten it with schema-set-field and check
    it with schema-validate. A project-local schema shadows the builtin of the same id when resolved
    by the schema-* commands. Note: other commands (examples-append, import-commit, export) still use
    the builtin schema of that id - honoring project-local schemas there is a planned follow-up.
    """
    from corpus_studio.schemas.project_schemas import (
        SchemaError,
        has_project_schema,
        project_schema_path,
        save_project_schema,
    )

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    try:
        schema = load_builtin_schema(source)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    target_id = new_id or source
    try:
        target_path = project_schema_path(project_dir, target_id)
    except SchemaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if has_project_schema(project_dir, target_id) and not force:
        typer.echo(
            f"A project-local schema '{target_id}' already exists ({target_path}); pass --force to "
            "overwrite.",
            err=True,
        )
        raise typer.Exit(code=1)

    derived = schema.model_copy(update={"id": target_id, "name": name or schema.name})
    path = save_project_schema(project_dir, derived)
    result = {
        "path": str(path),
        "id": target_id,
        "source_builtin": source,
        "field_count": len(derived.fields),
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(
            f"Derived project-local schema '{target_id}' from builtin '{source}' "
            f"({len(derived.fields)} field(s)) at {path}."
        )


@app.command("schema-set-field")
def schema_set_field(
    project_dir: Path,
    schema_id: str = typer.Argument(..., help="Project-local schema id to edit."),
    field: str = typer.Option(..., "--name", help="Top-level field name to add or modify."),
    field_type: Optional[str] = typer.Option(
        None, "--type", help="FieldType (string/integer/...); required when adding a new field."
    ),
    required: Optional[bool] = typer.Option(
        None, "--required/--optional", help="Tighten to required (or relax); unchanged if omitted."
    ),
    enum: Optional[str] = typer.Option(
        None,
        "--enum",
        help="Comma-separated allowed string values to pin; an empty string clears the enum.",
    ),
    description: Optional[str] = typer.Option(None, "--description", help="Field description."),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Add or modify a TOP-LEVEL field of a project-local schema - pin a label enum, add a field, or
    tighten a field to required.

    The edited schema is re-validated as a whole before it is written; an invalid edit (an unknown
    field type, a broken shape) is refused and nothing changes. Nested object/list-element fields are
    out of scope here - edit the .schema.json directly for those.
    """
    from pydantic import ValidationError

    from corpus_studio.schemas.base import DatasetSchema, SchemaField
    from corpus_studio.schemas.project_schemas import (
        SchemaError,
        load_project_schema,
        save_project_schema,
    )

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    try:
        schema = load_project_schema(project_dir, schema_id)
    except SchemaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    fields = list(schema.fields)
    index = next((i for i, existing in enumerate(fields) if existing.name == field), None)
    if index is None and field_type is None:
        typer.echo(f"Adding the new field '{field}' requires --type.", err=True)
        raise typer.Exit(code=1)

    data: dict[str, Any] = (
        fields[index].model_dump() if index is not None else {"name": field, "type": field_type}
    )
    if field_type is not None:
        data["type"] = field_type
    if required is not None:
        data["required"] = required
    if description is not None:
        data["description"] = description
    if enum is not None:
        values = [value.strip() for value in enum.split(",") if value.strip()]
        data["enum"] = values or None

    try:
        updated_field = SchemaField(**data)
        if index is not None:
            fields[index] = updated_field
        else:
            fields.append(updated_field)
        # Re-validate the WHOLE schema so a broken edit can never be written.
        edited = DatasetSchema.model_validate(schema.model_copy(update={"fields": fields}).model_dump())
    except ValidationError as exc:
        typer.echo(f"Refusing the edit - the schema would be invalid: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    path = save_project_schema(project_dir, edited)
    action = "modified" if index is not None else "added"
    result = {
        "path": str(path),
        "field": field,
        "action": action,
        "field_count": len(edited.fields),
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(
            f"{action.capitalize()} field '{field}' in project schema '{schema_id}' "
            f"({len(edited.fields)} field(s)) at {path}."
        )


def _path_fields_requiring_existence(
    fields: list[SchemaField],
    prefix: str = "",
) -> list[str]:
    """Leaf paths of every ``file_path`` / ``image_path`` field that declares ``path_must_exist``.

    Reported by schema-validate whether or not the check ran, so a schema that ASKS for path
    existence never passes silently when no --path-root was supplied to check it against.
    """
    found: list[str] = []
    for field in fields:
        name = f"{prefix}{field.name}"
        if field.type == "object" and field.fields:
            found.extend(_path_fields_requiring_existence(field.fields, f"{name}."))
        elif field.type == "list" and field.item_type == "object" and field.item_fields:
            found.extend(_path_fields_requiring_existence(field.item_fields, f"{name}[]."))
        elif field.type in PATH_FIELD_TYPES and field.path_must_exist:
            found.append(name)
    return found


def _image_fields(fields: list[SchemaField], prefix: str = "") -> list[str]:
    """Leaf paths of every ``image_path`` field, whether or not it declares ``path_must_exist``.

    Reported whether or not --check-images ran, for the same reason the path-existence fields are:
    a dataset whose images were never opened must not read as one whose images were checked.
    """
    found: list[str] = []
    for field in fields:
        name = f"{prefix}{field.name}"
        if field.type == "object" and field.fields:
            found.extend(_image_fields(field.fields, f"{name}."))
        elif field.type == "list" and field.item_type == "object" and field.item_fields:
            found.extend(_image_fields(field.item_fields, f"{name}[]."))
        elif field.type == "image_path":
            found.append(name)
        elif field.type == "list" and field.item_type == "image_path":
            found.append(f"{name}[]")
    return found


def _iter_image_values(
    row: dict[str, Any],
    fields: list[SchemaField],
    prefix: str = "",
) -> Iterator[tuple[str, Any]]:
    """Yield ``(field path, value)`` for every declared ``image_path`` value present in the row.

    List indices are 1-BASED to match the validator's field paths, so a finding on the second
    sprite of a row reads ``frames[2]`` and lines up with what schema-validate reports beside it.
    """
    for field in fields:
        name = f"{prefix}{field.name}"
        value = row.get(field.name)
        if value is None:
            continue
        if field.type == "object" and field.fields and isinstance(value, dict):
            yield from _iter_image_values(value, field.fields, f"{name}.")
        elif field.type == "list" and field.item_type == "object" and field.item_fields:
            if isinstance(value, list):
                for index, element in enumerate(value, start=1):
                    if isinstance(element, dict):
                        yield from _iter_image_values(
                            element, field.item_fields, f"{name}[{index}]."
                        )
        elif field.type == "list" and field.item_type == "image_path" and isinstance(value, list):
            for index, element in enumerate(value, start=1):
                yield f"{name}[{index}]", element
        elif field.type == "image_path":
            yield name, value


@app.command("schema-validate")
def schema_validate(
    project_dir: Path,
    schema_id: str = typer.Argument(..., help="Schema id (project-local first, then builtin)."),
    data: Optional[Path] = typer.Option(
        None, "--data", help="Also validate this JSONL dataset against the schema."
    ),
    path_root: Optional[Path] = typer.Option(
        None,
        "--path-root",
        help="Root for the opt-in existence check on path fields that declare path_must_exist. Omit it and those fields stay string-only checks (the skipped ones are reported).",
    ),
    check_images: bool = typer.Option(
        False,
        "--check-images",
        help="Also OPEN each declared image and report what it is (needs --path-root and the 'images' extra).",
    ),
    min_image_dimension: int = typer.Option(
        0,
        "--min-image-dimension",
        help="Fail an image whose shorter side is below this. 0 (default) does not enforce a floor; dimensions are reported either way.",
    ),
    image_near_dups: bool = typer.Option(
        False,
        "--image-near-dups",
        help="Report-only three-tier image exact/canonical/near-dup and flip-pair analysis (requires --check-images); feeds quality report and debt grade.",
    ),
    near_dup_distance: int = typer.Option(
        20,
        "--near-dup-distance",
        help="Provisional dHash-16 Hamming distance threshold for near-dup clustering (default 20, calibrated on toy data only).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Validate a schema (project-local first, else builtin) is well-formed, and optionally validate a
    JSONL dataset against it.

    Resolving the schema proves it is well-formed (it parses as a DatasetSchema). With --data every
    row is checked and the failures are reported, each naming the field path that failed. The path
    carries the list index the validator builds, which is 1-BASED like the row number beside it,
    so the second box of a row reads annotations[2].x_center. Exit 1 if the schema is
    unresolved/malformed or any data row fails.

    A path field that declares path_must_exist is only existence-checked when --path-root is given;
    the result always names which of those checks ran and which were skipped, so a validated file is
    never mistaken for one whose paths were confirmed to resolve.

    --check-images goes further and OPENS each declared image, reporting dimensions, mode, alpha,
    frame count, palette size and any integer upscale, and failing a row whose image cannot be
    decoded, is multi-frame, uses a mode that needs conversion, or whose extension contradicts its
    real format. It requires --path-root, because an image is only opened once its path has been
    resolved and contained; dataset content is untrusted, and opening an uncontained path would be a
    strictly larger exposure than probing one. Image fields are listed as checked or unchecked for
    the same reason the path fields are.
    """
    from corpus_studio.quality.images import image_content_problems, inspect_image
    from corpus_studio.schemas.project_schemas import SchemaError, resolve_schema
    from corpus_studio.validators.basic_validator import (
        resolve_contained_path,
        validate_example_fields_against,
    )

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    try:
        schema, source = resolve_schema(project_dir, schema_id)
    except (SchemaError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if path_root is not None and not path_root.is_dir():
        typer.echo(f"Path root '{path_root}' does not exist.", err=True)
        raise typer.Exit(code=1)

    if check_images and path_root is None:
        typer.echo(
            "--check-images needs --path-root: an image is only opened after its declared path has "
            "been resolved and contained under that root.",
            err=True,
        )
        raise typer.Exit(code=1)
    if min_image_dimension < 0:
        typer.echo("--min-image-dimension must be 0 or greater.", err=True)
        raise typer.Exit(code=1)
    if image_near_dups and not check_images:
        typer.echo("--image-near-dups requires --check-images (and --path-root).", err=True)
        raise typer.Exit(code=1)
    if near_dup_distance < 0:
        typer.echo("--near-dup-distance must be 0 or greater.", err=True)
        raise typer.Exit(code=1)
    if check_images:
        # Probe once: a run either inspects every image or refuses before opening any of them.
        from corpus_studio.quality.images import ImageSupportUnavailable, ensure_image_support

        try:
            ensure_image_support()
        except ImageSupportUnavailable as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc

    row_errors: list[dict[str, Any]] = []
    rows_checked = 0
    images_inspected = 0
    image_facts: list[dict[str, Any]] = []
    inspected_image_paths: list[tuple[str, Path]] = []
    loaded_rows: list[dict[str, Any]] = []
    if data is not None:
        try:
            rows = list(read_jsonl(data))
        except (OSError, ValueError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        for number, row in enumerate(rows, start=1):
            rows_checked += 1
            if not isinstance(row, dict):
                row_errors.append(
                    {"row_number": number, "field": None, "message": "Row must be a JSON object."}
                )
                continue
            loaded_rows.append(row)
            for issue in validate_example_fields_against(row, schema, number, path_root):
                # Carry the validator's field path (it already includes the list index) into both
                # outputs: on a large corpus "Value must be <= 1.0." without it cannot be triaged.
                row_errors.append(
                    {"row_number": number, "field": issue.field, "message": issue.message}
                )
            if check_images and path_root is not None:
                for field_path, value in _iter_image_values(row, schema.fields):
                    if not isinstance(value, str):
                        # A non-string in an image field is already a type error from the
                        # validator above; do not report it twice as an image problem.
                        continue
                    resolved, reason = resolve_contained_path(value, path_root)
                    if resolved is None:
                        # The validator already reported this field when the schema declared
                        # path_must_exist, so only report it when it did not: an uncontained path
                        # must never be silently skipped just because the schema omitted the
                        # opt-in, and must never be reported twice when it did not.
                        if not any(
                            entry["row_number"] == number and entry["field"] == field_path
                            for entry in row_errors
                        ):
                            row_errors.append(
                                {"row_number": number, "field": field_path, "message": reason}
                            )
                        continue
                    try:
                        facts = inspect_image(resolved)
                    except Exception as exc:  # noqa: BLE001 - any decode failure is a row problem
                        row_errors.append(
                            {
                                "row_number": number,
                                "field": field_path,
                                "message": f"Image could not be read: {type(exc).__name__}: {exc}",
                            }
                        )
                        continue
                    images_inspected += 1
                    image_facts.append(
                        {"row_number": number, "field": field_path, **facts.model_dump()}
                    )
                    inspected_image_paths.append((f"row:{number}:{field_path}", resolved))
                    for problem in image_content_problems(
                        facts, resolved, min_dimension=min_image_dimension
                    ):
                        row_errors.append(
                            {"row_number": number, "field": field_path, "message": problem}
                        )

    declared_path_fields = _path_fields_requiring_existence(schema.fields)
    declared_image_fields = _image_fields(schema.fields)
    result = {
        "schema_id": schema_id,
        "source": source,
        "field_count": len(schema.fields),
        "valid_schema": True,
        "rows_checked": rows_checked,
        "row_error_count": len(row_errors),
        "row_errors": row_errors[:50],
        "path_existence": {
            "root": str(path_root) if path_root is not None else None,
            "checked_fields": declared_path_fields if path_root is not None else [],
            "skipped_fields": [] if path_root is not None else declared_path_fields,
        },
        "image_content": {
            "checked": check_images,
            "min_dimension": min_image_dimension,
            "checked_fields": declared_image_fields if check_images else [],
            "skipped_fields": [] if check_images else declared_image_fields,
            "images_inspected": images_inspected,
            "facts": image_facts[:50],
        },
    }
    if image_near_dups:
        from corpus_studio.quality.image_near_dups import analyze_image_near_dups
        from corpus_studio.reporting.debt_report import build_debt_report

        near_dup_report = analyze_image_near_dups(
            inspected_image_paths, max_distance=near_dup_distance
        )
        quality_report = build_basic_quality_report(
            loaded_rows, schema, image_near_dup_report=near_dup_report
        )
        debt_report = build_debt_report(quality_report)
        result["image_near_dups"] = near_dup_report.model_dump()
        result["quality_report"] = {
            "example_count": quality_report.example_count,
            "image_duplicate_count": quality_report.image_duplicate_count,
        }
        result["debt_grade"] = debt_report.grade
        result["debt_grade_reason"] = debt_report.grade_reason
        result["debt_items"] = [item.model_dump() for item in debt_report.items]
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(
            f"Schema '{schema_id}' ({source}) is well-formed: {len(schema.fields)} field(s)."
        )
        if data is not None:
            verdict = "all rows valid" if not row_errors else f"{len(row_errors)} row error(s)"
            typer.echo(f"Checked {rows_checked} row(s) against it: {verdict}.")
        if declared_path_fields:
            names = ", ".join(declared_path_fields)
            if path_root is None:
                typer.echo(
                    f"Path existence NOT checked for: {names} (pass --path-root to check them)."
                )
            else:
                typer.echo(f"Path existence checked under {path_root} for: {names}.")
        if declared_image_fields:
            image_names = ", ".join(declared_image_fields)
            if not check_images:
                typer.echo(
                    f"Image content NOT checked for: {image_names} "
                    "(pass --check-images to open them)."
                )
            else:
                floor = (
                    "no minimum dimension"
                    if min_image_dimension == 0
                    else f"minimum dimension {min_image_dimension}"
                )
                typer.echo(
                    f"Image content checked for: {image_names} "
                    f"({images_inspected} image(s) opened, {floor})."
                )
    for entry in row_errors[:20]:
        field = entry.get("field")
        location = f"{field}: " if field else ""
        typer.echo(f"  row {entry['row_number']}: {location}{entry['message']}", err=True)
    if row_errors:
        raise typer.Exit(code=1)


@app.command("schema-list")
def schema_list(
    project_dir: Path,
    as_json: bool = typer.Option(False, "--json", help="Emit the listing as JSON."),
):
    """List a project's schemas: project-local (editable) first, then builtin - marking which builtin
    ids a project-local schema shadows.

    Shadowing is keyed on the project schema FILE existing (exactly what resolution keys on), so a
    present-but-malformed project schema is shown as malformed and still marks its builtin shadowed -
    never silently hidden while it breaks resolution for that id.
    """
    from corpus_studio.schemas.project_schemas import project_schema_entries

    if not project_dir.is_dir():
        typer.echo(f"Project directory '{project_dir}' does not exist.", err=True)
        raise typer.Exit(code=1)
    project_entries = project_schema_entries(project_dir)
    project_ids = {schema_id for schema_id, _ in project_entries}  # existence-based (incl. malformed)
    malformed_ids: list[str] = []
    entries: list[dict[str, Any]] = []
    for schema_id, schema in project_entries:
        if schema is None:
            malformed_ids.append(schema_id)
            entries.append({"id": schema_id, "source": "project", "malformed": True})
        else:
            entries.append(
                {
                    "id": schema.id,
                    "name": schema.name,
                    "source": "project",
                    "field_count": len(schema.fields),
                }
            )
    for schema in list_builtin_schemas():
        entries.append(
            {
                "id": schema.id,
                "name": schema.name,
                "source": "builtin",
                "shadowed_by_project": schema.id in project_ids,
                "field_count": len(schema.fields),
            }
        )
    if as_json:
        typer.echo(json.dumps({"schemas": entries}, indent=2))
    else:
        for entry in entries:
            if entry.get("malformed"):
                typer.echo(f"  {entry['id']:<20} project (MALFORMED - fix or remove the file)")
                continue
            tag = entry["source"]
            if entry.get("shadowed_by_project"):
                tag += " (shadowed by a project-local schema)"
            typer.echo(f"  {entry['id']:<20} {tag}  ({entry['field_count']} field(s))")
    for schema_id in malformed_ids:
        typer.echo(
            f"  warning: project schema '{schema_id}' is malformed and is shadowing the builtin - "
            f"schema-validate will fail for '{schema_id}' until it is fixed or removed.",
            err=True,
        )


@app.command("gate-run")
def gate_run(
    input_path: Path,
    schema: str,
    scope: str = typer.Option("dataset", "--scope", help="dataset or export."),
    project_dir: Optional[Path] = typer.Option(
        None,
        "--project-dir",
        help="Resolve the schema project-local first, apply project thresholds, and write the report under gate_reports/.",
    ),
):
    """Run gates over a dataset and emit a serializable pass/warn/block report.

    With --project-dir the schema resolves project-local first and builtin second, through the same
    helper schema-validate uses, so a project's own schema gates its data instead of failing as an
    unknown id. The resolved schema also tells the quality signals which of them this data SHAPE
    supports: on a non-text dataset the report names what it could not assess rather than passing
    quality silently.
    """

    normalized = scope.strip().lower()
    if normalized not in {"dataset", "export"}:
        typer.echo("Unsupported gate scope. Use dataset or export.", err=True)
        raise typer.Exit(code=1)

    from corpus_studio.gates.models import gate_thresholds_path, load_gate_thresholds
    from corpus_studio.schemas.project_schemas import SchemaError, resolve_schema

    try:
        resolved_schema, _ = resolve_schema(project_dir, schema)
    except (SchemaError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    thresholds = load_gate_thresholds(project_dir) if project_dir is not None else None
    if project_dir is None and gate_thresholds_path(input_path.parent).exists():
        typer.echo(
            "Note: a gate_thresholds.json sits next to the input but was NOT applied. "
            "Pass --project-dir to use project thresholds.",
            err=True,
        )

    try:
        rows = list(read_jsonl(input_path))
        generated_at = _utc_now_iso()
        if normalized == "dataset":
            report = run_dataset_gates(
                rows,
                schema,
                thresholds=thresholds,
                target=str(input_path),
                generated_at=generated_at,
                schema=resolved_schema,
            )
        else:
            report = run_export_gates(
                rows,
                schema,
                thresholds=thresholds,
                target=str(input_path),
                generated_at=generated_at,
                schema=resolved_schema,
            )
    except (ValueError, json.JSONDecodeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if project_dir is not None:
        save_gate_report(project_dir, report)

    typer.echo(report.model_dump_json(indent=2))


@app.command("chat-gate")
def chat_gate(
    input_path: Path,
    schema: str = typer.Option("chat", "--schema", help="Schema id for per-message validation."),
    project_dir: Optional[Path] = typer.Option(
        None,
        "--project-dir",
        help="Resolve the schema project-local first, apply project thresholds, and write the report under gate_reports/.",
    ),
):
    """Gate a chat dataset's conversation structure (chat_suite scope). Advisory: prints a
    pass/warn/block report over input presence, per-message schema, and conversation-sequence
    structure. Verdicts structure, not semantic quality; exit code stays 0 (the verdict is in
    the report)."""

    from corpus_studio.gates.models import gate_thresholds_path, load_gate_thresholds
    from corpus_studio.schemas.project_schemas import SchemaError, resolve_schema

    thresholds = load_gate_thresholds(project_dir) if project_dir is not None else None
    if project_dir is None and gate_thresholds_path(input_path.parent).exists():
        typer.echo(
            "Note: a gate_thresholds.json sits next to the input but was NOT applied. "
            "Pass --project-dir to use project thresholds.",
            err=True,
        )

    try:
        resolved_schema, _ = resolve_schema(project_dir, schema)
    except (SchemaError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    try:
        rows = list(read_jsonl(input_path))
        report = run_chat_gates(
            rows,
            schema,
            thresholds=thresholds,
            target=str(input_path),
            generated_at=_utc_now_iso(),
            schema=resolved_schema,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if project_dir is not None:
        save_gate_report(project_dir, report)

    typer.echo(report.model_dump_json(indent=2))


@app.command("provenance-gate")
def provenance_gate(
    input_path: Path,
    teacher_field: str = typer.Option(
        "meta.teacher",
        "--teacher-field",
        help="Dotted path to each row's generating-model tag (default meta.teacher).",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Also BLOCK on rows with unknown provenance (default: WARN on unknown).",
    ),
    allow_teacher: Optional[list[str]] = typer.Option(
        None,
        "--allow-teacher",
        help="Declare a teacher (or provider) trainable-clean, e.g. --allow-teacher z-ai/glm-5.2. Repeatable.",
    ),
    project_dir: Optional[Path] = typer.Option(
        None,
        "--project-dir",
        help="Load the project's provenance_allowlist.json (an --allow-teacher entry adds to it).",
    ),
):
    """Gate a dataset's PER-ROW provenance: read each row's teacher (meta.teacher) and
    quarantine rows generated by a restricted provider (e.g. Anthropic/OpenAI) whose terms
    forbid training on their outputs. The licensing counterpart to provider-policy (which
    gates generation-time) and run-provenance (which fingerprints a run). The verdict
    (BLOCK/WARN/PASS) is the JSON report on stdout; a human table + verdict go to stderr.

    Exit stays 0 - the verdict IS the report. Honest scope: it trusts each row's DECLARED
    teacher (a mislabeled/omitted teacher is not caught by content), and an unknown teacher
    is quarantine-until-verified, never assumed safe."""

    from corpus_studio.gates.provenance_gate import (
        load_provenance_allowlist,
        render_provenance_gate_text,
        run_provenance_gate,
    )

    _refuse_frontier_allow_teachers(allow_teacher)
    allowlist: dict[str, str] = load_provenance_allowlist(project_dir) if project_dir else {}
    for entry in allow_teacher or []:
        name = entry.strip()
        if name:
            allowlist.setdefault(name, "allow-listed via --allow-teacher")

    try:
        rows = list(read_jsonl(input_path))
    except (ValueError, json.JSONDecodeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    report = run_provenance_gate(
        rows,
        teacher_field=teacher_field,
        allowlist=allowlist,
        strict=strict,
        target=str(input_path),
        generated_at=_utc_now_iso(),
    )
    typer.echo(render_provenance_gate_text(report), err=True)
    typer.echo(report.model_dump_json(indent=2))


def _newest_dataset_gate_report(project_dir: Path) -> Optional[str]:
    """Absolute path to the newest dataset-scope gate report in the project, or None.

    Deterministic: only links a gate report already on disk; never runs a gate.
    """

    from corpus_studio.gates.runner import GATE_REPORTS_DIRNAME, load_gate_report

    directory = project_dir / GATE_REPORTS_DIRNAME
    if not directory.exists():
        return None
    best_path: Optional[Path] = None
    best_key: Optional[str] = None
    for path in directory.glob("dataset-*.json"):
        try:
            report = load_gate_report(path)
        except Exception:  # noqa: BLE001 - a corrupt report is not a link candidate.
            continue
        key = report.generated_at or ""
        if best_key is None or key > best_key:
            best_key = key
            best_path = path
    return str(best_path.resolve()) if best_path is not None else None


@app.command("dataset-version-create")
def dataset_version_create(
    project_dir: Path,
    label: str = typer.Option("", "--label", help="Human label for this version."),
    trigger: str = typer.Option(
        "manual",
        "--trigger",
        help="What produced this version: manual | manual_add | import_commit | pre_training.",
    ),
    link_run: list[str] = typer.Option(None, "--link-run", help="Source training run id (repeatable)."),
    link_artifact: list[str] = typer.Option(None, "--link-artifact", help="Model artifact id (repeatable)."),
    eval_report_path: Optional[str] = typer.Option(
        None, "--eval-report-path", help="Absolute path to a linked evaluation report."
    ),
    gate_report_path: Optional[str] = typer.Option(
        None, "--gate-report-path", help="Path to a linked dataset gate report (else newest is auto-linked)."
    ),
    stamp_run: Optional[str] = typer.Option(
        None, "--stamp-run", help="Also write source_snapshot_id=this version onto the given run."
    ),
    store_rows: bool = typer.Option(
        True,
        "--store-rows/--no-store-rows",
        help="Store row bodies in a content-addressed store so this version can be diffed (default: on).",
    ),
):
    """Capture a dataset version: fingerprint + row count of examples.jsonl with pinned lineage links.

    With row storage (the default) it also records each row in a content-addressed
    store plus an ordered manifest, so the version can later be diffed. Reads
    examples.jsonl and writes only under dataset_versions/; it never moves, copies,
    or deletes the dataset or any weight file.
    """

    from corpus_studio.versions.store_lock import VersionStoreLockError
    from corpus_studio.versions.version_registry import publish_dataset_version

    # Resolve everything that can refuse BEFORE capturing, so a bad --stamp-run never leaves an
    # orphan manifest or orphan store rows behind.
    run_to_stamp = None
    source_run_ids = list(link_run or [])
    if stamp_run is not None:
        from corpus_studio.training.run_registry import (
            load_run_record,
            record_path as run_record_path,
        )

        run_path = run_record_path(project_dir, stamp_run)
        if not run_path.exists():
            typer.echo(f"No training run '{stamp_run}' to stamp.", err=True)
            raise typer.Exit(code=1)
        run_to_stamp = load_run_record(run_path)
        if stamp_run not in source_run_ids:
            source_run_ids.append(stamp_run)

    # Capture -> manifest -> record is ONE critical section under the version-store lock, so a
    # concurrent dataset-version-gc can never prune this version's rows before its manifest exists.
    try:
        record, capture = publish_dataset_version(
            project_dir,
            label=label,
            trigger=trigger,
            store_rows=store_rows,
            source_run_ids=source_run_ids,
            artifact_ids=list(link_artifact or []),
            eval_report_path=eval_report_path,
            gate_report_path=gate_report_path or _newest_dataset_gate_report(project_dir),
        )
    except VersionStoreLockError as exc:
        typer.echo(f"Could not capture a dataset version, nothing was written: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if capture.content_fingerprint is None:
        typer.echo(
            "Note: examples.jsonl is missing or unreadable; recording a version without a fingerprint.",
            err=True,
        )
    elif store_rows and not capture.rows_stored:
        # Readable dataset, but the row store could not be written: record a
        # fingerprint-only version rather than falsely claiming it is diffable.
        typer.echo(
            "Note: the row store could not be written; recording a fingerprint-only version (not diffable).",
            err=True,
        )
    elif capture.rows_stored and capture.row_count > 0:
        typer.echo(
            f"Stored {capture.row_count} row(s) ({capture.new_rows_stored} new) to the row store.",
            err=True,
        )

    # The version is committed FIRST (publish_dataset_version saved the record), then the run's
    # back-link. If the version save fails, no run is left pointing at a version that was never
    # saved (a version listing a run that lacks the back-link is tolerated; the reverse corrupts
    # lineage).
    if run_to_stamp is not None:
        from corpus_studio.training.run_registry import save_run_record

        save_run_record(
            project_dir,
            run_to_stamp.model_copy(
                update={"source_snapshot_id": record.version_id, "updated_at": record.created_at}
            ),
        )

    typer.echo(record.model_dump_json(indent=2))


@app.command("dataset-version-list")
def dataset_version_list(project_dir: Path):
    """List dataset versions (newest first), each annotated with live integrity."""

    from corpus_studio.versions.version_registry import (
        compute_content_fingerprint,
        integrity_from_fingerprints,
        list_version_records,
    )

    records = list_version_records(project_dir)
    live_fingerprint = compute_content_fingerprint(project_dir / "examples.jsonl")
    versions = []
    for record in records:
        data = record.model_dump()
        data["current_integrity"] = integrity_from_fingerprints(
            record.content_fingerprint, live_fingerprint
        )
        versions.append(data)
    typer.echo(json.dumps({"versions": versions}, indent=2))


@app.command("dataset-version-gc")
def dataset_version_gc(
    project_dir: Path,
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report what would be pruned without rewriting the row store."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
):
    """Prune row-store rows that no dataset version references.

    Safe by construction: the rows to keep are the union of every version manifest, and a row that
    can't be positively identified as unreferenced is kept. If any manifest is unreadable or cannot
    be trusted (torn, not UTF-8, disagreeing with its record), GC aborts rather than risk deleting
    referenced rows. GC holds the version-store lock, so it never races a version capture; it waits
    a bounded time for an in-flight capture and refuses (nothing pruned) if the store stays busy.
    """
    from corpus_studio.versions.gc import RowStoreGcRefusedError, gc_row_store
    from corpus_studio.versions.store_lock import VersionStoreLockError

    try:
        result = gc_row_store(project_dir, dry_run=dry_run)
    except VersionStoreLockError as exc:
        typer.echo(f"GC refused, nothing was pruned: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except RowStoreGcRefusedError as exc:
        typer.echo(f"GC aborted: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        typer.echo(f"GC aborted (a version manifest could not be read): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    action = "Would prune" if dry_run else "Pruned"
    typer.echo(
        f"Row store: {result.scanned_rows} row(s), {result.referenced_row_ids} referenced. "
        f"{action} {result.pruned_rows}, kept {result.kept_rows}."
    )


@app.command("dataset-version-show")
def dataset_version_show(
    project_dir: Path,
    version_id: str = typer.Option(..., "--version-id"),
    as_json: bool = typer.Option(False, "--json", help="Emit the resolved card as JSON instead of Markdown."),
):
    """Render a dataset version card (live projection; nothing stored)."""

    from corpus_studio.evaluation.reports import EvaluationReport
    from corpus_studio.gates.models import GateReport
    from corpus_studio.training.artifact_registry import (
        artifact_integrity,
        artifact_path,
        load_artifact_record,
    )
    from corpus_studio.training.run_registry import (
        load_run_record,
        record_path as run_record_path,
    )
    from corpus_studio.versions.version_card import (
        build_version_card,
        render_version_card_markdown,
    )
    from corpus_studio.versions.version_registry import (
        compute_content_fingerprint,
        load_version_record,
        record_path,
    )

    path = record_path(project_dir, version_id)
    if not path.exists():
        typer.echo(f"No dataset version '{version_id}'.", err=True)
        raise typer.Exit(code=1)
    record = load_version_record(path)

    live_fingerprint = compute_content_fingerprint(project_dir / "examples.jsonl")

    runs_by_id: dict[str, object] = {}
    for run_id in record.source_run_ids:
        run_path = run_record_path(project_dir, run_id)
        if run_path.exists():
            try:
                runs_by_id[run_id] = load_run_record(run_path)
            except Exception:  # noqa: BLE001 - a corrupt run record resolves as 'not found'.
                pass

    artifacts_by_id: dict[str, tuple[object, str]] = {}
    for artifact_id in record.artifact_ids:
        ap = artifact_path(project_dir, artifact_id)
        if ap.exists():
            try:
                artifact = load_artifact_record(ap)
                artifacts_by_id[artifact_id] = (artifact, artifact_integrity(artifact))
            except Exception:  # noqa: BLE001 - a corrupt artifact resolves as 'not found'.
                pass

    def load_eval(report_path: str):
        try:
            return EvaluationReport.model_validate_json(
                Path(report_path).read_text(encoding="utf-8")
            )
        # ValueError covers json.JSONDecodeError and a non-UTF-8 file
        # (UnicodeDecodeError); a corrupt linked report degrades to a card flag.
        except (ValidationError, ValueError, OSError):
            return None

    def load_gate(report_path: str):
        try:
            return GateReport.model_validate_json(Path(report_path).read_text(encoding="utf-8"))
        except (ValidationError, ValueError, OSError):
            return None

    card = build_version_card(
        record,
        current_fingerprint=live_fingerprint,
        runs_by_id=runs_by_id,
        artifacts_by_id=artifacts_by_id,
        load_eval_report=load_eval,
        load_gate_report=load_gate,
    )

    if as_json:
        typer.echo(card.model_dump_json(indent=2))
    else:
        typer.echo(render_version_card_markdown(card))


@app.command("dataset-version-diff")
def dataset_version_diff(
    project_dir: Path,
    version_id: str = typer.Option(..., "--version-id", help="Base version."),
    other: str = typer.Option(..., "--other", help="Other version to compare against the base."),
    samples: int = typer.Option(5, "--samples", help="Sample added/removed rows to show."),
    as_json: bool = typer.Option(False, "--json", help="Emit the DatasetVersionDiff as JSON."),
):
    """Diff two dataset versions by their stored row manifests (read-only).

    Reports added/removed/common rows as multisets. Requires both versions to
    have been captured with row storage (``dataset-version-create --store-rows``,
    the default); a version without stored rows cannot be diffed. Never touches
    examples.jsonl.
    """

    from corpus_studio.versions.row_store import load_rows_by_id
    from corpus_studio.versions.version_diff import (
        diff_manifests,
        render_dataset_version_diff_markdown,
    )
    from corpus_studio.versions.version_registry import (
        load_row_manifest,
        load_version_record,
        record_path,
    )

    def manifest_or_exit(vid: str) -> list[str]:
        path = record_path(project_dir, vid)
        if not path.exists():
            typer.echo(f"No dataset version '{vid}'.", err=True)
            raise typer.Exit(code=1)
        try:
            record = load_version_record(path)
        except Exception as exc:  # noqa: BLE001 - a corrupt record degrades cleanly.
            typer.echo(f"Version '{vid}' could not be read (corrupt record).", err=True)
            raise typer.Exit(code=1) from exc
        manifest = load_row_manifest(project_dir, vid)
        if not record.rows_stored or manifest is None:
            typer.echo(
                f"Version '{vid}' has no stored rows; recapture it with row storage "
                "(dataset-version-create --store-rows) to diff.",
                err=True,
            )
            raise typer.Exit(code=1)
        return manifest

    base_ids = manifest_or_exit(version_id)
    other_ids = manifest_or_exit(other)
    diff = diff_manifests(base_ids, other_ids, version_id, other)

    if as_json:
        typer.echo(diff.model_dump_json(indent=2))
        return

    limit = max(samples, 0)
    wanted = set(diff.added_row_ids[:limit]) | set(diff.removed_row_ids[:limit])
    rows = load_rows_by_id(project_dir, wanted) if wanted else {}
    sample_added = [rows[rid] for rid in diff.added_row_ids[:limit] if rid in rows]
    sample_removed = [rows[rid] for rid in diff.removed_row_ids[:limit] if rid in rows]
    typer.echo(render_dataset_version_diff_markdown(diff, sample_added, sample_removed))


@app.command("dataset-version-restore")
def dataset_version_restore(
    project_dir: Path,
    version_id: str = typer.Option(..., "--version-id", help="Version to reconstruct."),
    output: Optional[Path] = typer.Option(
        None, "--output", help="File to write the reconstructed rows to (mutually exclusive with --in-place)."
    ),
    in_place: bool = typer.Option(
        False,
        "--in-place",
        help="Replace the project's examples.jsonl with the restored rows (captures an undo version first).",
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite --output if it already exists."),
    verify: bool = typer.Option(
        True,
        "--verify/--no-verify",
        help="Verify the reconstruction against the recorded fingerprint (default: on).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit the RestoreResult as JSON."),
):
    """Reconstruct a version's exact rows - to --output, or in-place into examples.jsonl.

    Rows are rebuilt in canonical form (keys normalized); by default the result is
    verified against the version's recorded fingerprint, proving it is semantically
    identical. With --in-place, the engine's sanctioned single writer replaces
    examples.jsonl after first capturing the current dataset as an undo version, and
    refuses if a safe undo cannot be captured. All-or-nothing: if any row is missing
    from the store, or verification fails, nothing is written.
    """

    from corpus_studio.versions.row_store import load_rows_by_id
    from corpus_studio.versions.version_registry import (
        load_row_manifest,
        load_version_record,
        record_path,
    )
    from corpus_studio.versions.version_restore import RestoreResult, reconstruct_and_verify

    if in_place and output is not None:
        typer.echo("Choose either --output or --in-place, not both.", err=True)
        raise typer.Exit(code=1)
    if not in_place and output is None:
        typer.echo("Provide --output <file> to restore to a path, or --in-place.", err=True)
        raise typer.Exit(code=1)

    path = record_path(project_dir, version_id)
    if not path.exists():
        typer.echo(f"No dataset version '{version_id}'.", err=True)
        raise typer.Exit(code=1)
    try:
        record = load_version_record(path)
    except Exception as exc:  # noqa: BLE001 - a corrupt record degrades cleanly.
        typer.echo(f"Version '{version_id}' could not be read (corrupt record).", err=True)
        raise typer.Exit(code=1) from exc

    manifest = load_row_manifest(project_dir, version_id)
    if not record.rows_stored or manifest is None:
        typer.echo(
            f"Version '{version_id}' has no stored rows; recapture with row storage "
            "(dataset-version-create --store-rows) to restore.",
            err=True,
        )
        raise typer.Exit(code=1)

    examples_path = project_dir / "examples.jsonl"
    if not in_place:
        # --output must not target examples.jsonl (use --in-place for that). Compare
        # robustly: resolve() follows symlinks; os.path.samefile catches a case-insensitive
        # or hard-linked match when the target exists; a normcase compare covers a not-yet-
        # existing output on a case-insensitive filesystem (macOS).
        assert output is not None  # the exactly-one-of check above guarantees this
        try:
            resolved_output = output.resolve()
            resolved_examples = examples_path.resolve()
            if resolved_output.exists() and resolved_examples.exists():
                targets_examples = os.path.samefile(resolved_output, resolved_examples)
            else:
                targets_examples = (
                    os.path.normcase(str(resolved_output))
                    == os.path.normcase(str(resolved_examples))
                )
        except OSError:
            targets_examples = False
        if targets_examples:
            typer.echo(
                "Refusing to overwrite examples.jsonl with --output; use --in-place to "
                "restore into the dataset (it captures an undo version first).",
                err=True,
            )
            raise typer.Exit(code=1)

        if output.is_dir():
            typer.echo(f"--output '{output}' is a directory.", err=True)
            raise typer.Exit(code=1)
        if output.exists() and not force:
            typer.echo(f"'{output}' exists; pass --force to overwrite.", err=True)
            raise typer.Exit(code=1)

    rows_by_id = load_rows_by_id(project_dir, set(manifest))
    lines, _computed, matches, missing_ids = reconstruct_and_verify(
        manifest, rows_by_id, record.content_fingerprint
    )

    if missing_ids:
        sample = ", ".join(missing_ids[:5])
        typer.echo(
            f"{len(missing_ids)} row(s) missing from the store (e.g. {sample}); "
            "cannot faithfully restore.",
            err=True,
        )
        raise typer.Exit(code=1)

    verify_skipped = not verify
    if verify:
        if record.content_fingerprint is None:
            verify_skipped = True
            typer.echo(
                "Warning: cannot verify (no recorded fingerprint); writing a best-effort restore.",
                err=True,
            )
        elif not matches:
            typer.echo(
                "Reconstructed fingerprint does not match the recorded version; "
                "refusing to write a corrupted restore.",
                err=True,
            )
            raise typer.Exit(code=1)

    # In-place overwrites the live dataset, so it must fail CLOSED: never write an
    # unverified reconstruction over examples.jsonl.
    if in_place and verify_skipped:
        typer.echo(
            "Refusing --in-place without verification: the target version has no recorded "
            "fingerprint (or --no-verify was set). In-place restore requires a verified "
            "reconstruction; restore to --output to inspect an unverifiable version first.",
            err=True,
        )
        raise typer.Exit(code=1)

    undo_version_id: Optional[str] = None
    if in_place:
        from corpus_studio.storage.examples_writer import (
            ExamplesLockedError,
            replace_examples_lines_locked,
            single_writer_lock,
        )
        from corpus_studio.versions.store_lock import VersionStoreLockError
        from corpus_studio.versions.version_registry import create_dataset_version
        from corpus_studio.versions.version_restore import reconstruct_version_lines

        # Hold the single-writer lock across snapshot -> verify-undo -> swap so the whole
        # thing is ONE atomic critical section: a concurrent writer cannot slip rows in
        # between the undo snapshot and the replace (they would be lost with no undo).
        try:
            with single_writer_lock(project_dir):
                if examples_path.exists():
                    # Lock order: the writer lock (held) BEFORE the version-store lock inside.
                    try:
                        undo = create_dataset_version(
                            project_dir,
                            label=f"undo before restore of {version_id}",
                            trigger="restore_undo",
                            store_rows=True,
                        )
                    except VersionStoreLockError as exc:
                        typer.echo(
                            "Refusing --in-place: could not capture an undo version "
                            f"({exc}); nothing changed.",
                            err=True,
                        )
                        raise typer.Exit(code=1) from exc
                    # An existing dataset that yields NO fingerprint is UNREADABLE (e.g. a
                    # torn line), not empty - refuse rather than destroy it with a dead undo.
                    if undo.content_fingerprint is None:
                        typer.echo(
                            "Refusing --in-place: the current examples.jsonl is unreadable "
                            "(a malformed row?); no safe undo could be captured, nothing changed.",
                            err=True,
                        )
                        raise typer.Exit(code=1)
                    # A stored-row FLAG is not proof the rows reached disk: prove the undo is
                    # actually restorable (reconstruct + fingerprint verify) BEFORE overwriting.
                    if undo.row_count > 0:
                        if not undo.rows_stored:
                            typer.echo(
                                "Refusing --in-place: could not store the current dataset as "
                                "a restorable undo; nothing changed.",
                                err=True,
                            )
                            raise typer.Exit(code=1)
                        try:
                            reconstruct_version_lines(project_dir, undo.version_id)
                        except (FileNotFoundError, ValueError) as exc:
                            typer.echo(
                                f"Refusing --in-place: the undo version did not verify ({exc}); "
                                "nothing changed.",
                                err=True,
                            )
                            raise typer.Exit(code=1) from exc
                    undo_version_id = undo.version_id
                # else: no current dataset -> nothing to undo (undo_version_id stays None).
                replace_examples_lines_locked(project_dir, lines)
        except ExamplesLockedError as exc:
            typer.echo(f"Could not write examples.jsonl: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        written_to: Path = examples_path
    else:
        assert output is not None  # the exactly-one-of check above guarantees this
        # Atomic write: a UNIQUE temp file beside --output (mkstemp is exclusive, so it
        # can't clobber a real sibling or race a concurrent restore), then os.replace.
        # Guarded so a write/replace failure (locked/read-only target, bad parent path)
        # degrades to a clean exit-1 and never leaves a dangling temp.
        import tempfile

        content = ("\n".join(lines) + "\n") if lines else ""
        tmp_path: Optional[Path] = None
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=str(output.parent), prefix=output.name + ".", suffix=".tmp")
            os.close(fd)
            tmp_path = Path(tmp_name)
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(tmp_path, output)
        except OSError as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            typer.echo(f"Could not write '{output}': {exc}", err=True)
            raise typer.Exit(code=1) from exc
        written_to = output

    result = RestoreResult(
        version_id=version_id,
        rows_written=len(lines),
        verified=verify and not verify_skipped and matches,
        verify_skipped=verify_skipped,
        output_path=str(written_to),
        in_place=in_place,
        undo_version_id=undo_version_id,
    )
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
    else:
        status = (
            "verified - fingerprint matches, semantically identical to the recorded version"
            if result.verified
            else ("unverified" if verify_skipped else "written")
        )
        undo_note = f" (undo version {undo_version_id})" if undo_version_id else ""
        typer.echo(
            f"Restored version {version_id}: {result.rows_written} row(s) -> {written_to}"
            f"{undo_note} [{status}]. Rows are reconstructed in canonical form (keys normalized)."
        )


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _build_backend(
    backend: str,
    model: str,
    base_url: str | None,
    api_key: str | None,
    timeout_seconds: int,
    adapter: str | None = None,
):
    normalized_backend = backend.replace("_", "-").lower()
    if normalized_backend in {"in-process", "in-proc"}:
        if not adapter:
            raise ValueError("--backend in-process requires --adapter <trained-adapter-dir>")
        from corpus_studio.model_backends.in_process import (  # noqa: PLC0415
            InProcessAdapterBackend,
        )

        # base_model is the FALLBACK; the adapter's own recorded base wins (see base_model_for_adapter).
        return InProcessAdapterBackend(adapter, base_model=model)
    if normalized_backend == "ollama":
        config = default_ollama_config(model)
        if base_url is not None:
            config = config.model_copy(update={"base_url": base_url})
        config = config.model_copy(update={"timeout_seconds": timeout_seconds})
        return OllamaBackend(config)

    if normalized_backend in {"openai-compatible", "lm-studio"}:
        config = default_openai_compatible_config(
            model,
            base_url=base_url or "http://localhost:1234/v1",
            api_key=api_key,
        ).model_copy(update={"timeout_seconds": timeout_seconds})
        return OpenAICompatibleBackend(config)

    raise ValueError("Unsupported model backend. Use ollama or openai-compatible.")


def _build_backend_health_report(backend_client) -> BackendHealthReport:
    config = backend_client.config
    try:
        available_models = list(backend_client.list_models())
    except Exception as exc:  # noqa: BLE001 - provider adapters raise varied network exceptions.
        return BackendHealthReport(
            provider_name=config.provider_name,
            base_url=config.base_url,
            model_name=config.model_name,
            reachable=False,
            error=str(exc),
        )

    return BackendHealthReport(
        provider_name=config.provider_name,
        base_url=config.base_url,
        model_name=config.model_name,
        reachable=True,
        model_available=config.model_name in available_models,
        available_models=available_models,
    )


def _build_backend_model_list_report(backend_client) -> BackendModelListReport:
    config = backend_client.config
    try:
        available_models = list(backend_client.list_models())
    except Exception as exc:  # noqa: BLE001 - provider adapters raise varied network exceptions.
        return BackendModelListReport(
            provider_name=config.provider_name,
            base_url=config.base_url,
            reachable=False,
            error=str(exc),
        )

    return BackendModelListReport(
        provider_name=config.provider_name,
        base_url=config.base_url,
        reachable=True,
        models=available_models,
    )


def _ensure_utf8_stdio() -> None:
    """Force UTF-8 on stdout/stderr so non-ASCII JSON output never dies on the
    Windows console/pipe code page (cp1252). Safe no-op where a stream does not
    support reconfigure (e.g. some test capture buffers)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass


def main() -> None:
    """Console-script + ``-m`` entry point. Forces UTF-8 stdio BEFORE the CLI runs so
    non-ASCII output - including the ``->`` arrows in ``--help`` - never dies on a Windows
    cp1252 console (``UnicodeEncodeError``). The ``corpus-studio`` script points here so it
    gets the same UTF-8 handling as ``python -m corpus_studio.cli`` (previously only the
    ``__main__`` path reconfigured, so the bare ``corpus-studio --help`` crashed)."""
    _ensure_utf8_stdio()
    app()


if __name__ == "__main__":
    main()
