"""Environment Manager substrate — the recipe registry + the pure install-preview resolver.

Everything here is pure: it renders the argv-structured install PLAN without creating a venv or
installing anything, so the whole 3-layer dependency model is provable in CI with no heavy deps.
"""

from __future__ import annotations

import json
import sys

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.platform.contracts import (
    DependencyRequirement,
    DependencyResolution,
    EnvironmentDescriptor,
    EnvironmentHealthReport,
    EnvironmentLock,
    EnvironmentRecipe,
)
from corpus_studio.platform.common import Ref
from corpus_studio.platform.enums import (
    AssuranceTier,
    DependencyLayer,
    EnvironmentState,
    OperatingSystem,
    RecipeVerification,
)
from corpus_studio.platform.environments import (
    PYPI_INDEX_URL,
    PYTORCH_INDEX_URLS,
    _parse_min_python,
    _python_tuple,
    builtin_recipes,
    get_recipe,
    recipe_digest,
    recipes_for_layer,
    resolve_dependencies,
    select_accelerator_tag,
)

# Exact reviewed per-lineage source floors used as env-plan input in these tests. These are supplied at
# plan time (never baked into a recipe). The v7 exact floor and the broad historical minimum are
# DISTINCT and must never be treated as interchangeable (see the dedicated regression test).
_V7_EXACT_FLOOR = "25c901ec85fd6f6303eff6c3dd81938afe328a2b"
_HISTORICAL_MINIMUM = "df86db53e294a6e15b724c586f7016a1c9fdac00"
_REVIEWED_SOURCE_COMMIT = "fedd7d5e04c2161c1393016f0b83f469a17d0cd2"

runner = CliRunner()


# ---- recipe registry ---------------------------------------------------------


def test_builtin_recipes_have_unique_ids_and_cover_all_three_layers():
    recipes = builtin_recipes()
    ids = [r.recipe_id for r in recipes]
    assert len(ids) == len(set(ids))  # unique
    layers = {r.layer for r in recipes}
    assert layers == {
        DependencyLayer.control_plane,
        DependencyLayer.capability,
        DependencyLayer.backend_worker,
    }


def test_control_plane_recipe_pulls_no_ml_framework():
    control = get_recipe("control-plane")
    assert control is not None and control.layer == DependencyLayer.control_plane
    names = {d.name for d in control.dependency_requirements}
    assert "torch" not in names and "transformers" not in names  # the core stays lightweight


def test_corpus_studio_backend_recipe_matches_the_train_extra():
    recipe = get_recipe("backend-corpus-studio")
    assert recipe is not None and recipe.layer == DependencyLayer.backend_worker
    names = {d.name for d in recipe.dependency_requirements}
    assert {"torch", "transformers", "peft", "trl", "bitsandbytes"} <= names
    assert recipe.verification == RecipeVerification.hardware_verified  # ran on a real 5070


def test_readiness_v2_recipe_is_exact_and_probe_changes_reseal_the_plan():
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None and recipe.required_execution_probe is not None
    assert recipe.requires_worker_wheel is True
    # The recipe DECLARES a worker wheel is required, but does NOT carry the changing floor VALUE.
    assert not hasattr(recipe, "required_git_ancestor")
    assert recipe.verification == RecipeVerification.declared
    assert all(
        requirement.specifier and requirement.specifier.startswith("==")
        for requirement in recipe.dependency_requirements
    )
    first = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    changed_probe = recipe.required_execution_probe.model_copy(
        update={
            "required_distributions": sorted(
                recipe.required_execution_probe.required_distributions + ["x-runtime"]
            )
        }
    )
    changed_recipe = recipe.model_copy(
        update={"required_execution_probe": changed_probe}
    )
    second = resolve_dependencies(
        changed_recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert first.recipe_ref.hash != second.recipe_ref.hash
    assert first.resolution_hash != second.resolution_hash


def test_readiness_recipe_fails_closed_when_no_torch_index_for_host_accelerator():
    # The readiness recipes pin cuda_index_urls to {"cu128"} only. On a GPU host whose CUDA runtime
    # reports 12.6/12.1 (select_accelerator_tag -> "cu126"/"cu121"), the recipe has no wheel index for
    # that tag and no "cpu" fallback. resolve_dependencies MUST fail closed (resolvable False, with a
    # reason) rather than silently drop the torch install step and let PyPI pull an unpinned transitive
    # torch in place of the recipe's exact pin.
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None
    assert set(recipe.cuda_index_urls) == {"cu128"}  # precondition this regression guard relies on
    resolution = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu126",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert resolution.resolvable is False
    assert any(
        "no PyTorch wheel index for accelerator 'cu126'" in reason
        for reason in resolution.blocking_reasons
    )


def _readiness_resolution(**overrides):
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None and recipe.min_compute_capability == "12.0"
    kwargs = dict(
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    kwargs.update(overrides)
    return resolve_dependencies(recipe, **kwargs)


def test_readiness_recipe_blocks_a_known_sub_floor_compute_capability():
    # A Blackwell-only recipe (min_compute_capability 12.0) is NOT resolvable on a known cc8 (Ampere)
    # host, even though a cu128 wheel would install - installed != supported.
    resolution = _readiness_resolution(host_compute_capability_major=8)
    assert resolution.resolvable is False
    assert any("below this recipe's declared floor" in r for r in resolution.blocking_reasons)


def test_readiness_recipe_compute_floor_allows_an_at_floor_host():
    resolution = _readiness_resolution(host_compute_capability_major=12)  # Blackwell
    assert not any("declared floor" in r for r in resolution.blocking_reasons)


def test_unknown_host_compute_capability_does_not_block_at_resolve():
    # Fail-safe: an unknown host capability does not block here; the execution probe is the authority.
    resolution = _readiness_resolution(host_compute_capability_major=None)
    assert not any("declared floor" in r for r in resolution.blocking_reasons)


def _unsloth_cc(major, minor):
    recipe = get_recipe("backend-unsloth")  # declares min_compute_capability "7.5" (Turing+)
    assert recipe is not None and recipe.min_compute_capability == "7.5"
    return resolve_dependencies(
        recipe, os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12",
        host_compute_capability_major=major, host_compute_capability_minor=minor,
    )


def test_fractional_floor_blocks_a_sub_minor_host_7_0_below_7_5():
    # The bug: a 7.5 floor was rounded to 'any 7.x', so a Volta (CC 7.0) passed. Now (major, minor) is
    # compared: 7.0 < 7.5 is BELOW the floor.
    resolution = _unsloth_cc(7, 0)
    assert any("below this recipe's declared floor" in r for r in resolution.blocking_reasons)


def test_fractional_floor_allows_an_at_floor_7_5_host():
    resolution = _unsloth_cc(7, 5)  # Turing CC 7.5 == floor
    assert not any("declared floor" in r for r in resolution.blocking_reasons)


def test_fractional_floor_blocks_when_minor_is_unknown_and_major_ties():
    # Fail-safe: a known major that ties the floor major but an UNKNOWN minor cannot be claimed to meet
    # a fractional floor - block rather than round up.
    resolution = _unsloth_cc(7, None)
    assert any("below this recipe's declared floor" in r for r in resolution.blocking_reasons)


def test_readiness_flash_v1_is_exact_forced_flash_and_independent_of_math():
    math_recipe = get_recipe("backend-corpus-studio-readiness-v2")
    flash_recipe = get_recipe("backend-corpus-studio-readiness-flash-v1")
    assert math_recipe is not None and flash_recipe is not None
    assert flash_recipe.required_execution_probe is not None
    assert flash_recipe.requires_worker_wheel is True
    assert not hasattr(flash_recipe, "required_git_ancestor")
    assert flash_recipe.verification == RecipeVerification.declared
    assert flash_recipe.required_execution_probe.probe == "cuda_qlora_sdpa_flash_execution"
    assert flash_recipe.required_execution_probe.flash_sdp_enabled is True
    assert flash_recipe.required_execution_probe.math_sdp_enabled is False
    assert (
        flash_recipe.required_execution_probe.execution_combination.attention_kernel.value
        == "torch_sdpa_flash"
    )
    # Flash readiness is a Linux-positive path (native Windows WDDM flash is refused elsewhere).
    assert flash_recipe.supported_os == [OperatingSystem.linux]
    assert flash_recipe.requires_cuda is True
    assert all(
        requirement.specifier and requirement.specifier.startswith("==")
        for requirement in flash_recipe.dependency_requirements
    )
    math_resolution = resolve_dependencies(
        math_recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    flash_resolution = resolve_dependencies(
        flash_recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert math_resolution.recipe_ref.hash != flash_resolution.recipe_ref.hash
    assert math_resolution.resolution_hash != flash_resolution.resolution_hash
    # The recipe no longer carries the floor, so the recipe digests are UNCHANGED from pre-#471
    # (the floor moved entirely to the plan input); math and flash keep DISTINCT recipe identities.
    assert (
        recipe_digest(math_recipe)
        == "4c0cb365b596cfe2b1371afd5f95130a40e41c7e5b27df833b0c914bd492289c"
    )
    assert (
        recipe_digest(flash_recipe)
        == "52016adedd5011328efb05e089d54c8edd5c9308e0a38409897cd0f554240fb7"
    )


def test_supplied_plan_floor_changes_resolution_and_confirmation_hash():
    # The exact reviewed floor is a per-lineage PLAN INPUT: supplying a different floor reseals the
    # resolution and its confirmation hash, so a stale resolution cannot be replayed after the floor
    # changes. The recipe digest (recipe_ref.hash) is unchanged because the recipe does not carry it.
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None
    base = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert base.required_git_ancestor == _V7_EXACT_FLOOR
    assert base.resolvable is True
    moved = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_HISTORICAL_MINIMUM,
    )
    assert moved.required_git_ancestor == _HISTORICAL_MINIMUM
    assert moved.recipe_ref.hash == base.recipe_ref.hash  # recipe identity unchanged
    assert moved.resolution_hash != base.resolution_hash  # confirmation hash reseals on floor change


def test_supplied_worker_source_commit_seals_reseals_and_is_optional():
    # The reviewed worker source commit is an OPTIONAL per-lineage plan input: supplying it seals the
    # resolution and its confirmation hash; a different commit reseals; and omitting it leaves the plan
    # resolvable with a hash byte-identical to before the field existed (pop-when-None).
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None
    common = dict(
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    without = resolve_dependencies(recipe, **common)
    assert without.worker_source_commit is None
    with_commit = resolve_dependencies(recipe, **common, worker_source_commit=_REVIEWED_SOURCE_COMMIT)
    assert with_commit.worker_source_commit == _REVIEWED_SOURCE_COMMIT
    assert with_commit.resolvable is True
    # Omitting the commit keeps the confirmation hash exactly as before the field existed.
    again_without = resolve_dependencies(recipe, **common)
    assert again_without.resolution_hash == without.resolution_hash
    # Sealing a commit reseals the confirmation hash (a stale plan cannot be replayed under a new commit).
    assert with_commit.resolution_hash != without.resolution_hash
    other = resolve_dependencies(recipe, **common, worker_source_commit=_V7_EXACT_FLOOR)
    assert other.resolution_hash != with_commit.resolution_hash
    assert with_commit.recipe_ref.hash == without.recipe_ref.hash  # recipe identity unchanged


def test_worker_source_commit_is_validated_and_scoped():
    # A malformed worker source commit for a worker recipe blocks the plan; a non-worker recipe refuses
    # one entirely. A worker recipe simply omitting it stays resolvable (the field is optional).
    worker = get_recipe("backend-corpus-studio-readiness-v2")
    assert worker is not None
    malformed = resolve_dependencies(
        worker,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
        worker_source_commit="not-a-commit",
    )
    assert malformed.resolvable is False
    assert any("worker-source-commit" in reason for reason in malformed.blocking_reasons)

    non_worker = get_recipe("backend-corpus-studio")
    assert non_worker is not None and non_worker.requires_worker_wheel is False
    refused = resolve_dependencies(
        non_worker,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        worker_source_commit=_REVIEWED_SOURCE_COMMIT,
    )
    assert refused.resolvable is False
    assert any(
        "only a sealed_research recipe accepts a --worker-source-commit" in reason
        for reason in refused.blocking_reasons
    )


def test_worker_recipe_refuses_missing_or_malformed_plan_floor():
    # A worker-wheel recipe REQUIRES an exact reviewed floor at plan time. Omission, a non-hex value,
    # and an uppercase value each make the plan unresolvable (refused), never silently accepted.
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None
    missing = resolve_dependencies(
        recipe, os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12"
    )
    assert missing.resolvable is False
    assert any("requires an exact reviewed" in reason for reason in missing.blocking_reasons)
    assert missing.required_git_ancestor is None
    for bad in ("NOT-A-CANONICAL-SHA", _V7_EXACT_FLOOR.upper(), "abc123"):
        rejected = resolve_dependencies(
            recipe,
            os_value=OperatingSystem.linux,
            accelerator_tag="cu128",
            python_version="3.12",
            required_git_ancestor=bad,
        )
        assert rejected.resolvable is False
        assert any(
            "exact 40-character lowercase-hex" in reason for reason in rejected.blocking_reasons
        )
        assert rejected.required_git_ancestor is None


def test_non_worker_recipe_unaffected_by_floor():
    # Non-worker recipes declare no floor; their recipe digest is byte-identical to pre-#471, their
    # resolution carries a null floor (popped from the confirmation hash), and supplying a floor to a
    # non-worker recipe is refused (the field has ONE meaning: a per-worker-lineage plan input).
    recipe = get_recipe("backend-corpus-studio")
    assert recipe is not None
    assert recipe.requires_worker_wheel is False
    assert not hasattr(recipe, "required_git_ancestor")
    assert (
        recipe_digest(recipe)
        == "7fd0c05d0eb5083b41230201a509e8dddf317884f1caefbbf2e76e6fe0ca94c4"
    )
    resolution = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
    )
    assert resolution.required_git_ancestor is None
    refused = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert refused.resolvable is False
    assert any(
        "only a sealed_research recipe accepts a --required-git-ancestor" in reason
        for reason in refused.blocking_reasons
    )


def test_historical_minimum_and_exact_lineage_floor_are_not_interchangeable():
    # Regression for the corrected semantics: the broad historical minimum (df86db5) and the v7 exact
    # lineage floor (25c901e) are DISTINCT values. A plan sealing one produces a different confirmation
    # hash and a different sealed floor than a plan sealing the other; equality never conflates them.
    assert _HISTORICAL_MINIMUM != _V7_EXACT_FLOOR
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None
    minimum_plan = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_HISTORICAL_MINIMUM,
    )
    exact_plan = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert minimum_plan.required_git_ancestor == _HISTORICAL_MINIMUM
    assert exact_plan.required_git_ancestor == _V7_EXACT_FLOOR
    assert minimum_plan.required_git_ancestor != exact_plan.required_git_ancestor
    assert minimum_plan.resolution_hash != exact_plan.resolution_hash


@pytest.mark.parametrize(
    "recipe_id",
    ["backend-corpus-studio-readiness-v2", "backend-corpus-studio-readiness-flash-v1"],
)
def test_readiness_pins_hash_backed_pytorch_prerequisites_before_cuda_torch(recipe_id):
    recipe = get_recipe(recipe_id)
    assert recipe is not None
    resolution = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
    )
    prerequisite_step = next(
        step
        for step in resolution.install_steps
        if step.evidence_path
        and step.evidence_path.endswith("install-pytorch-prerequisites.json")
    )
    torch_step = _torch_install_step(resolution)

    assert resolution.install_steps.index(prerequisite_step) < resolution.install_steps.index(
        torch_step
    )
    assert prerequisite_step.configured_index_urls == [PYPI_INDEX_URL]
    assert prerequisite_step.argv[prerequisite_step.argv.index("--index-url") + 1] == PYPI_INDEX_URL
    assert "--no-deps" in prerequisite_step.argv
    assert prerequisite_step.argv[-5:] == [
        "cuda-pathfinder==1.2.2",
        "setuptools==78.1.0",
        "typing-extensions==4.15.0",
        "jinja2==3.1.6",
        "markupsafe==3.0.3",
    ]
    assert torch_step.configured_index_urls == [PYTORCH_INDEX_URLS["cu128"]]
    assert all(requirement not in torch_step.argv for requirement in prerequisite_step.argv[-5:])


def test_unpinned_backend_does_not_invent_version_specific_torch_prerequisites():
    resolution = resolve_dependencies(
        _corpus_studio(),
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
    )
    assert all(
        not step.evidence_path
        or not step.evidence_path.endswith("install-pytorch-prerequisites.json")
        for step in resolution.install_steps
    )


def test_complete_qlora_tuple_uses_bf16_autocast_without_sdpa_fallback():
    """Forced flash/math QLoRA probes must match trainer bf16 compute and never soft-fallback.

    Live host evidence: PEFT k-bit prep leaves float32 residual tensors; forced FLASH_ATTENTION
    aborts without CUDA bf16 autocast and must not enable math/mem-efficient as a substitute.
    """
    import inspect

    from corpus_studio.platform import probes as probes_mod

    source = inspect.getsource(probes_mod._probe_cuda_qlora_sdpa_execution_tuple)
    assert "torch.autocast" in source
    assert "bfloat16" in source
    assert "No fallback to math / mem-efficient / eager" in source
    assert "enable_mem_efficient_sdp(False)" in source
    # Flash and math share the tuple helper; flash entrypoint forces FLASH only.
    flash_src = inspect.getsource(probes_mod._probe_cuda_qlora_sdpa_flash_execution)
    assert "FLASH_ATTENTION" in flash_src
    assert "enable_math=False" in flash_src
    math_src = inspect.getsource(probes_mod._probe_cuda_qlora_math_execution)
    assert "enable_flash=False" in math_src
    assert "enable_math=True" in math_src
    assert "adapter_round_trip_verified" in source
    assert "_placement_deviation" in source
    assert "get_rng_state_all" in source


def test_complete_qlora_probe_cleanup_restores_every_global_and_stops_sampler():
    from corpus_studio.platform.probes import _restore_qlora_probe_process_state

    calls = []

    class Stop:
        def set(self):
            calls.append(("stop", True))

    class Thread:
        def join(self, *, timeout):
            calls.append(("join", timeout))

        def is_alive(self):
            return False

    class Cuda:
        class Backend:
            @staticmethod
            def enable_flash_sdp(value):
                calls.append(("flash", value))

            @staticmethod
            def enable_mem_efficient_sdp(value):
                calls.append(("memory", value))

            @staticmethod
            def enable_math_sdp(value):
                calls.append(("math", value))

        def __init__(self):
            self.set_rng_state_all = lambda value: calls.append(("cuda_rng", value))

    cuda = Cuda()
    cuda.enable_flash_sdp = cuda.Backend.enable_flash_sdp
    cuda.enable_mem_efficient_sdp = cuda.Backend.enable_mem_efficient_sdp
    cuda.enable_math_sdp = cuda.Backend.enable_math_sdp
    torch = type(
        "Torch",
        (),
        {
            "backends": type("Backends", (), {"cuda": cuda})(),
            "cuda": cuda,
            "random": type(
                "Random",
                (),
                {"set_rng_state": staticmethod(lambda value: calls.append(("cpu_rng", value)))},
            )(),
        },
    )()
    _restore_qlora_probe_process_state(
        torch,
        previous_toggles=(True, False, True),
        cpu_rng_state="cpu-state",
        cuda_rng_states="cuda-state",
        sampler_stop=Stop(),
        sampler_thread=Thread(),
    )
    assert calls == [
        ("stop", True),
        ("join", 3),
        ("flash", True),
        ("memory", False),
        ("math", True),
        ("cpu_rng", "cpu-state"),
        ("cuda_rng", "cuda-state"),
    ]


def test_complete_qlora_probe_cleanup_attempts_all_restores_before_failing():
    from corpus_studio.platform.probes import _restore_qlora_probe_process_state

    calls = []

    class Thread:
        def join(self, *, timeout):
            calls.append(("join", timeout))

        def is_alive(self):
            return True

    def broken_flash(value):
        calls.append(("flash", value))
        raise RuntimeError("simulated")

    cuda_backend = type(
        "CudaBackend",
        (),
        {
            "enable_flash_sdp": staticmethod(broken_flash),
            "enable_mem_efficient_sdp": staticmethod(
                lambda value: calls.append(("memory", value))
            ),
            "enable_math_sdp": staticmethod(lambda value: calls.append(("math", value))),
        },
    )()
    cuda = type(
        "Cuda",
        (),
        {"set_rng_state_all": staticmethod(lambda value: calls.append(("cuda_rng", value)))},
    )()
    torch = type(
        "Torch",
        (),
        {
            "backends": type("Backends", (), {"cuda": cuda_backend})(),
            "cuda": cuda,
            "random": type(
                "Random",
                (),
                {"set_rng_state": staticmethod(lambda value: calls.append(("cpu_rng", value)))},
            )(),
        },
    )()
    with pytest.raises(RuntimeError, match="sampler did not terminate.*flash SDPA"):
        _restore_qlora_probe_process_state(
            torch,
            previous_toggles=(True, False, True),
            cpu_rng_state="cpu",
            cuda_rng_states="cuda",
            sampler_stop=None,
            sampler_thread=Thread(),
        )
    assert ("memory", False) in calls
    assert ("math", True) in calls
    assert ("cpu_rng", "cpu") in calls
    assert ("cuda_rng", "cuda") in calls


def test_unsloth_recipe_is_declared_cuda_only_and_conflict_flagged():
    recipe = get_recipe("backend-unsloth")
    assert recipe is not None
    assert recipe.requires_cuda is True
    assert recipe.verification == RecipeVerification.declared  # happy path not verified on our Blackwell
    assert recipe.known_conflicts  # pins torch/xformers → can't share the corpus_studio env
    assert OperatingSystem.macos not in recipe.supported_os


def test_recipes_for_layer_filters():
    caps = recipes_for_layer(DependencyLayer.capability)
    assert caps and all(r.layer == DependencyLayer.capability for r in caps)


def test_get_recipe_unknown_returns_none():
    assert get_recipe("does-not-exist") is None


# ---- resolver: argv, CUDA index, feasibility ---------------------------------


def _corpus_studio():
    recipe = get_recipe("backend-corpus-studio")
    assert recipe is not None
    return recipe


def _torch_install_step(resolution):
    return next(
        step
        for step in resolution.install_steps
        if any(token.startswith("torch") for token in step.argv)
    )


def test_backend_resolution_creates_a_venv_and_uses_the_cuda_index():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12"
    )
    assert res.resolvable is True
    phases = [s.phase for s in res.install_steps]
    assert phases[0] == "create_venv"  # a backend gets its OWN isolated env
    # torch installs from the cu128 wheel index, as separate argv tokens (never a shell string).
    torch_step = _torch_install_step(res)
    idx = torch_step.argv.index("--index-url")
    assert torch_step.argv[idx + 1] == PYTORCH_INDEX_URLS["cu128"]
    assert any(tok.startswith("torch") for tok in torch_step.argv)
    assert PYTORCH_INDEX_URLS["cu128"] in res.resolved_index_urls
    assert PYPI_INDEX_URL in res.resolved_index_urls
    assert all("--isolated" in step.argv for step in res.install_steps if step.phase != "create_venv")


def test_every_install_step_is_argv_structured_not_a_shell_string():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.windows, accelerator_tag="cu128", python_version="3.12"
    )
    for step in res.install_steps:
        assert isinstance(step.argv, list) and len(step.argv) >= 1
        assert all(isinstance(tok, str) for tok in step.argv)
    # The bitsandbytes env-marker ';' lives INSIDE a single argv token — argv is a list, so pip gets it
    # literally and no shell ever interprets the ';' (the no-shell guarantee is the list structure).
    all_tokens = [tok for step in res.install_steps for tok in step.argv]
    marker = next(tok for tok in all_tokens if tok.startswith("bitsandbytes"))
    assert marker == "bitsandbytes>=0.43; platform_system != 'Darwin'"
    # Windows venv interpreter path is under Scripts\.
    pip_step = next(s for s in res.install_steps if s.phase == "upgrade_pip")
    assert "Scripts" in pip_step.argv[0]


def test_cpu_accelerator_warns_and_uses_cpu_torch_index():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.linux, accelerator_tag="cpu", python_version="3.12"
    )
    assert any("CPU" in w for w in res.warnings)
    torch_step = _torch_install_step(res)
    idx = torch_step.argv.index("--index-url")
    assert torch_step.argv[idx + 1] == PYTORCH_INDEX_URLS["cpu"]


def test_macos_flags_the_bitsandbytes_skip():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.macos, accelerator_tag="cpu", python_version="3.12"
    )
    assert any("bitsandbytes" in w for w in res.warnings)


def test_python_floor_unmet_is_unresolvable():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.9"
    )
    assert res.resolvable is False
    assert any("below the recipe floor" in r for r in res.blocking_reasons)


def test_cuda_required_recipe_on_cpu_host_is_unresolvable():
    res = resolve_dependencies(
        get_recipe("backend-unsloth"),  # requires_cuda=True
        os_value=OperatingSystem.linux,
        accelerator_tag="cpu",
        python_version="3.12",
    )
    assert res.resolvable is False
    assert any("CUDA" in r for r in res.blocking_reasons)


def test_unsupported_os_is_unresolvable():
    res = resolve_dependencies(
        get_recipe("backend-unsloth"),  # no macOS support
        os_value=OperatingSystem.macos,
        accelerator_tag="cpu",
        python_version="3.12",
    )
    assert res.resolvable is False
    assert any("not supported" in r for r in res.blocking_reasons)


def test_capability_recipe_installs_into_the_control_plane_not_a_new_venv():
    res = resolve_dependencies(
        get_recipe("capability-tokenization"),
        os_value=OperatingSystem.linux,
        accelerator_tag="cpu",
        python_version="3.12",
    )
    assert res.resolvable is True
    phases = [s.phase for s in res.install_steps]
    assert "create_venv" not in phases  # a capability augments the core process, not a fresh env
    assert any("CONTROL_PLANE" in " ".join(s.argv) for s in res.install_steps)


def test_size_estimates_are_present_and_disk_exceeds_download():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12"
    )
    assert res.estimated_download_bytes and res.estimated_download_bytes > 0
    assert res.estimated_disk_bytes and res.estimated_disk_bytes > res.estimated_download_bytes


def test_native_build_recipe_warns():
    recipe = EnvironmentRecipe(
        recipe_id="synthetic-native",
        layer=DependencyLayer.backend_worker,
        requires_native_build=True,
        dependency_requirements=[DependencyRequirement(name="deepspeed")],
        supported_os=[OperatingSystem.linux],
    )
    res = resolve_dependencies(
        recipe, os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12"
    )
    assert any("native build" in w for w in res.warnings)


def test_unknown_accelerator_tag_falls_back_to_cpu_index():
    res = resolve_dependencies(
        _corpus_studio(), os_value=OperatingSystem.linux, accelerator_tag="cu999", python_version="3.12"
    )
    torch_step = _torch_install_step(res)
    idx = torch_step.argv.index("--index-url")
    assert torch_step.argv[idx + 1] == PYTORCH_INDEX_URLS["cpu"]


def test_python_version_parsers_handle_odd_inputs():
    assert _parse_min_python("==3.11") is None  # not a floor specifier
    assert _parse_min_python(">=oops") is None
    assert _python_tuple("weird") is None
    assert _python_tuple("3.12.1") == (3, 12)


# ---- accelerator selection ---------------------------------------------------


def test_select_accelerator_tag():
    assert select_accelerator_tag(None, None, has_gpu=False) == "cpu"
    assert select_accelerator_tag("12.8", 12, has_gpu=True) == "cu128"
    assert select_accelerator_tag(None, 12, has_gpu=True) == "cu128"  # Blackwell by cc
    assert select_accelerator_tag(None, 8, has_gpu=True) == "cu121"  # Ampere/Ada
    assert select_accelerator_tag(None, 7, has_gpu=True) == "cu118"  # older CUDA arch
    assert select_accelerator_tag(None, None, has_gpu=True) == "cu121"  # unknown CUDA GPU default


# ---- CLI (env-recipes / env-plan) --------------------------------------------


def test_env_recipes_cli_lists_and_filters():
    result = runner.invoke(app, ["env-recipes", "--json"])
    assert result.exit_code == 0
    ids = {r["recipe_id"] for r in json.loads(result.stdout)}
    assert "backend-corpus-studio" in ids and "control-plane" in ids

    filtered = runner.invoke(app, ["env-recipes", "--layer", "backend_worker", "--json"])
    layers = {r["layer"] for r in json.loads(filtered.stdout)}
    assert layers == {"backend_worker"}

    bad = runner.invoke(app, ["env-recipes", "--layer", "nonsense"])
    assert bad.exit_code == 2


def test_env_plan_cli_previews_a_backend_install():
    result = runner.invoke(
        app,
        [
            "env-plan",
            "backend-corpus-studio",
            "--accelerator",
            "cu128",
            "--runtime",
            sys.executable,
            "--json",
        ],
    )
    assert result.exit_code == 0
    resolution = json.loads(result.stdout)
    assert resolution["resolvable"] is True
    assert any(step["phase"] == "create_venv" for step in resolution["install_steps"])


def test_env_plan_cli_unknown_recipe_exits_2():
    result = runner.invoke(app, ["env-plan", "no-such-recipe"])
    assert result.exit_code == 2


def test_env_plan_cli_unresolvable_exits_1():
    # Unsloth requires CUDA; forcing --accelerator cpu makes the plan unresolvable → exit 1.
    result = runner.invoke(app, ["env-plan", "backend-unsloth", "--accelerator", "cpu", "--python", "3.12"])
    assert result.exit_code == 1
    assert "BLOCKED" in result.stdout


def test_env_plan_cli_threads_required_git_ancestor_to_resolver():
    # The --required-git-ancestor option reaches the resolver end to end: a NON-worker recipe does not
    # accept a floor (it is a per-worker-lineage plan input), so supplying one makes the plan
    # unresolvable and env-plan exits 1 - proving the CLI wiring, not just the resolver.
    result = runner.invoke(
        app,
        [
            "env-plan",
            "backend-corpus-studio",
            "--accelerator",
            "cu128",
            "--runtime",
            sys.executable,
            "--required-git-ancestor",
            "25c901ec85fd6f6303eff6c3dd81938afe328a2b",
        ],
    )
    assert result.exit_code == 1
    assert "only a sealed_research recipe accepts a --required-git-ancestor" in result.stdout


# ---- contract round-trips ----------------------------------------------------


def test_environment_contracts_round_trip():
    recipe = get_recipe("backend-corpus-studio")
    assert EnvironmentRecipe.model_validate_json(recipe.model_dump_json()).recipe_id == "backend-corpus-studio"

    res = resolve_dependencies(recipe, os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12")
    assert DependencyResolution.model_validate_json(res.model_dump_json()).resolvable is True

    lock = EnvironmentLock(lock_id="lock-1", recipe_ref=Ref(id="backend-corpus-studio"), python_version="3.12")
    assert EnvironmentLock.model_validate_json(lock.model_dump_json()).lock_id == "lock-1"

    desc = EnvironmentDescriptor(
        env_id="env-1", recipe_ref=Ref(id="backend-corpus-studio"), layer=DependencyLayer.backend_worker
    )
    assert desc.state == EnvironmentState.not_installed  # a fresh descriptor is NOT_INSTALLED

    health = EnvironmentHealthReport(environment_ref=Ref(id="env-1"), state=EnvironmentState.importable)
    assert EnvironmentHealthReport.model_validate_json(health.model_dump_json()).drift_detected is False


# ---- explicit assurance-tier selector (#492) --------------------------------


def _verified_recipe(**overrides) -> EnvironmentRecipe:
    # A minimal VERIFIED product recipe: a pinned worker wheel under standard-tier governance, with NO
    # reviewed git floor. requires_worker_wheel must be True to satisfy the tier<->wheel invariant.
    kwargs = dict(
        recipe_id="synthetic-verified",
        layer=DependencyLayer.backend_worker,
        assurance_tier=AssuranceTier.verified,
        requires_worker_wheel=True,
        dependency_requirements=[DependencyRequirement(name="torch", specifier="==2.5.0")],
        supported_os=[OperatingSystem.linux],
    )
    kwargs.update(overrides)
    return EnvironmentRecipe(**kwargs)


def test_builtin_recipe_tiers_are_consistent():
    # backend-corpus-studio (loose product) is STANDARD; backend-corpus-studio-verified is VERIFIED
    # (pinned wheel, no reviewed floor); every worker-wheel readiness recipe is SEALED_RESEARCH.
    recipes = builtin_recipes()
    tiers = {r.recipe_id: r.assurance_tier for r in recipes}
    assert tiers["backend-corpus-studio"] == AssuranceTier.standard
    assert tiers["backend-corpus-studio-verified"] == AssuranceTier.verified
    # A worker wheel iff the tier is not standard (the recipe validator enforces the pairing); every
    # worker-wheel builtin is either the VERIFIED product recipe or a SEALED_RESEARCH readiness recipe.
    for recipe in recipes:
        if recipe.requires_worker_wheel:
            assert recipe.assurance_tier in {
                AssuranceTier.verified,
                AssuranceTier.sealed_research,
            }, recipe.recipe_id
        else:
            assert recipe.assurance_tier == AssuranceTier.standard, recipe.recipe_id


def test_builtin_verified_recipe_resolves_floor_free():
    # The shipped VERIFIED product recipe resolves with NO reviewed git floor (that is sealed_research
    # only) - the plan half of an end-to-end verified run; the sealed-wheel admission gate accepts its
    # wheel with no expected floor (see test_build_provenance).
    recipe = get_recipe("backend-corpus-studio-verified")
    assert recipe is not None
    assert recipe.assurance_tier == AssuranceTier.verified and recipe.requires_worker_wheel
    assert recipe.required_execution_probe is None  # verified relies on capability probes, not a tuple
    resolution = resolve_dependencies(
        recipe, os_value=OperatingSystem.linux, accelerator_tag="cu128", python_version="3.12"
    )
    assert resolution.resolvable is True
    assert resolution.required_git_ancestor is None
    assert not any("required-git-ancestor" in r for r in resolution.blocking_reasons)


def test_tier_and_worker_wheel_must_agree():
    # The tier is the ENFORCED control: STANDARD may not pin a worker wheel; VERIFIED / SEALED_RESEARCH
    # are defined by one, so they must pin it.
    with pytest.raises(ValueError, match="inconsistent"):
        EnvironmentRecipe(
            recipe_id="bad-standard-with-wheel",
            layer=DependencyLayer.backend_worker,
            assurance_tier=AssuranceTier.standard,
            requires_worker_wheel=True,
        )
    with pytest.raises(ValueError, match="inconsistent"):
        EnvironmentRecipe(
            recipe_id="bad-verified-without-wheel",
            layer=DependencyLayer.backend_worker,
            assurance_tier=AssuranceTier.verified,
            requires_worker_wheel=False,
        )


def test_verified_recipe_resolves_without_a_git_floor():
    # The core VERIFIED capability: a pinned-wheel recipe resolves with NO reviewed
    # --required-git-ancestor (which only sealed_research demands). No floor block, no sealed floor.
    resolution = resolve_dependencies(
        _verified_recipe(),
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
    )
    assert not any("required-git-ancestor" in r for r in resolution.blocking_reasons)
    assert resolution.required_git_ancestor is None


def test_verified_recipe_refuses_a_supplied_git_floor():
    # Only sealed_research carries the reviewed floor; a floor handed to a verified recipe is refused.
    resolution = resolve_dependencies(
        _verified_recipe(),
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
        required_git_ancestor=_V7_EXACT_FLOOR,
    )
    assert any(
        "only a sealed_research recipe accepts a --required-git-ancestor" in r
        for r in resolution.blocking_reasons
    )


def test_sealed_research_recipe_still_requires_the_floor():
    # Unchanged behavior: a sealed_research (worker-wheel) recipe with NO floor is unresolvable.
    recipe = get_recipe("backend-corpus-studio-readiness-v2")
    assert recipe is not None and recipe.assurance_tier == AssuranceTier.sealed_research
    resolution = resolve_dependencies(
        recipe,
        os_value=OperatingSystem.linux,
        accelerator_tag="cu128",
        python_version="3.12",
    )  # no required_git_ancestor supplied
    assert resolution.resolvable is False
    assert any(
        "sealed_research recipe requires an exact reviewed --required-git-ancestor" in r
        for r in resolution.blocking_reasons
    )


def test_recipe_install_drift_digest_ignores_the_governance_tier():
    # assurance_tier is governance, not an install-affecting field, so it is excluded from the
    # recipe-install-drift digest - this additive migration never invalidates an existing managed
    # environment. verified and sealed_research (both worker-wheel, so tier<->wheel-consistent) differ
    # ONLY in tier, and must hash identically.
    common = dict(
        recipe_id="drift-probe",
        layer=DependencyLayer.backend_worker,
        requires_worker_wheel=True,
        dependency_requirements=[DependencyRequirement(name="torch", specifier="==2.5.0")],
        supported_os=[OperatingSystem.linux],
    )
    verified = EnvironmentRecipe(assurance_tier=AssuranceTier.verified, **common)
    sealed = EnvironmentRecipe(assurance_tier=AssuranceTier.sealed_research, **common)
    assert recipe_digest(verified) == recipe_digest(sealed)

_V2_RECIPE_DIGEST = "9ebf3ab6d7e2f7525ae6f24ca4e85cee6bb25437a860214ee8cee7d70c5b72e3"


# ---- backend-corpus-studio-v2: security-fixed pins, unverified ---------------

# Recipe digests of the six locked specs (the VERIFIED recipe and the five sealed readiness
# recipes) as they are on main before backend-corpus-studio-v2 was added.
_LOCKED_RECIPE_DIGESTS = {
    "backend-corpus-studio-verified": (
        "36c39ef8eb88e1085434245598f37baea537224330c6eaae962319e9302373aa"
    ),
    "backend-corpus-studio-readiness-v2": (
        "4c0cb365b596cfe2b1371afd5f95130a40e41c7e5b27df833b0c914bd492289c"
    ),
    "backend-corpus-studio-readiness-flash-v1": (
        "52016adedd5011328efb05e089d54c8edd5c9308e0a38409897cd0f554240fb7"
    ),
    "backend-corpus-studio-readiness-liger-v1": (
        "c982e1f58e8d298c0228398d29d398ebf492fc3a27a9d952c0c5e6e08eba4e6a"
    ),
    "backend-corpus-studio-readiness-flash-liger-v1": (
        "a2ded7cb936857869a29d21637e551a7c384ccd9143c90284e8d557e266b2c76"
    ),
    "backend-corpus-studio-readiness-flash-liger-paged-v1": (
        "ccec25e8ecd945240c2610b934bc478295f0342c2be6606826e8c170dde1d980"
    ),
}


def test_locked_recipe_digests_are_unchanged_by_the_v2_recipe():
    for recipe_id, digest in _LOCKED_RECIPE_DIGESTS.items():
        recipe = get_recipe(recipe_id)
        assert recipe is not None, recipe_id
        assert recipe_digest(recipe) == digest, recipe_id
    locked = {r.recipe_id for r in builtin_recipes() if r.requires_worker_wheel}
    assert locked == set(_LOCKED_RECIPE_DIGESTS) | {"backend-corpus-studio-v2"}


def test_v2_recipe_pins_are_exact_security_fixed_and_have_no_orjson():
    from corpus_studio.platform.environments import CORPUS_STUDIO_V2_RECIPE_ID

    recipe = get_recipe(CORPUS_STUDIO_V2_RECIPE_ID)
    assert recipe is not None
    pins = {d.name: d.specifier for d in recipe.dependency_requirements}
    assert pins == {
        "pydantic": "==2.13.4",
        "typer": "==0.26.8",
        "torch": "==2.13.0+cu129",
        "transformers": "==5.25.0",
        "peft": "==0.19.1",
        "trl": "==1.8.0",
        "accelerate": "==1.14.0",
        "datasets": "==5.1.0",
        "bitsandbytes": "==0.49.2",
        "safetensors": "==0.8.0",
        "tokenizers": "==0.23.3",
    }
    assert "orjson" not in pins
    assert all(spec is not None and spec.startswith("==") for spec in pins.values())
    assert "verified" not in recipe.recipe_id
    assert recipe.verification == RecipeVerification.declared
    assert any("Unverified: not yet trained on a GPU" in note for note in recipe.notes)
    assert recipe.required_execution_probe is None


def test_v2_recipe_digest_is_pinned():
    from corpus_studio.platform.environments import CORPUS_STUDIO_V2_RECIPE_ID

    recipe = get_recipe(CORPUS_STUDIO_V2_RECIPE_ID)
    assert recipe is not None
    assert recipe_digest(recipe) == _V2_RECIPE_DIGEST


def test_v2_recipe_maps_the_cu128_host_tag_to_the_cu129_index():
    from corpus_studio.platform.environments import (
        CORPUS_STUDIO_V2_RECIPE_ID,
        PYTORCH_CU129_INDEX_URL,
    )

    recipe = get_recipe(CORPUS_STUDIO_V2_RECIPE_ID)
    assert recipe is not None
    assert PYTORCH_CU129_INDEX_URL == "https://download.pytorch.org/whl/cu129"
    assert recipe.cuda_index_urls == {"cu128": PYTORCH_CU129_INDEX_URL}
    # A Blackwell host is detected as cu128; the plan installs torch from the cu129 index.
    tag = select_accelerator_tag("13.2", 12, True)
    assert tag == "cu128"
    resolution = resolve_dependencies(
        recipe, os_value=OperatingSystem.linux, accelerator_tag=tag, python_version="3.12"
    )
    assert resolution.resolvable is True
    assert resolution.required_git_ancestor is None
    torch_steps = [
        step for step in resolution.install_steps if "torch==2.13.0+cu129" in step.argv
    ]
    assert len(torch_steps) == 1
    argv = torch_steps[0].argv
    assert argv[argv.index("--index-url") + 1] == PYTORCH_CU129_INDEX_URL
    assert not any("orjson" in token for step in resolution.install_steps for token in step.argv)


def test_accelerator_selection_and_existing_recipe_indexes_are_unchanged():
    # Host tag selection is unchanged for every input combination the selector distinguishes.
    assert select_accelerator_tag(None, None, False) == "cpu"
    assert select_accelerator_tag("12.8", 12, True) == "cu128"
    assert select_accelerator_tag("13.2", 12, True) == "cu128"
    assert select_accelerator_tag(None, 12, True) == "cu128"
    assert select_accelerator_tag("12.6", 8, True) == "cu126"
    assert select_accelerator_tag("12.4", 8, True) == "cu126"
    assert select_accelerator_tag("12.1", 8, True) == "cu121"
    assert select_accelerator_tag("11.8", 7, True) == "cu118"
    assert select_accelerator_tag(None, 8, True) == "cu121"
    assert select_accelerator_tag(None, 7, True) == "cu118"
    assert select_accelerator_tag(None, None, True) == "cu121"
    assert PYTORCH_INDEX_URLS["cu128"] == "https://download.pytorch.org/whl/cu128"

    # Every pre-existing torch recipe keeps its own cu128 index; only v2 maps cu128 to cu129.
    for recipe in builtin_recipes():
        if recipe.recipe_id == "backend-corpus-studio-v2":
            continue
        for tag, url in recipe.cuda_index_urls.items():
            assert url == PYTORCH_INDEX_URLS[tag], (recipe.recipe_id, tag)
    for recipe_id in _LOCKED_RECIPE_DIGESTS:
        recipe = get_recipe(recipe_id)
        assert recipe is not None
        assert recipe.cuda_index_urls == {"cu128": "https://download.pytorch.org/whl/cu128"}
        resolution = resolve_dependencies(
            recipe,
            os_value=OperatingSystem.linux,
            accelerator_tag="cu128",
            python_version="3.12",
            required_git_ancestor=(
                _V7_EXACT_FLOOR
                if recipe.assurance_tier == AssuranceTier.sealed_research
                else None
            ),
        )
        assert resolution.resolvable is True, (recipe_id, resolution.blocking_reasons)
        torch_steps = [
            step for step in resolution.install_steps if "torch==2.11.0+cu128" in step.argv
        ]
        assert len(torch_steps) == 1, recipe_id
        argv = torch_steps[0].argv
        assert argv[argv.index("--index-url") + 1] == "https://download.pytorch.org/whl/cu128"
