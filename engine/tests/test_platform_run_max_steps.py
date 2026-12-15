"""platform-run --max-steps is an assertion against the sealed schedule on every variant.

The subprocess parent already refused an unequal value before spawn. The default path is
in-process, and build_lane_runner forwarded the flag only to the adapter SFT runner, so the
other five lanes dropped it and ran the sealed length with no warning. The refusal now happens
in the CLI, before lane selection and before either path dispatches.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_subprocess_variant_admission import _binding, _plan
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.platform.enums import FailureTaxonomy
from corpus_studio.platform.runners import build_lane_runner as real_build_lane_runner
from corpus_studio.platform.subprocess_supervisor import (
    MAX_STEPS_OVERRIDE_MESSAGE,
    MAX_STEPS_OVERRIDE_REMEDIATION,
)
from corpus_studio.platform.supervisor import RunnerFailure

runner = CliRunner()

# Lane labels the conformance matrix uses. platform-run --runner auto (the default) is what
# selects the lane; the --runner allowlist does not name every variant.
LANES = ("training", "preference", "reward", "rollout", "full_finetune", "pretraining")


def _manifest(result) -> dict:
    assert result.stdout.strip(), result.output
    return json.loads(result.stdout)


@pytest.mark.parametrize("lane", LANES)
def test_platform_run_refuses_an_unequal_max_steps_for_every_variant(
    tmp_path: Path, lane: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(lane, tmp_path / "output-root")
    sealed = _binding(plan).config.schedule.max_steps
    assert sealed is not None
    path = tmp_path / "RunPlan.json"
    path.write_text(plan.model_dump_json(), encoding="utf-8")
    entered: list[str] = []
    spawned: list[str] = []

    def factory(name: str, *, max_steps: int | None = None, corpus_root: str = "."):
        built = real_build_lane_runner(name, max_steps=max_steps, corpus_root=corpus_root)

        def _run(_ctx, _name: str = name):
            entered.append(_name)
            raise RunnerFailure("dispatched-for-test", taxonomy=FailureTaxonomy.FAIL)

        built.run = _run  # type: ignore[method-assign]
        return built

    def _no_spawn(*_args, **_kwargs):
        spawned.append("spawn")
        raise AssertionError("subprocess spawned after an unequal --max-steps")

    monkeypatch.setattr("corpus_studio.platform.runners.build_lane_runner", factory)
    monkeypatch.setattr(
        "corpus_studio.platform.subprocess_supervisor.execute_run_subprocess", _no_spawn
    )

    out = tmp_path / "records"
    refused = runner.invoke(
        app,
        [
            "platform-run",
            str(path),
            "--max-steps",
            str(sealed + 7),
            "--out",
            str(out),
        ],
    )
    assert refused.exit_code == 1, refused.output
    body = _manifest(refused)
    assert body["state"] == "failed"
    assert body["failure"]["taxonomy"] == FailureTaxonomy.UNSUPPORTED_CONFIGURATION.value
    assert body["failure"]["message"] == MAX_STEPS_OVERRIDE_MESSAGE
    assert body["failure"]["remediation"] == MAX_STEPS_OVERRIDE_REMEDIATION
    written = list(out.glob("runs/*/RunManifest.json"))
    assert len(written) == 1
    assert json.loads(written[0].read_text(encoding="utf-8"))["failure"]["message"] == (
        MAX_STEPS_OVERRIDE_MESSAGE
    )
    assert entered == []
    assert spawned == []

    # The subprocess flag must hit the same refusal before a child is spawned.
    refused_sub = runner.invoke(
        app,
        [
            "platform-run",
            str(path),
            "--subprocess",
            "--max-steps",
            str(sealed + 7),
        ],
    )
    assert refused_sub.exit_code == 1, refused_sub.output
    assert _manifest(refused_sub)["failure"]["message"] == MAX_STEPS_OVERRIDE_MESSAGE
    assert spawned == []

    # The sealed value is not an override. Adapter SFT reaches its runner. The other lanes
    # stop at the next real gate (managed environment, or rollout not yet executable) and
    # that refusal must not be the schedule-override message.
    entered.clear()
    allowed = runner.invoke(
        app,
        ["platform-run", str(path), "--max-steps", str(sealed)],
    )
    combined = allowed.stdout + allowed.stderr
    assert MAX_STEPS_OVERRIDE_MESSAGE not in combined
    if lane == "training":
        assert entered, combined
        assert "dispatched-for-test" in combined
    else:
        assert entered == []
        assert allowed.exit_code != 0


def test_platform_run_echo_has_no_sealed_schedule_to_assert() -> None:
    result = runner.invoke(app, ["platform-run", "--demo", "--max-steps", "99"])
    assert result.exit_code == 0, result.output
    body = _manifest(result)
    assert body["state"] == "succeeded"
    assert body["failure"] is None
