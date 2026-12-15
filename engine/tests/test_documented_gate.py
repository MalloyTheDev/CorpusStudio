"""The documented local gate must invoke the same tools CI does.

`python -m pytest` inserts `engine/` at the front of `sys.path`; the bare `pytest` console script
CI runs does not. A `tests.` import therefore passes the documented gate and fails CI at
collection, which aborts the whole run. The same split used to hide ruff findings outside
`corpus_studio` and `tests`, and the documented pytest command omitted `--cov`, so the 88% floor
was never exercised locally.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Linux job commands, without the CI-only coverage XML report (that file feeds the upload job
# and is not part of the pass/fail gate).
LINUX_COMMANDS = (
    "ruff check .",
    "mypy",
    "mypy --platform win32",
    "pytest --cov=corpus_studio --cov-report=term-missing",
)


def _linux_job() -> str:
    workflow = (ROOT / ".github/workflows/engine-tests.yml").read_text(encoding="utf-8")
    linux, windows = workflow.split("windows-engine:", 1)
    assert "runs-on: ubuntu-latest" in linux
    assert "pytest -q --no-header" in windows
    return linux


def _gate_block() -> str:
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    start = agents.index("## Build & verify (the gate)")
    end = agents.index("## Rules", start)
    return agents[start:end]


def _fenced_commands(block: str) -> list[str]:
    fence = block.split("```", 2)
    assert len(fence) == 3, "the gate section must contain one fenced command block"
    return [line.strip() for line in fence[1].splitlines() if line.strip()]


def test_documented_gate_matches_the_linux_ci_commands() -> None:
    linux = _linux_job()
    for command in LINUX_COMMANDS:
        assert command in linux, command
    assert "pytest --cov=corpus_studio --cov-report=term-missing --cov-report=xml" in linux

    commands = _fenced_commands(_gate_block())
    assert commands == [f".venv/bin/{command}" for command in LINUX_COMMANDS]


def test_documented_gate_calls_out_the_intentional_differences() -> None:
    block = _gate_block()
    assert "python -m pytest" in block
    assert "PYTHONPATH=." in block
    assert "tests." in block
    assert "fail_under = 88" in block
    assert "--cov-report=xml" in block
    assert "--basetemp=.pytest_tmp" in block
    assert "windows-engine" in block
    assert "pytest -q --no-header" in block
    # The fence itself must not be the old python -m spelling.
    fence = "\n".join(_fenced_commands(block))
    assert "python -m" not in fence
    assert "corpus_studio tests" not in fence


def test_make_test_engine_does_not_put_the_engine_root_on_sys_path() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    target, _rest = makefile.split("validate-examples:", 1)
    assert "PYTHONPATH" not in target
    assert "pytest --cov=corpus_studio --cov-report=term-missing" in target
