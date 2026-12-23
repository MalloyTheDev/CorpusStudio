"""Build a non-editable engine wheel and confirm built-in schemas load outside the repo.

Usage (from engine/, with the project venv):

    .venv/bin/python scripts/smoke_noneditable_wheel_schemas.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import venv
from pathlib import Path


ENGINE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_DIR.parent
INSTRUCTION_DATA = REPO_ROOT / "examples" / "datasets" / "instruction" / "train.jsonl"


def _run(argv: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )


def main() -> int:
    if not INSTRUCTION_DATA.is_file():
        print(f"missing instruction fixture: {INSTRUCTION_DATA}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="cs-wheel-schema-smoke-") as tmp:
        tmp_path = Path(tmp)
        dist_dir = tmp_path / "dist"
        outside = tmp_path / "outside"
        venv_dir = tmp_path / "venv"
        dist_dir.mkdir()
        outside.mkdir()

        build = _run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_dir)],
            cwd=ENGINE_DIR,
        )
        if build.returncode != 0:
            print(build.stdout, end="")
            print(build.stderr, end="", file=sys.stderr)
            print("wheel build failed", file=sys.stderr)
            return 1

        wheels = sorted(dist_dir.glob("corpus_studio_engine-*.whl"))
        if len(wheels) != 1:
            print(f"expected one wheel, found {wheels}", file=sys.stderr)
            return 1

        venv.create(venv_dir, with_pip=True)
        python = venv_dir / ("Scripts" if sys.platform == "win32" else "bin") / (
            "python.exe" if sys.platform == "win32" else "python"
        )
        cli = venv_dir / ("Scripts" if sys.platform == "win32" else "bin") / (
            "corpus-studio.exe" if sys.platform == "win32" else "corpus-studio"
        )

        install = _run([str(python), "-m", "pip", "install", str(wheels[0])])
        if install.returncode != 0:
            print(install.stdout, end="")
            print(install.stderr, end="", file=sys.stderr)
            print("wheel install failed", file=sys.stderr)
            return 1

        listed = _run([str(cli), "schemas"], cwd=outside)
        if listed.returncode != 0:
            print(listed.stdout, end="")
            print(listed.stderr, end="", file=sys.stderr)
            print("corpus-studio schemas failed", file=sys.stderr)
            return 1
        try:
            rows = json.loads(listed.stdout)
        except json.JSONDecodeError as exc:
            print(listed.stdout, end="")
            print(f"schemas output was not JSON: {exc}", file=sys.stderr)
            return 1
        ids = [row.get("id") for row in rows]
        if "instruction" not in ids:
            print(listed.stdout, end="")
            print(f"built-in schemas missing instruction: {ids}", file=sys.stderr)
            return 1

        validated = _run(
            [str(cli), "validate", str(INSTRUCTION_DATA), "instruction"],
            cwd=outside,
        )
        if validated.returncode != 0:
            print(validated.stdout, end="")
            print(validated.stderr, end="", file=sys.stderr)
            print("corpus-studio validate instruction failed", file=sys.stderr)
            return 1

        print(f"listed {len(ids)} built-in schemas: {', '.join(ids)}")
        print("validate instruction: ok")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
