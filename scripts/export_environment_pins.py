"""Write the pinned requirements of each locked training-environment spec for pip-audit.

The locked specs are the built-in recipes in ``engine/corpus_studio/platform/environments.py``
that install a pinned, hash-verified worker wheel (``requires_worker_wheel``): the VERIFIED
recipe and the sealed readiness recipes. Each declares its dependencies exactly, except for
range specifiers such as ``liger-kernel>=0.3.0``.

``pip-audit --no-deps -r`` audits exactly the lines it is given, without resolving the
dependency tree, but it requires every line to be pinned to an exact version. This script
therefore writes each declared requirement as it stands when it is an exact ``==`` pin, and
replaces a range specifier with the exact version pip currently resolves for that specifier.
Only the requested distribution's own version is taken from that resolution; its dependencies
are not audited, so the audit stays about what the spec declares. A range is therefore audited
at whatever version resolves on the day the job runs, which is not necessarily the version a
sealed environment installed. Each such requirement is printed as a warning.

A local version suffix (``+cu128`` in ``torch==2.11.0+cu128``) names a build that is not
published on PyPI, and pip-audit skips such a pin as "not found on PyPI" without auditing it.
The suffix is stripped before writing, so the public release with the same version number is
audited instead. Each stripped pin is listed in the output.

The module is imported from the source tree, never modified, so the specs and their recipe
digests are unchanged. Standard library plus pydantic (an engine runtime dependency) only.

Usage: python scripts/export_environment_pins.py OUTPUT_DIR
Writes OUTPUT_DIR/<recipe_id>.txt for each locked spec and prints one path per line.
Exits non-zero unless exactly EXPECTED_LOCKED_SPEC_COUNT specs are found.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"

# The VERIFIED recipe plus the five sealed readiness recipes.
EXPECTED_LOCKED_SPEC_COUNT = 6

_EXACT_PIN = re.compile(r"===?\s*[^,;\s*]+\Z")
_SAFE_ID = re.compile(r"[A-Za-z0-9._-]+\Z")


def _locked_recipes():
    sys.path.insert(0, str(ENGINE_DIR))
    from corpus_studio.platform.environments import builtin_recipes

    return [recipe for recipe in builtin_recipes() if recipe.requires_worker_wheel]


def _resolve_exact(requirement: str) -> str:
    """Return the version pip resolves for a requirement that is not an exact pin."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--dry-run",
                "--ignore-installed",
                "--report",
                str(report),
                requirement,
            ],
            check=True,
        )
        data = json.loads(report.read_text(encoding="utf-8"))
    for item in data.get("install", []):
        if item.get("requested"):
            return str(item["metadata"]["version"])
    raise SystemExit(f"could not resolve an exact version for {requirement!r}")


def _strip_local_suffix(pin: str) -> tuple[str, bool]:
    """Drop a PEP 440 local version suffix (``+...``) from an exact pin."""
    if "+" not in pin:
        return pin, False
    return pin.split("+", 1)[0], True


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out_dir = Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.txt"):
        stale.unlink()

    recipes = _locked_recipes()
    if len(recipes) != EXPECTED_LOCKED_SPEC_COUNT:
        found = ", ".join(recipe.recipe_id for recipe in recipes) or "none"
        print(
            f"::error::expected {EXPECTED_LOCKED_SPEC_COUNT} locked environment specs "
            f"(requires_worker_wheel), found {len(recipes)}: {found}",
            file=sys.stderr,
        )
        return 1

    stripped: list[str] = []
    ranged: list[str] = []
    written: list[Path] = []
    for recipe in recipes:
        if not _SAFE_ID.fullmatch(recipe.recipe_id):
            print(f"unexpected recipe id {recipe.recipe_id!r}", file=sys.stderr)
            return 1
        lines: list[str] = []
        for req in recipe.dependency_requirements:
            specifier = (req.specifier or "").strip()
            if _EXACT_PIN.fullmatch(specifier):
                pin = f"{req.name}{specifier}"
            else:
                declared = f"{req.name}{specifier}" if specifier else f"{req.name} (any version)"
                version = _resolve_exact(f"{req.name}{specifier}")
                pin = f"{req.name}=={version}"
                ranged.append(f"{recipe.recipe_id}: {declared} audited as {pin}")
            pin, was_stripped = _strip_local_suffix(pin)
            if was_stripped:
                stripped.append(f"{recipe.recipe_id}: {req.name}{specifier} audited as {pin}")
            lines.append(pin)
        if not lines:
            print(f"{recipe.recipe_id}: no requirements declared", file=sys.stderr)
            return 1
        path = out_dir / f"{recipe.recipe_id}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)

    files = sorted(out_dir.glob("*.txt"))
    if len(written) != EXPECTED_LOCKED_SPEC_COUNT or len(files) != EXPECTED_LOCKED_SPEC_COUNT:
        print(
            f"::error::expected {EXPECTED_LOCKED_SPEC_COUNT} spec requirement files in {out_dir}, "
            f"wrote {len(written)} and found {len(files)}",
            file=sys.stderr,
        )
        return 1

    if stripped:
        print("Pins with a local version suffix, stripped before auditing:")
        for note in stripped:
            print(f"  {note}")
    else:
        print("No pins had a local version suffix.")
    if ranged:
        print(
            "::warning::Some requirements are not pinned with ==. They are audited at the "
            "version pip resolves today, which may differ from the version a sealed "
            "environment installed."
        )
        for note in ranged:
            print(f"  {note}")
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
