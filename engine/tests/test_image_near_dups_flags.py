"""Flag guards of ``schema-validate --image-near-dups`` (#976) that need no Pillow.

The analysis itself is tested in ``test_image_near_dups``, which skips without the optional images
extra. These refusals happen before any image library is touched, so they run in every install.
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from corpus_studio.cli import app

runner = CliRunner()


def test_image_near_dups_requires_check_images(tmp_path: Path) -> None:
    result = runner.invoke(app, ["schema-validate", str(tmp_path), "image_caption", "--image-near-dups"])
    assert result.exit_code == 1
    assert "--image-near-dups requires --check-images" in result.output


def test_near_dup_distance_must_not_be_negative(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["schema-validate", str(tmp_path), "image_caption", "--near-dup-distance", "-1"]
    )
    assert result.exit_code == 1
    assert "--near-dup-distance must be 0 or greater" in result.output
