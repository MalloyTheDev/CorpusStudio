"""Tests for report-only three-tier image near-dup and flip-pair detection (#976).

Pillow is an optional extra (``images``) that the CI ``dev`` install does not include, so the whole
module skips without it, as ``test_image_content_validation`` does. Without Pillow the analysis cannot
run at all: ``--image-near-dups`` requires ``--check-images``, which refuses before opening any image.
The flag guards that need no Pillow are in ``test_image_near_dups_flags``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.quality.basic_quality import build_basic_quality_report
from corpus_studio.quality.image_near_dups import (
    ALGORITHM_VERSION,
    DEFAULT_DHASH_DISTANCE,
    analyze_image_near_dups,
)
from corpus_studio.reporting.debt_report import build_debt_report

Image = pytest.importorskip("PIL.Image", reason="image near-dup checks need the optional images extra")


def _make_sprite(
    size: int = 16,
    *,
    bg: tuple[int, int, int, int] = (0, 0, 0, 0),
    body: tuple[int, int, int, int] = (220, 40, 40, 255),
    accent: tuple[int, int, int, int] = (240, 220, 60, 255),
    tweak_pixel: tuple[int, int, tuple[int, int, int, int]] | None = None,
) -> Image.Image:
    """Generate a deterministic asymmetric pixel-art sprite in memory (no third-party art)."""
    img = Image.new("RGBA", (size, size), bg)
    px = img.load()
    assert px is not None
    for y in range(2, size - 2):
        for x in range(2, 7):
            px[x, y] = body
    for y in range(size - 6, size - 2):
        for x in range(2, size - 2):
            px[x, y] = body
    for y in range(3, 6):
        for x in range(3, 6):
            px[x, y] = accent
    if tweak_pixel is not None:
        tx, ty, color = tweak_pixel
        px[tx, ty] = color
    return img


def test_tier1_exact_normalizes_transparent_rgb_garbage(tmp_path: Path) -> None:
    a = _make_sprite(bg=(0, 0, 0, 0))
    b = _make_sprite(bg=(123, 234, 55, 0))
    pa, pb = tmp_path / "a.png", tmp_path / "b.png"
    a.save(pa)
    b.save(pb)

    report = analyze_image_near_dups([("a", pa), ("b", pb)])
    assert report.algorithm_version == ALGORITHM_VERSION
    assert report.dhash_distance_threshold == DEFAULT_DHASH_DISTANCE
    assert report.exact_duplicate_count == 1
    assert report.duplicate_count == 1
    assert len(report.clusters) == 1
    assert report.clusters[0].tier == "exact"
    assert report.clusters[0].members == ["a", "b"]
    assert report.group_ids["a"] == report.group_ids["b"]


def test_tier2_canonical_matches_integer_upscaled_pixel_art(tmp_path: Path) -> None:
    native = _make_sprite(16)
    upscaled = native.resize((64, 64), Image.NEAREST)
    p1, p2 = tmp_path / "native.png", tmp_path / "up4x.png"
    native.save(p1)
    upscaled.save(p2)

    report = analyze_image_near_dups([("native", p1), ("up4x", p2)])
    assert report.exact_duplicate_count == 0
    assert report.canonical_duplicate_count == 1
    assert report.duplicate_count == 1
    assert len(report.clusters) == 1
    assert report.clusters[0].tier == "canonical"
    assert report.group_ids["native"] == report.group_ids["up4x"]


def test_tier3_near_dup_clusters_minor_edit_via_union_find(tmp_path: Path) -> None:
    base = _make_sprite(16)
    edit1 = _make_sprite(16, tweak_pixel=(4, 10, (190, 40, 40, 255)))
    edit2 = _make_sprite(16, tweak_pixel=(5, 11, (200, 45, 45, 255)))
    p0, p1, p2 = tmp_path / "s0.png", tmp_path / "s1.png", tmp_path / "s2.png"
    base.save(p0)
    edit1.save(p1)
    edit2.save(p2)

    report = analyze_image_near_dups([("s0", p0), ("s1", p1), ("s2", p2)])
    assert report.near_duplicate_count == 2
    assert report.duplicate_count == 2
    assert len(report.clusters) == 1
    assert report.clusters[0].tier == "near_dup"
    assert report.clusters[0].members == ["s0", "s1", "s2"]


def test_palette_swap_is_distinct_not_clustered(tmp_path: Path) -> None:
    red = _make_sprite(16, body=(220, 40, 40, 255), accent=(240, 220, 60, 255))
    blue = _make_sprite(16, body=(30, 80, 230, 255), accent=(80, 230, 210, 255))
    p1, p2 = tmp_path / "red.png", tmp_path / "blue.png"
    red.save(p1)
    blue.save(p2)

    report = analyze_image_near_dups([("red", p1), ("blue", p2)])
    assert report.duplicate_count == 0
    assert report.clusters == []
    assert report.group_ids["red"] != report.group_ids["blue"]


def test_flip_pair_reported_as_flip_of_not_counted_as_dup_and_shares_split_group_id(
    tmp_path: Path,
) -> None:
    orig = _make_sprite(16)
    flipped = orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    p1, p2 = tmp_path / "orig.png", tmp_path / "flip.png"
    orig.save(p1)
    flipped.save(p2)

    report = analyze_image_near_dups([("orig", p1), ("flip", p2)])
    assert report.duplicate_count == 0
    assert report.clusters == []
    assert report.flip_pair_count == 1
    assert len(report.flip_pairs) == 1
    assert report.flip_pairs[0].key == "flip"
    assert report.flip_pairs[0].flip_of == "orig"
    assert report.group_ids["orig"] == report.group_ids["flip"]
    assert len(report.group_ids["orig"]) == 64
    assert report.flip_pairs[0].group_id == report.group_ids["orig"]


def test_cluster_and_group_ids_are_order_independent(tmp_path: Path) -> None:
    s0 = _make_sprite(16)
    s1 = s0.resize((32, 32), Image.NEAREST)
    p0, p1 = tmp_path / "s0.png", tmp_path / "s1.png"
    s0.save(p0)
    s1.save(p1)

    r_ab = analyze_image_near_dups([("a", p0), ("b", p1)])
    r_ba = analyze_image_near_dups([("b", p1), ("a", p0)])
    assert r_ab.clusters[0].cluster_id == r_ba.clusters[0].cluster_id
    assert r_ab.group_ids == r_ba.group_ids


def test_near_dup_feeds_quality_report_and_debt_grade_while_flips_do_not(tmp_path: Path) -> None:
    base = _make_sprite(16)
    flipped = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    p_base, p_dup, p_flip = tmp_path / "base.png", tmp_path / "dup.png", tmp_path / "flip.png"
    base.save(p_base)
    base.save(p_dup)
    flipped.save(p_flip)

    rows = [
        {"instruction": f"describe sprite {i}", "output": f"sprite description number {i} with detail"}
        for i in range(4)
    ]

    flip_only = analyze_image_near_dups([("a", p_base), ("b", p_flip)])
    q_flip = build_basic_quality_report(rows, image_near_dup_report=flip_only)
    d_flip = build_debt_report(q_flip)
    assert q_flip.image_duplicate_count == 0
    assert not any(item.category == "image_near_duplicates" for item in d_flip.items)

    dup_rep = analyze_image_near_dups([("a", p_base), ("b", p_dup)])
    q_dup = build_basic_quality_report(rows, image_near_dup_report=dup_rep)
    d_dup = build_debt_report(q_dup)
    assert q_dup.image_duplicate_count == 1
    assert any(item.category == "image_near_duplicates" for item in d_dup.items)
    assert d_dup.grade != "A"


def test_cli_schema_validate_check_images_image_near_dups_flag(tmp_path: Path) -> None:
    runner = CliRunner()
    project_dir = tmp_path / "proj"
    schemas_dir = project_dir / "schemas"
    schemas_dir.mkdir(parents=True)
    schema_def = {
        "id": "sprites",
        "name": "Sprites",
        "version": "1.0.0",
        "fields": [
            {"name": "image", "type": "image_path", "required": True, "path_must_exist": True},
            {"name": "caption", "type": "string", "required": True},
        ],
    }
    (schemas_dir / "sprites.schema.json").write_text(json.dumps(schema_def), encoding="utf-8")

    img_root = tmp_path / "assets"
    img_root.mkdir()
    s = _make_sprite(16)
    s.save(img_root / "a.png")
    s.resize((32, 32), Image.NEAREST).save(img_root / "b.png")
    s.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(img_root / "c.png")

    data_path = tmp_path / "dataset.jsonl"
    data_rows = [
        {"image": "a.png", "caption": "red hero facing right in pixel art"},
        {"image": "b.png", "caption": "upscaled hero sprite in crisp pixel art"},
        {"image": "c.png", "caption": "hero sprite facing left in pixel art"},
    ]
    data_path.write_text("\n".join(json.dumps(r) for r in data_rows) + "\n", encoding="utf-8")

    bad = runner.invoke(
        app,
        [
            "schema-validate",
            str(project_dir),
            "sprites",
            "--data",
            str(data_path),
            "--path-root",
            str(img_root),
            "--image-near-dups",
        ],
    )
    assert bad.exit_code != 0

    ok = runner.invoke(
        app,
        [
            "schema-validate",
            str(project_dir),
            "sprites",
            "--data",
            str(data_path),
            "--path-root",
            str(img_root),
            "--check-images",
            "--image-near-dups",
            "--json",
        ],
    )
    assert ok.exit_code == 0, ok.output
    out = json.loads(ok.output)
    nd = out["image_near_dups"]
    assert nd["images_analyzed"] == 3
    assert nd["canonical_duplicate_count"] == 1
    assert nd["duplicate_count"] == 1
    assert nd["flip_pair_count"] == 1
    assert nd["group_ids"]["row:1:image"] == nd["group_ids"]["row:2:image"] == nd["group_ids"]["row:3:image"]
    assert out["quality_report"]["image_duplicate_count"] == 1
    assert any(item["category"] == "image_near_duplicates" for item in out["debt_items"])
    for fname in ("a.png", "b.png", "c.png"):
        assert (img_root / fname).is_file()
