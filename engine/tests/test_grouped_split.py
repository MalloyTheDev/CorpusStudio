"""Tests for grouped splitting, split manifest sealing, and group-key leakage detection (#955)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corpus_studio.cli import app
from corpus_studio.gates.models import GateStatus
from corpus_studio.gates.runner import run_split_gate
from corpus_studio.platform.contracts import RunPlan, SplitManifest
from corpus_studio.platform.planner import compute_plan_hash, run_plan_hash_payload, verify_run_plan_hash
from corpus_studio.platform.runners import demo_training_plan
from corpus_studio.splitters.leakage import detect_split_leakage
from corpus_studio.splitters.random_splitter import grouped_split, random_split


def _rows(num_groups: int = 30, per_group: int = 3) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for g in range(num_groups):
        for i in range(per_group):
            out.append(
                {
                    "instruction": f"question for group {g} item {i}",
                    "output": f"answer for group {g} item {i}",
                    "group_id": f"grp-{g:03d}",
                }
            )
    return out


def test_grouped_split_keeps_every_group_in_one_partition() -> None:
    rows = _rows(num_groups=40, per_group=3)
    res = grouped_split(rows, group_by="group_id", train_ratio=0.7, validation_ratio=0.15, seed=7)

    assert len(res.train) + len(res.validation) + len(res.test) == len(rows)
    assert res.group_key == "group_id"
    assert res.group_counts is not None
    assert sum(res.group_counts.values()) == 40
    assert res.achieved_ratios is not None
    assert abs(sum(res.achieved_ratios.values()) - 1.0) < 1e-9
    assert res.assignment_digest is not None and len(res.assignment_digest) == 64

    train_keys = {r["group_id"] for r in res.train}
    val_keys = {r["group_id"] for r in res.validation}
    test_keys = {r["group_id"] for r in res.test}
    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)


def test_grouped_split_refuses_dotted_paths() -> None:
    with pytest.raises(ValueError, match="top-level fields only"):
        grouped_split(_rows(10), group_by="meta.group_id")


def test_grouped_split_refuses_missing_key_by_default_and_names_rows() -> None:
    rows = _rows(20, per_group=1)
    del rows[2]["group_id"]
    rows[7]["group_id"] = None
    rows[11]["group_id"] = "   "

    with pytest.raises(ValueError, match=r"rows \[2, 7, 11\]"):
        grouped_split(rows, group_by="group_id", train_ratio=0.7, validation_ratio=0.15, seed=42)


def test_grouped_split_allow_missing_group_isolates_rows_with_warning() -> None:
    rows = _rows(30, per_group=2)
    del rows[0]["group_id"]
    rows[5]["group_id"] = None

    res = grouped_split(
        rows,
        group_by="group_id",
        train_ratio=0.7,
        validation_ratio=0.15,
        seed=42,
        allow_missing_group=True,
    )
    assert any("lacked group_by field 'group_id'" in w for w in res.warnings)
    assert res.group_counts is not None
    assert sum(res.group_counts.values()) == 32


def test_grouped_split_assignment_is_independent_of_python_hash_seed() -> None:
    """sha256(f'{seed}:{key}') must produce identical assignments across PYTHONHASHSEED values."""
    script = (
        "import json\n"
        "from corpus_studio.splitters.random_splitter import grouped_split\n"
        "rows = [{'id': i, 'g': f'grp-{i % 25}'} for i in range(50)]\n"
        "res = grouped_split(rows, group_by='g', train_ratio=0.7, validation_ratio=0.15, seed=99)\n"
        "print(json.dumps({'digest': res.assignment_digest, 'counts': res.group_counts}))\n"
    )
    outputs = []
    for hash_seed in ("1", "123456"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(json.loads(proc.stdout))
    assert outputs[0] == outputs[1]


def test_grouped_split_fails_when_nonzero_target_partition_is_empty() -> None:
    rows = _rows(num_groups=2, per_group=2)
    with pytest.raises(ValueError, match="empty partition"):
        grouped_split(rows, group_by="group_id", train_ratio=0.7, validation_ratio=0.15, seed=42)


def test_grouped_split_warns_when_achieved_ratio_drifts_over_5pct() -> None:
    rows = _rows(num_groups=25, per_group=1)
    for i in range(40):
        rows.append({"instruction": f"big {i}", "output": f"ans {i}", "group_id": "grp-000"})
    res = grouped_split(rows, group_by="group_id", train_ratio=0.7, validation_ratio=0.15, seed=42)
    assert any("off target" in w for w in res.warnings)


def test_random_split_without_group_by_is_unchanged() -> None:
    rows = _rows(num_groups=10, per_group=2)
    res = random_split(rows, train_ratio=0.8, validation_ratio=0.1, seed=42)
    assert res.group_key is None
    assert res.group_counts is None
    assert res.assignment_digest is None
    assert len(res.train) == 16
    assert len(res.validation) == 2
    assert len(res.test) == 2


def test_leakage_gate_reports_group_key_crossings_and_states_when_not_checking() -> None:
    train = [{"instruction": "a1", "output": "b1", "group_id": "g1"}]
    val = [{"instruction": "a2", "output": "b2", "group_id": "g2"}]
    test = [{"instruction": "a3", "output": "b3", "group_id": "g1"}]

    report_no_group = detect_split_leakage(train, val, test)
    assert report_no_group.group_check_performed is False
    assert "Not checking group-key leakage" in report_no_group.group_check_note
    gate_no_group = run_split_gate(train, val, test)
    assert gate_no_group.results[0].status == GateStatus.PASS
    assert "Not checking group-key leakage" in gate_no_group.results[0].message

    report_grouped = detect_split_leakage(train, val, test, group_by="group_id")
    assert report_grouped.group_check_performed is True
    assert report_grouped.leaked_group_keys_count == 1
    assert report_grouped.leaked_group_keys[0].group_value == "g1"
    assert report_grouped.leaked_group_keys[0].splits == ["test", "train"]

    gate_grouped = run_split_gate(train, val, test, group_by="group_id")
    assert gate_grouped.results[0].status == GateStatus.BLOCK
    assert "g1" in gate_grouped.results[0].message


def test_split_manifest_is_sealed_by_run_plan_and_legacy_plans_verify_unchanged() -> None:
    legacy_plan = demo_training_plan()
    assert legacy_plan.split_manifest is None
    assert "split_manifest" not in json.loads(legacy_plan.model_dump_json())
    assert verify_run_plan_hash(legacy_plan)

    reloaded = RunPlan.model_validate_json(legacy_plan.model_dump_json())
    assert verify_run_plan_hash(reloaded)

    manifest = SplitManifest(
        group_key="group_id",
        seed=42,
        target_ratios={"train": 0.7, "validation": 0.15, "test": 0.15},
        achieved_ratios={"train": 0.72, "validation": 0.14, "test": 0.14},
        row_counts={"train": 72, "validation": 14, "test": 14},
        group_counts={"train": 21, "validation": 5, "test": 4},
        assignment_digest="a" * 64,
    )
    with_manifest = legacy_plan.model_copy(update={"split_manifest": manifest})
    sealed = with_manifest.model_copy(update={"plan_hash": compute_plan_hash(run_plan_hash_payload(with_manifest))})
    assert verify_run_plan_hash(sealed)

    tampered_manifest = manifest.model_copy(update={"assignment_digest": "b" * 64})
    tampered = sealed.model_copy(update={"split_manifest": tampered_manifest})
    assert not verify_run_plan_hash(tampered)


def test_cli_split_grouped_and_ungrouped(tmp_path: Path) -> None:
    runner = CliRunner()
    rows = _rows(num_groups=30, per_group=2)
    in_path = tmp_path / "data.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_plain = tmp_path / "out-plain"
    r_plain = runner.invoke(app, ["split", str(in_path), str(out_plain), "instruction"])
    assert r_plain.exit_code == 0, r_plain.output
    assert not (out_plain / "split_manifest.json").exists()
    data_plain = json.loads(r_plain.output)
    assert data_plain["leakage"]["group_check_performed"] is False

    out_grp = tmp_path / "out-grouped"
    r_grp = runner.invoke(
        app,
        [
            "split",
            str(in_path),
            str(out_grp),
            "instruction",
            "--train-ratio",
            "0.7",
            "--validation-ratio",
            "0.15",
            "--seed",
            "7",
            "--group-by",
            "group_id",
        ],
    )
    assert r_grp.exit_code == 0, r_grp.output
    manifest_file = out_grp / "split_manifest.json"
    assert manifest_file.exists()
    data_grp = json.loads(r_grp.output)
    assert data_grp["group_key"] == "group_id"
    assert data_grp["leakage"]["group_check_performed"] is True
    assert data_grp["leakage"]["leaked_group_keys_count"] == 0
    assert data_grp["split_manifest"]["assignment_digest"] == data_grp["assignment_digest"]


def _row(text: str, **extra: object) -> dict[str, object]:
    return {"instruction": text, "output": f"answer {text}", **extra}


def test_rows_without_usable_group_key_are_counted_and_reported_by_the_gate() -> None:
    train = [
        _row("t1", group_id="g1"),
        _row("t2"),  # missing key
        _row("t3", group_id=None),  # null
    ]
    val = [
        _row("v1", group_id="g2"),
        _row("v2", group_id=""),  # empty
        _row("v3", group_id="   "),  # whitespace-only
    ]
    test = [
        _row("s1", group_id="g3"),
        _row("s2", group_id={"nested": "g1"}),  # dict, refused by the splitter
        _row("s3", group_id=["g1"]),  # list, refused by the splitter
    ]

    report = detect_split_leakage(train, val, test, group_by="group_id")
    assert report.group_check_performed is True
    assert report.rows_without_group_key == 6
    assert report.leaked_group_keys_count == 0
    assert "6 row(s) had no usable group key" in report.group_check_note
    assert "not checked for group leakage" in report.group_check_note

    gate = run_split_gate(train, val, test, group_by="group_id").results[0]
    assert gate.status == GateStatus.PASS
    assert "6 row(s) had no usable group key" in gate.message
    assert "not checked for group leakage" in gate.message
    assert "6 row(s) had no usable group key" in gate.observed
    assert "not checked for group leakage" in gate.observed


def test_rows_without_group_key_are_reported_when_the_gate_blocks() -> None:
    train = [_row("t1", group_id="g1"), _row("t2")]
    val = [_row("v1", group_id="g2")]
    test = [_row("s1", group_id="g1"), _row("s2", group_id=None)]

    report = detect_split_leakage(train, val, test, group_by="group_id")
    assert report.rows_without_group_key == 2
    gate = run_split_gate(train, val, test, group_by="group_id").results[0]
    assert gate.status == GateStatus.BLOCK
    assert "g1" in gate.message
    assert "2 row(s) had no usable group key" in gate.message
    assert "2 row(s) had no usable group key" in gate.observed


def test_fully_keyed_splits_report_zero_rows_without_group_key() -> None:
    train = [_row("t1", group_id="g1")]
    val = [_row("v1", group_id="g2")]
    test = [_row("s1", group_id="g3")]
    report = detect_split_leakage(train, val, test, group_by="group_id")
    assert report.rows_without_group_key == 0
    assert report.group_check_note == "Checked group-key leakage on top-level field 'group_id'."
    gate = run_split_gate(train, val, test, group_by="group_id").results[0]
    assert "no usable group key" not in gate.message
    assert "no usable group key" not in gate.observed
    # Without group_by nothing is checked, so the count stays zero.
    assert detect_split_leakage([_row("x")], [], []).rows_without_group_key == 0


def test_whitespace_only_group_keys_are_not_checked() -> None:
    train = [_row("t1", group_id="  ")]
    test = [_row("s1", group_id="\t")]
    report = detect_split_leakage(train, [], test, group_by="group_id")
    assert report.rows_without_group_key == 2
    assert report.leaked_group_keys_count == 0


def test_int_and_string_group_keys_are_one_group() -> None:
    # Intentional: keys are normalized with str(), matching the grouped splitter.
    train = [_row("t1", group_id=1)]
    test = [_row("s1", group_id="1")]
    report = detect_split_leakage(train, [], test, group_by="group_id")
    assert report.rows_without_group_key == 0
    assert report.leaked_group_keys_count == 1
    assert report.leaked_group_keys[0].group_value == "1"
    assert report.leaked_group_keys[0].splits == ["test", "train"]


def test_group_leakage_reports_total_group_rows() -> None:
    train = [_row("t1", group_id="g1"), _row("t2", group_id="g1"), _row("t3", group_id="g1")]
    test = [_row("s1", group_id="g1")]
    report = detect_split_leakage(train, [], test, group_by="group_id")
    leak = report.leaked_group_keys[0]
    assert leak.group_row_count == 4
    assert "row_count" not in leak.model_dump()
    schema = type(leak).model_json_schema()
    assert "total rows in this group across all splits" in (
        schema["properties"]["group_row_count"]["description"].lower()
    )


@pytest.mark.parametrize("group_by", ["meta.group_id", "", "   "])
def test_detect_split_leakage_refuses_dotted_or_blank_group_by(group_by: str) -> None:
    with pytest.raises(ValueError, match="top-level fields only"):
        detect_split_leakage([_row("t1")], [], [_row("s1")], group_by=group_by)


def test_leaked_group_key_listing_is_capped_but_count_is_not() -> None:
    from corpus_studio.splitters.leakage import SPLIT_LEAKAGE_SAMPLE_LIMIT

    train = [_row(f"t{i}", group_id=f"g{i:03d}") for i in range(25)]
    test = [_row(f"s{i}", group_id=f"g{i:03d}") for i in range(25)]
    report = detect_split_leakage(train, [], test, group_by="group_id")
    assert SPLIT_LEAKAGE_SAMPLE_LIMIT == 20
    assert report.leaked_group_keys_count == 25
    assert len(report.leaked_group_keys) == SPLIT_LEAKAGE_SAMPLE_LIMIT

