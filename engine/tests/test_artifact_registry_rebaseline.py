"""Re-registration and no-baseline handling at the promote gate (issue #893, parts 2 and 3)."""

from pathlib import Path

import pytest

from corpus_studio.gates.basic_gates import artifact_integrity_gate
from corpus_studio.gates.models import GateStatus
from corpus_studio.gates.runner import PromoteBlockedError, promote_artifact
from corpus_studio.training.artifact_registry import (
    CANDIDATE,
    KEPT,
    OK,
    REJECTED,
    artifact_content_integrity,
    artifact_integrity,
    compute_content_hash,
    artifact_path,
    load_artifact_record,
    register_artifact,
    update_artifact_status,
)
from corpus_studio.training.run_registry import TrainingRunRecord, save_run_record

RUN_ID = "20260702T180000-a"
# Literal values (not the module constants) so the expected record content is pinned.
UNVERIFIED = "unverified"
STATUS_RESET_NOTE = "status reset to candidate: registered bytes changed"


def _make_run(project: Path) -> None:
    save_run_record(
        project,
        TrainingRunRecord(
            run_id=RUN_ID, created_at="t", updated_at="t", status="succeeded",
            base_model="Qwen/Qwen2.5-Coder-7B",
        ),
    )


def _adapter_dir(root: Path) -> Path:
    adapter = root / "out" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"\x01" * 64)
    return adapter


def test_reregister_with_changed_weights_resets_kept_to_candidate(tmp_path: Path):
    _make_run(tmp_path)
    adapter = _adapter_dir(tmp_path)
    first = register_artifact(tmp_path, RUN_ID, str(adapter), notes="first run", now="t1")
    update_artifact_status(tmp_path, first.artifact_id, KEPT, now="t2")

    (adapter / "adapter_model.safetensors").write_bytes(b"\x02" * 128)
    again = register_artifact(tmp_path, RUN_ID, str(adapter), now="t3")

    assert again.status == CANDIDATE
    assert again.notes == f"first run; {STATUS_RESET_NOTE}"
    assert again.content_hash == compute_content_hash(str(adapter))
    assert again.content_hash != first.content_hash
    assert again.created_at == "t1"
    stored = load_artifact_record(artifact_path(tmp_path, first.artifact_id))
    assert stored.status == CANDIDATE


def test_reregister_with_changed_weights_resets_rejected_to_candidate(tmp_path: Path):
    _make_run(tmp_path)
    adapter = _adapter_dir(tmp_path)
    first = register_artifact(tmp_path, RUN_ID, str(adapter), now="t1")
    update_artifact_status(tmp_path, first.artifact_id, REJECTED, now="t2")

    (adapter / "adapter_model.safetensors").write_bytes(b"\x03" * 32)
    again = register_artifact(tmp_path, RUN_ID, str(adapter), now="t3")

    assert again.status == CANDIDATE
    assert again.notes == STATUS_RESET_NOTE


def test_reregister_with_identical_bytes_keeps_status(tmp_path: Path):
    _make_run(tmp_path)
    adapter = _adapter_dir(tmp_path)
    first = register_artifact(tmp_path, RUN_ID, str(adapter), now="t1")
    update_artifact_status(tmp_path, first.artifact_id, KEPT, now="t2")

    again = register_artifact(tmp_path, RUN_ID, str(adapter), now="t3")

    assert again.status == KEPT
    assert again.notes == ""
    assert again.content_hash == first.content_hash


def test_reregister_legacy_record_without_content_hash_uses_fingerprint(tmp_path: Path):
    from corpus_studio.training.artifact_registry import save_artifact_record

    _make_run(tmp_path)
    adapter = _adapter_dir(tmp_path)
    first = register_artifact(tmp_path, RUN_ID, str(adapter), now="t1")
    legacy = first.model_copy(update={"content_hash": None, "status": KEPT})
    save_artifact_record(tmp_path, legacy)

    unchanged = register_artifact(tmp_path, RUN_ID, str(adapter), now="t2")
    assert unchanged.status == KEPT

    save_artifact_record(tmp_path, legacy)
    (adapter / "adapter_model.safetensors").write_bytes(b"\x04" * 200)
    changed = register_artifact(tmp_path, RUN_ID, str(adapter), now="t3")
    assert changed.status == CANDIDATE


def test_empty_dir_registration_is_unverified_after_weights_appear(tmp_path: Path):
    _make_run(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    record = register_artifact(tmp_path, RUN_ID, str(out), now="t1")
    assert record.fingerprint is None and record.content_hash is None

    (out / "adapter_config.json").write_text("{}", encoding="utf-8")
    (out / "adapter_model.safetensors").write_bytes(b"\x07" * 32)

    assert artifact_content_integrity(record) == UNVERIFIED
    # The cheap LIST check is intentionally unchanged.
    assert artifact_integrity(record) == OK
    assert artifact_integrity_gate(UNVERIFIED).status == GateStatus.BLOCK


def test_empty_dir_registration_blocks_promotion(tmp_path: Path):
    _make_run(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    record = register_artifact(tmp_path, RUN_ID, str(out), now="t1")
    (out / "adapter_model.safetensors").write_bytes(b"\x07" * 32)

    with pytest.raises(PromoteBlockedError) as excinfo:
        promote_artifact(tmp_path, record.artifact_id, now="t2")
    integrity = [r for r in excinfo.value.report.results if r.gate_id == "integrity"]
    assert integrity and integrity[0].status == GateStatus.BLOCK
    assert "unverified" in integrity[0].observed
    stored = load_artifact_record(artifact_path(tmp_path, record.artifact_id))
    assert stored.status == CANDIDATE

    # Re-registering now that the weights exist sets a real baseline.
    rebased = register_artifact(tmp_path, RUN_ID, str(out), now="t3")
    assert rebased.content_hash is not None
    assert artifact_content_integrity(rebased) == OK


def test_legacy_record_with_fingerprint_only_still_ok_when_unchanged(tmp_path: Path):
    _make_run(tmp_path)
    adapter = _adapter_dir(tmp_path)
    record = register_artifact(tmp_path, RUN_ID, str(adapter), now="t1")
    legacy = record.model_copy(update={"content_hash": None})
    assert artifact_content_integrity(legacy) == OK
