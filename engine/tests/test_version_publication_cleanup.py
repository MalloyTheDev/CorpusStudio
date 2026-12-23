"""A failed version-record save must not leave a record-less row manifest (issue #945, registry part)."""

import json
from pathlib import Path

import pytest

import corpus_studio.versions.version_registry as vr

ROW = {"instruction": "Explain recursion.", "input": "", "output": "A function calls itself."}


def _project(tmp_path: Path) -> Path:
    (tmp_path / "project.json").write_text(
        json.dumps({"id": "p", "name": "P", "schema_id": "instruction"}), encoding="utf-8"
    )
    (tmp_path / "examples.jsonl").write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    return tmp_path


def _manifests(project: Path) -> list[str]:
    directory = vr.registry_dir(project)
    if not directory.exists():
        return []
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(vr.ROW_MANIFEST_SUFFIX))


def _disk_full(*_args, **_kwargs):
    raise OSError(28, "No space left on device")


def test_failed_record_save_removes_the_manifest_and_reraises(tmp_path: Path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.setattr(vr, "save_version_record", _disk_full)

    with pytest.raises(OSError) as excinfo:
        vr.publish_dataset_version(project, trigger="manual")

    assert excinfo.value.errno == 28  # the original error, unchanged
    assert vr.list_version_records(project) == []
    assert _manifests(project) == []


def test_publication_succeeds_after_a_failed_one(tmp_path: Path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.setattr(vr, "save_version_record", _disk_full)
    with pytest.raises(OSError):
        vr.publish_dataset_version(project, trigger="manual")
    monkeypatch.undo()

    record, capture = vr.publish_dataset_version(project, trigger="manual")

    assert capture.rows_stored
    assert [r.version_id for r in vr.list_version_records(project)] == [record.version_id]
    assert _manifests(project) == [vr.manifest_path(project, record.version_id).name]
    assert vr.load_row_manifest(project, record.version_id) == capture.row_ids


def test_success_path_writes_record_and_manifest(tmp_path: Path):
    project = _project(tmp_path)

    record, capture = vr.publish_dataset_version(project, trigger="manual")

    assert vr.record_path(project, record.version_id).exists()
    assert vr.manifest_path(project, record.version_id).exists()
    assert record.rows_stored and record.stored_row_count == capture.row_count == 1


def test_manifest_is_kept_when_the_record_landed_before_the_error(tmp_path: Path, monkeypatch):
    # If the record file is already in place when an error surfaces, the publication did
    # commit: its manifest must stay, or the record would point at nothing.
    project = _project(tmp_path)
    real_save = vr.save_version_record

    def save_then_fail(project_dir, record):
        real_save(project_dir, record)
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(vr, "save_version_record", save_then_fail)
    with pytest.raises(OSError):
        vr.publish_dataset_version(project, trigger="manual")

    (record,) = vr.list_version_records(project)
    assert vr.manifest_path(project, record.version_id).exists()


def test_fingerprint_only_failure_writes_nothing(tmp_path: Path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.setattr(vr, "save_version_record", _disk_full)

    with pytest.raises(OSError):
        vr.publish_dataset_version(project, trigger="manual", store_rows=False)

    assert vr.list_version_records(project) == []
    assert _manifests(project) == []
