"""Cloud-sync folders below the mount point and symlinked paths in the storage profiler (issue #903)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from corpus_studio.platform.contracts import StorageDevice
from corpus_studio.platform.enums import StorageInterface, StorageRole, StorageSuitability
from corpus_studio.platform.storage_profiler import (
    assess_path_for_role,
    assess_role,
    build_storage_profile,
    find_device_for_path,
)

_GB = 1_000_000_000
_CLOUD_REASON = "inside a cloud-sync folder"


def _device(mount_point: str, interface: StorageInterface = StorageInterface.nvme_pcie) -> StorageDevice:
    return StorageDevice(
        mount_point=mount_point,
        filesystem="ext4",
        interface=interface,
        total_bytes=2000 * _GB,
        free_bytes=1500 * _GB,
        removable=False,
        rotational=False,
        cloud_synced=False,
        wsl_host_drive=False,
    )


def _has_cloud_reason(reasons: list[str]) -> bool:
    return any(reason.startswith(_CLOUD_REASON) for reason in reasons)


def _symlink_or_skip(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")


def test_dropbox_folder_below_the_mount_is_unsuitable_for_checkpoints(tmp_path: Path):
    root = _device(str(tmp_path))
    path = str(tmp_path / "home" / "someone" / "Dropbox" / "corpus-runs" / "checkpoints")

    verdict = assess_path_for_role(path, StorageRole.checkpoints, devices=[root])

    assert verdict.suitability == StorageSuitability.unsuitable
    assert _has_cloud_reason(verdict.reasons)
    assert verdict.path == path


def test_onedrive_business_folder_is_unsuitable_for_offload(tmp_path: Path):
    root = _device(str(tmp_path))
    path = str(tmp_path / "home" / "someone" / "OneDrive - Contoso" / "offload")

    verdict = assess_path_for_role(path, StorageRole.optimizer_offload, devices=[root])

    assert verdict.suitability == StorageSuitability.unsuitable
    assert _has_cloud_reason(verdict.reasons)


def test_plain_folder_verdict_is_unchanged(tmp_path: Path):
    root = _device(str(tmp_path))
    path = str(tmp_path / "home" / "someone" / "runs" / "checkpoints")

    verdict = assess_path_for_role(path, StorageRole.checkpoints, devices=[root])

    assert verdict.suitability == StorageSuitability.suitable
    assert verdict.reasons == []


def test_low_write_role_in_a_sync_folder_is_not_flagged(tmp_path: Path):
    root = _device(str(tmp_path))
    path = str(tmp_path / "Dropbox" / "models")

    verdict = assess_path_for_role(path, StorageRole.model_cache, devices=[root])

    assert not _has_cloud_reason(verdict.reasons)


def test_assess_role_path_flag_is_honored_and_defaults_off():
    device = _device("/data")
    flagged = assess_role(
        role=StorageRole.checkpoints, path="/data/x", device=device,
        inside_source_repo=False, path_cloud_synced=True,
    )
    plain = assess_role(
        role=StorageRole.checkpoints, path="/data/x", device=device, inside_source_repo=False,
    )
    assert flagged.suitability == StorageSuitability.unsuitable and _has_cloud_reason(flagged.reasons)
    assert plain.suitability == StorageSuitability.suitable


def test_symlink_onto_a_usb_mount_resolves_to_the_usb_device(tmp_path: Path):
    base = Path(os.path.realpath(tmp_path))
    usb_mount = base / "usbmount"
    (usb_mount / "ck").mkdir(parents=True)
    link = base / "ck-link"
    _symlink_or_skip(usb_mount / "ck", link)
    devices = [_device(str(base)), _device(str(usb_mount), StorageInterface.usb)]

    found = find_device_for_path(str(link), devices)
    verdict = assess_path_for_role(str(link), StorageRole.checkpoints, devices=devices)

    assert found is not None and found.mount_point == str(usb_mount)
    assert verdict.suitability == StorageSuitability.unsuitable
    assert verdict.interface == StorageInterface.usb
    assert verdict.path == str(link)


def test_symlink_into_a_sync_folder_is_flagged(tmp_path: Path):
    base = Path(os.path.realpath(tmp_path))
    synced = base / "Dropbox" / "ck"
    synced.mkdir(parents=True)
    link = base / "ck-link"
    _symlink_or_skip(synced, link)

    verdict = assess_path_for_role(str(link), StorageRole.checkpoints, devices=[_device(str(base))])

    assert verdict.suitability == StorageSuitability.unsuitable
    assert _has_cloud_reason(verdict.reasons)


def test_build_storage_profile_flags_a_sync_folder_path(tmp_path: Path):
    path = str(tmp_path / "Dropbox" / "offload")
    profile = build_storage_profile({StorageRole.optimizer_offload: path})
    (assessment,) = profile.assessments
    if assessment.suitability == StorageSuitability.unknown:
        pytest.skip("no storage device could be characterized for the temp dir on this host")
    assert assessment.suitability == StorageSuitability.unsuitable
    assert _has_cloud_reason(assessment.reasons)
