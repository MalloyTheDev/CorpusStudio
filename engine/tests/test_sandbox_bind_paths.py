"""The sandbox launcher refuses binds that would re-open the read-only root, and unshares PID (#907)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from corpus_studio.platform import sandbox as sb
from corpus_studio.platform.contracts import SandboxPolicy

INNER = ["python", "-c", "pass"]


def _subseq(argv: list[str], seq: list[str]) -> bool:
    return any(argv[i : i + len(seq)] == seq for i in range(len(argv) - len(seq) + 1))


def test_bubblewrap_argv_unshares_the_pid_namespace():
    argv = sb.build_sandboxed_argv(SandboxPolicy(), INNER, backend="bubblewrap")
    assert "--unshare-pid" in argv
    assert argv.index("--unshare-pid") < argv.index("--")


@pytest.mark.parametrize(
    "path",
    ["/", "/home", "/usr", "/usr/lib", "/etc/ssh", "/var", "/tmp", "/proc/self", "/run"],
)
@pytest.mark.parametrize("backend", ["bubblewrap", "unshare"])
def test_writable_root_or_system_paths_are_refused(path: str, backend: str):
    with pytest.raises(sb.SandboxUnavailableError):
        sb.build_sandboxed_argv(SandboxPolicy(writable_paths=[path]), INNER, backend=backend)


@pytest.mark.parametrize(
    "path", ["/tmp/..", "/home/user/../../", "/run//out", "/run/out/", "/run/./out", "//run/out"]
)
def test_non_normalized_writable_paths_are_refused(path: str):
    with pytest.raises(sb.SandboxUnavailableError):
        sb.build_sandboxed_argv(SandboxPolicy(writable_paths=[path]), INNER, backend="bubblewrap")


@pytest.mark.parametrize("path", ["/run/out", "/home/someone/project/runs/r1", "/var/tmp/run-1"])
def test_run_scoped_writable_path_is_bound(path: str):
    argv = sb.build_sandboxed_argv(SandboxPolicy(writable_paths=[path]), INNER, backend="bubblewrap")
    assert _subseq(argv, ["--bind", path, path])


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="needs a host where /etc is a real system tree and POSIX writable paths are accepted",
)
def test_symlink_into_a_system_tree_is_refused(tmp_path: Path):
    link = tmp_path / "out"
    try:
        os.symlink("/etc", link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    real_tmp = os.path.realpath(tmp_path)
    if real_tmp != str(tmp_path):
        pytest.skip("temp dir is itself behind a symlink on this host")
    with pytest.raises(sb.SandboxUnavailableError):
        sb.build_sandboxed_argv(SandboxPolicy(writable_paths=[str(link)]), INNER, backend="bubblewrap")


def test_gpu_device_under_dev_is_accepted():
    policy = SandboxPolicy(gpu_devices=["/dev/nvidia0", "/dev/nvidiactl"])
    argv = sb.build_sandboxed_argv(policy, INNER, backend="bubblewrap")
    assert _subseq(argv, ["--dev-bind", "/dev/nvidia0", "/dev/nvidia0"])


@pytest.mark.parametrize("device", ["/dev/../etc", "/etc/passwd", "/dev", "/dev/", "/dev//nvidia0"])
def test_gpu_device_outside_dev_or_unnormalized_is_refused(device: str):
    with pytest.raises(sb.SandboxUnavailableError):
        sb.build_sandboxed_argv(SandboxPolicy(gpu_devices=[device]), INNER, backend="bubblewrap")


def test_no_backend_still_refuses_before_path_checks():
    with pytest.raises(sb.SandboxUnavailableError, match="no usable sandbox backend"):
        sb.build_sandboxed_argv(SandboxPolicy(writable_paths=["/"]), INNER, backend=None)
