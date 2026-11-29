import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mi.core.guard import (
    MARKER_NAME,
    MNT_IGNORE_OWNERSHIP,
    MNT_ROOTFS,
    DataRootError,
    MountInfo,
    check_data_root,
    darwin_statfs,
    data_dir,
    diskutil_info,
)
from mi.core.settings import Settings

EXT = "/Volumes/mi-archive"
GOOD_MOUNT = MountInfo(mount_point=EXT, fs_type="apfs", device="/dev/disk4s1", flags=0x1000)
BOOT_INFO = {
    "MountPoint": "/",
    "FilesystemType": "apfs",
    "APFSContainerReference": "disk1",
    "Internal": True,
    "Writable": False,
}
EXT_INFO = {
    "MountPoint": EXT,
    "FilesystemType": "apfs",
    "APFSContainerReference": "disk4",
    "Internal": False,
    "Writable": True,
}


class FakeDisks:
    def __init__(self, mount: MountInfo = GOOD_MOUNT, **ext_overrides: Any) -> None:
        self.mount = mount
        self.ext = {**EXT_INFO, **ext_overrides}
        self.ext = {k: v for k, v in self.ext.items() if v is not ...}
        self.statfs_calls: list[str] = []

    def statfs(self, path: str) -> MountInfo:
        self.statfs_calls.append(path)
        return self.mount

    def diskutil(self, target: str) -> dict[str, Any]:
        if target == "/":
            return dict(BOOT_INFO)
        if target == self.mount.mount_point:
            return dict(self.ext)
        raise DataRootError(f"unknown volume {target}")


def make_root(parent: Path) -> Path:
    r = parent / "market-intelligence"
    r.mkdir()
    (r / MARKER_NAME).write_text("")
    return r


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def run(root: Path, disks: FakeDisks, *, platform: str = "darwin", allow: bool = False) -> Path:
    return check_data_root(
        Settings(data_root=root, allow_any_data_root=allow),
        platform=platform,
        statfs_fn=disks.statfs,
        diskutil_fn=disks.diskutil,
    )


def test_accepts_marked_external_apfs_volume(root: Path) -> None:
    disks = FakeDisks()
    assert run(root, disks) == root.resolve()
    assert disks.statfs_calls == [str(root.resolve())]


def test_accepts_symlinked_root_and_checks_real_location(root: Path, tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(root)
    disks = FakeDisks()
    assert run(link, disks) == root.resolve()
    assert disks.statfs_calls == [str(root.resolve())]


def test_missing_root_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(DataRootError, match="does not exist"):
        run(tmp_path / "absent", FakeDisks())
    assert not (tmp_path / "absent").exists()


def test_relative_root_rejected() -> None:
    with pytest.raises(DataRootError, match="absolute"):
        run(Path("relative/dir"), FakeDisks())


def test_missing_marker_fails(root: Path) -> None:
    (root / MARKER_NAME).unlink()
    with pytest.raises(DataRootError, match="marker"):
        run(root, FakeDisks())


def test_marker_must_be_regular_file(root: Path, tmp_path: Path) -> None:
    (root / MARKER_NAME).unlink()
    (root / MARKER_NAME).mkdir()
    with pytest.raises(DataRootError, match="marker"):
        run(root, FakeDisks())
    (root / MARKER_NAME).rmdir()
    target = tmp_path / "elsewhere"
    target.write_text("")
    (root / MARKER_NAME).symlink_to(target)
    with pytest.raises(DataRootError, match="marker"):
        run(root, FakeDisks())


@pytest.mark.parametrize("fs", ["hfs", "exfat", "msdos", "smbfs", "nfs"])
def test_non_apfs_statfs_rejected(root: Path, fs: str) -> None:
    mount = MountInfo(mount_point=EXT, fs_type=fs, device="/dev/disk4s1", flags=0)
    with pytest.raises(DataRootError, match="not APFS"):
        run(root, FakeDisks(mount))


def test_non_apfs_diskutil_rejected(root: Path) -> None:
    with pytest.raises(DataRootError, match="not an APFS"):
        run(root, FakeDisks(FilesystemType="hfs"))


@pytest.mark.parametrize(
    "mount",
    [
        MountInfo("/", "apfs", "/dev/disk1s1s1", 0),
        MountInfo("/System/Volumes/Data", "apfs", "/dev/disk1s5", 0),
        MountInfo(EXT, "apfs", "/dev/disk1s1s1", MNT_ROOTFS),
    ],
    ids=["root", "data-volume", "rootfs-flag"],
)
def test_boot_volume_rejected(root: Path, mount: MountInfo) -> None:
    """An unmounted /Volumes/<name> dir sits on the boot volume and must be refused."""
    with pytest.raises(DataRootError, match="boot volume"):
        run(root, FakeDisks(mount))


def test_same_container_as_boot_rejected(root: Path) -> None:
    with pytest.raises(DataRootError, match="boot volume's APFS container"):
        run(root, FakeDisks(APFSContainerReference="disk1"))


def test_missing_container_rejected(root: Path) -> None:
    with pytest.raises(DataRootError, match="container"):
        run(root, FakeDisks(APFSContainerReference=...))


@pytest.mark.parametrize("internal", [True, ...], ids=["internal", "unknown"])
def test_internal_or_unknown_disk_rejected(root: Path, internal: Any) -> None:
    with pytest.raises(DataRootError, match="not an external volume"):
        run(root, FakeDisks(Internal=internal))


def test_read_only_volume_rejected(root: Path) -> None:
    with pytest.raises(DataRootError, match="read-only"):
        run(root, FakeDisks(Writable=False))


def test_noowners_mount_rejected_with_remediation(root: Path) -> None:
    mount = MountInfo(
        mount_point=EXT, fs_type="apfs", device="/dev/disk4s1", flags=0x1000 | MNT_IGNORE_OWNERSHIP
    )
    with pytest.raises(DataRootError, match=r"ignores ownership \(noowners\).*enableOwnership"):
        run(root, FakeDisks(mount))


def test_diskutil_owners_disabled_rejected_with_remediation(root: Path) -> None:
    with pytest.raises(DataRootError, match=r"ignores ownership \(noowners\).*enableOwnership"):
        run(root, FakeDisks(GlobalPermissionsEnabled=False))


def test_wrong_directory_owner_uid_rejected_with_remediation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("os.getuid", lambda: 99999)
    with pytest.raises(DataRootError, match=r"owned by uid .*enableOwnership.*chown"):
        run(root, FakeDisks())


def test_mount_point_disagreement_rejected(root: Path) -> None:
    with pytest.raises(DataRootError, match="mount point"):
        run(root, FakeDisks(MountPoint="/Volumes/other"))


def test_diskutil_failure_propagates(root: Path) -> None:
    def broken(target: str) -> dict[str, Any]:
        raise DataRootError("diskutil exploded")

    with pytest.raises(DataRootError, match="exploded"):
        check_data_root(
            Settings(data_root=root),
            platform="darwin",
            statfs_fn=FakeDisks().statfs,
            diskutil_fn=broken,
        )


@pytest.mark.parametrize("platform", ["linux", "win32", "freebsd"])
def test_non_macos_fails_closed_without_flag(root: Path, platform: str) -> None:
    disks = FakeDisks()
    with pytest.raises(DataRootError, match="MI_ALLOW_ANY_DATA_ROOT"):
        run(root, disks, platform=platform)
    assert disks.statfs_calls == []


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_allow_any_flag_bypasses_checks(tmp_path: Path, platform: str) -> None:
    target = tmp_path / "ci-data" / "nested"
    disks = FakeDisks(MountInfo("/", "ext4", "/dev/sda1", MNT_ROOTFS))
    assert run(target, disks, platform=platform, allow=True) == target.resolve()
    assert target.is_dir()
    assert disks.statfs_calls == []


def test_allow_any_flag_read_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "d"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    assert check_data_root(Settings(), platform="linux") == (tmp_path / "d").resolve()
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "0")
    with pytest.raises(DataRootError):
        check_data_root(Settings(), platform="linux")


def test_data_dir_creates_subdirectories(tmp_path: Path) -> None:
    s = Settings(data_root=tmp_path / "root", allow_any_data_root=True)
    path = data_dir("exports", "2026-10-28", settings=s)
    assert path == (tmp_path / "root" / "exports" / "2026-10-28").resolve()
    assert path.is_dir()


def test_data_dir_refuses_escape(tmp_path: Path) -> None:
    s = Settings(data_root=tmp_path / "root", allow_any_data_root=True)
    with pytest.raises(DataRootError, match="escapes"):
        data_dir("..", "outside", settings=s)
    assert not (tmp_path / "outside").exists()


def test_data_dir_runs_guard(tmp_path: Path) -> None:
    s = Settings(data_root=tmp_path / "absent")
    with pytest.raises(DataRootError):
        data_dir("exports", settings=s)
    assert not (tmp_path / "absent").exists()


darwin_only = pytest.mark.skipif(sys.platform != "darwin", reason="macOS volume checks")


@pytest.fixture
def internal_root() -> Iterator[Path]:
    """A marked root on the boot volume, wherever TMPDIR points.

    ``tmp_path`` follows TMPDIR, which local CI points at an external APFS volume where the guard
    rightly accepts a marked directory. ``/private/tmp`` is always on the boot volume.
    """
    with tempfile.TemporaryDirectory(prefix="mi-guard-", dir="/private/tmp") as d:
        yield make_root(Path(d))


@darwin_only
def test_real_statfs_root_is_rootfs() -> None:
    info = darwin_statfs("/")
    assert info.mount_point == "/"
    assert info.fs_type == "apfs"
    assert info.flags & MNT_ROOTFS


@darwin_only
def test_real_diskutil_boot_volume() -> None:
    info = diskutil_info("/")
    assert info["MountPoint"] == "/"
    assert info.get("APFSContainerReference")


@darwin_only
def test_real_guard_rejects_internal_disk(
    internal_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default macOS checks on a marked directory on the internal disk must fail.

    Runs under local CI's MI_ALLOW_ANY_DATA_ROOT=1: the flag is pinned off, so the checks run.
    """
    assert darwin_statfs(str(internal_root)).mount_point in ("/", "/System/Volumes/Data")
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    with pytest.raises(DataRootError, match="boot volume"):
        check_data_root(Settings(data_root=internal_root, allow_any_data_root=False))


@darwin_only
def test_real_guard_rejects_unmounted_default(tmp_path: Path) -> None:
    with pytest.raises(DataRootError):
        check_data_root(Settings(data_root=Path("/Volumes/mi-guard-test-not-mounted/mi")))
