"""Data-root guard: refuse to write anywhere but a mounted external APFS data volume.

The guard fails closed. ``MI_DATA_ROOT`` is accepted only when

* it exists and is a directory (after resolving symlinks),
* it contains the marker file ``.mi-data-root`` (a regular file, not a symlink),
* ``statfs`` places it on an APFS file system that is not the root/boot file system,
* ``diskutil`` agrees on the mount point and file system, the volume is writable, is not
  internal, and does not share an APFS container with the boot volume.

An unmounted ``/Volumes/<name>`` directory lives on the boot volume and therefore fails.
Non-macOS hosts (Linux CI) always fail unless ``MI_ALLOW_ANY_DATA_ROOT`` is set; that flag
is for tests only and skips every volume check.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import plistlib
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mi.core.settings import Settings, get_settings

log = logging.getLogger(__name__)

MARKER_NAME = ".mi-data-root"
MNT_ROOTFS = 0x00004000  # <sys/mount.h>: identifies the root file system
MNT_IGNORE_OWNERSHIP = 0x00200000  # <sys/mount.h>: the volume is mounted `noowners`
DISKUTIL = "/usr/sbin/diskutil"
_BOOT_MOUNT_PREFIXES = ("/System/Volumes/",)


class DataRootError(RuntimeError):
    """The data root is not safe to write to."""


@dataclass(frozen=True)
class MountInfo:
    """The parts of ``struct statfs`` the guard needs."""

    mount_point: str
    fs_type: str
    device: str
    flags: int


StatfsFn = Callable[[str], MountInfo]
DiskutilFn = Callable[[str], dict[str, Any]]


class _Statfs64(ctypes.Structure):
    # struct statfs with 64-bit inodes (macOS, <sys/mount.h>, MFSTYPENAMELEN 16, MAXPATHLEN 1024)
    _fields_ = [
        ("f_bsize", ctypes.c_uint32),
        ("f_iosize", ctypes.c_int32),
        ("f_blocks", ctypes.c_uint64),
        ("f_bfree", ctypes.c_uint64),
        ("f_bavail", ctypes.c_uint64),
        ("f_files", ctypes.c_uint64),
        ("f_ffree", ctypes.c_uint64),
        ("f_fsid", ctypes.c_int32 * 2),
        ("f_owner", ctypes.c_uint32),
        ("f_type", ctypes.c_uint32),
        ("f_flags", ctypes.c_uint32),
        ("f_fssubtype", ctypes.c_uint32),
        ("f_fstypename", ctypes.c_char * 16),
        ("f_mntonname", ctypes.c_char * 1024),
        ("f_mntfromname", ctypes.c_char * 1024),
        ("f_flags_ext", ctypes.c_uint32),
        ("f_reserved", ctypes.c_uint32 * 7),
    ]


def darwin_statfs(path: str) -> MountInfo:
    """Call libc ``statfs`` (64-bit inode variant) on macOS."""
    if sys.platform != "darwin":
        raise DataRootError("statfs check is only implemented for macOS")
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    fn = getattr(libc, "statfs$INODE64", None) or libc.statfs
    fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(_Statfs64)]
    fn.restype = ctypes.c_int
    buf = _Statfs64()
    if fn(os.fsencode(path), ctypes.byref(buf)) != 0:
        err = ctypes.get_errno()
        raise DataRootError(f"statfs({path!r}) failed: {os.strerror(err)}")
    return MountInfo(
        mount_point=os.fsdecode(buf.f_mntonname),
        fs_type=os.fsdecode(buf.f_fstypename),
        device=os.fsdecode(buf.f_mntfromname),
        flags=int(buf.f_flags),
    )


def diskutil_info(target: str) -> dict[str, Any]:
    """``diskutil info -plist <target>`` as a dict."""
    try:
        proc = subprocess.run(
            [DISKUTIL, "info", "-plist", target],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DataRootError(f"diskutil info {target!r} failed: {exc}") from exc
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip() or proc.stdout[:200]
        raise DataRootError(f"diskutil info {target!r} failed: {msg!r}")
    try:
        info = plistlib.loads(proc.stdout)
    except Exception as exc:
        raise DataRootError(f"diskutil info {target!r}: unreadable plist") from exc
    if not isinstance(info, dict):
        raise DataRootError(f"diskutil info {target!r}: unexpected output")
    return info


def check_data_root(
    settings: Settings | None = None,
    *,
    platform: str | None = None,
    statfs_fn: StatfsFn | None = None,
    diskutil_fn: DiskutilFn | None = None,
) -> Path:
    """Return the resolved data root, or raise :class:`DataRootError`."""
    settings = settings or get_settings()
    platform = platform or sys.platform
    root = Path(settings.data_root)
    if not root.is_absolute():
        raise DataRootError(f"MI_DATA_ROOT must be an absolute path, got {str(root)!r}")

    if settings.allow_any_data_root:
        log.warning("MI_ALLOW_ANY_DATA_ROOT is set: data-root volume checks are disabled")
        root.mkdir(parents=True, exist_ok=True)
        return root.resolve(strict=True)

    if platform != "darwin":
        raise DataRootError(
            f"data-root guard only accepts macOS volumes (platform {platform!r}); "
            "set MI_ALLOW_ANY_DATA_ROOT=1 for tests"
        )

    if not root.is_dir():
        raise DataRootError(f"data root {str(root)!r} does not exist (volume not mounted?)")
    resolved = root.resolve(strict=True)
    marker = resolved / MARKER_NAME
    if marker.is_symlink() or not marker.is_file():
        raise DataRootError(f"marker file {str(marker)!r} is missing")

    mount = (statfs_fn or darwin_statfs)(str(resolved))
    if mount.fs_type.lower() != "apfs":
        raise DataRootError(f"{str(resolved)!r} is on {mount.fs_type!r}, not APFS")
    if (
        mount.flags & MNT_ROOTFS
        or mount.mount_point == "/"
        or mount.mount_point.startswith(_BOOT_MOUNT_PREFIXES)
    ):
        raise DataRootError(
            f"{str(resolved)!r} is on the boot volume ({mount.mount_point!r}); "
            "is the data volume mounted?"
        )
    if mount.flags & MNT_IGNORE_OWNERSHIP:
        raise DataRootError(
            f"{mount.mount_point!r} ignores ownership (noowners); enable ownership on the "
            f"volume before running services or backups: sudo diskutil enableOwnership "
            f"{mount.mount_point} (docs/ops.md)"
        )

    get_info = diskutil_fn or diskutil_info
    info = get_info(mount.mount_point)
    boot = get_info("/")
    if info.get("MountPoint") != mount.mount_point:
        raise DataRootError(
            f"diskutil reports mount point {info.get('MountPoint')!r}, "
            f"statfs reports {mount.mount_point!r}"
        )
    if str(info.get("FilesystemType", "")).lower() != "apfs":
        raise DataRootError(f"{mount.mount_point!r} is not an APFS volume according to diskutil")
    if info.get("Writable") is False:
        raise DataRootError(f"{mount.mount_point!r} is mounted read-only")
    if info.get("GlobalPermissionsEnabled") is False:
        raise DataRootError(
            f"{mount.mount_point!r} ignores ownership (noowners): diskutil reports "
            f"'Owners: Disabled'; enable ownership on the volume before running services or "
            f"backups: sudo diskutil enableOwnership {mount.mount_point} (docs/ops.md)"
        )
    if info.get("Internal") is not False:
        raise DataRootError(f"{mount.mount_point!r} is not an external volume")
    container = info.get("APFSContainerReference")
    if not container:
        raise DataRootError(f"{mount.mount_point!r} has no APFS container reference")
    if container == boot.get("APFSContainerReference"):
        raise DataRootError(f"{mount.mount_point!r} shares the boot volume's APFS container")
    owner_uid = resolved.stat().st_uid
    if owner_uid != os.getuid():
        raise DataRootError(
            f"data root {str(resolved)!r} is owned by uid {owner_uid}, expected uid "
            f"{os.getuid()}; enable ownership on the volume and fix ownership: "
            f"sudo diskutil enableOwnership {mount.mount_point} && "
            f"sudo chown -R $(id -un):$(id -gn) {resolved} (docs/ops.md)"
        )
    return resolved


def data_dir(*parts: str, settings: Settings | None = None) -> Path:
    """A directory under the guarded data root, created on demand."""
    root = check_data_root(settings)
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise DataRootError(f"{str(path)!r} escapes the data root {str(root)!r}")
    path.mkdir(parents=True, exist_ok=True)
    return path
