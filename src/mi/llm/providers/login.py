"""Read the session's login without letting inference update its source files.

Only credential records are copied to the call workspace; settings, plugins and tools are
never imported. macOS keychain reads use the original provider namespace and normal user.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from mi.llm import sandbox
from mi.llm.types import AuthExpired


def source_dir(variable: str, default: str) -> Path:
    return Path(os.environ.get(variable) or Path.home() / default).expanduser()


def keychain_read(service: str, account: str, ws: sandbox.Workspace) -> str | None:
    if sys.platform != "darwin":
        return None
    # Never include returned bytes in errors, argv logs, or raw model responses.
    try:
        result = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-s", service, "-a", account, "-w"],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
            cwd=ws.cwd,
            env=sandbox.scrubbed_env(extra={"TMPDIR": str(ws.tmp)}),
        )
    except (OSError, subprocess.SubprocessError):
        raise AuthExpired("could not read provider login from the user keychain") from None
    if result.returncode == 44:  # errSecItemNotFound: provider can report missing auth normally
        return None
    if result.returncode:
        raise AuthExpired("could not read provider login from the user keychain")
    return result.stdout.strip() or None


def copy_login(source: Path, destination: Path, filename: str) -> None:
    text = sandbox.read_private(source, filename)
    if text is not None:
        sandbox.write_private(destination, filename, text)
