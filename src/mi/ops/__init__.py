"""Operations: rendering the launchd/Postgres/Tailscale templates under ``ops/``, nightly
backups, restore drills and the host2 -> host1 migration.

Nothing in this package installs anything: rendered files go to a directory the caller names,
and the scripts under ``ops/bin`` are run by hand (installation is scheduled for December).
"""

from pathlib import Path

# The repository checkout's ``ops/`` directory (templates, scripts, host configs).
OPS_DIR = Path(__file__).resolve().parents[3] / "ops"
