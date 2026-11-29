# ops/

Templates, host configs and scripts for running market-intelligence on host1 (production from
December 2026). Nothing here is installed by the build; see [docs/ops.md](../docs/ops.md).

The owner-authorized host2 interim uses `bin/prepare-host2-interim` and
`config/host2-interim-routing.yaml`; see [its runbook](../docs/interim-host2.md).

- `config/<host>.toml`: paths, volumes, ports and service commands for one host.
- `templates/`: launchd plists, service environment, Postgres config, `tailscale serve`.
- `bin/mi-service`: the entry point of rendered service LaunchAgents (mount guard, TMPDIR/cache/log
  containment, fast shutdown).
- `bin/mi-ops`: `mi ops ...` with the rendered environment, behind the same mount guard and
  TMPDIR/cache containment.
- `bin/pg-init-cluster`: creates the Postgres + pgvector cluster on mi-fast.
- `bin/migrate-host2-interim`: runs the `host2-interim -> host1` cutover migration (dry run by
  default; `--apply` to execute) and generates the row-count + blob SHA-256 parity report.
- `lib/volume-guard.sh`: the two-volume mount check and the containment checks (directories,
  files, caches and every symlink below them) shared by the scripts.

`[window]` in the host config controls heavy work (default 00:30–07:00 Europe/Zurich,
600-second grace). RSS/Telegram default to hourly daytime light polls; other collectors
wait for night. The grace deadline covers preparation, cleanup and checkpoint I/O. A stuck
worker is killed by an independent watchdog; its bounded, fenced leases are deferred by the
next worker's lease reaper without spending retries. Providers execute only after that
watchdog acknowledges group custody, with the startup owner retained as fallback. Failed or
late acknowledgement prevents execution; custody lasts through group cleanup and reaping.
See the host-window runbook for recovery
and RSS revision guarantees. `mi ops render` includes the daily guarded `com.mi.annotation-panel` calendar,
replacing the standalone weekly template. See [the host work window](../docs/ops.md#host-work-window)
and [the annotation runbook](../docs/annotation.md#9-nightly-user-launchagent).
Nothing is installed or loaded by rendering or by this build. `mi ops run-now <job>` is the
owner's one-invocation timing override; it preserves quota and data-root guards.
