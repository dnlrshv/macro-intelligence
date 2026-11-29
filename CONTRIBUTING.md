# Working in this repo (humans and agents)

- Layout: `src/mi/<package>/`, tests in `tests/<package>/`. Python 3.12, uv.
- One package per PR where possible; add dependencies to `pyproject.toml` in the same PR.
- Tests run in local CI on host2 (`local-ci` commit status; GitHub Actions budget exhausted, workflow kept for manual dispatch). Do **not** run test suites,
  installs or builds on host1 (RAM-starved); use CI or host2. Lint/format on touched files is fine.
- DB tests are marked `@pytest.mark.db` and use `MI_TEST_PG_DSN`; network tests are marked
  `@pytest.mark.network`, are deselected by default (`pytest -m network` runs them) and never run in CI — use recorded fixtures under `tests/fixtures/`.
- Runtime data lives under `MI_DATA_ROOT` (ARCHIVE) and `MI_PG_DATA` (mi-fast). Never write
  outside them; never to an internal disk.
- LLM calls go through `mi.llm` only. Agents working here must not invoke `claude`, `codex`,
  `agy`, `gemini` or `qwen` CLIs themselves except inside `mi.llm` adapter tests explicitly
  marked `network`.
- Design docs: `docs/01-adjusted-view.md`, `docs/02-implementation-plan.md`,
  `docs/03-plan-review-synthesis.md`.
