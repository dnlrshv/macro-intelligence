# Insights

`mi alerts` evaluates active forecast consensus, linked stance revisions, owner thesis
forecasts, and upcoming release-calendar events. It sends a single report to Telegram chat
IDs configured in `MI_TELEGRAM_ALLOWED_CHAT_IDS`, using the existing token settings and
owner identity. Use `mi alerts --no-send --json` to inspect without delivery.

Directional consensus gives each forecaster identity one vote per target: the arithmetic
mean of its active current call directions. Conflicting calls cancel, and skill weights
apply once per identity. The top decile contains `ceil(eligible identities / 10)` forecasters,
ranked by skill with identity as the tie-breaker. Its stance averages those same identity
votes. `n_forecasts` and `directions` remain raw active directional-call counts.
Thesis checks compare up/flat/down with the sign of each selected forecaster's mean stance;
contrary attribution lists each identity once, even when different identities share a name.

Maintain the calendar at `$MI_DATA_ROOT/config/release-calendar.yaml`; the expected YAML
shape is shown in [`config/release-calendar.example.yaml`](../../../config/release-calendar.example.yaml).
Supported `kind` values are `cpi`, `nfp`, and `central_bank`. The job emits pre-notes for the
next seven days and compares supplied or forecast-median consensus with the highest-ranked
active forecasts.

To create a thesis eligible for invalidation checks, add it with both a canonical target and
a directional stance:

```text
mi thesis add "Inflation stays high" "Inflation remains elevated" \
  --target US.CPI.YOY --direction 1
```

Legacy text-only theses remain available but cannot be compared with forecast directions.
Forecast insights are appended to matching `mi brief` results when a target ID or target name
matches the brief topic.
