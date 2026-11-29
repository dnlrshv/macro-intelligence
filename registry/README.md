# Registry seeds

These YAML files are the tracked source of truth for canonical people,
institutions, affiliation history, targets, and dated provider bindings. Apply
changes by editing the YAML and running `mi registry sync` after the database
has been migrated. Sync is idempotent by slug, canonical target ID, and binding
identity.

Targets require a canonical `id`, `sign_convention`, `unit`, and
`reference_period`. A name that does not resolve to a target remains unresolved;
target resolution intentionally accepts canonical IDs only. Single stocks are
added after an OpenFIGI match as `STOCK:<FIGI>`.

Run `mi registry review` weekly to print unresolved person and institution
clusters with at least five sightings.
