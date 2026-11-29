"""One-off import of the trading-bot source registry into the ``sources`` table.

Reads ``config/research_document_sources.yaml`` (the ``sources`` list plus ``defaults``) and
``config/source_tiers.yaml``. Per source it writes slug, name, URL, source type, license class,
region / asset / type tags, tier, enabled flag, the crawl ``config`` and ``notes``.

YAML parsers drop comments, but the legacy comments carry onboarding history and issue
references (``#2196``), so the file is also scanned line by line: every comment inside a
source's block (and the comment lines directly above it, plus the ``# ---- section ----``
heading it falls under) goes into ``notes`` verbatim. The issue numbers are also listed in
``config.legacy.issue_refs``. Re-running the import updates the same rows by slug and keeps
``my_pick``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import Engine, select, text, update
from sqlalchemy.dialects.postgresql import insert

from mi.db.models import LicenseClass, Source

REGION_TAGS = frozenset(
    {
        "russia",
        "ukraine",
        "europe",
        "eastern_europe",
        "china",
        "us",
        "uk",
        "asia",
        "asia_pacific",
        "indo_pacific",
        "japan",
        "korea",
        "india",
        "australia",
        "brazil",
        "italy",
        "hk",
        "cis",
        "central_asia",
        "eurasia",
        "iran",
        "middle_east",
        "global",
        "em",
        "international",
        "transatlantic",
        "canada",
    }
)
REGION_ALIASES = {"eu": "europe", "emerging_markets": "em", "us_economy": "us", "uk_eu": "uk"}
ASSET_TAGS = frozenset(
    {
        "equities",
        "fixed_income",
        "credit",
        "private_credit",
        "credit_markets",
        "commodities",
        "oil",
        "gas",
        "energy",
        "gold",
        "metals",
        "uranium",
        "coal",
        "lng",
        "renewables",
        "crypto",
        "real_estate",
        "real_assets",
        "alternatives",
        "private_markets",
        "private_assets",
        "multi_asset",
        "etf",
        "funds",
        "fx",
        "clo",
        "municipal",
        "small_cap",
    }
)
ASSET_ALIASES = {
    "equity": "equities",
    "fixed-income": "fixed_income",
    "bonds": "fixed_income",
    "ruble": "fx",
}
COUNTRY_REGION = {
    "RU": "russia", "UA": "ukraine", "US": "us", "GB": "uk", "CN": "china", "JP": "japan",
    "AU": "australia", "CA": "canada", "KZ": "cis", "EU": "europe", "INTL": "global",
    "DE": "europe", "FR": "europe", "CH": "europe", "BE": "europe", "NL": "europe",
    "SE": "europe", "LU": "europe", "FI": "europe", "PL": "europe", "NO": "europe",
    "IT": "europe", "DK": "europe", "ES": "europe", "CZ": "europe",
    "SG": "asia", "PH": "asia", "HK": "asia",
}  # fmt: skip
ACCESS_LICENSE = {
    "public_http": LicenseClass.PUBLIC,
    "public_cffi": LicenseClass.PUBLIC,
    "public_browser": LicenseClass.PUBLIC,
    "public_api": LicenseClass.PUBLIC,
    "telegram_mtproto": LicenseClass.PUBLIC,
    "authenticated_manual": LicenseClass.PREMIUM,
    "imap": LicenseClass.PRIVATE,
    "manual_drop": LicenseClass.UNKNOWN,
}
TIER_BY_NAME = {
    "tier_1_wire": 1,
    "tier_2_quality": 2,
    "tier_3_general": 3,
    "tier_4_state": 4,
    "tier_global": 5,
}
DEFAULT_TIER = 3
# config keys copied verbatim when present
PASSTHROUGH_KEYS = (
    "access_mode", "provider", "country", "language", "user_agent", "request_headers",
    "request_timeout_seconds", "request_delay_seconds", "crawl_budget_seconds", "verify_tls", "impersonate",
    "tls_trust", "channel", "mailbox", "drop_path", "metadata",
)  # fmt: skip
_BLOCK_RE = re.compile(r"^(\s*)-\s+source_id:\s*(\S+)")
_SECTION_RE = re.compile(r"^#\s*-{2,}\s*(.*?)\s*-{2,}\s*$")
_ISSUE_RE = re.compile(r"#\d{2,6}\b")


@dataclass
class ImportResult:
    created: int = 0
    updated: int = 0
    tier_matched: int = 0
    tier_stubs: int = 0
    slugs: list[str] = field(default_factory=list)


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def split_inline_comment(line: str) -> tuple[str, str | None]:
    """Split ``value  # comment`` outside quotes (a ``#`` counts only after whitespace)."""
    quote: str | None = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == quote:
                if quote == "'" and line[i + 1 : i + 2] == "'":
                    i += 1  # '' escape
                else:
                    quote = None
            elif ch == "\\" and quote == '"':
                i += 1
        elif ch in "'\"" and (i == 0 or line[i - 1] in " \t[{,:-"):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip(), line[i + 1 :].strip()
        i += 1
    return line, None


def extract_comments(raw: str) -> dict[str, list[str]]:
    """Comments per ``source_id``: block comments, inline comments (``key: text``), the comment
    lines directly above the block, and the section heading in force."""
    lines = raw.splitlines()
    starts = [(i, m.group(2)) for i, line in enumerate(lines) if (m := _BLOCK_RE.match(line))]
    comments: dict[str, list[str]] = {}
    section: str | None = None
    for n, (start, slug) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        # lines above the block: contiguous comments only
        above: list[str] = []
        j = start - 1
        while j >= 0 and lines[j].strip().startswith("#"):
            above.insert(0, lines[j].strip())
            j -= 1
        # trailing comment lines of this block that directly precede the next block belong there
        tail = 0
        if n + 1 < len(starts):
            k = end - 1
            while k > start and lines[k].strip().startswith("#"):
                tail += 1
                k -= 1
        body = lines[start : end - tail]
        notes: list[str] = []
        for text_line in above:
            if m := _SECTION_RE.match(text_line):
                section = m.group(1)
        if section:
            notes.append(f"section: {section}")
        for text_line in above:
            if not _SECTION_RE.match(text_line):
                notes.append(text_line.lstrip("#").strip())
        for line in body:
            stripped = line.strip()
            if stripped.startswith("#"):
                notes.append(stripped.lstrip("#").strip())
                continue
            code, inline = split_inline_comment(line)
            if inline:
                key = code.strip().lstrip("- ").split(":", 1)[0].strip()
                notes.append(f"{key}: {inline}" if key else inline)
        comments[slug] = [n_ for n_ in notes if n_]
    return comments


def _tags(entry: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    region: list[str] = []
    asset: list[str] = []
    types: list[str] = []

    def add(bucket: list[str], tag: str) -> None:
        if tag not in bucket:
            bucket.append(tag)

    country = entry.get("country")
    if country:
        add(region, COUNTRY_REGION.get(str(country).upper(), str(country).lower()))
        add(region, str(country).upper())
    for raw in entry.get("tags") or []:
        tag = str(raw)
        if (alias := REGION_ALIASES.get(tag, tag)) in REGION_TAGS:
            add(region, alias)
        elif (alias := ASSET_ALIASES.get(tag, tag)) in ASSET_TAGS:
            add(asset, alias)
        else:
            add(types, tag)
    return region, asset, types


def _tier_for(name: str, weight: float) -> int:
    if name in TIER_BY_NAME:
        return TIER_BY_NAME[name]
    for limit, tier in ((1.5, 1), (1.0, 2), (0.6, 3), (0.2, 4)):
        if weight >= limit:
            return tier
    return 5


def _license(entry: dict[str, Any]) -> LicenseClass:
    license_class = ACCESS_LICENSE.get(str(entry.get("access_mode")), LicenseClass.UNKNOWN)
    if "paywall" in (entry.get("tags") or []) and license_class is LicenseClass.PUBLIC:
        return LicenseClass.PREMIUM
    return license_class


def build_rows(
    registry_yaml: str, tiers_yaml: str | None = None
) -> tuple[list[dict[str, Any]], ImportResult]:
    """Source column values for every registry entry (plus tier-only stubs), unsaved."""
    data = yaml.safe_load(registry_yaml) or {}
    defaults = data.get("defaults") or {}
    comments = extract_comments(registry_yaml)
    tiers = _load_tiers(tiers_yaml)
    result = ImportResult()
    rows: list[dict[str, Any]] = []
    matched: set[str] = set()
    for entry in data.get("sources") or []:
        slug = str(entry["source_id"])
        merged = {**defaults, **entry}
        region, asset, types = _tags(merged)
        lookup = {
            _norm(slug),
            _norm(str(merged.get("display_name", ""))),
            _norm(str(merged.get("provider", ""))),
        }
        tier_info = next((tiers[k] for k in tiers if k in lookup), None)
        if tier_info:
            matched.add(_norm(tier_info["name_raw"]))
            result.tier_matched += 1
        notes_lines = comments.get(slug, [])
        refs = sorted({m for line in notes_lines for m in _ISSUE_RE.findall(line)})
        config: dict[str, Any] = {
            k: merged[k] for k in PASSTHROUGH_KEYS if merged.get(k) is not None
        }
        config["extract"] = dict(merged.get("extract") or {})
        config["legacy"] = {
            "tags": list(merged.get("tags") or []),
            "source_type": merged.get("source_type"),
            "max_documents_per_run": merged.get("max_documents_per_run"),
            "refresh_interval_hours": merged.get("refresh_interval_hours"),
            "issue_refs": refs,
        }
        if tier_info:
            config["tier"] = {"name": tier_info["tier"], "weight": tier_info["weight"]}
        elif tiers:
            config["tier"] = {"name": None, "weight": tiers_default_weight(tiers)}
        rows.append(
            {
                "slug": slug,
                "name": str(merged.get("display_name") or slug),
                "url": merged.get("base_url"),
                "source_type": str(merged.get("source_type") or "web"),
                "license_class": _license(merged),
                "region_tags": region,
                "asset_tags": asset,
                "type_tags": types,
                "tier": tier_info["number"] if tier_info else DEFAULT_TIER,
                "enabled": bool(merged.get("enabled", False)),
                "config": config,
                "notes": "\n".join(notes_lines) or None,
            }
        )
    for key, info in tiers.items():
        if key == "__default__" or _norm(info["name_raw"]) in matched:
            continue
        rows.append(
            {
                "slug": f"tier-{_slugify(info['name_raw'])}",
                "name": info["name_raw"],
                "url": None,
                "source_type": "news",
                "license_class": LicenseClass.UNKNOWN,
                "region_tags": [],
                "asset_tags": [],
                "type_tags": [],
                "tier": info["number"],
                "enabled": False,
                "config": {"stub": True, "tier": {"name": info["tier"], "weight": info["weight"]}},
                "notes": (
                    f"Listed in source_tiers.yaml ({info['tier']}, weight {info['weight']}); "
                    "no collector configured."
                ),
            }
        )
        result.tier_stubs += 1
    return rows, result


def tiers_default_weight(tiers: dict[str, Any]) -> float:
    return float(tiers.get("__default__", {}).get("weight", 0.5))


def _load_tiers(tiers_yaml: str | None) -> dict[str, dict[str, Any]]:
    if not tiers_yaml:
        return {}
    data = yaml.safe_load(tiers_yaml) or {}
    out: dict[str, dict[str, Any]] = {"__default__": {"weight": data.get("default_weight", 0.5)}}
    for tier in data.get("tiers") or []:
        weight = float(tier.get("weight", 0.5))
        for name in tier.get("sources") or []:
            out[_norm(str(name))] = {
                "name_raw": str(name),
                "tier": str(tier.get("name")),
                "weight": weight,
                "number": _tier_for(str(tier.get("name")), weight),
            }
    return out


def import_registry(
    engine: Engine, registry_path: Path, tiers_path: Path | None = None
) -> ImportResult:
    """Upsert the registry (and tiers) into ``sources`` by slug; ``my_pick`` is left alone."""
    rows, result = build_rows(
        registry_path.read_text(encoding="utf-8"),
        tiers_path.read_text(encoding="utf-8") if tiers_path else None,
    )
    # RSS promotion can give a tier stub its collector slug. Match the already
    # promoted source by display name so importing tiers again does not recreate
    # the old ``tier-*`` stub beside it.
    stub_names = {_norm(str(row["name"])) for row in rows if row["config"].get("stub")}
    with engine.begin() as conn:
        if stub_names:
            promoted_by_name = {
                _norm(source.name): source
                for source in conn.execute(select(Source.__table__)).mappings()
                if source.name is not None and not (source.config or {}).get("stub")
            }
            kept_rows = []
            for row in rows:
                promoted = promoted_by_name.get(_norm(str(row["name"])))
                if row["config"].get("stub") and promoted is not None:
                    conn.execute(
                        update(Source)
                        .where(Source.id == promoted.id)
                        .values(
                            tier=row["tier"],
                            config={**promoted.config, "tier": row["config"]["tier"]},
                        )
                    )
                    result.tier_matched += 1
                    result.tier_stubs -= 1
                    result.updated += 1
                    result.slugs.append(promoted.slug)
                else:
                    kept_rows.append(row)
            rows = kept_rows
        existing = set(
            conn.scalars(select(Source.slug).where(Source.slug.in_([r["slug"] for r in rows])))
        )
        # Reimporting a copied legacy registry must not silently undo reviewed recovery
        # routes/disables or erase their history. Metadata columns still refresh normally.
        recovered = {
            row.slug: row
            for row in conn.execute(
                select(Source.__table__).where(Source.slug.in_([r["slug"] for r in rows]))
            ).mappings()
            if (row.config or {}).get("source_recovery")
        }
        for row in rows:
            if previous := recovered.get(row["slug"]):
                row.update(
                    url=previous.url,
                    source_type=previous.source_type,
                    enabled=previous.enabled,
                    license_class=previous.license_class,
                    config={**row["config"], **previous.config},
                )
                notes = list(dict.fromkeys(filter(None, [previous.notes, row["notes"]])))
                row["notes"] = "\n".join(notes) or None
        stmt = insert(Source)
        update_cols = [c for c in rows[0] if c != "slug"] if rows else []
        for chunk_start in range(0, len(rows), 100):
            chunk = rows[chunk_start : chunk_start + 100]
            upsert = stmt.values(chunk)
            conn.execute(
                upsert.on_conflict_do_update(
                    index_elements=["slug"],
                    set_={
                        **{c: upsert.excluded[c] for c in update_cols},
                        "updated_at": text("now()"),
                    },
                )
            )
    for row in rows:
        result.slugs.append(row["slug"])
        if row["slug"] in existing:
            result.updated += 1
        else:
            result.created += 1
    return result
