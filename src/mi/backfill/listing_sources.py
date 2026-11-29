"""Insert dedicated, disabled sources for the historical Russian news archives."""

from __future__ import annotations

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.backfill.archive import BACKFILL_GLOBAL_FLOOR
from mi.collectors.tls import TlsTrust
from mi.db.models import Document, LicenseClass, Source

PRIME_SITEMAP = "https://1prime.ru/sitemap_article.xml?date_start={date_from_compact}&date_end={date_to_compact}"
ISS_SLUG = "arch_moex_iss_sitenews"


def ensure_listing_sources(
    engine: Engine,
    *,
    iss_ca_sha256: str | None = None,
    set_iss_pin: str | None = None,
) -> dict:
    if set_iss_pin is not None:
        if iss_ca_sha256 is not None:
            raise ValueError("use only one ISS fingerprint option")
        with Session(engine) as session, session.begin():
            source = session.scalar(select(Source).filter_by(slug=ISS_SLUG).with_for_update())
            if source is None:
                raise ValueError("ISS row missing; create it with --iss-ca-sha256")
            if (
                source.enabled
                or source.config.get("backfill_only") is not True
                or session.scalar(
                    select(Document.id)
                    .where(Document.source_id == source.id, Document.backfill.is_not(True))
                    .limit(1)
                )
            ):
                raise ValueError(
                    "ISS pin updates require a disabled archive source with no live documents"
                )
            old_trust = source.config.get("tls_trust")
            if not isinstance(old_trust, dict):
                raise ValueError("ISS row is missing its tls_trust configuration")
            trust = TlsTrust.model_validate({**old_trust, "fingerprints_sha256": [set_iss_pin]})
            source.config = {
                **source.config,
                "tls_trust": {**old_trust, "fingerprints_sha256": list(trust.fingerprints_sha256)},
            }
        return {"pin_updated": [ISS_SLUG]}

    iss_trust = {
        "ca_bundle": "russian_trusted_root_ca",
        "domains": ["iss.moex.com"],
        "fingerprints_sha256": [],
        "provenance": "Russian Trusted Root CA, Russian Ministry of Digital Development",
    }

    sources = (
        (
            "arch_interfax_business",
            "Interfax Business Archive",
            "https://www.interfax.ru/business/",
            {"kind": "listing", "enumerator": "interfax_day", "params": {"section": "business"}},
            {},
        ),
        (
            "arch_prime_articles",
            "PRIME Article Archive",
            "https://1prime.ru/",
            {
                "kind": "archive",
                "enumerator": "prime_sitemap",
                "sitemap_url": PRIME_SITEMAP,
                "article_body_selector": ".article__body",
            },
            {
                "extract": {
                    "capture_articles": True,
                    "link_allow": [r"https://1prime\.ru/\d{8}/[^/?]+\.html"],
                }
            },
        ),
        (
            ISS_SLUG,
            "MOEX ISS News Archive",
            "https://iss.moex.com/iss/sitenews",
            {"kind": "listing", "enumerator": "iss_sitenews", "fetch_article": "never"},
            {},
        ),
    )
    summary = {"created": [], "unchanged": []}
    with engine.begin() as conn:
        for slug, name, url, backfill, extra in sources:
            if slug == ISS_SLUG:
                if conn.scalar(select(Source.id).where(Source.slug == ISS_SLUG)) is not None:
                    summary["unchanged"].append(slug)
                    if iss_ca_sha256 is not None:
                        summary["ignored"] = {"iss_ca_sha256": "row exists; use --set-iss-pin"}
                    continue
                if iss_ca_sha256 is None:
                    summary["skipped_missing_pin"] = [slug]
                    continue
                trust = TlsTrust.model_validate(
                    {**iss_trust, "fingerprints_sha256": [iss_ca_sha256]}
                )
                extra = {"tls_trust": trust.model_dump(mode="json")}
            added = conn.execute(
                insert(Source)
                .values(
                    slug=slug,
                    name=name,
                    url=url,
                    source_type="web",
                    enabled=False,
                    license_class=LicenseClass.PUBLIC,
                    region_tags=["RU", "russia"],
                    tier=2,
                    config={
                        **extra,
                        "timezone": "Europe/Moscow",
                        "language": "ru",
                        "russian_feed": True,
                        "backfill_only": True,
                        "backfill": {**backfill, "min_date": BACKFILL_GLOBAL_FLOOR.isoformat()},
                    },
                )
                .on_conflict_do_nothing(index_elements=[Source.slug])
                .returning(Source.slug)
            ).scalar_one_or_none()
            summary["created" if added else "unchanged"].append(slug)
            if slug == ISS_SLUG and added is None:
                summary["ignored"] = {"iss_ca_sha256": "row exists; use --set-iss-pin"}
    return summary
