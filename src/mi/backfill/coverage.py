"""Read-only inventory of captured backfill, including existing P1 imports."""

from collections import Counter
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.backfill.manifest import ManifestEntry, load_manifest
from mi.db.models import Document, Source


def coverage_report(
    engine: Engine, *, entries: tuple[ManifestEntry, ...] | None = None
) -> dict[str, Any]:
    """Count actual documents by source/year/region, independently of seed readiness.

    Regions are memberships: a document with two regions appears in both cells.
    Missing dates/regions remain visible as 'unknown'; seeds are never counted as captures.
    """
    counts = Counter()
    with Session(engine) as session:
        rows = session.execute(
            select(Source.slug, Document.published_at, Document.meta["regions"], Source.region_tags)
            .join(Source, Document.source_id == Source.id)
            .where(Document.backfill.is_(True))
            .execution_options(yield_per=500)
        )
        total = 0
        for slug, published_at, doc_regions, source_regions in rows:
            total += 1
            year = str(published_at.year) if published_at else "unknown"
            regions = doc_regions or source_regions or ["unknown"]
            for region in set(regions):
                counts[slug, year, region] += 1
    manifest = load_manifest() if entries is None else entries
    return {
        "documents": total,
        "coverage": [
            {"source": source, "year": year, "region": region, "documents": count}
            for (source, year, region), count in sorted(counts.items())
        ],
        "seeds": [
            {
                "id": entry.id,
                "source": entry.source,
                "year": entry.published_at.year if entry.published_at else None,
                "regions": list(entry.regions),
                "status": entry.status,
                "kind": entry.kind,
            }
            for entry in manifest
        ],
    }
