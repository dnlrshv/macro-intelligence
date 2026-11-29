from copy import deepcopy
from urllib.parse import urlsplit

import pytest
import yaml

from mi.backfill.anchors import load_anchors
from mi.backfill.manifest import load_manifest


def seed():
    return {
        "id": "house-2020",
        "source": "house",
        "publisher": "House",
        "authors": ["Team"],
        "published_at": "2020-12-15",
        "doc_type": "outlook",
        "regions": ["global"],
        "url": "https://example.test/files/outlook-2020.pdf",
        "license_class": "public",
        "status": "verified",
        "kind": "document",
        "evidence": "https://example.test/archive",
        "notes": "Exact release and date verified at publisher archive.",
    }


def write_manifest(tmp_path, items):
    path = tmp_path / "anchors.yaml"
    path.write_text(yaml.safe_dump({"anchors": items}), encoding="utf-8")
    return path


def test_seed_manifest_covers_owner_sources_and_marks_unverified_entries():
    entries = load_manifest()
    assert {e.source for e in entries} == {
        "imf-weo",
        "oecd-economic-outlook",
        "dbresearch",
        "fed",
        "ecb",
        "snb",
        "boe",
        "boj",
        "cbr",
        "crimsonanalytics",
    }
    assert all(e.evidence and e.notes and e.regions and e.authors and e.publisher for e in entries)
    hosts = {e.source: urlsplit(e.url).hostname for e in entries if e.url}
    assert hosts == {
        "imf-weo": "www.imf.org",
        "oecd-economic-outlook": "www.oecd.org",
        "dbresearch": "www.dbresearch.com",
        "fed": "www.federalreserve.gov",
        "ecb": "www.ecb.europa.eu",
        "snb": "www.snb.ch",
        "boe": "www.bankofengland.co.uk",
        "boj": "www.boj.or.jp",
        "cbr": "www.cbr.ru",
    }
    by_source = {e.source: e for e in entries}
    for name in ("dbresearch", "crimsonanalytics"):
        assert by_source[name].status == "unverified"
        assert by_source[name].tier == 1 and by_source[name].my_pick
    assert by_source["crimsonanalytics"].kind == "export"
    assert by_source["crimsonanalytics"].url is None
    assert "P1" in by_source["crimsonanalytics"].notes
    for name in ("imf-weo", "oecd-economic-outlook", "fed", "ecb", "cbr"):
        assert by_source[name].status == "verified" and by_source[name].kind == "catalog"
    assert {e.source for e in load_anchors()} == {"snb", "boe", "boj"}
    assert all(e.published_at and e.url.endswith(".pdf") for e in load_anchors())


@pytest.mark.parametrize(
    "field",
    [
        "source",
        "url",
        "published_at",
        "license_class",
        "status",
        "publisher",
        "authors",
        "doc_type",
        "regions",
        "evidence",
        "notes",
        "kind",
    ],
)
def test_manifest_requires_acquisition_and_provenance_fields(tmp_path, field):
    item = seed()
    del item[field]
    with pytest.raises(ValueError):
        load_manifest(write_manifest(tmp_path, [item]))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "probably"),
        ("tier", 0),
        ("tier", 6),
        ("license_class", "free"),
        ("published_at", "not-a-date"),
        ("published_at", None),
        ("url", "https://example.test/outlook?year=2020"),
        ("url", "https://example.test/{year}.pdf"),
        ("url", "http://example.test/a.pdf"),
        ("url", "https://user:password@example.test/a.pdf"),
        ("url", None),
        ("authors", []),
        ("authors", "Team"),
        ("regions", []),
        ("publisher", " "),
        ("license_class", "premium"),
        ("unexpected", "ignored?"),
    ],
)
def test_manifest_rejects_invalid_or_guessed_document_metadata(tmp_path, field, value):
    item = seed()
    item[field] = value
    with pytest.raises(ValueError):
        load_manifest(write_manifest(tmp_path, [item]))


def test_manifest_accepts_exact_pdf_and_excludes_catalogs_and_unverified(tmp_path):
    document = seed()
    catalog = {
        **deepcopy(document),
        "id": "catalog",
        "kind": "catalog",
        "published_at": None,
        "url": "https://example.test/archive",
    }
    unverified = {
        **deepcopy(document),
        "id": "unverified",
        "status": "unverified",
        "published_at": None,
        "url": None,
        "license_class": "unknown",
    }
    path = write_manifest(tmp_path, [document, catalog, unverified])
    assert len(load_manifest(path)) == 3
    [anchor] = load_anchors(str(path))
    assert anchor.source == "house" and anchor.published_at.isoformat() == "2020-12-15"


def test_manifest_rejects_duplicate_ids_and_bad_structure(tmp_path):
    with pytest.raises(ValueError, match="duplicate anchor id"):
        load_manifest(write_manifest(tmp_path, [seed(), seed()]))
    path = tmp_path / "bad.yaml"
    path.write_text("anchors: {}")
    with pytest.raises(ValueError, match="anchors list"):
        load_manifest(path)
