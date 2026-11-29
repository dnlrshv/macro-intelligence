import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from mi.marketdata import ParquetCache
from mi.marketdata.config import cache_root


def frame():
    return pd.DataFrame(
        {
            "series_id": ["A", "A"],
            "as_of": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "value": [1.5, float("nan")],
            "known_at": pd.to_datetime(["2024-03-01", "2024-03-01"], utc=True),
            "source": ["t", "t"],
        }
    )


def test_default_root_is_under_mi_data_root(data_root):
    assert cache_root() == data_root / "cache" / "marketdata"
    assert ParquetCache().root == data_root / "cache" / "marketdata"


def test_relative_data_root_rejected(monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", "relative/dir")
    with pytest.raises(ValueError, match="absolute"):
        cache_root()


def test_roundtrip_preserves_frame(data_root):
    c = ParquetCache()
    c.put("k", frame())
    got = c.get("k")
    pd.testing.assert_frame_equal(got, frame())


def test_writes_only_under_cache_root(data_root, tmp_path):
    ParquetCache().put("evil/../../../escape", frame())
    ParquetCache().put("/abs/path", frame())
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written
    root = data_root / "cache" / "marketdata"
    assert all(root in p.parents for p in written), written
    assert not list(root.glob(".*tmp"))  # atomic write leaves no temp file


def test_explicit_root_outside_data_root_rejected(data_root, tmp_path):
    outside = tmp_path / "elsewhere"
    with pytest.raises(ValueError, match="outside"):
        ParquetCache(root=outside)
    with pytest.raises(ValueError, match="outside"):
        ParquetCache(root=data_root / "cache" / "marketdata" / ".." / ".." / "..")
    with pytest.raises(ValueError, match="outside"):
        ParquetCache(root=data_root / "cache")  # parent of the cache root
    assert not outside.exists()


def test_explicit_root_symlink_escape_rejected(data_root, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    link = data_root / "cache" / "marketdata" / "link"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        ParquetCache(root=link)


def test_root_swapped_for_symlink_after_init_cannot_write_outside(data_root, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    sub = data_root / "cache" / "marketdata" / "sub"
    c = ParquetCache(root=sub)
    sub.parent.mkdir(parents=True)
    c.root = data_root / "cache" / "marketdata" / "link"
    c.root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        c.put("k", frame())
    assert not list(outside.iterdir())


def test_put_creates_no_directory_through_a_symlinked_root(data_root, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    link = cache_root() / "link"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    c = ParquetCache(root=cache_root() / "sub")
    c.root = link / "nested"
    with pytest.raises(ValueError, match="outside"):
        c.put("k", frame())
    assert not list(outside.iterdir())  # confinement is checked before mkdir, not only after


@pytest.mark.parametrize("op", ["get", "get_or_fetch", "put", "invalidate"])
@pytest.mark.parametrize(
    "redirect", ["reassign-root", "swap-default-root", "swap-explicit-root", "swap-entry"]
)
def test_redirect_outside_after_init_is_refused(data_root, tmp_path, redirect, op):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    c = ParquetCache() if redirect == "swap-default-root" else ParquetCache(cache_root() / "sub")
    entry = c.put("k", frame())  # root and entry now exist as a real directory and file
    planted = outside / entry.name  # where a redirected cache would find key "k"
    pd.DataFrame({"planted": [1]}).to_parquet(planted)
    before = planted.read_bytes()
    if redirect == "reassign-root":
        c.root = cache_root() / "link"
        c.root.symlink_to(outside, target_is_directory=True)
    elif redirect == "swap-entry":
        entry.unlink()
        entry.symlink_to(planted)
    else:  # the root directory itself is replaced on disk
        shutil.rmtree(c.root)
        c.root.symlink_to(outside, target_is_directory=True)
    run = {
        "get": lambda: c.get("k"),
        "get_or_fetch": lambda: c.get_or_fetch("k", frame),
        "put": lambda: c.put("k", frame()),
        "invalidate": lambda: c.invalidate("k"),
    }[op]
    with pytest.raises(ValueError, match="outside"):
        run()
    assert planted.read_bytes() == before  # neither deleted nor overwritten
    assert list(outside.iterdir()) == [planted]  # and nothing created beside it


def test_explicit_root_inside_data_root_accepted(data_root):
    sub = data_root / "cache" / "marketdata" / "yahoo"
    c = ParquetCache(root=sub)
    path = c.put("k", frame())
    assert path.parent == sub and c.get("k") is not None


def test_ttl_expiry(data_root):
    now = [1_000_000.0]
    c = ParquetCache(ttl=60, clock=lambda: now[0])
    path = c.put("k", frame())
    os.utime(path, (now[0], now[0]))
    now[0] += 59
    assert c.get("k") is not None
    now[0] += 2
    assert c.get("k") is None
    assert c.get("k", ttl=3600) is not None  # per-call override


def test_get_or_fetch_fetches_once_then_refetches_after_expiry(data_root):
    now = [1_000_000.0]
    c = ParquetCache(ttl=60, clock=lambda: now[0])
    calls = []

    def fetch():
        calls.append(1)
        return frame()

    c.get_or_fetch("k", fetch)
    os.utime(c.path_for("k"), (now[0], now[0]))
    c.get_or_fetch("k", fetch)
    assert len(calls) == 1
    now[0] += 120
    c.get_or_fetch("k", fetch)
    assert len(calls) == 2


def test_distinct_keys_do_not_collide(data_root):
    c = ParquetCache()
    assert c.path_for("a/b") != c.path_for("a_b")
    assert c.path_for("x").parent == Path(c.root)


def test_invalidate(data_root):
    c = ParquetCache()
    c.put("k", frame())
    c.invalidate("k")
    assert c.get("k") is None


def test_put_stamps_mtime_from_injected_clock(data_root):
    c = ParquetCache(ttl=60, clock=lambda: 1_000_000.0)
    path = c.put("k", frame())
    assert path.stat().st_mtime == 1_000_000.0
    assert c.get("k") is not None  # no os.utime needed to sync with the simulated clock


def test_concurrent_puts_of_one_key_do_not_collide(data_root):
    c = ParquetCache()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: c.put("k", frame()), range(40)))
    pd.testing.assert_frame_equal(c.get("k"), frame())
    assert not list(c.root.glob(".*tmp"))


@pytest.mark.parametrize("serialization_fails", [False, True])
def test_put_pins_file_and_directory_during_threaded_swap(
    data_root, tmp_path, monkeypatch, serialization_fails
):
    cache = ParquetCache()
    cache.root.mkdir(parents=True)
    moved = cache.root.with_name("original")
    outside = tmp_path / "outside"
    outside.mkdir()
    serialize = pd.DataFrame.to_parquet

    def swap():
        cache.root.rename(moved)
        cache.root.symlink_to(outside, target_is_directory=True)

    def serialize_after_swap(df, destination, **kwargs):
        # Pause at serialization, after the temp file has already been created.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(swap).result(timeout=7200)
        serialize(df, destination, **kwargs)
        if serialization_fails:
            raise RuntimeError("serialization failed")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", serialize_after_swap)
    if serialization_fails:
        with pytest.raises(RuntimeError, match="serialization failed"):
            cache.put("k", frame())
        assert list(moved.iterdir()) == []
    else:
        cache.put("k", frame())
        pd.testing.assert_frame_equal(pd.read_parquet(moved / cache.path_for("k").name), frame())
        assert len(list(moved.iterdir())) == 1
    assert list(outside.iterdir()) == []
    assert not list(moved.glob(".*tmp"))


def test_get_pins_file_before_parquet_read(data_root, tmp_path, monkeypatch):
    cache = ParquetCache()
    entry = cache.put("k", frame())
    outside = tmp_path / "outside"
    outside.mkdir()
    pd.DataFrame({"planted": [1]}).to_parquet(outside / entry.name)
    read = pd.read_parquet

    def read_after_swap(source, **kwargs):
        cache.root.rename(cache.root.with_name("original"))
        cache.root.symlink_to(outside, target_is_directory=True)
        return read(source, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_after_swap)
    pd.testing.assert_frame_equal(cache.get("k"), frame())


@pytest.mark.parametrize("operation", ["invalidate", "purge_expired"])
def test_deletion_uses_pinned_directory(data_root, tmp_path, monkeypatch, operation):
    cache = ParquetCache(ttl=0, clock=lambda: 1000)
    entry = cache.put("k", frame())
    os.utime(entry, (1, 1))
    outside = tmp_path / "outside"
    outside.mkdir()
    planted = outside / entry.name
    planted.write_bytes(b"keep")
    moved = cache.root.with_name("original")
    unlink = os.unlink

    def unlink_after_swap(path, *args, **kwargs):
        if Path(path).name == entry.name:
            cache.root.rename(moved)
            cache.root.symlink_to(outside, target_is_directory=True)
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink_after_swap)
    if operation == "invalidate":
        cache.invalidate("k")
    else:
        assert cache.purge_expired() == 1
    assert planted.read_bytes() == b"keep"
    assert not (moved / entry.name).exists()


def test_put_creates_directories_relative_to_pinned_parent(data_root, tmp_path, monkeypatch):
    parent = cache_root() / "parent"
    parent.mkdir(parents=True)
    cache = ParquetCache(parent / "nested")
    moved = parent.with_name("original")
    outside = tmp_path / "outside"
    outside.mkdir()
    mkdir = os.mkdir

    def mkdir_after_swap(path, *args, **kwargs):
        if Path(path).name == "nested":
            parent.rename(moved)
            parent.symlink_to(outside, target_is_directory=True)
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", mkdir_after_swap)
    cache.put("k", frame())
    pd.testing.assert_frame_equal(
        pd.read_parquet(moved / "nested" / cache.path_for("k").name), frame()
    )
    assert list(outside.iterdir()) == []


def test_adapters_cache_by_default_and_none_disables(net, clock, data_root):
    import httpx

    from mi.marketdata import EcbAdapter

    n = net(lambda r: httpx.Response(200, text="KEY,TIME_PERIOD,OBS_VALUE\nk,2024-01-02,1.0\n"))
    assert isinstance(EcbAdapter(n.fetcher, clock=clock).cache, ParquetCache)
    assert EcbAdapter(n.fetcher, None, clock=clock).cache is None
