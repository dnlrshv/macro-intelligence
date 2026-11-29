"""End-to-end: adapter + default cache writes land only under MI_DATA_ROOT/cache/marketdata."""

import httpx
from conftest import fixture_text

from mi.marketdata import EcbAdapter, ParquetCache


def test_adapter_cache_writes_only_under_data_root(net, clock, data_root, tmp_path):
    n = net(lambda r: httpx.Response(200, text=fixture_text("ecb_exr_usd.csv")))
    a = EcbAdapter(n.fetcher, ParquetCache(), clock=clock)
    first = a.series("EXR", "D.USD.EUR.SP00.A")
    second = a.series("EXR", "D.USD.EUR.SP00.A")
    assert len(n.requests) == 1 and first.equals(second)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    root = data_root / "cache" / "marketdata"
    assert len(files) == 1 and files[0].parent == root and files[0].suffix == ".parquet"
