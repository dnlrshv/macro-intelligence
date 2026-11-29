"""The tracked session-probe template is valid and covers every session, FT included."""

from __future__ import annotations

import shutil
from pathlib import Path
from urllib.parse import urlparse

from mi.collectors.probe import PROBE_CONFIG_RELPATH, load_configured_probe_urls
from mi.collectors.sessions import AUTH_COOKIES

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "session_probes.example.yaml"


def test_session_probes_example_loads_with_an_ft_probe_url(tmp_path: Path) -> None:
    target = tmp_path.joinpath(*PROBE_CONFIG_RELPATH)
    target.parent.mkdir(parents=True)
    shutil.copyfile(EXAMPLE, target)
    urls = load_configured_probe_urls(tmp_path)
    assert set(urls) == set(AUTH_COOKIES)  # wsj, barrons, ft, sponsr
    ft = urlparse(urls["ft"])
    assert ft.scheme == "https" and ft.hostname == "www.ft.com"
    assert ft.path.startswith("/content/")
