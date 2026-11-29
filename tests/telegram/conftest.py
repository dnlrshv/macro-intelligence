from __future__ import annotations

import json
import threading
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from tests.briefs.conftest import briefs_conn, briefs_engine  # noqa: F401 - shared DB fixtures


@pytest.fixture
def bot_server():
    """A real loopback Bot API, with scripted failures and recorded wire requests."""
    calls = []
    replies = defaultdict(deque)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            method = self.path.rsplit("/", 1)[-1]
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((method, body, self.path))
            status, payload = (
                replies[method].popleft()
                if replies[method]
                else (
                    200,
                    {"ok": True, "result": [] if method == "getUpdates" else {"message_id": 1}},
                )
            )
            if method == "sendMessage" and payload.get("ok"):
                # Validate the literal MarkdownV2 subset used by the bot, including escapes.
                value = body["text"]
                decoded = []
                i = 0
                while i < len(value):
                    char = value[i]
                    if char == "\\":
                        i += 1
                        assert i < len(value), "dangling Markdown escape"
                        char = value[i]
                    else:
                        assert char not in "_*[]()~`>#+-=|{}.!", "unescaped Markdown syntax"
                    decoded.append(char)
                    i += 1
                assert 0 < len("".join(decoded).encode("utf-16-le")) // 2 <= 4096
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *_args):
            pass  # Request paths contain the bot token.

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            url=f"http://127.0.0.1:{server.server_port}", calls=calls, replies=replies
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def core_settings(tmp_path):
    from mi.core.settings import Settings

    return Settings(data_root=tmp_path, allow_any_data_root=True)
