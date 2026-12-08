"""Launch the web UI: uvicorn in a background thread + a native window (pywebview), or the system browser."""

from __future__ import annotations

import socket
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from ..config import Config
from .server import create_app


def _free_port(preferred: int) -> int:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def _wait_ready(url: str, server: uvicorn.Server, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.started:
            try:
                urllib.request.urlopen(url + "/api/status", timeout=1).read()
                return
            except OSError:
                pass
        time.sleep(0.1)
    raise RuntimeError("웹 서버가 시작되지 않았습니다")


def run_app(cfg: Config, *, port: int = 8765, browser: bool = False, test_input: Path | None = None) -> None:
    port = _free_port(port)
    url = f"http://127.0.0.1:{port}"
    app = create_app(cfg, test_input)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                           ws_ping_interval=20, ws_ping_timeout=20, timeout_graceful_shutdown=5))

    if browser:
        def open_when_ready() -> None:
            _wait_ready(url, server)
            webbrowser.open(url)

        threading.Thread(target=open_when_ready, daemon=True).start()
        print(f"FreeTalk: {url}  (끝내려면 Ctrl+C)")
        server.run()  # blocks; Ctrl+C runs the lifespan shutdown (stops the LLM server)
        return

    import webview

    thread = threading.Thread(target=server.run, name="uvicorn", daemon=True)
    thread.start()
    _wait_ready(url, server)
    title = "FreeTalk Korean" if cfg.session.language == "ko" else "FreeTalk"
    webview.create_window(title, url, width=1240, height=840, min_size=(900, 640))
    try:
        webview.start()
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        if thread.is_alive():  # shutdown hung: at least do not leave the LLM server running
            for srv in app.state.ft.servers.values():
                srv.stop()
