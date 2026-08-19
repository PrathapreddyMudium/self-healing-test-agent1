"""Tiny demo server.

Serves page_v1.html or page_v2.html at / depending on DEMO_APP_VERSION,
simulating "the app before a deploy" vs "the app after a deploy that
refactored the checkout button." This is what makes the demo controllable:
flip the version, rerun the test, watch it fail, then let the agent heal it.

Usage:
    DEMO_APP_VERSION=v1 python serve.py    # test passes against this
    DEMO_APP_VERSION=v2 python serve.py    # test fails against this (button renamed)
"""
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
VERSION = os.getenv("DEMO_APP_VERSION", "v1")
PORT = int(os.getenv("DEMO_APP_PORT", "8000"))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        page = DEMO_DIR / f"page_{VERSION}.html"
        body = page.read_text().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass  # keep demo output quiet


if __name__ == "__main__":
    print(f"Serving checkout page {VERSION} at http://127.0.0.1:{PORT}")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
