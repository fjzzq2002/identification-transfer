#!/usr/bin/env python3
"""Local viewer for the frozen prompt sets.

Usage: python3 viewer.py [--data-dir data] [--port 7860] [--no-browser]
"""

import argparse
import http.server
import json
import threading
import urllib.parse
import webbrowser
from pathlib import Path

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, (ROOT / "viewer.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/files":
                files = sorted(data_dir.rglob("*.jsonl"))
                out = [
                    {"name": str(p.relative_to(data_dir)), "rows": sum(1 for _ in open(p))}
                    for p in files
                ]
                self._send(200, json.dumps(out).encode(), "application/json")
            elif self.path.startswith("/api/file/"):
                name = urllib.parse.unquote(self.path[len("/api/file/"):])
                p = (data_dir / name).resolve()
                base = data_dir.resolve()
                if not (p.suffix == ".jsonl" and p.is_file() and p.is_relative_to(base)):
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
                rows = [json.loads(l) for l in open(p, encoding="utf-8")]
                self._send(200, json.dumps(rows).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"viewer at {url} (data dir: {data_dir.resolve()}), ctrl-c to stop")
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
