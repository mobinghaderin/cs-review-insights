"""A tiny web server that serves reports and records who opens them and what they rate.

Share a personal link per teammate, e.g. http://host:8000/report/3?u=ayse
The name is kept in a cookie, so later 👍/👎 clicks are attributed to the same person.
Standard library only; for a real team you would put this behind the company's login (SSO).
"""
from __future__ import annotations

import html
import re
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .tracking import Tracker

FEEDBACK_TYPES = {"up": "feedback_up", "down": "feedback_down", "actioned": "actioned"}


def make_handler(tracker: Tracker):
    class Handler(BaseHTTPRequestHandler):
        def _user(self, qs: dict) -> str:
            if "u" in qs:
                return re.sub(r"[^\w.-]", "", qs["u"][0])[:40] or "anonymous"
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            return cookie["u"].value if "u" in cookie else "anonymous"

        def _send(self, code: int, body: str, user: str | None = None) -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if user:
                self.send_header("Set-Cookie", f"u={user}; Path=/; Max-Age=31536000; SameSite=Lax")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            qs = parse_qs(url.query)
            user = self._user(qs)
            m = re.fullmatch(r"/report/(\d+)", url.path)
            if m:
                path = tracker.report_path(int(m.group(1)))
                if not path or not Path(path).exists():
                    return self._send(404, "Report not found")
                tracker.log_event(user, "report_view", int(m.group(1)))
                return self._send(200, Path(path).read_text(encoding="utf-8"), user)
            if url.path == "/feedback":
                type_ = FEEDBACK_TYPES.get(qs.get("v", [""])[0])
                if not type_ or "r" not in qs or "i" not in qs:
                    return self._send(400, "Bad feedback link")
                tracker.log_event(user, type_, int(qs["r"][0]), qs["i"][0])
                back = f"/report/{int(qs['r'][0])}"
                return self._send(200, f"<p>Thanks, {html.escape(user)}! Feedback saved.</p><a href='{back}'>Back to the report</a>", user)
            self._send(404, "Not found")

        def log_message(self, *args):   # keep the console quiet
            pass

    return Handler


def serve(tracker: Tracker, host: str = "127.0.0.1", port: int = 8000) -> None:
    print(f"Serving reports on http://{host}:{port}/report/<id>?u=<your-name>  (Ctrl+C to stop)")
    ThreadingHTTPServer((host, port), make_handler(tracker)).serve_forever()
