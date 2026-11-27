"""Local HTTP routes for the review service."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from PIL import Image

WEB = Path(__file__).with_name("reviewer_web")
MAX_REQUEST_BYTES = 28 * 1024 * 1024


def serve(checkpoint, dataset, runs, device, port, calibration=None):
    from reviewer import Reviewer

    reviewer = Reviewer(checkpoint, dataset, runs, device, calibration)

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, payload, status=200):
            self.send_data(json.dumps(payload).encode(), "application/json", status)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/info":
                self.send_json(reviewer.info())
            elif url.path == "/api/experiments":
                self.send_json(reviewer.experiments())
            elif url.path == "/api/experiment-report":
                try:
                    run_id = parse_qs(url.query).get("run", [""])[0]
                    report = reviewer.experiment_report(run_id)
                except (OSError, ValueError):
                    self.send_json({"error": "Report not found"}, 404)
                else:
                    self.send_data(report, "text/plain; charset=utf-8")
            elif self.path in {"/", "/app.js", "/style.css"}:
                path = WEB / ("index.html" if self.path == "/" else self.path[1:])
                self.send_data(path.read_bytes(), mimetypes.guess_type(path)[0])
            else:
                self.send_json({"error": "Page not found"}, 404)

        def do_POST(self):
            handlers = {"/api/analyze": reviewer.analyze, "/api/screen": reviewer.screen}
            if self.path not in handlers:
                self.send_json({"error": "Page not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("Request exceeds the upload limit or has no content")
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Send the request as JSON")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object")
                self.send_json(handlers[self.path](payload))
            except (OSError, ValueError, TypeError, Image.DecompressionBombError) as error:
                self.send_json({"error": str(error)}, 400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Reviewer: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
