"""Standalone synthetic exercise for the same reporting panel, without camera dependencies."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


HERE = Path(__file__).resolve().parent
FILES = {"/report/" + name: HERE / name for name in (
    "session.mjs", "panel.mjs", "narrative.mjs", "pdf.mjs")}
FILES["/report/rules.js"] = HERE.parent / "web_demo" / "service-report.js"
FILES["/visits.js"] = HERE.parent / "web" / "visits.js"
FILES["/style.css"] = HERE.parent / "web" / "style.css"
FILES["/"] = HERE / "report_demo.html"


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, mime, content):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path not in FILES:
            return self.send_error(404)
        mime = {"/": "text/html", "/style.css": "text/css"}.get(self.path, "text/javascript")
        self.send_bytes(mime, FILES[self.path].read_bytes())


if __name__ == "__main__":
    import sys
    import webbrowser
    with ThreadingHTTPServer(("127.0.0.1", 8011), Handler) as httpd:
        url = "http://127.0.0.1:8011/"
        print("AIView synthetic demo:", url, flush=True)
        if "--open" in sys.argv:
            webbrowser.open(url)
        httpd.serve_forever()
