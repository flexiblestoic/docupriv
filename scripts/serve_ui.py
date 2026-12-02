"""Serve the DocuPriv desktop UI over LAN for remote testing.

The React UI talks to Python exclusively via ``window.pywebview.api`` (which
only exists inside the pywebview desktop shell). This server injects a tiny
shim mapping every bridge method to ``POST /api/<method>`` and serves
the built React UI (``frontend/dist/index.html``) + the real ``UiBridge`` over HTTP, so another computer on
the LAN gets a fully working interface.

Stdlib only. LAN-only: no auth — everyone on the network can process local
documents through it. Stop with Ctrl-C (or ``hub stop docupriv-ui``).
"""

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from docupriv.ui_bridge import UiBridge  # noqa: E402

SHIM = """<script>
if (!window.pywebview) {
  window.pywebview = { api: new Proxy({}, { get: function(_, method) {
    if (method === "then") return undefined;
    return function() {
      var args = Array.prototype.slice.call(arguments);
      return fetch("/api/" + method, {method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({args: args})}).then(function(r) {
          if (!r.ok) throw new Error("bridge HTTP " + r.status);
          return r.json();
        });
    };
  }})};
}
</script>"""


class Handler(SimpleHTTPRequestHandler):
    bridge: UiBridge = None  # type: ignore[assignment]
    ui_dir: Path = REPO / "frontend" / "dist"

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: ANN202
        sys.stdout.write("[ui-server] " + fmt % args + "\n")

    def _send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: ANN202
        self.directory = str(self.ui_dir)
        if self.path.split("?")[0] in ("/", "/index.html"):
            html = (self.ui_dir / "index.html").read_text(encoding="utf-8")
            html = html.replace("<head>", "<head>" + SHIM, 1)
            body = html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: ANN202
        parts = self.path.split("?")[0].rstrip("/").split("/")
        if len(parts) != 3 or parts[1] != "api" or not parts[2]:
            self.send_error(404, "use POST /api/<method>")
            return
        method = parts[2]
        if method.startswith("_") or not hasattr(self.bridge, method):
            self.send_error(404, f"unknown bridge method: {method}")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            result = getattr(self.bridge, method)(*payload.get("args", []))
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
            return
        self._send_json(result)


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve DocuPriv UI over LAN")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ui-dir", default=str(REPO / "frontend" / "dist"), help="Directory containing the built index.html and static assets (make frontend-build).")
    args = parser.parse_args()
    Handler.bridge = UiBridge()
    Handler.ui_dir = Path(args.ui_dir).resolve()
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[ui-server] DocuPriv UI at http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
