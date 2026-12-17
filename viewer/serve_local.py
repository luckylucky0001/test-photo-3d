"""Local helper for rendering the photo composites (and 3D-view snapshots) in a browser.

Serves WORKDIR (written by scripts/make_visuals.py --scratch WORKDIR: photos, cams.json, scene_dense.json) at /,
this viewer/ folder at /viewer/, and saves any image the page POSTs to /save/<name> into WORKDIR/out/.
Listens on 127.0.0.1 only and runs in the foreground until Ctrl-C; it installs nothing and starts nothing at boot.

Usage: python3 viewer/serve_local.py PORT WORKDIR
"""
import http.server
import sys
from pathlib import Path

VIEWER = Path(__file__).resolve().parent
WORK = Path(sys.argv[2]).resolve()
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        path = path.split("?")[0]
        if path.startswith("/viewer/"):
            return str(VIEWER / path[len("/viewer/"):])
        return str(WORK / path.lstrip("/"))

    def do_POST(self):
        name = Path(self.path.split("?")[0]).name  # basename only: nothing outside OUT can be written
        data = self.rfile.read(int(self.headers["Content-Length"]))
        (OUT / name).write_bytes(data)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1])
    print(f"serving {WORK} and viewer/ on http://127.0.0.1:{port}/  (Ctrl-C to stop)")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
