"""Read-only presentation server for the call: the deck, the 3D scene and the demo clips.

deck serve     deck on port 8766, bound to this machine only (a tunnel can forward it)
"""
import json
import re
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from fieldscan import handfit

HERE = Path(__file__).parent
CALL = Path("data/call")
SNAP = 232  # roster frame of the snap (reel frame 0672)
FPS = 30

# only these files leave the machine; nothing else under data/ is reachable
MEDIA = {
    "firstdown.mp4": CALL / "fieldscan_firstdown.mp4",
    "firstdown.jpg": CALL / "firstdown_poster.jpg",
    "pursuit.mp4": CALL / "fieldscan_pursuit.mp4",
    "retro.mp4": Path("data/retro_options/eightbit.mp4"),
    "playbook.png": CALL / "play92_playbook.png",
    "card_lockwood.png": CALL / "card_lockwood.png",
    "card_payne.png": CALL / "card_payne.png",
    "court_0300.png": Path("data/basketball/proof_0300.png"),
}
TYPES = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg"}
SCENE_EXACT = {"/3d", "/scene.json"}
SCENE_PREFIX = ("/frame/", "/drone_frame/")


def play_facts():
    """Play 92 as a stat keeper would log it, read off the tracked positions (field yards, offense runs toward x=0)."""
    R = json.loads(Path("data/roster.json").read_text())
    at_snap = lambda team: [p["xy"][SNAP][0] for p in R["players"] if p["team"] == team]
    los = (min(at_snap("O")) + max(at_snap("D"))) / 2
    lw = next(p for p in R["players"] if p["name"] == "A Lockwood")
    x = np.array([q[0] for q in lw["xy"]], float)
    crossed = np.where(np.isfinite(x) & (x <= 0))[0]
    return {
        "play": 92,
        "carrier": "A Lockwood",
        "los_x": round(los, 1),
        "start_yard_line": round(100 - los, 1),
        "gain_yd": round(los, 1) if len(crossed) else round(los - float(np.nanmin(x)), 1),
        "touchdown": bool(len(crossed)),
        "snap_s": round(SNAP / FPS, 2),
        "score_s": round(int(crossed[0]) / FPS, 2) if len(crossed) else None,
    }


class Handler(handfit.Handler):
    def send(self, body: bytes, ctype: str, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        # frames never change during a call; caching keeps 3D playback smooth through a tunnel
        self.send_header("Cache-Control", "public, max-age=3600" if ctype.startswith("image/") else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, f: Path):
        """Whole file or one byte range; Safari will not play video without range support."""
        size = f.stat().st_size
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        a, b = 0, size - 1
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                a = max(0, size - int(m.group(2)))
            if a > b:
                return self.send(b"bad range", "text/plain", 416)
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", TYPES[f.suffix])
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        with f.open("rb") as fh:
            fh.seek(a)
            left = b - a + 1
            while left > 0:
                chunk = fh.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            return self.send((HERE / "deck.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/play.json":
            return self.send(json.dumps(play_facts()).encode(), "application/json")
        if p.startswith("/media/"):
            f = MEDIA.get(p[len("/media/"):])
            if f and f.exists():
                return self.send_file(f)
            return self.send(b"not found", "text/plain", 404)
        if p in SCENE_EXACT or p.startswith(SCENE_PREFIX):
            return super().do_GET()
        self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        # the click page's save routes must not exist on a server a tunnel can reach
        self.send(b"read only", "text/plain", 405)


def serve(port=8766):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"deck on http://localhost:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    {"serve": serve, "facts": lambda: print(json.dumps(play_facts(), indent=1))}[sys.argv[1]]()
