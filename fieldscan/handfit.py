"""Hand-placed control for the phone footage at the start of the reel.

A person clicks a landmark on a phone frame and the same landmark on a top-down photo of the field
stitched from the solved drone frames. Each keyframe with four or more pairs gets a field-to-image
homography; frames between keyframes follow from image-to-image motion.

  handfit map       stitch the drone frames into data/phone/map.png (paint only, players removed)
  handfit frames    pull the phone segment out of the reel into data/phone/frames/
  handfit serve     click page on port 8765; pairs saved to data/phone/clicks.json

The page can also show the drone frame at the same instant. A ground point clicked there gets its field
position from the drone's solved camera; a point off the ground clicked in both videos is triangulated.
"""
import json
import os
import sys
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

# HANDFIT_ROOT points the click page at another set of frames and map (the basketball court)
ROOT = Path(os.environ.get("HANDFIT_ROOT", "data/phone"))
PX = 12  # map pixels per yard
XMIN, XMAX = -10.0, 66.0  # the drone never sees past the far 35
PHONE_FIRST, PHONE_LAST = 0, 175  # reel frames of the phone shot of the play; 176+ is after the score


def map_A(width):
    """Field (X, Y) to map pixels: X runs left to right, Y=0 sideline at the bottom."""
    return np.array([[PX, 0, -XMIN * PX], [0, -PX, width * PX], [0, 0, 1]], float)


def build_map():
    from .render import Data
    from .register import UI_BANDS
    d = Data()
    W = d.field.width
    A = map_A(W)
    mw, mh = int((XMAX - XMIN) * PX), int(W * PX)
    stack, y0, y1 = [], UI_BANDS[0][1], UI_BANDS[1][0]
    for fr in d.frames[::6]:
        img = cv2.imread(f"data/frames/{fr}.png")
        pm = cv2.imread(f"data/masks/{fr}.png", cv2.IMREAD_GRAYSCALE)
        ok = np.zeros(img.shape[:2], np.uint8)
        ok[y0:y1] = 255
        if pm is not None:
            ok[cv2.dilate(pm, np.ones((9, 9), np.uint8)) > 0] = 0  # players stand out of the plane
        M = A @ np.linalg.inv(d.H(fr))
        w = cv2.warpPerspective(img, M, (mw, mh)).astype(np.float32)
        v = cv2.warpPerspective(ok, M, (mw, mh), flags=cv2.INTER_NEAREST) > 0
        w[~v] = np.nan
        stack.append(w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # turf no frame saw stays NaN
        med = np.nanmedian(np.stack(stack), axis=0)  # the median drops the app's moving overlays too
    med = np.nan_to_num(med, nan=24).clip(0, 255).astype(np.uint8)
    ROOT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ROOT / "map.png"), med)
    (ROOT / "map.json").write_text(json.dumps({"px_per_yd": PX, "xmin": XMIN, "width": W, "A": A.tolist(),
                                               "hash_y": list(d.field.hash_y)}))
    print("map", med.shape, "from", len(stack), "frames")


def extract_frames():
    out = ROOT / "frames"
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture("data/reel.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, PHONE_FIRST)
    for i in range(PHONE_FIRST, PHONE_LAST + 1):
        ok, f = cap.read()
        if not ok:
            break
        cv2.imwrite(str(out / f"{i:04d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("frames", PHONE_FIRST, "to", i)


PAGE = (Path(__file__).parent / "handfit.html")
PHONE_CENTER = np.array([57.8, 78.4, 10.0])  # yards; the three independent keyframe solves agree within 2 yd
PHONE_C = np.array([360.0, 640.0])


def sync():
    return json.loads((ROOT / "sync.json").read_text())


def drone_reel_frame(j):
    """Drone reel frame for phone frame j (the drone segment starts at reel frame 0440)."""
    s = sync()
    return 440 + int(round(s["offset"] + s["rate"] * j))


_drone = {}


def drone_cam(reel):
    if not _drone:
        from .register import Camera
        c = json.loads(Path("data/camera.json").read_text())
        _drone["cam"], _drone["poses"] = Camera(c["w"], c["h"], c["f"]), c["poses"]
    pose = np.array(_drone["poses"][f"{reel:04d}"])
    R, _ = cv2.Rodrigues(pose[:3])
    K = _drone["cam"].K()
    return {"H": _drone["cam"].H(pose).tolist(), "P": (K @ np.c_[R, pose[3:6]]).tolist()}


def phone_P(H):
    """Full projection for a phone frame: the camera center held at PHONE_CENTER, rotation and focal length
    fit so that field points land where the frame's field-to-image map puts them."""
    from scipy.optimize import least_squares
    g = np.array([[x, y] for x in np.arange(-10, 110.1, 2.5) for y in np.linspace(0, 48, 9)], float)
    h = np.c_[g, np.ones(len(g))] @ H.T
    uv = h[:, :2] / h[:, 2:]
    ok = (h[:, 2] > 0) & (uv[:, 0] > -100) & (uv[:, 0] < 820) & (uv[:, 1] > -100) & (uv[:, 1] < 1380)
    g, uv = g[ok], uv[ok]
    G = np.c_[g, np.zeros(len(g))]

    def proj(p):
        R, _ = cv2.Rodrigues(p[:3])
        q = (G - PHONE_CENTER) @ R.T
        return PHONE_C + p[3] * q[:, :2] / q[:, 2:3]

    # start from the frame's own rotation: look at the field point under the image center
    tgt = cv2.perspectiveTransform(PHONE_C.reshape(1, 1, 2), np.linalg.inv(H))[0, 0]
    z = np.r_[tgt, 0] - PHONE_CENTER
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, -1.0])  # image right, with image down toward the ground
    x /= np.linalg.norm(x)
    R0 = np.array([x, np.cross(z, x), z])
    best = None
    for flip in (1, -1):
        Ri = R0 * np.array([[flip], [flip], [1]])
        r0, _ = cv2.Rodrigues(Ri)
        res = least_squares(lambda p: (proj(p) - uv).ravel(), np.r_[r0.ravel(), 3250.0], loss="soft_l1")
        if best is None or res.cost < best.cost:
            best = res
    R, _ = cv2.Rodrigues(best.x[:3])
    f = best.x[3]
    K = np.array([[f, 0, PHONE_C[0]], [0, f, PHONE_C[1]], [0, 0, 1]])
    P = K @ np.c_[R, -R @ PHONE_CENTER]
    rms = float(np.sqrt(np.mean((proj(best.x) - uv) ** 2)))
    return P, f, rms


def ray(P, uv):
    """Camera center and unit direction through pixel uv."""
    M, p4 = P[:, :3], P[:, 3]
    c = -np.linalg.solve(M, p4)
    d = np.linalg.solve(M, np.r_[uv, 1.0])
    return c, d / np.linalg.norm(d)


def triangulate(P1, uv1, P2, uv2):
    """Midpoint of closest approach between two rays, and how far apart the rays pass (yards)."""
    c1, d1 = ray(P1, uv1)
    c2, d2 = ray(P2, uv2)
    w = c1 - c2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = c1 + s * d1, c2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def air_report(air):
    cams = json.loads((ROOT / "camera.json").read_text())
    out = {}
    for fr, pts in air.items():
        rows = []
        for p in pts:
            if not (p.get("phone") and p.get("drone")):
                rows.append({})
                continue
            Pp, f, rms = phone_P(np.array(cams[fr]["H"]))
            Pd = np.array(drone_cam(drone_reel_frame(int(fr)))["P"])
            X, miss = triangulate(Pp, np.array(p["phone"]), Pd, np.array(p["drone"]))
            rows.append({"xyz": X.round(2).tolist(), "miss_yd": round(miss, 2), "phone_f": round(f), "phone_rms_px": round(rms, 1)})
        out[fr] = rows
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body: bytes, ctype: str, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if p == "/3d":
            return self.send((Path(__file__).parent / "scene.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/scene.json":
            return self.send((ROOT / "scene.json").read_bytes(), "application/json")
        if p == "/map.png":
            return self.send((ROOT / "map.png").read_bytes(), "image/png")
        if p == "/meta.json":
            frames = sorted(f.stem for f in (ROOT / "frames").glob("*.jpg"))
            meta = json.loads((ROOT / "map.json").read_text())
            meta["frames"] = frames
            return self.send(json.dumps(meta).encode(), "application/json")
        if p == "/clicks.json":
            f = ROOT / "clicks.json"
            return self.send(f.read_bytes() if f.exists() else b"{}", "application/json")
        if p == "/camera.json":
            f = ROOT / "camera.json"
            return self.send(f.read_bytes() if f.exists() else b"{}", "application/json")
        if p in ("/marks.json", "/marks_ref.json"):
            f = ROOT / p[1:]
            return self.send(f.read_bytes() if f.exists() else b"{}", "application/json")
        if p == "/drone.json":
            return self.send(json.dumps(drone_lockwood()).encode(), "application/json")
        if p == "/air.json":
            f = ROOT / "air.json"
            return self.send(f.read_bytes() if f.exists() else b"{}", "application/json")
        if p.startswith("/drone_frame/"):
            reel = drone_reel_frame(int(Path(p).name))
            ok, buf = cv2.imencode(".jpg", cv2.imread(f"data/frames/{reel:04d}.png"), [cv2.IMWRITE_JPEG_QUALITY, 92])
            return self.send(buf.tobytes(), "image/jpeg")
        if p.startswith("/drone_cam/"):
            reel = drone_reel_frame(int(Path(p).name))
            return self.send(json.dumps({"reel": reel, **drone_cam(reel)}).encode(), "application/json")
        if p.startswith("/frame/"):
            f = ROOT / "frames" / (Path(p).name + ".jpg")
            if f.exists():
                return self.send(f.read_bytes(), "image/jpeg")
        self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path.startswith("/figure/"):
            import base64
            name = self.path[len("/figure/"):]
            if ".." in name or name.startswith("/"):
                return self.send(b"bad name", "text/plain", 400)
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            f = Path("data/figures/9_3d") / (name + (".png" if body.startswith("data:image/png") else ".jpg"))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(base64.b64decode(body.split(",", 1)[1]))
            return self.send(b"{}", "application/json")
        if self.path in ("/marks.json", "/marks_ref.json"):
            (ROOT / self.path[1:]).write_text(self.rfile.read(int(self.headers["Content-Length"])).decode())
            return self.send(b"{}", "application/json")
        if self.path == "/air.json":
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            (ROOT / "air.json").write_text(json.dumps(data, indent=1))
            return self.send(json.dumps(air_report(data)).encode(), "application/json")
        if self.path == "/clicks.json":
            body = self.rfile.read(int(self.headers["Content-Length"]))
            data = json.loads(body)
            (ROOT / "clicks.json").write_text(json.dumps(data, indent=1))
            return self.send(json.dumps(fit_report(data)).encode(), "application/json")
        self.send(b"not found", "text/plain", 404)


def drone_lockwood():
    """Lockwood's drone position for each phone frame under the current sync, if one has been solved."""
    f = ROOT / "sync.json"
    if not f.exists():
        return {}
    sync = json.loads(f.read_text())
    R = json.loads(Path("data/roster.json").read_text())
    who = {"lockwood": [p for p in R["players"] if p["name"] == "A Lockwood"],
           "ref": [p for p in R["players"] if p["team"] == "R"]}
    out = {}
    for j in range(PHONE_FIRST, PHONE_LAST + 1):
        k = int(round(sync["offset"] + sync["rate"] * j))
        row = {}
        for name, ps in who.items():
            pts = [p["xy"][k] for p in ps if 0 <= k < len(p["xy"]) and np.isfinite(p["xy"][k]).all()]
            if pts:
                row[name] = pts
        out[f"{j:04d}"] = row
    return out


def fit_report(clicks):
    """Per keyframe: homography from the pairs and each pair's leave-one-out error in yards."""
    out = {}
    for fr, pairs in clicks.items():
        pairs = [p for p in pairs if p.get("img") and p.get("fld")]
        if len(pairs) < 4:
            out[fr] = {"n": len(pairs)}
            continue
        img = np.array([p["img"] for p in pairs], float)
        fld = np.array([p["fld"] for p in pairs], float)
        H, _ = cv2.findHomography(fld, img, 0)
        loo = []
        for i in range(len(pairs)):
            if len(pairs) < 5:
                break
            keep = np.arange(len(pairs)) != i
            Hi, _ = cv2.findHomography(fld[keep], img[keep], 0)
            back = cv2.perspectiveTransform(img[i].reshape(1, 1, 2), np.linalg.inv(Hi))[0, 0]
            loo.append(float(np.linalg.norm(back - fld[i])))
        proj = cv2.perspectiveTransform(fld.reshape(-1, 1, 2), H).reshape(-1, 2)
        out[fr] = {"n": len(pairs), "H": H.tolist(), "px": np.linalg.norm(proj - img, axis=1).round(1).tolist(),
                   "loo_yd": [round(v, 2) for v in loo]}
    return out


def serve(port=8765):
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"handfit on http://localhost:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    {"map": build_map, "frames": extract_frames, "serve": serve}[sys.argv[1]]()
