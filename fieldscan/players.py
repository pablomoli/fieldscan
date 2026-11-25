"""Players onto the field: feet from person boxes, identity for the two highlighted players from the app's outlines."""
import json
from pathlib import Path

import cv2
import numpy as np

from .register import UI_BANDS, Camera

FPS = 30.0
# Outline colors drawn by the app (OpenCV HSV). Yellow sits above the orange 50 line and gold logo ring in value.
OUTLINES = {
    "Payne": ((20, 130, 170), (35, 255, 255)),
    "A Lockwood": ((88, 120, 150), (108, 255, 255)),
}
MATCH_PX = 30  # outline bottom to box bottom, in pixels


def outline_box(img, lo, hi):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo), np.array(hi))
    for y0, y1 in UI_BANDS:
        m[y0:y1] = 0
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h >= 18 and h >= 1.2 * w and (best is None or a > best[4]):  # outline is tall; the name label is wide
            best = (x, y, w, h, a)
    if best is None:
        return None
    x, y, w, h, _ = best
    return [float(x), float(y), float(x + w), float(y + h)]


def to_field(H, uv):
    return cv2.perspectiveTransform(np.array(uv, np.float64).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)


def build(frames: Path, cam_path: Path, det_path: Path) -> dict:
    cam = json.loads(cam_path.read_text())
    dets = json.loads(det_path.read_text())
    c = Camera(cam["w"], cam["h"], cam["f"])
    out = {"frames": [], "fps": FPS}
    for fr in sorted(cam["poses"]):
        H = c.H(np.array(cam["poses"][fr]))
        img = cv2.imread(str(frames / f"{fr}.png"))
        people = []
        for d in dets.get(fr, []):
            x0, y0, x1, y1 = d["box"]
            feet = ((x0 + x1) / 2, y1)
            if any(a <= feet[1] < b for a, b in UI_BANDS):
                continue
            X, Y = to_field(H, [feet])[0]
            if not (-12 <= X <= 112 and -4 <= Y <= 57.5):
                continue
            people.append({"id": d["id"], "box": d["box"], "feet_px": feet, "xy": [float(X), float(Y)]})
        named = {}
        for name, (lo, hi) in OUTLINES.items():
            ob = outline_box(img, lo, hi)
            if ob is None:
                continue
            ofeet = ((ob[0] + ob[2]) / 2, ob[3])
            entry = {"outline_box": ob, "outline_xy": to_field(H, [ofeet])[0].tolist()}
            if people:
                d = [np.hypot(p["feet_px"][0] - ofeet[0], p["feet_px"][1] - ofeet[1]) for p in people]
                k = int(np.argmin(d))
                entry["match_px"] = float(d[k])
                if d[k] <= MATCH_PX:
                    entry["person"] = k
            named[name] = entry
        out["frames"].append({"frame": fr, "people": people, "named": named})
    return out


if __name__ == "__main__":
    import sys
    res = build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    Path(sys.argv[4]).write_text(json.dumps(res))
    fr = res["frames"]
    for name in OUTLINES:
        seen = [f for f in fr if name in f["named"]]
        matched = [f for f in seen if "person" in f["named"][name]]
        md = np.array([f["named"][name]["match_px"] for f in seen if "match_px" in f["named"][name]])
        print(f"{name}: outline in {len(seen)}/{len(fr)} frames, matched to a box in {len(matched)}, "
              f"outline-to-box median {np.median(md):.1f}px p90 {np.percentile(md, 90):.1f}px")
