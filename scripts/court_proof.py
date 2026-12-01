"""Basketball proof: place the players of a gym-camera frame on the court, in feet, from hand-clicked landmarks.

    PYTHONPATH=. uv run python scripts/court_proof.py setup    frames, court map and click-page settings in data/basketball/
    HANDFIT_ROOT=data/basketball PYTHONPATH=. uv run python -m fieldscan.handfit serve    click page, port 8765
    PYTHONPATH=. uv run python scripts/court_proof.py solve    one figure per clicked frame

Court frame: X along the court from -42 to 42 with 0 at the center line, Y from 0 at the camera-side sideline
to 50 at the far sideline, feet. Only standard NFHS basketball markings are in the model; this floor also
carries volleyball lines and a painted design, which are not.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/basketball")
L, W = 84.0, 50.0
PAD, PPF = 4.0, 12          # map margin in feet, map pixels per foot
BASKET = 5.25               # basket center from the baseline (63 in)
ARC = 19.75                 # three-point radius, high school
TOP = 106, 611              # rows of the gym picture inside the 720x1280 reel
# caption-free stretches of the reel, seconds
CLEAN = [(10.0, 15.5), (36.0, 39.5), (75.0, 82.5), (92.0, 95.5)]


def court_lines():
    """Polyline segments of the basketball markings, for the map and for the overlay on a fitted frame."""
    S = []
    poly = lambda pts: S.extend([[list(map(float, a)), list(map(float, b))] for a, b in zip(pts[:-1], pts[1:])])
    poly([(-42, 0), (42, 0), (42, 50), (-42, 50), (-42, 0)])
    poly([(0, 0), (0, 50)])
    t = np.linspace(0, 2 * np.pi, 73)
    poly(np.c_[6 * np.cos(t), 25 + 6 * np.sin(t)])
    for s in (-1, 1):
        base, ft, bx = s * 42, s * (42 - 19), s * (42 - BASKET)
        poly([(base, 19), (ft, 19), (ft, 31), (base, 31)])                 # lane, 12 ft wide, 19 ft deep
        poly(np.c_[ft + 6 * np.cos(t), 25 + 6 * np.sin(t)])               # free-throw circle
        a = np.linspace(-np.pi / 2, np.pi / 2, 61)
        arc = np.c_[bx - s * ARC * np.cos(a), 25 + ARC * np.sin(a)]
        poly([(base, 25 - ARC), *arc, (base, 25 + ARC)])                   # arc with its straight runs to the baseline
        poly([(s * 38, 22), (s * 38, 28)])                                 # backboard, 4 ft in, 6 ft wide
    return S


def setup():
    (ROOT / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / "reel.mp4"))
    n = 0
    for a, b in CLEAN:
        for i in range(int(a * 30), int(b * 30) + 1, 15):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if ok:
                cv2.imwrite(str(ROOT / "frames" / f"{i:04d}.jpg"), f[TOP[0]:TOP[1]], [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
    xmin, width = -L / 2 - PAD, W + PAD
    m = np.full((int((W + 2 * PAD) * PPF), int((L + 2 * PAD) * PPF), 3), (24, 20, 20), np.uint8)
    P = lambda x, y: (int(round((x - xmin) * PPF)), int(round((width - y) * PPF)))
    for a, b in court_lines():
        cv2.line(m, P(*a), P(*b), (231, 234, 236), 2, cv2.LINE_AA)
    for s in (-1, 1):
        cv2.circle(m, P(s * (42 - BASKET), 25), int(0.75 * PPF), (59, 127, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(ROOT / "map.png"), m)
    (ROOT / "map.json").write_text(json.dumps({
        "px_per_yd": PPF, "xmin": xmin, "width": width, "hash_y": [], "unit": "ft", "lines": court_lines(),
        "frame_tag": "GYM CAMERA FRAME", "map_tag": "COURT FROM ABOVE (NFHS BASKETBALL MARKINGS ONLY)"}))
    print(n, "frames,", m.shape[1], "x", m.shape[0], "map")


def project(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def people(path):
    from ultralytics import YOLO
    from fieldscan.detect import MODEL
    r = YOLO(str(MODEL)).predict(str(path), classes=[0], imgsz=1280, conf=0.25, device="mps", verbose=False)[0]
    return r.boxes.xyxy.tolist()


def jersey(hsv, box):
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    torso = hsv[int(y0 + 0.2 * h):int(y0 + 0.5 * h), int(x0 + 0.25 * w):int(x1 - 0.25 * w)]
    return "light" if torso.size and np.median(torso[:, :, 2]) > 95 else "dark"


def solve(clicks_path=None):
    from fieldscan.handfit import fit_report
    clicks = json.loads(Path(clicks_path or ROOT / "clicks.json").read_text())
    report = fit_report(clicks)
    COL = {"light": (231, 234, 236), "dark": (122, 9, 169)}
    for fr, rep in sorted(report.items()):
        if "H" not in rep:
            print(fr, "needs four pairs, has", rep["n"])
            continue
        H = np.array(rep["H"])
        Hi = np.linalg.inv(H)
        path = ROOT / "frames" / f"{fr}.jpg"
        img = cv2.imread(str(path))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        rows = []
        for b in people(path):
            if b[3] >= img.shape[0] - 2:    # feet below the picture: no ground point to project
                continue
            x, y = project(Hi, [[(b[0] + b[2]) / 2, b[3]]])[0]
            if abs(x) <= L / 2 and 0 <= y <= W:
                rows.append({"box": [round(v, 1) for v in b], "court_ft": [round(float(x), 1), round(float(y), 1)],
                             "jersey": jersey(hsv, b)})
        over = img.copy()
        for a, b in court_lines():
            uv = project(H, np.linspace(a, b, 8))
            cv2.polylines(over, [uv.round().astype(np.int32)], False, (59, 127, 255), 1, cv2.LINE_AA)
        top = cv2.imread(str(ROOT / "map.png"))
        P = lambda x, y: (int(round((x + L / 2 + PAD) * PPF)), int(round((W + PAD - y) * PPF)))
        for r in rows:
            b = r["box"]
            cv2.circle(over, (int((b[0] + b[2]) / 2), int(b[3])), 4, COL[r["jersey"]], -1, cv2.LINE_AA)
            cv2.circle(top, P(*r["court_ft"]), 9, COL[r["jersey"]], -1, cv2.LINE_AA)
        s = top.shape[0] / over.shape[0]
        fig = np.hstack([cv2.resize(over, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4), top])
        out = ROOT / f"proof_{fr}.png"
        cv2.imwrite(str(out), fig)
        out.with_suffix(".json").write_text(json.dumps({"H": rep["H"], "fit_px": rep["px"], "hold_out_ft": rep["loo_yd"],
                                                        "people": rows}, indent=1))
        print(fr, "pairs", rep["n"], "fit px", rep["px"], "hold-out ft", rep["loo_yd"], "people", len(rows), "->", out)


if __name__ == "__main__":
    {"setup": setup, "solve": solve}[sys.argv[1]](*sys.argv[2:])
