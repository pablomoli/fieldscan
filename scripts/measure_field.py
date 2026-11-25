"""Measure where the painted sidelines and hash rows sit, in the coordinates of a solved camera track.

Paint pixels from many frames are projected onto the field; away from the yard lines, each long line
along the field shows up as a peak in the cross-field (Y) histogram. Writes data/field_fit.json,
re-origined so the left sideline is Y=0.
"""
import json
import sys

import cv2
import numpy as np

from fieldscan.field import FIT_PATH
from fieldscan.register import Camera, line_mask

cam_path = sys.argv[1] if len(sys.argv) > 1 else "data/camera.json"
c = json.load(open(cam_path))
dets = json.load(open("data/detections.json"))
cam = Camera(c["w"], c["h"], c["f"])
frames = sorted(c["poses"])


def ys(sel_frames):
    out = []
    for fr in sel_frames:
        img = cv2.imread(f"data/frames/{fr}.png")
        m = line_mask(img, [d["box"] for d in dets[fr]])
        v, u = np.nonzero(m)
        H = cam.H(np.array(c["poses"][fr]))
        xy = cv2.perspectiveTransform(np.c_[u, v].reshape(-1, 1, 2).astype(float), np.linalg.inv(H)).reshape(-1, 2)
        off5 = np.abs(xy[:, 0] - np.round(xy[:, 0] / 5) * 5) > 0.6  # drop yard-line pixels
        out.append(xy[off5, 1])
    return np.concatenate(out)


def peak(y, lo, hi, bw=0.05):
    h, e = np.histogram(y, bins=int(round((hi - lo) / bw)), range=(lo, hi))
    h = np.convolve(h, np.ones(5) / 5, "same")
    k = int(np.argmax(h))
    return float((e[k] + e[k + 1]) / 2)


old = c.get("field", {"width": 160 / 3, "hash_gap": 160 / 9})
old_hash = ((old["width"] - old["hash_gap"]) / 2) if old.get("hash_left") is None else old["hash_left"]
right = ys([f for f in frames if 820 <= int(f) <= 1030][::5])
left = ys([f for f in frames if 440 <= int(f) <= 700][::5])
mid = ys(frames[::10])
y_right = peak(right, old["width"] - 5, old["width"] - 1)
y_left = peak(left, 1, 4)
h_lo = peak(mid, old_hash - 1, old_hash + 1)
h_hi = peak(mid, old_hash + old["hash_gap"] - 1, old_hash + old["hash_gap"] + 1)
fit = {"width": y_right - y_left, "hash_gap": h_hi - h_lo, "hash_left": h_lo - y_left,
       "measured_in": cam_path, "y_left_sideline": y_left, "y_right_sideline": y_right,
       "y_hash_rows": [h_lo, h_hi], "f": c["f"], "origin_shift": y_left}
print(json.dumps(fit, indent=1))
FIT_PATH.write_text(json.dumps(fit))
