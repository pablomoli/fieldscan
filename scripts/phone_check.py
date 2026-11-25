"""Lockwood from the phone against Lockwood from the drone: positions per marked frame, speeds per span.

Reads the hand marks (data/phone/marks.json), the phone cameras (data/phone/camera.json, from
phone_track run) and the sync (data/phone/sync.json). Rerun after adding marks or keyframes.

  uv run python scripts/phone_check.py
"""
import json

import cv2
import numpy as np

MPH = 3600 / 1760  # yd/s to mph
SPANS = [(0, 36), (36, 66), (66, 92), (97, 114), (106, 136), (136, 160), (136, 172), (160, 175),
         (114, 175), (97, 175), (0, 175)]


def main():
    C = json.load(open("data/phone/camera.json"))
    m = json.load(open("data/phone/marks.json"))
    sync = json.load(open("data/phone/sync.json"))
    R = json.load(open("data/roster.json"))
    lw = next(p for p in R["players"] if p["name"] == "A Lockwood")
    xy = np.array(lw["xy"], float)

    def drone(j):
        t = sync["offset"] + sync["rate"] * j
        k = int(t)
        return xy[k] * (1 - (t - k)) + xy[k + 1] * (t - k)

    js = sorted(int(k) for k in m)
    P = {}
    for j in js:
        H = np.array(C[f"{j:04d}"]["H"])
        P[j] = cv2.perspectiveTransform(np.array(m[f"{j:04d}"], float).reshape(1, 1, 2), np.linalg.inv(H))[0, 0]
    print("frame  camera     phone X,Y       drone X,Y      gap   drone behind  across")
    for j in js:
        q = drone(j)
        print(f"{j:04d}  {C[f'{j:04d}']['source']:>9}  {P[j][0]:5.1f} {P[j][1]:5.1f}   {q[0]:5.1f} {q[1]:5.1f}"
              f"   {np.linalg.norm(P[j] - q):4.2f}   {q[0] - P[j][0]:+5.2f} yd   {q[1] - P[j][1]:+5.2f} yd")
    print("\nspan        seconds  phone mph  drone mph  diff")
    for j0, j1 in SPANS:
        if j0 not in P or j1 not in P:
            continue
        dt = (j1 - j0) / 30
        vp = np.linalg.norm(P[j1] - P[j0]) / dt * MPH
        vd = np.linalg.norm(drone(j1) - drone(j0)) / dt * MPH
        print(f"{j0:04d}-{j1:04d}   {dt:5.2f}    {vp:5.1f}      {vd:5.1f}    {100 * (vp - vd) / vd:+3.0f}%")


def refs():
    """Ref marks against whichever drone official is nearer. The drone tracked the officials from
    detections, not from the app's outline, so this separates phone-camera error from outline lag."""
    from pathlib import Path
    f = Path("data/phone/marks_ref.json")
    if not f.exists() or not json.loads(f.read_text()):
        return
    C = json.load(open("data/phone/camera.json"))
    m = json.loads(f.read_text())
    sync = json.load(open("data/phone/sync.json"))
    R = json.load(open("data/roster.json"))
    offs = [np.array(p["xy"], float) for p in R["players"] if p["team"] == "R"]
    seen = [p["seen"] for p in R["players"] if p["team"] == "R"]
    print("\nREF  frame  camera     phone X,Y       drone X,Y      gap   drone seen")
    gaps = []
    for k in sorted(m, key=int):
        j = int(k)
        H = np.array(C[k]["H"])
        ph = cv2.perspectiveTransform(np.array(m[k], float).reshape(1, 1, 2), np.linalg.inv(H))[0, 0]
        t = sync["offset"] + sync["rate"] * j
        i0 = int(t)
        cands = [xy[i0] * (1 - (t - i0)) + xy[i0 + 1] * (t - i0) for xy in offs]
        n = int(np.argmin([np.linalg.norm(c - ph) for c in cands]))
        g = float(np.linalg.norm(cands[n] - ph))
        gaps.append(g)
        print(f"     {k}  {C[k]['source']:>9}  {ph[0]:5.1f} {ph[1]:5.1f}   {cands[n][0]:5.1f} {cands[n][1]:5.1f}"
              f"   {g:4.2f}   {bool(seen[n][int(round(t))])}")
    print(f"     median gap {np.median(gaps):.2f} yd over {len(gaps)} marks")


if __name__ == "__main__":
    main()
    refs()
