"""Camera for every phone frame: hand-clicked keyframes, carried between them by image motion.

Frame-to-frame motion is one homography per step, measured from tracked corners with players and the
reel's captions masked out. Each frame's field-to-image map comes from the nearest keyframe on each side,
carried through those steps and blended by distance.

  phone_track check   carry each keyframe to the next and score it against that keyframe's own clicks
  phone_track run     write data/phone/camera.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/phone")
LAST = 175  # the phone shot ends here; the reel cuts to after the score
STATIC_LAST = 117  # frame 0000's clicks hold for every frame through this one
W_IMG, H_IMG = 720, 1280


def frame(j):
    return cv2.imread(str(ROOT / "frames" / f"{j:04d}.jpg"))


def static_mask(img, boxes):
    """Pixels whose motion is the camera's: no players, no caption text."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    text = ((v > 215) & (s < 40)) | ((h >= 125) & (h <= 155) & (s > 90) & (v > 120))
    m = np.full(img.shape[:2], 255, np.uint8)
    m[cv2.dilate(text.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0
    for b in boxes:
        x0, y0, x1, y1 = map(int, b["box"])
        m[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
    return m


def step(a, b, mask):
    """Homography taking frame a's pixels to frame b's."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    p = cv2.goodFeaturesToTrack(ga, 1500, 0.005, 8, mask=mask)
    q, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(21, 21), maxLevel=4)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, winSize=(21, 21), maxLevel=4)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - p, axis=2).ravel() < 0.5)
    M, inl = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 1.5)
    return M, int(inl.sum()), int(ok.sum())


def field_mask(H, margin=2.0):
    """Image pixels that land on the field plane (inside the sidelines and end lines, plus a margin)."""
    W = 48.733
    q = np.array([[[-10 - margin, -margin]], [[110 + margin, -margin]], [[110 + margin, W + margin]],
                  [[-10 - margin, W + margin]]], float)
    # sample the boundary densely so a quad partly behind the camera still clips sensibly
    edge = []
    for a, b in zip(q[:, 0], np.roll(q[:, 0], -1, axis=0)):
        for t in np.linspace(0, 1, 60):
            edge.append(a + (b - a) * t)
    e = np.array(edge)
    h = np.c_[e, np.ones(len(e))] @ H.T
    front = h[:, 2] > 0
    uv = h[front, :2] / h[front, 2:3]
    m = np.zeros((H_IMG, W_IMG), np.uint8)
    if len(uv) > 2:
        cv2.fillPoly(m, [np.round(np.clip(uv, -5000, 5000)).astype(np.int32)], 255)
    return m


def steps(j0, j1, guide=None):
    """guide: frame -> rough field-to-image map; when given, only turf pixels are tracked."""
    det = json.loads((ROOT / "detections.json").read_text())
    out = {}
    prev = frame(j0)
    for j in range(j0, j1):
        nxt = frame(j + 1)
        m = static_mask(prev, det.get(f"{j:04d}", []))
        if guide is not None:
            m &= field_mask(guide[j])
        M, ninl, nok = step(prev, nxt, m)
        out[j] = (M, ninl, nok)
        prev = nxt
    return out


def guided_steps(keys, ks):
    """Two passes: whole-frame motion gives rough cameras, which then restrict tracking to the turf."""
    st = steps(ks[0], ks[-1])
    guide = {j: carry(keys[ks[0]]["H"], st, ks[0], j) for j in range(ks[0], ks[-1] + 1)}
    return steps(ks[0], ks[-1], guide)


SKIP: set[int] = set()  # keyframes to leave out, e.g. while a mis-click is being fixed


def keyframes():
    clicks = json.loads((ROOT / "clicks.json").read_text())
    keys = {}
    for k, pairs in clicks.items():
        pairs = [p for p in pairs if p.get("img") and p.get("fld")]
        if len(pairs) >= 4 and int(k) not in SKIP:
            fld = np.array([p["fld"] for p in pairs], float)
            img = np.array([p["img"] for p in pairs], float)
            H, _ = cv2.findHomography(fld, img, 0)
            keys[int(k)] = {"H": H, "fld": fld, "img": img}
    if 0 in keys:
        keys[STATIC_LAST] = dict(keys.pop(0))  # the frame-0000 camera, stated at the last still frame
    return keys


def carry(H, st, a, b):
    """Field-to-image map at frame a carried to frame b."""
    if b >= a:
        for j in range(a, b):
            H = st[j][0] @ H
    else:
        for j in range(a - 1, b - 1, -1):
            H = np.linalg.inv(st[j][0]) @ H
    return H / H[2, 2]


def err_yd(H, fld, img):
    back = cv2.perspectiveTransform(img.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    return np.linalg.norm(back - fld, axis=1)


def check():
    keys = keyframes()
    ks = sorted(keys)
    st = guided_steps(keys, ks) if "--turf" in sys.argv else steps(ks[0], ks[-1])
    print("step inliers / tracked:", " ".join(f"{j}:{st[j][1]}/{st[j][2]}" for j in sorted(st) if j % 6 == 0))
    for a in ks:
        for b in ks:
            if a == b:
                continue
            Hc = carry(keys[a]["H"], st, a, b)
            e = err_yd(Hc, keys[b]["fld"], keys[b]["img"])
            own = err_yd(keys[b]["H"], keys[b]["fld"], keys[b]["img"])
            print(f"{a:04d} carried to {b:04d}: median {np.median(e):.2f} yd, worst {e.max():.2f} yd "
                  f"(that keyframe's own fit: median {np.median(own):.2f} yd)")


def blend(Ha, Hb, wa):
    """Average two field-to-image maps by where they put a grid of field points."""
    g = np.array([[x, y] for x in np.arange(-10, 110.1, 2.5) for y in np.linspace(0, 48, 9)], float)
    ha, hb = np.c_[g, np.ones(len(g))] @ Ha.T, np.c_[g, np.ones(len(g))] @ Hb.T
    pa, pb = ha[:, :2] / ha[:, 2:], hb[:, :2] / hb[:, 2:]
    # only points both maps put in front of the camera and near the picture; far ones swamp the fit
    pad = 400
    ok = (ha[:, 2] > 0) & (hb[:, 2] > 0) & (pa[:, 0] > -pad) & (pa[:, 0] < W_IMG + pad) & \
         (pa[:, 1] > -pad) & (pa[:, 1] < H_IMG + pad)
    H, _ = cv2.findHomography(g[ok], wa * pa[ok] + (1 - wa) * pb[ok], 0)
    return H


def run():
    keys = keyframes()
    ks = sorted(keys)
    st = steps(ks[0], LAST)
    out = {}
    for j in range(0, LAST + 1):
        if j <= STATIC_LAST:
            H, src = keys[STATIC_LAST]["H"], "still"
        else:
            lo = max([k for k in ks if k <= j], default=None)
            hi = min([k for k in ks if k >= j], default=None)
            if hi is None:
                H, src = carry(keys[lo]["H"], st, lo, j), f"from {lo}"
            elif lo == hi:
                H, src = keys[lo]["H"], "keyframe"
            else:
                wa = (hi - j) / (hi - lo)
                H = blend(carry(keys[lo]["H"], st, lo, j), carry(keys[hi]["H"], st, hi, j), wa)
                src = f"{lo}-{hi}"
        out[f"{j:04d}"] = {"H": (H / H[2, 2]).tolist(), "source": src}
    (ROOT / "camera.json").write_text(json.dumps(out))
    print("camera for", len(out), "frames")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
