"""What the hand-placed pairs say about the phone's lens.

For each keyframe with enough pairs:
  - closed-form focal length from the homography, twice (orthogonal axes, equal axis lengths), with the
    principal point at the image center; the two agreeing is a check on that assumption
  - full pinhole fit (pose + f) and pinhole + one radial term (k1), each scored by leave-one-out error in
    yards, so distortion only counts if it predicts held-out pairs better

  uv run python scripts/lens.py [data/phone/clicks.json]
"""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

W_IMG, H_IMG = 720, 1280
C = np.array([W_IMG / 2, H_IMG / 2])


def closed_form_f(H):
    T = np.array([[1, 0, -C[0]], [0, 1, -C[1]], [0, 0, 1]])
    h = T @ H
    h1, h2 = h[:, 0], h[:, 1]
    out = []
    num, den = -(h1[0] * h2[0] + h1[1] * h2[1]), h1[2] * h2[2]
    out.append(np.sqrt(num / den) if den and num / den > 0 else np.nan)
    num, den = -(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2), h1[2] ** 2 - h2[2] ** 2
    out.append(np.sqrt(num / den) if den and num / den > 0 else np.nan)
    return out


def project(p, fld, k1_on):
    rvec, tvec, f = p[:3], p[3:6], p[6]
    k1 = p[7] if k1_on else 0.0
    R, _ = cv2.Rodrigues(rvec)
    P = np.c_[fld, np.zeros(len(fld))] @ R.T + tvec
    xy = P[:, :2] / P[:, 2:3]
    r2 = (xy ** 2).sum(1, keepdims=True)
    return C + f * xy * (1 + k1 * r2)


def fit(img, fld, f0, k1_on):
    K = np.array([[f0, 0, C[0]], [0, f0, C[1]], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(np.c_[fld, np.zeros(len(fld))], img, K, None, flags=cv2.SOLVEPNP_IPPE)
    p0 = np.r_[rv.ravel(), tv.ravel(), f0, 0.0] if k1_on else np.r_[rv.ravel(), tv.ravel(), f0]
    r = least_squares(lambda p: (project(p, fld, k1_on) - img).ravel(), p0, x_scale="jac")
    return r.x


def to_field(p, uv, k1_on):
    """Image points back to the field plane (undistort by fixed-point iteration, then invert the plane map)."""
    rvec, tvec, f = p[:3], p[3:6], p[6]
    k1 = p[7] if k1_on else 0.0
    xd = (uv - C) / f
    x = xd.copy()
    for _ in range(20):
        x = xd / (1 + k1 * (x ** 2).sum(1, keepdims=True))
    R, _ = cv2.Rodrigues(rvec)
    Hn = np.c_[R[:, 0], R[:, 1], tvec]
    q = np.c_[x, np.ones(len(x))] @ np.linalg.inv(Hn).T
    return q[:, :2] / q[:, 2:3]


def loo(img, fld, f0, k1_on):
    errs = []
    for i in range(len(img)):
        keep = np.arange(len(img)) != i
        p = fit(img[keep], fld[keep], f0, k1_on)
        errs.append(np.linalg.norm(to_field(p, img[i:i + 1], k1_on)[0] - fld[i]))
    return np.array(errs)


def main(path):
    clicks = json.loads(open(path).read())
    for fr, pairs in sorted(clicks.items()):
        pairs = [p for p in pairs if p.get("img") and p.get("fld")]
        if len(pairs) < 5:
            continue
        img = np.array([p["img"] for p in pairs], float)
        fld = np.array([p["fld"] for p in pairs], float)
        H, _ = cv2.findHomography(fld, img, 0)
        fa, fb = closed_form_f(H)
        print(f"\nframe {fr}: {len(pairs)} pairs")
        print(f"  closed-form f: {fa:.0f} px (orthogonal axes), {fb:.0f} px (equal lengths)")
        f0 = np.nanmean([fa, fb]) if np.isfinite([fa, fb]).any() else 1000.0
        for k1_on in (False, True):
            p = fit(img, fld, f0, k1_on)
            res = np.linalg.norm(project(p, fld, k1_on) - img, axis=1)
            name = "pinhole + k1" if k1_on else "pinhole     "
            extra = f"  k1 {p[7]:+.3f}" if k1_on else ""
            R, _ = cv2.Rodrigues(p[:3])
            cam = -R.T @ p[3:6]
            line = (f"  {name}: f {p[6]:.0f} px{extra}  fit median {np.median(res):.1f} px")
            if len(pairs) >= 6:
                e = loo(img, fld, p[6], k1_on)
                line += f"  hold-out median {np.median(e):.2f} yd, worst {e.max():.2f} yd (pair {e.argmax() + 1})"
            print(line)
            if not k1_on:
                hfov = 2 * np.degrees(np.arctan(W_IMG / 2 / p[6]))
                print(f"    camera at field X {cam[0]:.1f}, Y {cam[1]:.1f}, height {abs(cam[2]):.1f} yd;"
                      f" across-frame view {hfov:.0f} deg; 35 mm equivalent about {p[6] * 36 / H_IMG:.0f} mm")
                print("    per-pair fit px:", " ".join(f"{v:.1f}" for v in res))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/phone/clicks.json")
