"""Fit the field's width, hash spacing and the focal length jointly over key frames.

Every key frame keeps its own camera pose; the three shared values come out of all of them at once.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .field import FIT_PATH, Field
from .register import Camera, FrameData, line_mask, residuals, valid_region


def run(cam_path: Path, det_path: Path, step: int = 30):
    cam0 = json.loads(cam_path.read_text())
    dets = json.loads(det_path.read_text())
    keys = sorted(cam0["poses"])[::step]
    valid = None
    fds = []
    for k in keys:
        img = cv2.imread(f"data/frames/{k}.png")
        valid = valid_region(img.shape) if valid is None else valid
        fds.append(FrameData(line_mask(img, [d["box"] for d in dets.get(k, [])]), valid))
    cam = Camera(cam0["w"], cam0["h"], cam0["f"])
    n_res = None

    def unpack(p):
        return Field(p[0], p[1]), p[2], p[3:].reshape(-1, 6)

    def fun(p):
        field, f, poses = unpack(p)
        s = field.samples()
        return np.concatenate([residuals(cam, field, poses[i], f, fds[i], s) for i in range(len(keys))])

    p0 = np.r_[Field().width, Field().hash_gap, cam.f, np.concatenate([cam0["poses"][k] for k in keys])]
    r0 = fun(p0)
    per = len(r0) // len(keys)
    sp = lil_matrix((len(r0), len(p0)), dtype=int)
    for i in range(len(keys)):
        sp[i * per:(i + 1) * per, :3] = 1
        sp[i * per:(i + 1) * per, 3 + 6 * i:9 + 6 * i] = 1

    def cost(r):
        return float(np.sum(np.log1p((r / 3) ** 2)))

    print(f"{len(keys)} key frames; NFHS start: cost {cost(r0):.0f}", flush=True)
    res = least_squares(fun, p0, jac_sparsity=sp, loss="cauchy", f_scale=3.0, x_scale="jac", max_nfev=200, verbose=1)
    field, f, _ = unpack(res.x)
    print(f"fitted: width {field.width:.2f} yd ({field.width * 3:.1f} ft), hash gap {field.hash_gap:.2f} yd "
          f"({field.hash_gap * 3:.1f} ft), hashes {field.hash_y[0]:.2f} yd in from each sideline, f {f:.1f}; "
          f"cost {cost(res.fun):.0f}")
    # Profile: how sharply the cost rises when the width is forced off the fit (poses re-solved per value).
    prof = []
    for dw in (-2, -1, 0, 1, 2):
        def fun_w(q, W=field.width + dw):
            return fun(np.r_[W, q[0], q[1], q[2:]])
        r = least_squares(fun_w, np.r_[res.x[1:]], jac_sparsity=sp[:, 1:], loss="cauchy", f_scale=3.0,
                          x_scale="jac", max_nfev=60)
        prof.append((round(field.width + dw, 2), round(cost(r.fun))))
        print("width profile", prof[-1], flush=True)
    FIT_PATH.write_text(json.dumps({"width": field.width, "hash_gap": field.hash_gap, "f": f, "keys": keys,
                                    "nfhs_cost": cost(r0), "fit_cost": cost(res.fun), "width_profile": prof}))
    print("DONE", FIT_PATH)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
