"""Everything the 3D view needs, per phone frame: both cameras' poses, every tracked player, hand air points.

Ground positions: the drone roster at the synced instant, corrected where the phone also sees the player.
A person box's bottom marks the foot nearest the camera, which is off the body's middle along the camera's
line of sight, while the box's center column is reliable. Each camera's center column traces a line on the
ground; the two lines cross under the player. That crossing minus the drone position is smoothed over time
and added to the drone track.

Cameras are stated as center, rotation (world to camera, rows are the camera's right/down/forward axes) and
focal length in pixels.

  uv run python -m fieldscan.scene     write data/phone/scene.json
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .render import LUT
from .handfit import PHONE_C, PHONE_FIRST, PHONE_LAST, ROOT, air_report, drone_cam, drone_reel_frame, phone_P, sync

MATCH_YD = 2.5  # phone feet to drone feet; the two disagree by up to about 1 yd along each line of sight
CAPTION_TOP = 150  # phone rows above this are captions and stands
HALF_WIN = 7  # frames each side when smoothing the correction
HOLD = 30  # frames a correction is carried into a gap before it fades to the drone alone
MPH = 3600 / 1760


def cam_dict(P, f, cx, cy, w, h):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    Rw = np.linalg.solve(K, P[:, :3])
    Rw /= np.cbrt(np.linalg.det(Rw))  # P is only known up to scale and sign
    C = -np.linalg.solve(P[:, :3], P[:, 3])
    return {"C": C.round(3).tolist(), "R": Rw.round(6).tolist(), "f": round(float(f), 1),
            "cx": cx, "cy": cy, "w": w, "h": h}


def column_line(P, u):
    """Ground points (z = 0) that project onto image column u: a, b, c with a x + b y + c = 0."""
    r = P[0] - u * P[2]
    return np.array([r[0], r[1], r[3]])


def project(P, xy):
    h = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ P.T
    return h[:, :2] / h[:, 2:3]


def crossings(Pp, Hp, Pd, drone_xy, boxes):
    """Per drone player: where the phone's and the drone's center-column lines cross, or NaN."""
    out = np.full_like(drone_xy, np.nan)
    b = np.array([d["box"] for d in boxes if d["conf"] >= 0.3 and d["box"][3] > CAPTION_TOP]).reshape(-1, 4)
    ok = np.isfinite(drone_xy).all(1)
    if not len(b) or not ok.any():
        return out
    feet_px = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    feet = cv2.perspectiveTransform(feet_px.reshape(-1, 1, 2), np.linalg.inv(Hp)).reshape(-1, 2)
    idx = np.flatnonzero(ok)
    D = np.linalg.norm(drone_xy[idx][:, None] - feet[None], axis=2)
    # out-of-gate pairs all cost the same, so a player the phone cannot see never takes a box from one it can
    rows, cols = linear_sum_assignment(np.where(D <= MATCH_YD, D, 1e3))
    ud = project(Pd, drone_xy[idx])[:, 0]
    for r, c in zip(rows, cols):
        if D[r, c] > MATCH_YD:
            continue
        lp, ld = column_line(Pp, feet_px[c, 0]), column_line(Pd, ud[r])
        A = np.array([lp[:2], ld[:2]])
        if abs(np.linalg.det(A)) < 1e-9 * np.abs(A).max() ** 2:
            continue
        x = np.linalg.solve(A, -np.array([lp[2], ld[2]]))
        if np.linalg.norm(x - drone_xy[idx[r]]) <= MATCH_YD:
            out[idx[r]] = x
    return out


def smooth_offsets(off):
    """off: frames x 2 with NaN gaps. Windowed median, carried into gaps, fading out past HOLD frames."""
    n = len(off)
    good = np.isfinite(off).all(1)
    out = np.zeros_like(off)
    if not good.any():
        return out, np.zeros(n)
    med = np.full_like(off, np.nan)
    for j in range(n):
        w = off[max(0, j - HALF_WIN):j + HALF_WIN + 1]
        w = w[np.isfinite(w).all(1)]
        if len(w) >= 3:
            med[j] = np.median(w, axis=0)
    have = np.flatnonzero(np.isfinite(med).all(1))
    if not len(have):
        return out, np.zeros(n)
    weight = np.zeros(n)
    for j in range(n):
        k = have[np.argmin(np.abs(have - j))]
        gap = abs(k - j)
        a = 1.0 if gap == 0 else max(0.0, 1 - gap / HOLD)
        if 0 < gap and have.min() < j < have.max():  # inside a gap: interpolate between both sides
            lo, hi = have[have < j].max(), have[have > j].min()
            t = (j - lo) / (hi - lo)
            out[j] = med[lo] * (1 - t) + med[hi] * t
            weight[j] = 1.0
            continue
        out[j] = a * med[k]
        weight[j] = a
    return out, weight


def build():
    cams = json.loads((ROOT / "camera.json").read_text())
    R = json.loads(Path("data/roster.json").read_text())
    dc = json.loads(Path("data/camera.json").read_text())
    det = json.loads((ROOT / "detections.json").read_text())
    s = sync()
    xy = np.array([p["xy"] for p in R["players"]], float)  # players x frames x 2
    seen = np.array([p["seen"] for p in R["players"]], float)
    n = xy.shape[1]
    js = list(range(PHONE_FIRST, PHONE_LAST + 1))
    drone_xy = np.zeros((len(xy), len(js), 2))
    vis = np.zeros((len(xy), len(js)))
    cross = np.full((len(xy), len(js), 2), np.nan)
    frames = {}
    for jj, j in enumerate(js):
        k = f"{j:04d}"
        Hp = np.array(cams[k]["H"])
        Pp, f, rms = phone_P(Hp)
        reel = drone_reel_frame(j)
        Pd = np.array(drone_cam(reel)["P"])
        t = s["offset"] + s["rate"] * j
        i0 = min(int(t), n - 2)
        a = t - i0
        drone_xy[:, jj] = xy[:, i0] * (1 - a) + xy[:, i0 + 1] * a
        vis[:, jj] = np.maximum(seen[:, i0], seen[:, i0 + 1])
        cross[:, jj] = crossings(Pp, Hp, Pd, drone_xy[:, jj], det.get(k, []))
        frames[k] = {
            "phone": {**cam_dict(Pp, f, *PHONE_C.tolist(), 2 * int(PHONE_C[0]), 2 * int(PHONE_C[1])),
                      "rms_px": round(rms, 1), "source": cams[k]["source"]},
            "drone": {**cam_dict(Pd, dc["f"], dc["w"] / 2, dc["h"] / 2, dc["w"], dc["h"]), "reel": reel},
        }
        print(f"\r{k}", end="", flush=True)
    fused = drone_xy.copy()
    both = np.zeros((len(xy), len(js)))
    for i in range(len(xy)):
        off, wgt = smooth_offsets(cross[i] - drone_xy[i])
        fused[i] = drone_xy[i] + off
        both[i] = wgt
    # speed exactly as the reel states it: drone track, centered 1 s window
    sp = np.full((len(xy), n), np.nan)
    for k in range(n):
        lo, hi = max(0, k - 15), min(n - 1, k + 15)
        sp[:, k] = np.linalg.norm(xy[:, hi] - xy[:, lo], axis=1) / ((hi - lo) / 30) * MPH
    mph = np.zeros((len(xy), len(js)))
    for jj, j in enumerate(js):
        t = s["offset"] + s["rate"] * j
        i0 = min(int(t), n - 2)
        mph[:, jj] = sp[:, i0] * (1 - (t - i0)) + sp[:, i0 + 1] * (t - i0)
    for jj, j in enumerate(js):
        frames[f"{j:04d}"]["players"] = [
            None if not np.isfinite(fused[i, jj]).all() else
            [round(fused[i, jj, 0], 2), round(fused[i, jj, 1], 2), int(vis[i, jj]), round(float(both[i, jj]), 2),
             round(float(mph[i, jj]), 1)]
            for i in range(len(xy))]
    air = json.loads((ROOT / "air.json").read_text()) if (ROOT / "air.json").exists() else {}
    rep = air_report(air)
    # each measured helmet belongs to the nearest player on its frame
    for fr, rows in rep.items():
        pl = frames[fr]["players"]
        for r in rows:
            if not r.get("xyz"):
                continue
            d = [np.hypot(p[0] - r["xyz"][0], p[1] - r["xyz"][1]) if p else 99 for p in pl]
            i = int(np.argmin(d))
            if d[i] < 1.5:
                r["player"] = i
    out = {
        "players": [{"team": p["team"], "name": p["name"]} for p in R["players"]],
        "frames": frames,
        "air": rep,
        "field_width": dc["field"]["width"],
        "hash_y": json.loads((ROOT / "map.json").read_text())["hash_y"],
        "magma": LUT.tolist(),  # the reel's saturated magma, so the 3D view uses the same colors
    }
    (ROOT / "scene.json").write_text(json.dumps(out))
    matched = np.isfinite(cross).all(2)
    print(f"\nscene for {len(frames)} frames; seen by both cameras: {matched.sum()} player-frames "
          f"({matched.any(1).sum()} of {len(xy)} players at least once)")
    # cross-check against the hand-triangulated helmets: horizontal distance helmet to ground point
    for fr, rows in rep.items():
        jj = js.index(int(fr))
        for r in rows:
            if "player" not in r:
                continue
            i = r["player"]
            h = np.array(r["xyz"][:2])
            print(f"  helmet {fr} player {i}: drone feet {np.linalg.norm(drone_xy[i, jj] - h):.2f} yd, "
                  f"corrected {np.linalg.norm(fused[i, jj] - h):.2f} yd from under the helmet")


if __name__ == "__main__":
    build()
