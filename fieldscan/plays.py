"""Field-space tracks for the render: every tracked person smoothed, teams, the two named players, camera footprint."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .field import FIELD_W
from .register import UI_BANDS, Camera

SNAP = "0672"  # median player speed jumps here
# Snap positions split at this yard line: defensive line at 56-57, offensive line at 58-59.
LOS_SPLIT = 57.6
SNAP_BOX = (46.0, 70.0, 1.5, FIELD_W - 1.5)  # X and Y range of the 22 players at the snap; the back judge is deeper
TEAM_SPLIT = 0.05  # jersey score dip between the two modes (data/team_scores.json histogram)
SMOOTH = 15  # frames, half a second


def smooth(xy):
    if len(xy) >= SMOOTH:
        return savgol_filter(xy, SMOOTH, 2, axis=0)
    return xy


def series(frames, values):
    """Interpolate gaps inside the observed span; NaN outside it."""
    t = np.arange(len(frames))
    v = np.array(values, float)
    ok = ~np.isnan(v[:, 0])
    out = np.full_like(v, np.nan)
    if ok.sum() < 2:
        return out, ok
    a, b = np.nonzero(ok)[0][[0, -1]]
    for k in range(2):
        out[a:b + 1, k] = np.interp(t[a:b + 1], t[ok], v[ok, k])
    out[a:b + 1] = smooth(out[a:b + 1])
    return out, ok


def build(players_path, cam_path, scores_path):
    P = json.loads(Path(players_path).read_text())["frames"]
    cam = json.loads(Path(cam_path).read_text())
    scores = json.loads(Path(scores_path).read_text())
    frames = [f["frame"] for f in P]
    idx = {fr: i for i, fr in enumerate(frames)}

    raw = defaultdict(dict)
    for f in P:
        for p in f["people"]:
            if p["id"] >= 0:
                raw[p["id"]][idx[f["frame"]]] = p["xy"]
    tracks = []
    for tid, obs in raw.items():
        ks = sorted(obs)
        if len(ks) < 8:
            continue
        a, b = ks[0], ks[-1]
        vals = [obs.get(k, [np.nan, np.nan]) for k in range(a, b + 1)]
        xy, _ = series(list(range(a, b + 1)), vals)
        inside = np.mean((xy[:, 1] > -1) & (xy[:, 1] < FIELD_W + 1))
        if inside < 0.5:
            continue  # sideline crowd and staff
        s = scores.get(str(tid), [0.0, 0])[0]
        team = "white" if s > TEAM_SPLIT else "dark"
        snap_team = None
        j = idx[SNAP] - a
        if 0 <= j < len(xy):
            X, Y = xy[j]
            if SNAP_BOX[0] <= X <= SNAP_BOX[1] and SNAP_BOX[2] <= Y <= SNAP_BOX[3]:
                snap_team = "dark" if X >= LOS_SPLIT else "white"
        tracks.append({"id": tid, "start": a, "xy": np.round(xy, 3).tolist(), "team": snap_team or team,
                       "jersey_team": team, "snap_team": snap_team, "score": s})

    named = {}
    for name in ("A Lockwood", "Payne"):
        vals, src = [], []
        for f in P:
            e = f["named"].get(name)
            if name == "Payne" and e and "person" in e:
                vals.append(f["people"][e["person"]]["xy"]); src.append("box")
            elif e:
                vals.append(e["outline_xy"]); src.append("outline")
            else:
                vals.append([np.nan, np.nan]); src.append("gap")
        xy, ok = series(frames, vals)
        named[name] = {"xy": np.where(np.isnan(xy), None, np.round(xy, 3)).tolist(), "source": src}

    c = Camera(cam["w"], cam["h"], cam["f"])
    y0, y1 = UI_BANDS[0][1], UI_BANDS[1][0]
    corners = np.array([[[0, y0]], [[cam["w"], y0]], [[cam["w"], y1]], [[0, y1]]], np.float64)
    footprint = []
    for fr in frames:
        H = c.H(np.array(cam["poses"][fr]))
        footprint.append(cv2.perspectiveTransform(corners, np.linalg.inv(H)).reshape(-1, 2).round(2).tolist())
    return {"frames": frames, "fps": 30.0, "tracks": tracks, "named": named, "footprint": footprint}


if __name__ == "__main__":
    out = build(*sys.argv[1:4])
    Path(sys.argv[4]).write_text(json.dumps(out))
    t = out["tracks"]
    st = [x for x in t if x["snap_team"]]
    print(len(st), "at the snap:", sum(x["snap_team"] == "dark" for x in st), "offense,",
          sum(x["snap_team"] == "white" for x in st), "defense; jersey color disagrees on",
          [x["id"] for x in st if x["snap_team"] != x["jersey_team"]])
    print(len(t), "tracks;", sum(x["team"] == "white" for x in t), "white,", sum(x["team"] == "dark" for x in t), "dark")
