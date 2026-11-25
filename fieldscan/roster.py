"""The 22 players and 2 officials as persistent identities, tracked out from the snap in both directions.

Seeds are the players standing in the formation at the snap. Each frame, the detections on the field
are assigned to the predicted positions (Hungarian, in yards); a player out of the drone's view coasts
to a stop and is flagged unseen rather than dropped, so both teams always show eleven.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

FPS = 30.0
SNAP = "0672"
LOCKWOOD = "A Lockwood"
# Formation at the snap, read off frame 0672 (field yards, left sideline Y=0). Two linemen are hidden
# from the detector at the snap (one under the overlay text, one kneeling on the logo); their seeds come
# from the formation and they are picked up once a detection appears beside them.
SEEDS = [
    # offense, dark jerseys
    ("O", 58.7, 6.4), ("O", 58.4, 19.2), ("O", 58.4, 20.4), ("O", 58.1, 21.6), ("O", 58.3, 23.7),
    ("O", 59.0, 24.8), ("O", 58.7, 31.8), ("O", 59.9, 37.3), ("O", 61.9, 21.7), ("O", 62.4, 23.0),
    ("O", 60.8, 17.2),  # A Lockwood in jet motion; his position comes from the app's outline
    # defense, white jerseys
    ("D", 48.8, 15.8), ("D", 49.3, 32.1), ("D", 50.4, 39.7), ("D", 52.8, 6.3), ("D", 53.1, 24.7),
    ("D", 54.0, 20.3), ("D", 55.8, 19.7), ("D", 56.0, 27.9), ("D", 56.6, 22.2), ("D", 56.9, 17.6),
    ("D", 56.3, 26.3),
    # officials: umpire behind the defensive line, back judge deep
    ("R", 51.6, 19.4), ("R", 33.1, 24.2),
]
# Seed slots the app outlines: Lockwood in jet motion, Payne the shotgun quarterback.
NAMED_SLOTS = {10: LOCKWOOD, 9: "Payne"}
GATE = 2.0  # yards from the prediction for a detection to be taken
GATE_GROW = 1.5  # extra yards per second unseen
GATE_MAX = 4.0
V_MAX = 10.0  # yards per second, about 20 mph: caps what a coasting player can carry
SAME_ID_BONUS = 0.8  # yards; the detector's own track id is evidence of continuity


def load(players_path):
    """Detections per frame, plus anchors: where the app's outline puts each named player."""
    P = json.loads(Path(players_path).read_text())
    frames = [f["frame"] for f in P["frames"]]
    dets = [[(np.array(p["xy"]), p["id"]) for p in f["people"]] for f in P["frames"]]
    anchors = {}
    for slot, name in NAMED_SLOTS.items():
        a = []
        for f in P["frames"]:
            e = f["named"].get(name)
            if e and "person" in e and name != LOCKWOOD:
                a.append(np.array(f["people"][e["person"]]["xy"]))  # our box on the outlined player
            elif e:
                a.append(np.array(e["outline_xy"]))
            else:
                a.append(None)
        anchors[slot] = fill_gaps(a)
    return frames, dets, anchors


def fill_gaps(a, max_gap=90):
    """Bridge short outline dropouts linearly: both ends are known, coasting would lag a sprinting player."""
    idx = [k for k, v in enumerate(a) if v is not None]
    out = list(a)
    for k0, k1 in zip(idx, idx[1:]):
        if 1 < k1 - k0 <= max_gap:
            for k in range(k0 + 1, k1):
                t = (k - k0) / (k1 - k0)
                out[k] = (1 - t) * a[k0] + t * a[k1]
    return out


def run_direction(order, seeds, dets, anchors, width):
    n_p = len(seeds)
    pos = np.array([[x, y] for _, x, y in seeds], float)
    vel = np.zeros((n_p, 2))
    unseen = np.zeros(n_p)
    last_id = [None] * n_p
    out = {}
    for k in order:
        pred = pos + vel / FPS
        cand = [(xy, tid) for xy, tid in dets[k] if -0.5 <= xy[1] <= width + 0.5 and -12 <= xy[0] <= 112]
        fixed = {i: a[k] for i, a in anchors.items() if a[k] is not None}
        for a in fixed.values():  # boxes on an outline belong to that named player
            cand = [(xy, tid) for xy, tid in cand if np.linalg.norm(xy - a) > 1.2]
        seen = np.zeros(n_p, bool)
        new = pred.copy()
        if cand:
            C = np.full((n_p, len(cand)), 1e3)
            for i in range(n_p):
                if i in fixed:
                    continue
                gate = min(GATE_MAX, GATE + GATE_GROW * unseen[i] / FPS)
                for j, (xy, tid) in enumerate(cand):
                    d = np.linalg.norm(xy - pred[i])
                    if d <= gate:
                        C[i, j] = d - (SAME_ID_BONUS if tid == last_id[i] else 0.0)
            rows, cols = linear_sum_assignment(C)
            for i, j in zip(rows, cols):
                if C[i, j] < 1e3:
                    new[i] = cand[j][0]
                    last_id[i] = cand[j][1]
                    seen[i] = True
        for i, a in fixed.items():
            new[i] = a
            seen[i] = True
        v_obs = (new - pos) * FPS
        was_seen = unseen == 0
        # Velocity only learns from consecutive sightings; a re-acquisition jump is not a speed.
        vel = np.where((seen & was_seen)[:, None], 0.6 * vel + 0.4 * v_obs, vel * 0.97)
        sp = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = np.where(sp > V_MAX, vel * V_MAX / np.maximum(sp, 1e-9), vel)
        pos = new
        unseen = np.where(seen, 0, unseen + 1)
        out[k] = (pos.copy(), seen.copy())
    return out


def build(players_path, width):
    frames, dets, anchors = load(players_path)
    ks = frames.index(SNAP)
    fwd = run_direction(range(ks, len(frames)), SEEDS, dets, anchors, width)
    bwd = run_direction(range(ks, -1, -1), SEEDS, dets, anchors, width)
    n = len(frames)
    xy = np.zeros((n, len(SEEDS), 2))
    seen = np.zeros((n, len(SEEDS)), bool)
    for k in range(n):
        p, s = (fwd if k >= ks else bwd)[k]
        xy[k], seen[k] = p, s
    sm = savgol_filter(xy, 15, 2, axis=0)
    players = []
    for i, (team, _, _) in enumerate(SEEDS):
        players.append({"team": team, "name": NAMED_SLOTS.get(i), "xy": np.round(sm[:, i], 3).tolist(),
                        "seen": seen[:, i].astype(int).tolist()})
    return {"frames": frames, "players": players}


if __name__ == "__main__":
    fit = json.loads(Path("data/field_fit.json").read_text())
    res = build(sys.argv[1], fit["width"])
    Path(sys.argv[2]).write_text(json.dumps(res))
    seen = np.array([p["seen"] for p in res["players"]])
    for team in "ODR":
        idx = [i for i, p in enumerate(res["players"]) if p["team"] == team]
        print(team, len(idx), "players; seen share", np.round(seen[idx].mean(axis=1), 2).tolist())
