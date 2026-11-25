"""Numbers card: Lockwood's separation from the nearest defender, and the top-speed board for all 22.

Only sightings count: separation uses defenders the drone can see in that frame, and a top speed
needs the player in view at both ends of its 1 s window.
"""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from .render import (BG, DEFENSE, FPS, FRAME, H, LOCKWOOD, MPH, MUTED, NAMED, OFFENSE, PANEL, PAYNE, S4, TEXT, W,
                     Data, Texts, magma)

SPEED_MAX = 24.0


def separation(d: Data):
    lw = d.named[LOCKWOOD]
    defs = [p for p in d.players if p["team"] == "D"]
    out = []
    for k in range(d.ks, d.lock_last + 1):
        if not lw["seen"][k]:
            continue
        ds = [np.linalg.norm(p["xy"][k] - lw["xy"][k]) for p in defs if p["seen"][k]]
        if ds:
            out.append((k, lw["xy"][k][0], min(ds), lw["mph"][k]))
    out = np.array(out)
    # Defenders drift in and out of the frame, so the raw nearest distance jumps; a 0.7 s median keeps the trend.
    out[:, 2] = median_filter(out[:, 2], size=21, mode="nearest")
    return out


def top_speeds(d: Data):
    rows = []
    n = len(d.frames)
    for i, p in enumerate(d.players):
        s, xy = p["seen"], p["xy"]
        v = [np.linalg.norm(xy[j + 15] - xy[j - 15]) * MPH for j in range(d.ks, n - 15)
             if s[j - 15] and s[j + 15] and s[j]]
        if v:
            rows.append((max(v), p))
    rows.sort(key=lambda r: -r[0])
    return rows


def yard_label(X):
    return f"{int(round(X if X <= 50 else 100 - X))}"


def numbers_card(p, d: Data, sep=None, board=None):
    """p runs 0..1 and reveals the chart and the bars."""
    sep = separation(d) if sep is None else sep
    board = top_speeds(d) if board is None else board
    img = np.full((H, W, 3), BG, np.uint8)
    t = Texts()
    t.add((96, 110), "PLAY 92, BY THE NUMBERS", 34, TEXT, "Bold", "ls")
    t.add((96, 144), "From the same tracks: who got away, and who ran fastest.", 18, MUTED, "Medium", "ls")

    # Separation chart: Lockwood's yard line on x (toward the BVSD goal), yards to the nearest defender on y.
    cx0, cy0, cw, ch = 96, 210, 1040, 700
    cv2.rectangle(img, (cx0, cy0), (cx0 + cw, cy0 + ch), PANEL, -1)
    cv2.rectangle(img, (cx0, cy0), (cx0 + cw, cy0 + ch), FRAME, 1)
    t.add((cx0 + 24, cy0 + 44), "A LOCKWOOD: YARDS TO THE NEAREST DEFENDER IN VIEW", 18, NAMED[LOCKWOOD], "Bold", "ls")
    xmax, xmin = 62.0, -8.0
    ymax = 20.0
    px0, py0, pw, ph = cx0 + 80, cy0 + 90, cw - 130, ch - 170

    def P(X, Y):
        return px0 + (xmax - X) / (xmax - xmin) * pw, py0 + ph - Y / ymax * ph

    for y in (0, 5, 10, 15, 20):
        u0, v = P(xmax, y)
        u1, _ = P(xmin, y)
        cv2.line(img, (int(u0), int(v)), (int(u1), int(v)), FRAME, 1)
        t.add((u0 - 14, v), str(y), 14, MUTED, "Medium", "rm")
    for X in (60, 50, 40, 30, 20, 10, 0):
        u, v = P(X, 0)
        t.add((u, v + 26), "GOAL" if X == 0 else yard_label(X), 14, MUTED, "Semibold", "mm")
    t.add((px0 + pw / 2, py0 + ph + 56), "YARD LINE, RUNNING TOWARD THE BVSD END ZONE", 13, MUTED, "Semibold", "mm")
    t.add((px0 - 54, py0 - 18), "YARDS", 13, MUTED, "Semibold", "ls")
    n_show = int(len(sep) * min(1.0, p * 1.3))
    for j in range(1, n_show):
        k0, X0, Y0, s0 = sep[j - 1]
        k1, X1, Y1, s1 = sep[j]
        if k1 - k0 > 3:
            continue  # a gap in sightings is left as a gap
        a, b = P(X0, Y0), P(X1, Y1)
        col = magma(0.3 + 0.67 * min(1.0, s1 / SPEED_MAX))
        cv2.line(img, (int(a[0] * S4), int(a[1] * S4)), (int(b[0] * S4), int(b[1] * S4)), col, 4, cv2.LINE_AA, 4)
    if n_show > 0:
        k, X, Y, s = sep[n_show - 1]
        u, v = P(X, Y)
        cv2.circle(img, (int(u * S4), int(v * S4)), 8 * S4, NAMED[LOCKWOOD], -1, cv2.LINE_AA, 4)
        t.add((u - 14, v - 20), f"{Y:.1f} YD", 18, TEXT, "Bold", "rd")
    # breakaway annotation: first sighting with more than 10 yd of room
    brk = next((r for r in sep if r[2] > 10), None)  # first time the smoothed room passes 10 yd
    if brk is not None and n_show > 0 and sep[n_show - 1][0] >= brk[0]:
        u, v = P(brk[1], brk[2])
        t.add((u + 12, v - 44), f"BREAKS FREE AT THE {yard_label(brk[1])}", 15, NAMED[LOCKWOOD], "Bold", "ls")

    # Top-speed board
    bx0, by0, bw = 1200, 210, 624
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + 700), PANEL, -1)
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + 700), FRAME, 1)
    t.add((bx0 + 24, by0 + 44), "TOP SPEED SINCE THE SNAP", 18, TEXT, "Bold", "ls")
    t.add((bx0 + bw - 24, by0 + 44), "MPH, 1 S WINDOW", 13, MUTED, "Semibold", "rs")
    rows = board[:10]
    for r, (v, pl) in enumerate(rows):
        y = by0 + 100 + r * 58
        grow = min(1.0, max(0.0, p * 1.6 - r * 0.06))
        name = pl["name"].upper() if pl["name"] else ("OFFENSE" if pl["team"] == "O" else "DEFENSE")
        col = NAMED.get(pl["name"], OFFENSE if pl["team"] == "O" else DEFENSE)
        t.add((bx0 + 24, y + 6), name, 15, col if pl["name"] else MUTED, "Bold", "lm")
        b0, b1 = bx0 + 170, bx0 + bw - 90
        L = int((b1 - b0) * v / SPEED_MAX * grow)
        cv2.rectangle(img, (b0, y - 6), (b0 + L, y + 16), col, -1)
        t.add((b0 + L + 12, y + 6), f"{v * grow:.1f}", 20, TEXT, "Semibold", "lm")
    t.add((bx0 + 24, by0 + 680), "Unnamed players are labeled by side; the app names only these two.", 13, MUTED,
          "Regular", "ls")
    t.add((96, 1000), "Speeds from his app's outline for Lockwood and from our detector for everyone else. "
                      "Instagram-quality source, 720p.", 14, MUTED, "Regular", "ls")
    return t.paint(img)
