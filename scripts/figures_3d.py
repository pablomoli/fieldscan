"""Figures for the two-camera 3D view, laid out like the reel's frames (fieldscan/render.py).

Panels come from the 3D page's capture hook (fig.save in fieldscan/scene.html, served at /3d), written to
data/figures/9_3d as p_*.png and clip/NNNN.png. This script adds the reel's header, frames, stat cards and
legend, and encodes the clip.

  PYTHONPATH=. uv run python scripts/figures_3d.py
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from fieldscan.render import (BG, DEFENSE, FRAME, LOCKWOOD, MUTED, NAMED, OFFENSE, PANEL, S4, SPEED_MAX, TEXT, Texts,
                              magma)

D = Path("data/figures/9_3d")
W, H = 1920, 1080
X0, X1 = 64, 1856


def canvas(sub, right=""):
    img = np.full((H, W, 3), BG, np.uint8)
    t = Texts()
    t.add((X0, 58), "PLAY 92", 30, TEXT, "Bold")
    t.add((X0 + 132, 58), sub, 19, MUTED, "Medium")
    if right:
        t.add((X1, 58), right, 22, MUTED, "Medium", "ra")
    return img, t


def panel(img, t, path, x, y, w, h, caption):
    p = cv2.imread(str(path))
    img[y:y + h, x:x + w] = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (x - 1, y - 1), (x + w, y + h), FRAME, 1)
    t.add((x + 16, y + h - 16), caption, 14, magma(0.97), "Semibold", "ls", 230)


def card(img, t, x, y, w, h, value, label, stripe):
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), FRAME, 1)
    cv2.rectangle(img, (x, y), (x + 5, y + h), stripe, -1)
    t.add((x + 28, y + 70), value, 52, TEXT, "Bold", "ls")
    t.add((x + 28, y + 100), label, 13, MUTED, "Semibold", "ls")


def legend(img, t, y, measured=True):
    x = X0
    items = [("OFFENSE", OFFENSE, True), ("DEFENSE", DEFENSE, True), ("OFFICIALS", MUTED, True)]
    if measured:
        items.append(("HELMET MEASURED BY BOTH CAMERAS", TEXT, True))
    items.append(("OUT OF THE DRONE'S VIEW", MUTED, False))
    for label, col, filled in items:
        cv2.circle(img, (int((x + 6) * S4), int(y * S4)), 5 * S4, col, -1 if filled else 2, cv2.LINE_AA, 4)
        t.add((x + 18, y), label, 13, MUTED, "Semibold", "lm")
        x += 40 + 8.2 * len(label)
    t.add((X1, y), "TRAIL COLOR = SPEED", 13, MUTED, "Semibold", "rm")


def helmet_stats(S):
    rows = [r for r in S["air"].get("0000", []) if r.get("xyz")]
    h = [r["xyz"][2] * 3 + 1e-6 for r in rows]  # nudge so 5.25 rounds up as the page's labels do
    miss = [r["miss_yd"] * 36 for r in rows]
    pl = S["frames"]["0000"]["players"]
    lean = [np.hypot(pl[r["player"]][0] - r["xyz"][0], pl[r["player"]][1] - r["xyz"][1]) for r in rows if "player" in r]
    return len(rows), min(h), max(h), max(miss), max(lean)


def snap_time(S, k):
    t = (S["frames"][k]["drone"]["reel"] - 672) / 30
    return f"{abs(t):.1f} S {'AFTER' if t >= 0 else 'BEFORE'} THE SNAP"


def two_cameras(S):
    n, h0, h1, miss, lean = helmet_stats(S)
    img, t = canvas("SAME INSTANT, TWO CAMERAS  ·  PHONE ON THE FAR SIDELINE, DRONE BEHIND THE PLAY",
                    snap_time(S, "0000"))
    y, h, pw, dw = 104, 750, 422, 1333
    panel(img, t, D / "p_phone_0000.png", X0, y, pw, h, "PHONE")
    panel(img, t, D / "p_drone_0000.png", X1 - dw, y, dw, h,
          "DRONE  ·  EVERY PLAYER FROM THE 3D SCENE, DRAWN THROUGH THIS CAMERA")
    cy, ch, gap = 880, 118, 32
    cw = (X1 - X0 - 3 * gap) // 4
    cards = [(f"{n}", "HELMETS CLICKED IN BOTH VIDEOS", TEXT),
             (f"{h0:.1f}-{h1:.1f} FT", "HELMET HEIGHT, RISING FROM THE STANCE", magma(0.97)),
             (f"{miss:.0f} IN", "WIDEST GAP BETWEEN THE TWO SIGHT LINES", magma(0.80)),
             (f"{lean * 36:.0f} IN", "MOST A HELMET LEANS PAST ITS GROUND POINT", magma(0.60))]
    for i, (v, lab, col) in enumerate(cards):
        card(img, t, X0 + i * (cw + gap), cy, cw, ch, v, lab, col)
    legend(img, t, 1036)
    cv2.imwrite(str(D / "fig_two_cameras.png"), t.paint(img))


def hero(S, src, out, k, sub, caption, lines):
    img, t = canvas(sub, snap_time(S, k))
    panel(img, t, D / src, X0, 104, X1 - X0, 770, caption)
    for i, s in enumerate(lines):
        t.add((X0, 920 + 32 * i), s, 17, TEXT if i == 0 else MUTED, "Medium", "lm")
    legend(img, t, 1036)
    cv2.imwrite(str(D / out), t.paint(img))


def lockwood_card(img, t, S, j, x, y, w, h):
    lw = next(i for i, p in enumerate(S["players"]) if p["name"] == LOCKWOOD)
    ks = sorted(S["frames"])
    mph = S["frames"][ks[j]]["players"][lw][4]
    after = [S["frames"][k]["players"][lw][4] for k in ks[:j + 1] if S["frames"][k]["drone"]["reel"] >= 672]
    col = NAMED[LOCKWOOD]
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), FRAME, 1)
    cv2.rectangle(img, (x, y), (x + 5, y + h), col, -1)
    t.add((x + 28, y + 36), "A LOCKWOOD", 20, col, "Bold", "ls")
    t.add((x + 28, y + 96), f"{mph:4.1f}", 64, TEXT, "Bold", "ls")
    t.add((x + 28, y + 118), "MPH NOW", 13, MUTED, "Semibold", "ls")
    t.add((x + 250, y + 80), f"{max(after):.1f}" if after else "--", 40, TEXT, "Semibold", "ls")
    t.add((x + 250, y + 104), "TOP MPH SINCE SNAP", 13, MUTED, "Semibold", "ls")
    bx0, bx1, by = x + 250, x + w - 28, y + 114
    frac = min(1.0, mph / SPEED_MAX)
    for i in range(bx0, bx1):
        f = (i - bx0) / (bx1 - bx0)
        cv2.line(img, (i, by), (i, by + 4), magma(0.3 + 0.67 * f) if f <= frac else FRAME, 1)


def clip(S):
    frames = sorted((D / "clip").glob("*.png"))
    if not frames:
        return
    out = D / "clip_frames"
    out.mkdir(exist_ok=True)
    ks = sorted(S["frames"])
    for j, f in enumerate(frames):
        img, t = canvas("TWO CAMERAS, ONE FIELD  ·  FOLLOWING LOCKWOOD THROUGH THE PHONE SHOT", snap_time(S, ks[j]))
        panel(img, t, f, X0, 104, X1 - X0, 770, "PLAYERS FROM THE DRONE TRACK, CORRECTED BY THE PHONE WHERE IT SEES THEM")
        lockwood_card(img, t, S, j, X0, 890, 560, 128)
        t.add((X0 + 600, 935), "Ground points: drone tracking, with the phone correcting each player it sees.", 17,
              MUTED, "Medium", "lm")
        t.add((X0 + 600, 967), "Speeds are the reel's: drone track, one-second window.", 17, MUTED, "Medium", "lm")
        legend(img, t, 1046, measured=False)
        cv2.imwrite(str(out / f"{j:04d}.png"), t.paint(img))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "30", "-i", str(out / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(D / "clip_follow_lockwood.mp4")],
                   check=True)
    cv2.imwrite(str(D / "fig_clip_still.png"), cv2.imread(str(out / f"{len(frames) - 16:04d}.png")))


def main():
    S = json.loads(Path("data/phone/scene.json").read_text())
    n, h0, h1, miss, lean = helmet_stats(S)
    two_cameras(S)
    hero(S, "p_orbit_drone_side_0000.png", "fig_snap_3d.png", "0000",
         "THE SNAP, REBUILT IN 3D FROM TWO CAMERAS", "BOTH REAL CAMERAS WHERE THEY STOOD, SHOWING THEIR OWN FOOTAGE",
         [f"White helmets: clicked in both videos and placed where the two sight lines meet "
          f"({h0:.1f}-{h1:.1f} ft up, lines within {miss:.0f} in).",
          "Every other player: drone tracking, corrected by the phone wherever it sees him. "
          "Unmeasured helmets sit at an estimated 4.8 ft."])
    hero(S, "p_orbit_offense_0000.png", "fig_snap_offense_side.png", "0000",
         "THE SNAP FROM THE OFFENSE'S SIDE", "MEASURED HELMET HEIGHTS IN FEET",
         [f"Linemen still rising out of their stances: helmets {h0:.1f}-{h1:.1f} ft up, each leaning up to "
          f"{lean * 36:.0f} in past its feet.",
          "Lines are the two cameras' sight lines to each measured helmet."])
    hero(S, "p_orbit_sprint_0160.png", "fig_sprint.png", "0160",
         "LOCKWOOD ALONG THE SIDELINE", "TRAIL COLORED BY SPEED, AS IN THE REEL",
         ["Lockwood's path from the phone shot's first frame, colored by speed on the reel's scale.",
          "Helmets here sit at an estimated height until more are clicked in both videos."])
    clip(S)
    print("wrote", ", ".join(sorted(p.name for p in D.glob("fig_*.png"))), "and clip_follow_lockwood.mp4")


if __name__ == "__main__":
    main()
