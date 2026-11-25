"""Broadcast-style graphics painted onto the turf of his clip: line of scrimmage, line to gain,
and a live speed tag on the ball carrier.

The lines are drawn on the field plane through each frame's solved camera, then hidden wherever a
player, the app's overlays or the reel's captions sit on top, so players run over them.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .render import (BG, FPS, LOCKWOOD, MUTED, NAMED, S4, TEXT, Data, Texts, magma)

LOS_X = 57.5  # between the defensive line (56.9) and the offensive line (58.1) at the snap
GAIN_X = LOS_X - 10  # the play runs toward X = 0
BAND = 0.33  # yards, about a foot, as wide as broadcast lines read
OUT_W, OUT_H = 1920, 1080
LOS_COLOR = magma(0.55)
GAIN_COLOR = magma(0.93)


def occluders(frame, person_mask):
    """Pixels that sit in front of the turf: players, the app's outlines and labels, the reel's captions."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    caption_white = (v > 215) & (s < 40)
    caption_purple = (h >= 125) & (h <= 155) & (s > 90) & (v > 120)
    outline_yellow = (h >= 20) & (h <= 35) & (s > 130) & (v > 170)
    outline_cyan = (h >= 88) & (h <= 108) & (s > 120) & (v > 150)
    m = (person_mask > 0) | caption_white | caption_purple | outline_yellow | outline_cyan
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
    return m


def band(H, X, width, half=BAND / 2):
    q = np.array([[[X - half, -0.5]], [[X + half, -0.5]], [[X + half, width + 0.5]], [[X - half, width + 0.5]]], float)
    return cv2.perspectiveTransform(q, H).reshape(-1, 2)


def frame_out(k, d: Data, cross_k):
    fr = d.frames[k]
    small = cv2.imread(f"data/frames/{fr}.png")
    pm = cv2.imread(f"data/masks/{fr}.png", cv2.IMREAD_GRAYSCALE)
    occ = occluders(small, pm)
    sx, sy = OUT_W / small.shape[1], OUT_H / small.shape[0]
    big = cv2.resize(small, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    occ_big = cv2.resize(occ, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR) > 0
    Hb = np.diag([sx, sy, 1.0]) @ d.H(fr)
    layer = big.copy()
    alpha = np.zeros((OUT_H, OUT_W), np.float32)
    pulse = 0.0
    if cross_k is not None and k >= cross_k:
        pulse = max(0.0, 1 - (k - cross_k) / 20)
    for X, col, a in ((LOS_X, LOS_COLOR, 0.8), (GAIN_X, GAIN_COLOR, 0.85 + 0.15 * pulse)):
        poly = band(Hb, X, d.field.width, BAND / 2 * (1 + 0.8 * pulse * (X == GAIN_X)))
        if not np.isfinite(poly).all():
            continue
        pts = np.round(poly * S4).astype(np.int32)
        cv2.fillPoly(layer, [pts], col, cv2.LINE_AA, 4)
        m = np.zeros((OUT_H, OUT_W), np.uint8)
        cv2.fillPoly(m, [pts], 255, cv2.LINE_AA, 4)
        alpha = np.maximum(alpha, m.astype(np.float32) / 255 * a)
    alpha[occ_big] = 0
    out = (big * (1 - alpha[..., None]) + layer * alpha[..., None]).astype(np.uint8)

    t = Texts()
    # Speed tag under the ball carrier, as broadcast tracking graphics do.
    lw = d.named[LOCKWOOD]
    if d.ks <= k <= d.lock_last and lw["seen"][k]:
        u, v = cv2.perspectiveTransform(lw["xy"][k].reshape(1, 1, 2), Hb)[0, 0]
        if 0 <= u < OUT_W and 0 <= v < OUT_H:
            cv2.ellipse(out, (int(u * S4), int(v * S4)), (26 * S4, 10 * S4), 0, 0, 360, NAMED[LOCKWOOD], 3,
                        cv2.LINE_AA, 4)
            tag = f"{lw['mph'][k]:.1f} MPH"
            x0, y0 = int(u - 62), int(v + 18)
            cv2.rectangle(out, (x0, y0), (x0 + 124, y0 + 30), BG, -1)
            cv2.rectangle(out, (x0, y0), (x0 + 4, y0 + 30), NAMED[LOCKWOOD], -1)
            t.add((x0 + 66, y0 + 15), tag, 17, TEXT, "Bold", "mm")
    # Lower third
    cv2.rectangle(out, (48, OUT_H - 112), (860, OUT_H - 48), BG, -1)
    t.add((72, OUT_H - 80), "PLAY 92", 24, TEXT, "Bold", "lm")
    cv2.rectangle(out, (196, OUT_H - 86), (226, OUT_H - 74), LOS_COLOR, -1)
    t.add((236, OUT_H - 80), "LINE OF SCRIMMAGE", 15, MUTED, "Semibold", "lm")
    cv2.rectangle(out, (430, OUT_H - 86), (460, OUT_H - 74), GAIN_COLOR, -1)
    t.add((470, OUT_H - 80), "10 YARDS TO GAIN", 15, MUTED, "Semibold", "lm")
    if pulse > 0 or (cross_k is not None and k >= cross_k):
        t.add((836, OUT_H - 80), "FIRST DOWN", 15, GAIN_COLOR, "Bold", "rm", 255)
    return t.paint(out)


def main(out: Path):
    d = Data()
    lx = d.named[LOCKWOOD]["xy"][:, 0]
    cross_k = next((k for k in range(d.ks, d.lock_last + 1) if lx[k] <= GAIN_X), None)
    tmp = out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    for k in range(len(d.frames)):
        cv2.imwrite(str(tmp / f"{k:05d}.png"), frame_out(k, d, cross_k))
        if k % 50 == 0:
            print(f"{k}/{len(d.frames)}", flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)],
                   check=True)
    print("DONE", out)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        d = Data()
        lx = d.named[LOCKWOOD]["xy"][:, 0]
        cross_k = next((k for k in range(d.ks, d.lock_last + 1) if lx[k] <= GAIN_X), None)
        cv2.imwrite(sys.argv[1], frame_out(int(sys.argv[2]), d, cross_k))
    else:
        main(Path(sys.argv[1]))
