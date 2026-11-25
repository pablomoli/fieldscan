"""Game-style replay of the tracked play: original pixel-art players on a scrolling field.

Drawn at 384 x 216 and scaled 5x with nearest-neighbor, so every graphic sits on the pixel grid.
Positions are the same roster tracks as the other cuts; nothing is animated by hand.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import FPS, LOCKWOOD, PAYNE, Data, magma

LW, LH, SCALE = 384, 216, 5
PPY = 5  # pixels per yard
TURF_A, TURF_B = (46, 122, 58), (40, 108, 51)  # RGB stripes, alternating every 5 yards
PAINT = (232, 232, 222)
INK = (10, 10, 12)


def rgb_of(bgr):
    return tuple(int(c) for c in bgr[::-1])


OFF = rgb_of(magma(0.80))
DEF = rgb_of(magma(0.45))
STAR = rgb_of(magma(0.97))
QB = rgb_of(magma(0.90))
END_ZONE = tuple(int(v * 0.7) for v in rgb_of(magma(0.5)))
APRON = (24, 58, 30)  # turf outside the lines
MONO = "/System/Library/Fonts/SFNSMono.ttf"


def pixel_font(size):
    return ImageFont.truetype(MONO, size)


def shade(c, f):
    return tuple(int(max(0, min(255, v * f))) for v in c)


def sprite(draw, x, y, body, phase, facing):
    """A 5 x 8 player standing at feet (x, y): helmet, jersey, two-frame legs, shadow."""
    x, y = int(round(x)), int(round(y))
    draw.rectangle([x - 2, y, x + 2, y], fill=shade(TURF_B, 0.55))  # shadow
    if phase:
        draw.point([(x - 1, y - 1), (x + 1, y - 2)], fill=INK)
        draw.point([(x - 1, y - 2), (x + 1, y - 1)], fill=INK)
    else:
        draw.rectangle([x - 1, y - 2, x - 1, y - 1], fill=INK)
        draw.rectangle([x + 1, y - 2, x + 1, y - 1], fill=INK)
    draw.rectangle([x - 2, y - 5, x + 2, y - 3], fill=body)  # jersey
    draw.point([(x - 2 + (4 if facing > 0 else 0), y - 4)], fill=shade(body, 0.7))  # arm swing side
    draw.rectangle([x - 1, y - 7, x + 1, y - 6], fill=shade(body, 0.6))  # helmet


def render_frame(k, d: Data, cam, handoff, td_k, dist_walk):
    fw = d.field.width
    img = Image.new("RGB", (LW, LH), APRON)
    dr = ImageDraw.Draw(img)
    dr.fontmode = "1"  # no anti-aliasing: text stays on the pixel grid
    cx, cy = cam

    def P(X, Y):
        return (X - cx) * PPY + LW / 2, (cy - Y) * PPY + LH / 2 + 8

    # turf stripes, end zone, lines
    for x5 in range(-10, 110, 5):
        a, b = P(x5, fw), P(x5 + 5, 0)
        dr.rectangle([a[0], a[1], b[0], b[1]], fill=TURF_A if (x5 // 5) % 2 == 0 else TURF_B)
    a, b = P(-10, fw), P(0, 0)
    dr.rectangle([a[0], a[1], b[0], b[1]], fill=END_ZONE)
    f6 = pixel_font(9)
    mid = P(-5, fw / 2)
    for i, ch in enumerate("BVSD"):
        dr.text((mid[0] - 3, mid[1] - 22 + i * 11), ch, font=f6, fill=shade(END_ZONE, 1.35))
    for x in range(0, 101, 5):
        a, b = P(x, fw), P(x, 0)
        dr.line([a, b], fill=PAINT)
    for y in (0, fw):
        a, b = P(-10, y), P(110, y)
        dr.line([a, b], fill=PAINT)
    a, b = P(-10, fw), P(-10, 0)
    dr.line([a, b], fill=PAINT)
    for x in range(1, 100):
        for hy in d.field.hash_y:
            u, v = P(x, hy)
            dr.line([(u, v - 1), (u, v + 1)], fill=PAINT)
    for x in range(10, 100, 10):
        n = str(x if x <= 50 else 100 - x)
        for y in (7, fw - 7):
            u, v = P(x, y)
            dr.text((u - 5, v - 5), n, font=f6, fill=PAINT)
    # players, sorted by screen y so nearer ones overlap farther ones
    order = sorted(d.players, key=lambda p: -p["xy"][k][1])
    for p in order:
        X, Y = p["xy"][k]
        u, v = P(X, Y)
        if not (-10 < u < LW + 10 and -10 < v < LH + 10):
            continue
        body = STAR if p["name"] == LOCKWOOD else QB if p["name"] == PAYNE else OFF if p["team"] == "O" else DEF
        vx = p["xy"][min(k + 3, len(d.frames) - 1)][0] - p["xy"][max(k - 3, 0)][0]
        phase = int(dist_walk[id(p)][k] / 0.6) % 2  # leg frame flips every 0.6 yd travelled
        sprite(dr, u, v, body, phase, -1 if vx < 0 else 1)
    # ball: with the quarterback until the handoff, then with the runner
    carrier = d.named[PAYNE] if k < handoff else d.named[LOCKWOOD]
    if k >= d.ks:
        X, Y = carrier["xy"][min(k, d.lock_last)]
        u, v = P(X, Y)
        dr.rectangle([u + 2, v - 5, u + 3, v - 4], fill=(139, 84, 40))
    # HUD
    dr.rectangle([0, 0, LW, 13], fill=INK)
    f8 = pixel_font(10)
    t_app = 3 + (int(d.frames[k]) - 488) / FPS
    dr.text((4, 1), f"PLAY 92   0:{t_app:04.1f}", font=f8, fill=PAINT)
    lw = d.named[LOCKWOOD]
    kk = min(k, d.lock_last)
    dr.text((LW - 4, 1), f"LOCKWOOD {lw['mph'][kk]:4.1f} MPH", font=f8, fill=STAR, anchor="ra")
    if td_k is not None and k >= td_k and (k - td_k) // 8 % 2 == 0:
        f16 = pixel_font(22)
        dr.text((LW / 2 + 1, LH / 2 + 1), "TOUCHDOWN!", font=f16, fill=INK, anchor="mm")
        dr.text((LW / 2, LH / 2), "TOUCHDOWN!", font=f16, fill=STAR, anchor="mm")
    big = img.resize((LW * SCALE, LH * SCALE), Image.NEAREST)
    return cv2.cvtColor(np.array(big), cv2.COLOR_RGB2BGR)


def setup():
    d = Data()
    n = len(d.frames)
    lw, qb = d.named[LOCKWOOD], d.named[PAYNE]
    window = range(d.ks, min(n, d.ks + 60))
    handoff = min(window, key=lambda k: np.linalg.norm(lw["xy"][k] - qb["xy"][k]))
    td_k = next((k for k in range(d.ks, d.lock_last + 1) if lw["xy"][k][0] <= 0), None)
    dist_walk = {}
    for p in d.players:
        steps = np.r_[0, np.linalg.norm(np.diff(p["xy"], axis=0), axis=1)]
        dist_walk[id(p)] = np.cumsum(steps)
    # camera follows the ball carrier, eased, clamped so the field edge stays in view
    target = np.array([lw["xy"][min(k, d.lock_last)] for k in range(n)])
    cams = np.zeros_like(target)
    cams[0] = target[0]
    for k in range(1, n):
        cams[k] = cams[k - 1] + 0.12 * (target[k] - cams[k - 1])
    half_h = LH / 2 / PPY
    cams[:, 1] = np.clip(cams[:, 1], half_h - 4, d.field.width - half_h + 6)
    return d, cams, handoff, td_k, dist_walk


def main(out: Path):
    d, cams, handoff, td_k, dist_walk = setup()
    tmp = out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    n = len(d.frames)
    for k in range(n):
        cv2.imwrite(str(tmp / f"{k:05d}.png"), render_frame(k, d, cams[k], handoff, td_k, dist_walk))
    for j in range(60):  # hold on the touchdown, still blinking
        cv2.imwrite(str(tmp / f"{n + j:05d}.png"),
                    render_frame(n - 1, d, cams[n - 1], handoff, td_k - j - 1 if td_k else None, dist_walk))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(out)],
                   check=True)
    print("DONE", out, "handoff frame", d.frames[handoff])


if __name__ == "__main__":
    if len(sys.argv) > 2:
        d, cams, handoff, td_k, dist_walk = setup()
        k = int(sys.argv[2])
        cv2.imwrite(sys.argv[1], render_frame(k, d, cams[k], handoff, td_k, dist_walk))
    else:
        main(Path(sys.argv[1]))
