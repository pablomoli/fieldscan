"""Game-style replay of the tracked play: original pixel-art players on a scrolling field.

Drawn small and scaled up with nearest-neighbor, so every graphic sits on the pixel grid.
Positions are the same roster tracks as the other cuts; nothing is animated by hand.
"""
import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import FPS, LOCKWOOD, PAYNE, Data, magma

HUD_H = 14


@dataclass(frozen=True)
class Style:
    """One look for the reel. lw x lh times scale must be 1920 x 1080."""
    lw: int = 384
    lh: int = 216
    scale: int = 5
    ppy: int = 5  # pixels per yard
    sprite: str = "small"
    camera: str = "runner"  # "runner" centers the ball carrier; "action" leads him and stays on the field
    trail: bool = False
    scrimmage: bool = False
    ppy_y: int = 0  # pixels per yard across the field when it differs from ppy (a foreshortened view)
    look: str = "pixel"


STYLES = {
    "wide": Style(),
    "tight": Style(240, 135, 8, 5, "small", "action"),
    "big": Style(240, 135, 8, 5, "medium", "action", trail=True),
    "detail": Style(320, 180, 6, 8, "large", "action", trail=True, scrimmage=True),
    "arcade": Style(240, 135, 8, 6, "large", "action", trail=True, scrimmage=True),
    "eightbit": Style(240, 135, 8, 6, "side", "action", ppy_y=4, look="8bit"),
}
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


# Sprites face right and stand on their bottom row. H helmet, F facemask, J jersey, A arm,
# N number, P pants, L leg, S shadow. Each has two leg rows sets, one per stride.
SPRITES = {
    "small": ([".HHH.",
               ".HHH.",
               "JJJJJ",
               "JJJJA",
               "JJJJJ"],
              ([".L.L.", ".L..."], [".L.L.", "...L."]),
              "SSSSS"),
    "medium": (["..HHH..",
                ".HHHHF.",
                "..HHH..",
                "JJJJJJJ",
                "JJNNJJA",
                ".JNNJJ.",
                ".PPPPP."],
               ([".PP.PP.", ".L..PP.", ".....L."], [".PP.PP.", ".PP..L.", ".L....."]),
               ".SSSSS."),
    "large": (["...HHH...",
               "..HHHHH..",
               "..HHHHFF.",
               "...HHH...",
               ".JJJJJJJ.",
               "JJJNNNJJJ",
               "JJJNNNJJA",
               ".JJJJJJA.",
               "..PPPPP.."],
              (["..PP.PP..", "..PP.PP..", "..L..PP..", ".......L."],
               ["..PP.PP..", "..PP.PP..", "..PP..L..", "..L......"]),
              ".SSSSSSS."),
}


def sprite(draw, x, y, body, phase, facing, kind="small"):
    """A player standing at feet (x, y): helmet, jersey, two-frame legs, shadow."""
    x, y = int(round(x)), int(round(y))
    top, legs, shadow = SPRITES[kind]
    rows = top + legs[phase] + [shadow]
    ink = {"H": shade(body, 0.6), "F": INK, "J": body, "A": shade(body, 0.7), "N": shade(body, 1.25),
           "P": shade(body, 0.45), "L": INK, "S": shade(TURF_B, 0.55)}
    half = len(shadow) // 2
    for r, row in enumerate(rows):
        for c, ch in enumerate(row if facing > 0 else row[::-1]):
            if ch != ".":
                draw.point((x - half + c, y - len(rows) + 1 + r), fill=ink[ch])


BAR_H = 16
E_TURF, E_TURF2, E_APRON, E_SHADOW = (0, 152, 60), (0, 136, 52), (0, 104, 44), (0, 84, 36)
E_WHITE, E_BLACK, E_GOLD, E_RED = (252, 252, 252), (0, 0, 0), (252, 216, 0), (216, 40, 0)
SKIN = (252, 188, 148)
# Uniforms as filmed: the offense in black, the defense in white with red helmets.
KITS = {"O": {"J": (56, 56, 84), "H": (24, 24, 40), "P": (88, 88, 120), "N": E_WHITE, "M": (188, 188, 188)},
        "D": {"J": E_WHITE, "H": E_RED, "P": (220, 220, 228), "N": E_RED, "M": E_WHITE}}
END_ZONES = {-10: (E_RED, (168, 16, 0)), 100: ((56, 56, 84), (36, 36, 60))}
CROWD_BG = (20, 16, 52)
SHIRTS = [E_WHITE, E_RED, (56, 56, 84), E_GOLD, (0, 120, 248), (188, 188, 188), (248, 120, 88)]
HEADS = [SKIN, (200, 132, 88), (136, 84, 48), SKIN, (252, 216, 168)]
# Side-on runner facing right. O outline, H helmet, M facemask, J jersey, N number, K hand, P pants, C sock.
SIDE = (["...OOOO...",
         "..OHHHHO..",
         "..OHHHMMO.",
         "..OHHHMO..",
         ".OJJJJJO..",
         "OJJNNJJKO.",
         ".OJJJJJO..",
         "..OPPPPO..",
         "..OPPPPO.."],
        ([".OPPOOPPO.", ".OCO..OCO.", ".OO....OO."], ["..OPPPPO..", "...OCCO...", "...OOOO..."]))


def side_sprite(dr, x, y, kit, phase, facing):
    rows = SIDE[0] + SIDE[1][phase]
    ink = {**kit, "O": E_BLACK, "K": SKIN, "C": E_WHITE}
    dr.rectangle([x - 4, y, x + 3, y + 1], fill=E_SHADOW)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row if facing > 0 else row[::-1]):
            if ch != ".":
                dr.point((x - 5 + c, y - len(rows) + 1 + r), fill=ink[ch])


def render_8bit(k, d: Data, cam, handoff, td_k, dist_walk, st: Style):
    """Console-era look: side-on runners in the filmed uniform colors, a crowd, a status bar."""
    fw = d.field.width
    LW, LH, sx, sy = st.lw, st.lh, st.ppy, st.ppy_y
    img = Image.new("RGB", (LW, LH), E_APRON)
    dr = ImageDraw.Draw(img)
    dr.fontmode = "1"
    cx, cy = cam

    def P(X, Y):
        return round((X - cx) * sx + LW / 2), round((cy - Y) * sy + (LH - BAR_H) / 2)

    party = td_k is not None and k >= td_k
    clock = k - td_k if party else 0
    # crowd behind the far sideline, in 2 px cells fixed to the ground so it scrolls with the field
    wall = P(0, fw + 3)[1]
    if wall > 0:
        dr.rectangle([0, 0, LW, wall - 1], fill=CROWD_BG)
    ox = round(cx * sx)
    for v in range(wall - 2, -3, -2):
        wy = (wall - v) // 2
        for u in range(-(ox % 2), LW, 2):
            wx = (u + ox) // 2
            h = (wx * 73856093 ^ ((wy + 1) // 2) * 19349663) & 0xFFFF
            if h % 7 == 0:
                continue  # empty seat
            col = SHIRTS[h % len(SHIRTS)] if wy % 2 else HEADS[h % len(HEADS)]
            up = 1 if party and (h + clock // 4) % 3 == 0 else 0
            dr.rectangle([u, v - up, u + 1, v + 1 - up], fill=col)
    dr.rectangle([0, wall, LW, wall + 1], fill=(188, 188, 188))
    # turf, end zones, lines
    for x5 in range(0, 100, 5):
        a, b = P(x5, fw), P(x5 + 5, 0)
        dr.rectangle([a[0], a[1], b[0] - 1, b[1]], fill=E_TURF if (x5 // 5) % 2 == 0 else E_TURF2)
    for x0, cols in END_ZONES.items():
        a, b = P(x0, fw), P(x0 + 10, 0)
        for u in range(a[0], b[0], 4):
            for v in range(a[1], b[1], 4):
                dr.rectangle([u, v, min(u + 3, b[0] - 1), min(v + 3, b[1])],
                             fill=cols[((u - a[0]) // 4 + (v - a[1]) // 4) % 2])
    for x in range(0, 101, 5):
        a, b = P(x, fw), P(x, 0)
        dr.line([a, b], fill=E_WHITE, width=2 if x in (0, 100) else 1)
    a, b = P(-10, fw), P(110, 0)
    dr.rectangle([a[0], a[1] - 1, b[0], a[1]], fill=E_WHITE)
    dr.rectangle([a[0], b[1], b[0], b[1] + 1], fill=E_WHITE)
    dr.rectangle([a[0] - 1, a[1] - 1, a[0], b[1] + 1], fill=E_WHITE)
    dr.rectangle([b[0], a[1] - 1, b[0] + 1, b[1] + 1], fill=E_WHITE)
    for x in range(1, 100):
        for hy in d.field.hash_y:
            u, v = P(x, hy)
            dr.line([(u, v - 1), (u, v)], fill=E_WHITE)
    f12 = pixel_font(13)
    for x in range(10, 100, 10):
        for y in (9, fw - 9):
            u, v = P(x, y)
            dr.text((u + 1, v), str(x if x <= 50 else 100 - x), font=f12, fill=E_WHITE, anchor="mm")
    # players, far side first so nearer ones overlap them
    lw = d.named[LOCKWOOD]
    kk = min(k, d.lock_last)
    carrier = d.named[PAYNE] if k < handoff else lw
    for p in sorted(d.players, key=lambda p: -p["xy"][k][1]):
        j = min(k, d.lock_last) if p is lw else k
        u, v = P(*p["xy"][j])
        if not (-10 < u < LW + 10 and -4 < v < LH + 14):
            continue
        vx = p["xy"][min(k + 3, len(d.frames) - 1)][0] - p["xy"][max(k - 3, 0)][0]
        facing = -1 if vx < 0 else 1
        side_sprite(dr, u, v, KITS[p["team"]], int(dist_walk[id(p)][k] / 0.9) % 2, facing)
        if p is carrier and k >= d.ks:
            dr.rectangle([u + 4 * facing - 1, v - 7, u + 4 * facing + 1, v - 6], fill=(172, 80, 16))
            dr.point((u + 4 * facing, v - 7), fill=E_WHITE)
    u, v = P(*lw["xy"][kk])  # arrow over the runner the reel follows, on top of everyone
    for i in range(4):
        dr.line([(u - 4 + i, v - 18 + i), (u + 3 - i, v - 18 + i)], fill=E_BLACK)
    for i in range(3):
        dr.line([(u - 3 + i, v - 18 + i), (u + 2 - i, v - 18 + i)], fill=E_GOLD if (k // 6) % 2 else E_WHITE)
    # status bar
    top = LH - BAR_H
    dr.rectangle([0, top, LW, LH], fill=E_BLACK)
    dr.line([(0, top), (LW, top)], fill=E_WHITE)
    f8 = pixel_font(10)
    t_app = 3 + (int(d.frames[k]) - 488) / FPS
    dr.text((4, top + 3), f"PLAY 92 0:{t_app:04.1f}", font=f8, fill=E_WHITE)
    dr.text((98, top + 3), "LOCKWOOD", font=f8, fill=E_GOLD)
    mph = lw["mph"][kk]
    for i in range(10):  # speed meter, full at 24 mph
        on = i < round(mph / 24 * 10)
        dr.rectangle([150 + i * 4, top + 5, 152 + i * 4, top + 11],
                     fill=(E_GOLD if i < 7 else E_RED) if on else (60, 60, 60))
    dr.text((LW - 3, top + 3), f"{mph:4.1f}MPH", font=f8, fill=E_WHITE, anchor="ra")
    if party and clock // 8 % 2 == 0:
        f16 = pixel_font(24)
        for dx, dy, col in ((2, 2, E_BLACK), (1, 1, E_RED), (0, 0, E_GOLD)):
            dr.text((LW / 2 + dx, top / 2 + dy), "TOUCHDOWN!", font=f16, fill=col, anchor="mm")
    big = img.resize((LW * st.scale, LH * st.scale), Image.NEAREST)
    return cv2.cvtColor(np.array(big), cv2.COLOR_RGB2BGR)


def render_frame(k, d: Data, cam, handoff, td_k, dist_walk, st: Style = STYLES["wide"]):
    if st.look == "8bit":
        return render_8bit(k, d, cam, handoff, td_k, dist_walk, st)
    fw = d.field.width
    LW, LH, PPY = st.lw, st.lh, st.ppy
    img = Image.new("RGB", (LW, LH), APRON)
    dr = ImageDraw.Draw(img)
    dr.fontmode = "1"  # no anti-aliasing: text stays on the pixel grid
    cx, cy = cam

    def P(X, Y):
        return round((X - cx) * PPY + LW / 2), round((cy - Y) * PPY + LH / 2 + HUD_H / 2)

    # turf stripes, end zone, lines
    for x5 in range(-10, 110, 5):
        a, b = P(x5, fw), P(x5 + 5, 0)
        dr.rectangle([a[0], a[1], b[0], b[1]], fill=TURF_A if (x5 // 5) % 2 == 0 else TURF_B)
    a, b = P(-10, fw), P(0, 0)
    dr.rectangle([a[0], a[1], b[0], b[1]], fill=END_ZONE)
    fs = round(9 * PPY / 5)
    f6 = pixel_font(fs)
    mid = P(-5, fw / 2)
    for i, ch in enumerate("BVSD"):
        dr.text((mid[0], mid[1] + (i - 1.5) * (fs + 2)), ch, font=f6, fill=shade(END_ZONE, 1.35), anchor="mm")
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
            dr.text((u, v), n, font=f6, fill=PAINT, anchor="mm")
    lw = d.named[LOCKWOOD]
    kk = min(k, d.lock_last)
    if st.scrimmage:
        u = P(d.scrimmage, 0)[0]
        for v in range(P(0, fw)[1], P(0, 0)[1], 4):
            dr.line([(u, v), (u, v + 1)], fill=STAR)
    if st.trail:  # one dot per yard the runner has covered since the snap, colored by his speed then
        mark = -1
        for j in range(d.ks, kk + 1):
            if int(dist_walk[id(lw)][j] - dist_walk[id(lw)][d.ks]) > mark:
                mark = int(dist_walk[id(lw)][j] - dist_walk[id(lw)][d.ks])
                dr.point(P(*lw["xy"][j]), fill=rgb_of(magma(0.3 + 0.67 * min(1.0, lw["mph"][j] / 24))))
    # players, sorted by screen y so nearer ones overlap farther ones
    order = sorted(d.players, key=lambda p: -p["xy"][k][1])
    for p in order:
        X, Y = p["xy"][k]
        u, v = P(X, Y)
        if not (-10 < u < LW + 10 and -10 < v < LH + 16):
            continue
        body = STAR if p["name"] == LOCKWOOD else QB if p["name"] == PAYNE else OFF if p["team"] == "O" else DEF
        vx = p["xy"][min(k + 3, len(d.frames) - 1)][0] - p["xy"][max(k - 3, 0)][0]
        phase = int(dist_walk[id(p)][k] / 0.6) % 2  # leg frame flips every 0.6 yd travelled
        sprite(dr, u, v, body, phase, -1 if vx < 0 else 1, st.sprite)
    # ball: with the quarterback until the handoff, then with the runner
    carrier = d.named[PAYNE] if k < handoff else d.named[LOCKWOOD]
    if k >= d.ks:
        X, Y = carrier["xy"][min(k, d.lock_last)]
        u, v = P(X, Y)
        h = len(SPRITES[st.sprite][2]) // 2
        dr.rectangle([u + h, v - 2 * h - 1, u + h + max(1, h // 2), v - 2 * h + h // 2 - 1], fill=(139, 84, 40))
    # HUD
    dr.rectangle([0, 0, LW, HUD_H - 1], fill=INK)
    f8 = pixel_font(10)
    t_app = 3 + (int(d.frames[k]) - 488) / FPS
    dr.text((4, 1), f"PLAY 92   0:{t_app:04.1f}", font=f8, fill=PAINT)
    dr.text((LW - 4, 1), f"LOCKWOOD {lw['mph'][kk]:4.1f} MPH", font=f8, fill=STAR, anchor="ra")
    if td_k is not None and k >= td_k and (k - td_k) // 8 % 2 == 0:
        f16 = pixel_font(22)
        dr.text((LW / 2 + 1, LH / 2 + 1), "TOUCHDOWN!", font=f16, fill=INK, anchor="mm")
        dr.text((LW / 2, LH / 2), "TOUCHDOWN!", font=f16, fill=STAR, anchor="mm")
    big = img.resize((LW * st.scale, LH * st.scale), Image.NEAREST)
    return cv2.cvtColor(np.array(big), cv2.COLOR_RGB2BGR)


def camera_path(d: Data, st: Style):
    n = len(d.frames)
    lw = d.named[LOCKWOOD]
    target = np.array([lw["xy"][min(k, d.lock_last)] for k in range(n)], float)
    ppy_y = st.ppy_y or st.ppy
    bar, above = (BAR_H, 8) if st.look == "8bit" else (HUD_H, 2)  # 8 yards above the far sideline holds the crowd
    half_w, half_h = st.lw / 2 / st.ppy, (st.lh - bar) / 2 / ppy_y
    if st.camera == "action":
        # look where he is headed (0.5 s ahead) and lean toward the players chasing him
        for k in range(n):
            a, b = max(0, k - 8), min(d.lock_last, k + 8)
            lead = (lw["xy"][b] - lw["xy"][a]) / max(1, b - a) * 15 if b > a else 0
            near = sorted(d.players, key=lambda p: np.linalg.norm(p["xy"][k] - target[k]))[:7]
            target[k] = 0.7 * (target[k] + lead) + 0.3 * np.mean([p["xy"][k] for p in near], axis=0)
    cams = np.zeros_like(target)
    cams[0] = target[0]
    for k in range(1, n):
        cams[k] = cams[k - 1] + 0.12 * (target[k] - cams[k - 1])
    if st.camera == "action":  # never show more than 2 yards of apron on any side
        cams[:, 0] = np.clip(cams[:, 0], -12 + half_w, 112 - half_w)
        cams[:, 1] = np.clip(cams[:, 1], -2 + half_h, d.field.width + above - half_h)
    else:
        cams[:, 1] = np.clip(cams[:, 1], st.lh / 2 / st.ppy - 4, d.field.width - st.lh / 2 / st.ppy + 6)
    return np.round(cams * [st.ppy, ppy_y]) / [st.ppy, ppy_y]  # whole pixels, so lines and players scroll together


def setup(st: Style = STYLES["wide"]):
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
    # Line of scrimmage is not tracked: taken as halfway between the two fronts at the snap.
    front = lambda team, sign: np.median(sorted(sign * p["xy"][d.ks][0] for p in d.players if p["team"] == team)[:5])
    d.scrimmage = (front("O", 1) - front("D", -1)) / 2
    return d, camera_path(d, st), handoff, td_k, dist_walk


def main(out: Path, st: Style, k0=0):
    d, cams, handoff, td_k, dist_walk = setup(st)
    tmp = out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    n = len(d.frames)
    for i, k in enumerate(range(k0, n)):
        cv2.imwrite(str(tmp / f"{i:05d}.png"), render_frame(k, d, cams[k], handoff, td_k, dist_walk, st))
    for j in range(60):  # hold on the touchdown, still blinking
        cv2.imwrite(str(tmp / f"{n - k0 + j:05d}.png"),
                    render_frame(n - 1, d, cams[n - 1], handoff, td_k - j - 1 if td_k else None, dist_walk, st))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(out)],
                   check=True)
    print("DONE", out, "handoff frame", d.frames[handoff])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("frame", type=int, nargs="?", help="write this one frame as an image instead of the reel")
    ap.add_argument("--style", choices=STYLES, default="wide")
    ap.add_argument("--start", type=int, default=0, help="first frame index of the reel")
    a = ap.parse_args()
    if a.frame is not None:
        d, cams, handoff, td_k, dist_walk = setup(STYLES[a.style])
        cv2.imwrite(str(a.out), render_frame(a.frame, d, cams[a.frame], handoff, td_k, dist_walk, STYLES[a.style]))
    else:
        main(a.out, STYLES[a.style], a.start)
