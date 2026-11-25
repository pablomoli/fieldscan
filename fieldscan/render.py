"""Side-by-side render: the drone frame with the registered grid, a top-down field with all 22 players,
live stats for the two named players, then a coach's-board diagram of the play.

Colors follow ytk's house figure style: near-black ground, black panels, and saturated magma
(scripts/plot_assets.py in ytk) for teams and speed.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .field import Field
from .register import UI_BANDS, Camera

W, H = 1920, 1080
FPS = 30
SNAP = "0672"  # median player speed jumps here; an estimate, not read off the ball
MPH = 3600 / 1760  # yards per second -> miles per hour
LOCKWOOD, PAYNE = "A Lockwood", "Payne"


def saturated_magma():
    """matplotlib magma with saturation x1.35 and value x1.06, as ytk's saturated_magma()."""
    base = plt.get_cmap("magma")(np.linspace(0, 1, 256))
    hsv = mcolors.rgb_to_hsv(base[:, :3])
    hsv[:, 1] = np.clip(hsv[:, 1] * 1.35, 0, 1)
    hsv[:, 2] = np.clip(hsv[:, 2] * 1.06, 0, 1)
    return (mcolors.hsv_to_rgb(hsv) * 255).round().astype(np.uint8)


LUT = saturated_magma()  # RGB


def magma(t):
    r, g, b = LUT[int(np.clip(t, 0, 1) * 255)]
    return int(b), int(g), int(r)  # BGR


def hexbgr(h):
    r, g, b = mcolors.to_rgb(h)
    return int(b * 255), int(g * 255), int(r * 255)


BG = hexbgr("#08080a")
PANEL = hexbgr("#000000")
FRAME = hexbgr("#2e2e36")
TEXT = hexbgr("#eceae7")
MUTED = hexbgr("#9a968f")
LINE = hexbgr("#eceae7")
OFFENSE = magma(0.80)
DEFENSE = magma(0.45)
NAMED = {LOCKWOOD: magma(0.97), PAYNE: magma(0.90)}
SPEED_MAX = 24.0  # mph at the top of the trail ramp

SF = "/System/Library/Fonts/SFNS.ttf"
_fonts = {}


def font(size, weight="Regular"):
    key = (size, weight)
    if key not in _fonts:
        f = ImageFont.truetype(SF, size)
        f.set_variation_by_name(weight)
        _fonts[key] = f
    return _fonts[key]


def rgb(bgr):
    return tuple(int(c) for c in bgr[::-1])


class Texts:
    """Text is queued during drawing and painted with PIL at the end of the frame."""

    def __init__(self):
        self.items = []

    def add(self, xy, s, size, color, weight="Regular", anchor="la", alpha=255):
        self.items.append((xy, s, size, color, weight, anchor, alpha))

    def paint(self, canvas):
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for xy, s, size, color, weight, anchor, alpha in self.items:
            d.text(xy, s, font=font(size, weight), fill=rgb(color) + (int(alpha),), anchor=anchor)
        img = Image.alpha_composite(img, layer).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def blend(canvas, draw_fn, alpha):
    layer = canvas.copy()
    draw_fn(layer)
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, canvas)


S4 = 16  # fixed-point scale for anti-aliased drawing (shift 4)


class TopDown:
    """Field with X (yards, BVSD goal line = 0) running up the screen as in the drone view,
    or across the screen for the board."""

    def __init__(self, field, x0, y0, height, xmin=-10.0, xmax=72.0, horizontal=False):
        self.field = field
        self.horizontal = horizontal
        self.xmin, self.xmax = xmin, xmax
        fw = field.width
        self.s = height / (fw if horizontal else (xmax - xmin))
        self.x0, self.y0 = x0, y0
        self.w = (xmax - xmin) * self.s if horizontal else fw * self.s
        self.h = fw * self.s if horizontal else height

    def px(self, X, Y):
        if self.horizontal:
            return self.x0 + (X - self.xmin) * self.s, self.y0 + (self.field.width - Y) * self.s
        return self.x0 + Y * self.s, self.y0 + (X - self.xmin) * self.s

    def pt(self, X, Y):
        u, v = self.px(X, Y)
        return int(round(u * S4)), int(round(v * S4))

    def line(self, img, a, b, color, th=1):
        cv2.line(img, self.pt(*a), self.pt(*b), color, th, cv2.LINE_AA, 4)

    def rect(self):
        return int(self.x0), int(self.y0), int(self.x0 + self.w), int(self.y0 + self.h)

    def draw_field(self, img, texts, td_flash=0.0):
        fw = self.field.width
        x0, y0, x1, y1 = self.rect()
        cv2.rectangle(img, (x0, y0), (x1, y1), PANEL, -1)
        a, b = self.px(-10, 0), self.px(0, fw)
        tint = tuple(int(p + (c - p) * (0.12 + 0.35 * td_flash)) for p, c in zip(PANEL, magma(0.6)))
        cv2.rectangle(img, (int(min(a[0], b[0])), int(min(a[1], b[1]))), (int(max(a[0], b[0])), int(max(a[1], b[1]))),
                      tint, -1)

        def lines(layer):
            for x in range(0, 101, 5):
                if self.xmin <= x <= self.xmax:
                    self.line(layer, (x, 0), (x, fw), LINE, 2 if x % 10 == 0 else 1)
            for y in (0, fw):
                self.line(layer, (max(self.xmin, -10), y), (self.xmax, y), LINE, 2)
            self.line(layer, (-10, 0), (-10, fw), LINE, 2)
            for x in range(1, 100):
                if x % 5 and self.xmin <= x <= self.xmax:
                    for hy in self.field.hash_y:
                        self.line(layer, (x, hy - 0.5), (x, hy + 0.5), LINE, 1)
        blend(img, lines, 0.2)
        cv2.rectangle(img, (x0, y0), (x1, y1), FRAME, 1)
        for x in range(10, 100, 10):
            if self.xmin + 2 <= x <= self.xmax - 1:
                n = str(x if x <= 50 else 100 - x)
                for y in (6.0, fw - 6.0):
                    u, v = self.px(x, y)
                    texts.add((u, v), n, int(self.s * 1.6), MUTED, "Semibold", "mm", 110)

    def footprint(self, img, poly):
        pts = np.array([self.pt(x, y) for x, y in poly], np.int32)
        blend(img, lambda l: cv2.fillPoly(l, [pts], TEXT, cv2.LINE_AA, 4), 0.045)
        blend(img, lambda l: cv2.polylines(l, [pts], True, TEXT, 1, cv2.LINE_AA, 4), 0.3)


class Data:
    def __init__(self):
        self.field = Field.fitted()
        self.cam_json = json.loads(Path("data/camera.json").read_text())
        c = self.cam_json
        self.cam = Camera(c["w"], c["h"], c["f"])
        R = json.loads(Path("data/roster.json").read_text())
        self.frames = R["frames"]
        self.players = []
        for p in R["players"]:
            if p["team"] == "R":
                continue  # officials are tracked so they cannot take a player's detections, not drawn
            self.players.append({**p, "xy": np.array(p["xy"]), "seen": np.array(p["seen"], bool)})
        self.ks = self.frames.index(SNAP)
        self.named = {p["name"]: p for p in self.players if p["name"]}
        n = len(self.frames)
        for p in self.players:
            xy = p["xy"]
            sp = np.full(n, np.nan)
            for j in range(n):
                lo, hi = max(0, j - 15), min(n - 1, j + 15)  # centered 1 s window
                sp[j] = np.linalg.norm(xy[hi] - xy[lo]) / ((hi - lo) / FPS) * MPH
            p["mph"] = sp
            dist = np.zeros(n)
            for j in range(self.ks + 5, n, 5):
                dist[j:] += np.linalg.norm(xy[j] - xy[j - 5])
            p["dist"] = dist
        # Lockwood's stats end where the app's outline of him ends.
        self.lock_last = int(np.nonzero(self.named[LOCKWOOD]["seen"])[0][-1])
        y0, y1 = UI_BANDS[0][1], UI_BANDS[1][0]
        corners = np.array([[[0, y0]], [[c["w"], y0]], [[c["w"], y1]], [[0, y1]]], np.float64)
        self.footprints = [cv2.perspectiveTransform(corners, np.linalg.inv(self.H(fr))).reshape(-1, 2)
                           for fr in self.frames]

    def H(self, fr):
        return self.cam.H(np.array(self.cam_json["poses"][fr]))


def draw_player(td, img, xy, color, seen, r=5.5):
    c = td.pt(*xy)
    if seen:
        cv2.circle(img, c, int(r * S4), color, -1, cv2.LINE_AA, 4)
    else:  # out of the drone's view: last known position, drawn as an outline
        blend(img, lambda l: cv2.circle(l, c, int(r * S4), color, 2, cv2.LINE_AA, 4), 0.55)


def speed_trail(td, img, xy, mph, k0, k1, th=3, fade=True):
    for j in range(k0 + 1, k1 + 1):
        a = (j - k0) / max(1, k1 - k0) if fade else 1.0
        col = magma(0.3 + 0.67 * min(1.0, mph[j] / SPEED_MAX))
        col = tuple(int(BG[i] + (col[i] - BG[i]) * (0.25 + 0.75 * a)) for i in range(3))
        cv2.line(img, td.pt(*xy[j - 1]), td.pt(*xy[j]), col, th, cv2.LINE_AA, 4)


def main_frame(k, d: Data):
    fr = d.frames[k]
    img = np.full((H, W, 3), BG, np.uint8)
    texts = Texts()
    fld = d.field

    texts.add((64, 58), "PLAY 92", 30, TEXT, "Bold")
    texts.add((196, 58), "JET SWEEP  ·  EVERY DRONE FRAME RESECTED OFF THE FIELD PAINT", 19, MUTED, "Medium")
    t_app = 3 + (int(fr) - 488) / FPS  # app clock reads 0:03 from frame 488; it flips every 30 frames
    texts.add((1216, 58), f"0:{t_app:05.2f}", 22, MUTED, "Medium", "ra")

    # Drone frame with the registered grid
    vx, vy, vw, vh = 64, 104, 1152, 648
    frame = cv2.imread(f"data/frames/{fr}.png")
    sx, sy = vw / frame.shape[1], vh / frame.shape[0]
    big = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_CUBIC)
    Hm = np.diag([sx, sy, 1.0]) @ d.H(fr)
    grid = big.copy()
    for pl in fld.polylines():
        p = cv2.perspectiveTransform(pl.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
        if np.isfinite(p).all() and np.abs(p).max() < 1e5:
            cv2.polylines(grid, [np.round(p * S4).astype(np.int32)], False, magma(0.97), 1, cv2.LINE_AA, 4)
    cv2.addWeighted(grid, 0.6, big, 0.4, 0, big)
    for name in (LOCKWOOD, PAYNE):
        p = d.named[name]
        if name == LOCKWOOD and k > d.lock_last:
            continue
        u, w_ = cv2.perspectiveTransform(p["xy"][k].reshape(1, 1, 2), Hm)[0, 0]
        if 0 <= u < vw and 0 <= w_ < vh:
            cv2.ellipse(big, (int(u * S4), int(w_ * S4)), (15 * S4, 6 * S4), 0, 0, 360, NAMED[name], 2, cv2.LINE_AA, 4)
    img[vy:vy + vh, vx:vx + vw] = big
    cv2.rectangle(img, (vx - 1, vy - 1), (vx + vw, vy + vh), FRAME, 1)
    texts.add((vx + 16, vy + vh - 16), "FIELD MODEL PROJECTED THROUGH THE SOLVED CAMERA", 14, magma(0.97), "Semibold",
              "ls", 230)

    # Top-down field
    td = TopDown(fld, 1300, 104, 900)
    lx = d.named[LOCKWOOD]["xy"][:, 0]
    crossed = next((j for j in range(len(lx)) if lx[j] <= 0 and j <= d.lock_last + 1), None)
    flash = 0.0
    if crossed is not None and k >= crossed:
        flash = max(0.0, 1 - (k - crossed) / 45) * 0.8 + 0.2
    td.draw_field(img, texts, flash)
    saved = img.copy()
    td.footprint(img, d.footprints[k])
    for p in d.players:
        if p["name"]:
            continue
        draw_player(td, img, p["xy"][k], OFFENSE if p["team"] == "O" else DEFENSE, p["seen"][k])
    for name in (PAYNE, LOCKWOOD):
        p = d.named[name]
        last = min(k, d.lock_last) if name == LOCKWOOD else k
        speed_trail(td, img, p["xy"], p["mph"], max(0, last - 240), last)
        c = td.pt(*p["xy"][last])
        cv2.circle(img, c, int(7 * S4), NAMED[name], -1, cv2.LINE_AA, 4)
        cv2.circle(img, c, int(11 * S4), NAMED[name], 2, cv2.LINE_AA, 4)
        u, w_ = td.px(*p["xy"][last])
        right = u > td.x0 + td.w - 120
        texts.add((u - 18 if right else u + 18, w_ + 1), name.upper(), 15, NAMED[name], "Bold", "rm" if right else "lm")
    x0, y0, x1, y1 = td.rect()
    keep = np.zeros(img.shape[:2], bool)
    keep[:, 1217:] = True
    keep[y0:y1 + 1, x0:x1 + 1] = False
    img[keep] = saved[keep]
    if flash > 0.2:
        u, w_ = td.px(-5, fld.width / 2)
        texts.add((u, w_), "TOUCHDOWN", 34, TEXT, "Heavy", "mm", int(255 * min(1, flash + 0.3)))
    lgx = td.x0
    for label, col, filled in (("OFFENSE", OFFENSE, True), ("DEFENSE", DEFENSE, True), ("OUT OF VIEW", MUTED, False)):
        cv2.circle(img, (int((lgx + 6) * S4), int(1030 * S4)), 5 * S4, col, -1 if filled else 2, cv2.LINE_AA, 4)
        texts.add((lgx + 18, 1030), label, 13, MUTED, "Semibold", "lm")
        lgx += 120
    texts.add((td.x0 + td.w, 1030), "TRAIL COLOR = SPEED", 13, MUTED, "Semibold", "rm")

    # Stat cards
    cx = vx
    for name in (LOCKWOOD, PAYNE):
        p = d.named[name]
        kk = min(k, d.lock_last) if name == LOCKWOOD else k
        mph = p["mph"][kk]
        top = np.max(p["mph"][d.ks:kk + 1]) if kk >= d.ks else np.nan
        dist = p["dist"][kk]
        cv2.rectangle(img, (cx, 784), (cx + 560, 1016), PANEL, -1)
        cv2.rectangle(img, (cx, 784), (cx + 560, 1016), FRAME, 1)
        cv2.rectangle(img, (cx, 784), (cx + 5, 1016), NAMED[name], -1)
        texts.add((cx + 32, 826), name.upper(), 24, NAMED[name], "Bold", "ls")
        src = "POSITION FROM HIS APP'S OUTLINE" if name == LOCKWOOD else "POSITION FROM OUR DETECTOR"
        texts.add((cx + 528, 826), src, 12, MUTED, "Medium", "rs")
        texts.add((cx + 32, 950), f"{mph:4.1f}", 104, TEXT, "Bold", "ls")
        texts.add((cx + 32, 985), "MPH NOW", 13, MUTED, "Semibold", "ls")
        texts.add((cx + 300, 900), "--" if np.isnan(top) else f"{top:.1f}", 44, TEXT, "Semibold", "ls")
        texts.add((cx + 300, 924), "TOP MPH SINCE SNAP", 13, MUTED, "Semibold", "ls")
        texts.add((cx + 300, 980), f"{dist:.0f}", 44, TEXT, "Semibold", "ls")
        texts.add((cx + 300, 1004), "YARDS SINCE SNAP", 13, MUTED, "Semibold", "ls")
        bx0, bx1, by = cx + 32, cx + 260, 1000
        frac = min(1.0, mph / SPEED_MAX)
        for i in range(bx0, bx1):
            t = (i - bx0) / (bx1 - bx0)
            cv2.line(img, (i, by), (i, by + 4), magma(0.3 + 0.67 * t) if t <= frac else FRAME, 1)
        cx += 592
    return texts.paint(img)


def board_frame(p, d: Data):
    """Coach's board: Xs and Os at the snap, routes drawing themselves. p runs 0..1."""
    img = np.full((H, W, 3), BG, np.uint8)
    texts = Texts()
    td = TopDown(d.field, 0, 170, 800, xmin=-10, xmax=72, horizontal=True)
    td.x0 = (W - td.w) / 2
    td.draw_field(img, texts)
    ks = d.ks
    end = len(d.frames) - 1
    reveal = ks + int((end - ks) * min(1.0, p * 1.25))
    texts.add((td.x0, 104), "PLAY 92, DRAWN FROM THE DRONE", 34, TEXT, "Bold", "ls")
    texts.add((td.x0, 138), "All 22 at the snap: offense O, defense X. Routes from the tracked positions, colored by speed.",
              18, MUTED, "Medium", "ls")
    for pl in d.players:
        xy = pl["xy"]
        color = NAMED.get(pl["name"], OFFENSE if pl["team"] == "O" else DEFENSE)
        stop = min(reveal, d.lock_last) if pl["name"] == LOCKWOOD else reveal
        if pl["name"]:
            speed_trail(td, img, xy, pl["mph"], ks, stop, th=4, fade=False)
            u, w_ = td.px(*xy[stop])
            texts.add((u + 10, w_ + (26 if pl["name"] == PAYNE else -26)), pl["name"].upper(), 16, color, "Bold", "lm")
        elif pl["team"] == "O":
            route_end = min(stop, ks + 75)
            if route_end > ks + 1:
                pts = np.array([td.pt(*q) for q in xy[ks:route_end + 1]], np.int32)
                blend(img, lambda l: cv2.polylines(l, [pts], False, color, 2, cv2.LINE_AA, 4), 0.55)
        u, v = td.px(*xy[ks])
        if pl["team"] == "O":
            cv2.circle(img, (int(u * S4), int(v * S4)), 9 * S4, color, 3, cv2.LINE_AA, 4)
        else:
            for sgn in (-1, 1):
                cv2.line(img, (int((u - 8) * S4), int((v - 8 * sgn) * S4)), (int((u + 8) * S4), int((v + 8 * sgn) * S4)),
                         color, 3, cv2.LINE_AA, 4)
    return texts.paint(img)


def main(out: Path):
    d = Data()
    tmp = out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    n = len(d.frames)
    i = 0
    for k in range(n):
        cv2.imwrite(str(tmp / f"{i:05d}.png"), main_frame(k, d))
        i += 1
        if k % 50 == 0:
            print(f"main {k}/{n}", flush=True)
    last = cv2.imread(str(tmp / f"{i - 1:05d}.png"))
    for _ in range(45):
        cv2.imwrite(str(tmp / f"{i:05d}.png"), last)
        i += 1
    board = 150
    for j in range(board):
        fr = board_frame(j / (board - 1), d)
        if j < 12:
            fr = cv2.addWeighted(fr, j / 12, last, 1 - j / 12, 0)
        cv2.imwrite(str(tmp / f"{i:05d}.png"), fr)
        i += 1
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)],
                   check=True)
    print("DONE", out)


if __name__ == "__main__":
    if len(sys.argv) > 2:  # preview: render.py out.png <frame index> [board progress]
        d = Data()
        img = board_frame(float(sys.argv[3]), d) if len(sys.argv) > 3 else main_frame(int(sys.argv[2]), d)
        cv2.imwrite(sys.argv[1], img)
    else:
        main(Path(sys.argv[1]))
