"""Coach-facing extras from the same tracks: a printable playbook diagram, recruiting cards for the
two named players, a defensive pursuit card, an outline-vs-player comparison, and a timing card.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .broadcast import GAIN_X, LOS_X
from .cards import separation
from .render import (BG, DEFENSE, FPS, FRAME, LOCKWOOD, MPH, MUTED, NAMED, OFFENSE, PANEL, PAYNE, S4, TEXT, Data,
                     Texts, TopDown, hexbgr, magma, speed_trail)

CALL = Path("data/call")
PAPER = hexbgr("#fafaf7")
INK = hexbgr("#16161a")
INK_SOFT = hexbgr("#8a8a90")


def arrow_head(img, a, b, color, size, th):
    """Arrowhead at b pointing along a->b (pixel coordinates)."""
    d = np.array(b, float) - np.array(a, float)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    d /= n
    left = np.array(b) - size * (d * np.cos(0.5) + np.array([-d[1], d[0]]) * np.sin(0.5))
    right = np.array(b) - size * (d * np.cos(0.5) - np.array([-d[1], d[0]]) * np.sin(0.5))
    pts = np.round(np.array([b, left, right]) * S4).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA, 4)


# ---------------------------------------------------------------- 1. playbook export

def playbook(d: Data, out_png: Path, out_pdf: Path):
    """Letter landscape at 300 dpi, ink on paper."""
    Wp, Hp = 3300, 2550
    img = np.full((Hp, Wp, 3), PAPER, np.uint8)
    t = Texts()
    fw = d.field.width
    td = TopDown(d.field, 0, 520, 1700, xmin=-10, xmax=66, horizontal=True)
    td.x0 = (Wp - td.w) / 2
    x0, y0, x1, y1 = td.rect()
    cv2.rectangle(img, (x0, y0), (x1, y1), INK, 4)
    a, b = td.px(-10, 0), td.px(0, fw)
    cv2.rectangle(img, (int(a[0]), int(b[1])), (int(b[0]), int(a[1])), hexbgr("#ececE6"), -1)
    for x in range(0, 67, 5):
        td.line(img, (x, 0), (x, fw), INK_SOFT, 3 if x % 10 == 0 else 1)
    for x in range(1, 66):
        if x % 5:
            for hy in d.field.hash_y:
                td.line(img, (x, hy - 0.4), (x, hy + 0.4), INK_SOFT, 2)
    for x in range(10, 66, 10):
        u, v = td.px(x, fw - 4)
        t.add((u, v), str(x if x <= 50 else 100 - x), 54, INK_SOFT, "Semibold", "mm")
    u, v = td.px(-5, fw / 2)
    t.add((u, v), "BVSD", 70, INK_SOFT, "Bold", "mm")
    for X, col, label in ((LOS_X, magma(0.5), "LINE OF SCRIMMAGE"), (GAIN_X, magma(0.72), "LINE TO GAIN")):
        a, b = td.px(X, 0), td.px(X, fw)
        cv2.line(img, (int(a[0] * S4), int(a[1] * S4)), (int(b[0] * S4), int(b[1] * S4)), col, 10, cv2.LINE_AA, 4)
        t.add((b[0], b[1] - 22), label, 30, col, "Bold", "md")
    ks = d.ks
    for p in d.players:
        xy = p["xy"]
        pt = lambda q: (td.px(*q)[0], td.px(*q)[1])
        if p["team"] == "O":
            end = d.lock_last if p["name"] == LOCKWOOD else (len(xy) - 1 if p["name"] == PAYNE else ks + 75)
            path = np.array([pt(q) for q in xy[ks:end + 1:2]])
            col = INK if not p["name"] else magma(0.55 if p["name"] == LOCKWOOD else 0.7)
            th = 10 if p["name"] else 5
            if len(path) > 2:
                cv2.polylines(img, [np.round(path * S4).astype(np.int32)], False, col, th, cv2.LINE_AA, 4)
                arrow_head(img, path[-3], path[-1], col, 34, th)
            u, v = pt(xy[ks])
            cv2.circle(img, (int(u * S4), int(v * S4)), 26 * S4, PAPER, -1, cv2.LINE_AA, 4)
            cv2.circle(img, (int(u * S4), int(v * S4)), 26 * S4, col, 7, cv2.LINE_AA, 4)
            if p["name"]:
                t.add((u + 44, v), p["name"].upper(), 34, col, "Bold", "lm")
        else:
            u, v = pt(xy[ks])
            for sgn in (-1, 1):
                cv2.line(img, (int((u - 22) * S4), int((v - 22 * sgn) * S4)), (int((u + 22) * S4),
                         int((v + 22 * sgn) * S4)), INK, 8, cv2.LINE_AA, 4)
    t.add((td.x0, 200), "PLAY 92", 120, INK, "Heavy", "ls")
    t.add((td.x0, 290), "Jet sweep, touchdown. Drawn from the drone footage: every player where he stood at the snap, "
                        "offensive routes from the tracked positions.", 40, INK_SOFT, "Medium", "ls")
    t.add((td.x0, 360), "O offense   X defense   colored paths: the two players his app names", 36, INK_SOFT,
          "Medium", "ls")
    t.add((td.x0, Hp - 140), "Positions measured from Instagram-quality 720p video; one offensive lineman is placed "
                             "from the formation, not detected.", 32, INK_SOFT, "Regular", "ls")
    img = t.paint(img)
    cv2.imwrite(str(out_png), img)
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(out_pdf, "PDF", resolution=300)


# ---------------------------------------------------------------- 2. recruiting cards

def fastest_split(xy, k0, k1, yards=40.0):
    """Shortest time to cover `yards` along the smoothed path between frames k0 and k1 (s), or None."""
    step = np.r_[0, np.linalg.norm(np.diff(xy[k0:k1 + 1], axis=0), axis=1)]
    cum = np.cumsum(step)
    best = None
    j = 0
    for i in range(len(cum)):
        while j < len(cum) and cum[j] - cum[i] < yards:
            j += 1
        if j == len(cum):
            break
        dt = (j - i) / FPS
        best = dt if best is None or dt < best else best
    return best


def player_card(d: Data, name: str, sep):
    Wc, Hc = 1080, 1350
    img = np.full((Hc, Wc, 3), BG, np.uint8)
    t = Texts()
    p = d.named[name]
    col = NAMED[name]
    last = d.lock_last if name == LOCKWOOD else len(p["xy"]) - 1
    ks = d.ks
    dist = p["dist"][last]
    gain = p["xy"][ks][0] - p["xy"][last][0]
    split = fastest_split(p["xy"], ks, last)
    cv2.rectangle(img, (0, 0), (Wc, 10), col, -1)
    t.add((64, 120), name.upper(), 76, col, "Heavy", "ls")
    t.add((64, 170), "PLAY 92  ·  JET SWEEP" + ("  ·  TOUCHDOWN" if name == LOCKWOOD else ""), 24, MUTED,
          "Semibold", "ls")
    stats = []
    if split:
        stats.append((f"{split:.1f}", "SECONDS, FASTEST 40 YD OF THE PLAY"))
        stats.append((f"{40 / split * MPH:.1f}", "MPH OVER THOSE 40 YD"))
    stats.append((f"{gain:.0f}", "YARDS GAINED DOWNFIELD"))
    if name == LOCKWOOD and len(sep):
        stats.append((f"{sep[-1][2]:.0f}", "YARDS OF ROOM AT THE GOAL LINE"))
    else:
        stats.append((f"{dist:.0f}", "YARDS COVERED"))
    for i, (v, lab) in enumerate(stats):
        y = 340 + i * 210
        t.add((64, y), v, 104, TEXT, "Bold", "ls")
        t.add((68, y + 40), lab, 19, MUTED, "Semibold", "ls")
    td = TopDown(d.field, 0, 250, 900, xmin=-10, xmax=66)
    td.x0 = Wc - 64 - td.w
    td.draw_field(img, t)
    speed_trail(td, img, p["xy"], p["mph"], ks, last, th=6, fade=False)
    cv2.circle(img, td.pt(*p["xy"][last]), 9 * S4, col, -1, cv2.LINE_AA, 4)
    lx = int(td.x0)
    t.add((lx, 1196), "ROUTE FROM THE SNAP, COLORED BY SPEED", 16, MUTED, "Semibold", "ls")
    for i in range(int(td.w)):
        cv2.line(img, (lx + i, 1212), (lx + i, 1224), magma(0.3 + 0.67 * i / td.w), 1)
    t.add((lx, 1250), "slow", 15, MUTED, "Medium", "ls")
    t.add((lx + td.w, 1250), "24 mph", 15, MUTED, "Medium", "rs")
    src = "his app's outline" if name == LOCKWOOD else "our player detection"
    t.add((64, Hc - 50), f"Measured from drone video. Position from {src}; Instagram-quality source.", 17, MUTED,
          "Regular", "ls")
    return t.paint(img)


# ---------------------------------------------------------------- 3. pursuit

def pursuit_card(p, d: Data):
    img = np.full((1080, 1920, 3), BG, np.uint8)
    t = Texts()
    td = TopDown(d.field, 0, 190, 780, xmin=-10, xmax=66, horizontal=True)
    td.x0 = 96
    td.draw_field(img, t)
    ks, last = d.ks, d.lock_last
    lw = d.named[LOCKWOOD]
    reveal = ks + int((last - ks) * min(1.0, p * 1.3))
    speed_trail(td, img, lw["xy"], lw["mph"], ks, reveal, th=5, fade=False)
    rows = []
    for q in d.players:
        if q["team"] != "D":
            continue
        dd = np.linalg.norm(q["xy"][ks:last + 1] - lw["xy"][ks:last + 1], axis=1)
        seen = q["seen"][ks:last + 1] & lw["seen"][ks:last + 1]
        if not seen.any():
            continue
        dd_seen = np.where(seen, dd, np.inf)
        j = int(np.argmin(dd_seen))
        rows.append((dd_seen[j], j + ks, q))
    rows.sort(key=lambda r: r[0])
    for rank, (dmin, kmin, q) in enumerate(rows):
        xy, s = q["xy"], q["seen"]
        for j in range(ks + 1, reveal + 1):
            col = DEFENSE if s[j] else FRAME
            cv2.line(img, td.pt(*xy[j - 1]), td.pt(*xy[j]), col, 2, cv2.LINE_AA, 4)
        c = td.pt(*xy[min(reveal, len(xy) - 1)])
        cv2.circle(img, c, 6 * S4, DEFENSE, -1, cv2.LINE_AA, 4)
        if reveal >= kmin:
            a, b = td.pt(*xy[kmin]), td.pt(*lw["xy"][kmin])
            cv2.line(img, a, b, magma(0.97), 1, cv2.LINE_AA, 4)
            u, v = td.px(*xy[kmin])
            t.add((u + 8, v + 16), f"{dmin:.1f}", 15, MUTED, "Semibold", "lm")
    c = td.pt(*lw["xy"][reveal])
    cv2.circle(img, c, 9 * S4, NAMED[LOCKWOOD], -1, cv2.LINE_AA, 4)
    x0, y0, x1, y1 = td.rect()
    outside = np.ones(img.shape[:2], bool)
    outside[y0:y1 + 1, x0:x1 + 1] = False
    img[outside] = BG  # coasting estimates can wander past the sidelines; the card shows the field only
    t.add((96, 100), "PURSUIT: HOW CLOSE EACH DEFENDER GOT", 34, TEXT, "Bold", "ls")
    t.add((96, 136), "Defender paths from the snap (gray where out of the drone's view). Thin lines mark each "
                     "defender's closest approach to Lockwood, in yards.", 18, MUTED, "Medium", "ls")
    bx = td.x0 + td.w + 48
    t.add((bx, 210), "CLOSEST APPROACH", 18, TEXT, "Bold", "ls")
    for i, (dmin, kmin, q) in enumerate(rows[:11]):
        yy = 252 + i * 40
        x_at = lw["xy"][kmin][0]
        t.add((bx, yy), f"{dmin:4.1f} yd", 20, TEXT if i < 3 else MUTED, "Semibold", "ls")
        t.add((bx + 110, yy), f"at the {int(round(x_at if x_at <= 50 else 100 - x_at))}", 16, MUTED, "Medium", "ls")
    t.add((96, 1030), "Both players must be in view for a distance to count; a defender who left the frame may have "
                      "been closer than shown.", 15, MUTED, "Regular", "ls")
    return t.paint(img)


# ---------------------------------------------------------------- 4. outline vs player

def outline_card(d: Data):
    P = {f["frame"]: f for f in json.loads(Path("data/players.json").read_text())["frames"]}
    picks = [("0470", PAYNE, "Payne's body stands above his outline"),
             ("0706", LOCKWOOD, "Lockwood is to the right of his outline"),
             ("0724", LOCKWOOD, "Lockwood is at the outline's right edge"),
             ("0800", LOCKWOOD, "Here the outline covers him")]
    img = np.full((1080, 1920, 3), BG, np.uint8)
    t = Texts()
    t.add((96, 100), "HIS OUTLINE AND THE PLAYER UNDER IT", 34, TEXT, "Bold", "ls")
    t.add((96, 136), "Close-ups from Play 92. In some frames the highlight sits beside the player rather than on him, "
                     "most when he changes direction.", 18, MUTED, "Medium", "ls")
    x = 96
    for fr, name, cap in picks:
        e = P[fr]["named"][name]
        x0, y0, x1, y1 = map(int, e["outline_box"])
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        frame = cv2.imread(f"data/frames/{fr}.png")
        pad = np.pad(frame, ((70, 70), (70, 70), (0, 0)))
        crop = cv2.resize(pad[cy:cy + 140, cx:cx + 140], (400, 400), interpolation=cv2.INTER_CUBIC)
        img[260:660, x:x + 400] = crop
        cv2.rectangle(img, (x - 1, 259), (x + 400, 660), FRAME, 1)
        t.add((x, 700), f"FRAME {fr}", 15, MUTED, "Semibold", "ls")
        t.add((x, 730), cap, 17, TEXT, "Medium", "ls")
        x += 440
    t.add((96, 860), "What this means: speeds read off the outline inherit its delay and wobble. With the app's raw "
                     "positions, or the original clip, the two can be checked against each other frame by frame.",
          18, MUTED, "Medium", "ls")
    t.add((96, 1030), "Visual observation on four frames; the delay is not measured.", 15, MUTED, "Regular", "ls")
    return t.paint(img)


# ---------------------------------------------------------------- 5. timing

def timing_card(p):
    tm = json.loads(Path("data/timing.json").read_text())
    ms = tm["per_frame_ms"]
    img = np.full((1080, 1920, 3), BG, np.uint8)
    t = Texts()
    t.add((96, 110), "HOW LONG IT TAKES", 34, TEXT, "Bold", "ls")
    t.add((96, 146), f"Measured on an M3 MacBook Pro, per frame of 720p drone video. The {tm['clip_seconds']:.0f} s play "
                     f"took {tm['clip_compute_seconds'] / 60:.1f} minutes end to end.", 18, MUTED, "Medium", "ls")
    steps = [("Find the field paint", ms["paint_mask"]), ("Solve the camera", ms["camera_solve"]),
             ("Detect the players", ms["detect_players"]), ("Track all 22", ms["roster"])]
    mx = max(v for _, v in steps)
    for i, (lab, v) in enumerate(steps):
        y = 300 + i * 120
        grow = min(1.0, max(0.0, p * 1.5 - i * 0.1))
        L = int(1100 * v / mx * grow)
        t.add((96, y + 14), lab.upper(), 20, TEXT, "Semibold", "lm")
        cv2.rectangle(img, (470, y), (470 + max(L, 2), y + 28), magma(0.35 + 0.15 * i), -1)
        t.add((470 + L + 16, y + 14), f"{v * grow:.1f} ms", 20, TEXT, "Semibold", "lm")
    reg = ms["paint_mask"] + ms["camera_solve"]
    t.add((96, 830), f"Registration is the cheap part: about {reg:.0f} ms a frame. Player detection is the cost; "
                     "it moves to a graphics card or runs on fewer frames.", 18, MUTED, "Medium", "ls")
    t.add((96, 870), f"Against the 17 s his clips already take to reach the site, registering a 20 s clip adds about "
                     f"{reg * 600 / 1000:.0f} s on this laptop.", 18, MUTED, "Medium", "ls")
    t.add((96, 1030), "GPU speed is not measured here; the detector numbers are for this Mac only.", 15, MUTED,
          "Regular", "ls")
    return t.paint(img)


def write_clip(fn, n, out: Path):
    tmp = out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    for j in range(n):
        cv2.imwrite(str(tmp / f"{j:05d}.png"), fn(j / max(1, n - 1)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)],
                   check=True)


def still_clip(png: Path, seconds: float, out: Path):
    """A still as a 1080p clip for the reel, letterboxed onto the house background."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-t", str(seconds), "-r", "30",
                    "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,"
                           "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x08080a,format=yuv420p",
                    "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    d = Data()
    sep = separation(d)
    playbook(d, CALL / "play92_playbook.png", CALL / "play92_playbook.pdf")
    for name, fn in ((LOCKWOOD, "card_lockwood.png"), (PAYNE, "card_payne.png")):
        cv2.imwrite(str(CALL / fn), player_card(d, name, sep))
    cv2.imwrite(str(CALL / "outline_vs_player.png"), outline_card(d))
    write_clip(lambda p: pursuit_card(p, d), 180, CALL / "fieldscan_pursuit.mp4")
    write_clip(timing_card, 150, CALL / "fieldscan_timing.mp4")
    still_clip(CALL / "play92_playbook.png", 5, CALL / "fieldscan_playbook.mp4")
    # the two recruiting cards side by side for the reel
    a, b = cv2.imread(str(CALL / "card_lockwood.png")), cv2.imread(str(CALL / "card_payne.png"))
    pair = np.full((1350, 2280, 3), BG, np.uint8)
    pair[:, :1080], pair[:, 1200:] = a, b
    cv2.imwrite(str(CALL / "cards_pair.png"), pair)
    still_clip(CALL / "cards_pair.png", 5, CALL / "fieldscan_cards.mp4")
    print("DONE extras")
