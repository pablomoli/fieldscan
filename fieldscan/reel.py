"""Cards that close the demo, and the assembly of every cut into one reel.

The courts card is a pitch, not a result: basketball and volleyball courts carry the same kind of
painted control as a football field, so the same resection applies. Nothing on it is measured.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .cards import numbers_card
from .render import BG, FPS, FRAME, MUTED, PANEL, S4, TEXT, Data, Texts, magma

W, H = 1920, 1080


def arc(cx, cy, r, a0, a1, n=60):
    a = np.linspace(np.radians(a0), np.radians(a1), n)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def basketball_lines():
    """High school court, feet: 84 x 50, basket 5.25 ft in, 3-point arc 19.75 ft, lane 12 x 19 ft."""
    L, Wd = 84.0, 50.0
    lines = [np.array([[0, 0], [L, 0], [L, Wd], [0, Wd], [0, 0]]), np.array([[L / 2, 0], [L / 2, Wd]]),
             arc(L / 2, Wd / 2, 6, 0, 360)]
    for end, sgn in ((0.0, 1), (L, -1)):
        lane = np.array([[end, Wd / 2 - 6], [end + sgn * 19, Wd / 2 - 6], [end + sgn * 19, Wd / 2 + 6],
                         [end, Wd / 2 + 6]])
        lines.append(lane)
        lines.append(arc(end + sgn * 19, Wd / 2, 6, -90, 90) if sgn > 0 else arc(end + sgn * 19, Wd / 2, 6, 90, 270))
        bx = end + sgn * 5.25
        a = np.degrees(np.arcsin(min(1.0, (Wd / 2 - 3) / 19.75)))
        three = arc(bx, Wd / 2, 19.75, -a, a) if sgn > 0 else arc(bx, Wd / 2, 19.75, 180 - a, 180 + a)
        corner0 = np.array([[end, three[0][1]], three[0]])  # straight runs from the baseline to the arc
        corner1 = np.array([three[-1], [end, three[-1][1]]])
        lines += [corner0, three, corner1]
    return lines, (L, Wd), "ft"


def volleyball_lines():
    """Indoor court, meters: 18 x 9, center line, attack lines 3 m from it."""
    L, Wd = 18.0, 9.0
    lines = [np.array([[0, 0], [L, 0], [L, Wd], [0, Wd], [0, 0]]), np.array([[L / 2, 0], [L / 2, Wd]]),
             np.array([[L / 2 - 3, 0], [L / 2 - 3, Wd]]), np.array([[L / 2 + 3, 0], [L / 2 + 3, Wd]])]
    return lines, (L, Wd), "m"


def draw_court(img, t, lines, size, x0, y0, w, label, sub, p):
    L, Wd = size
    s = w / L
    h = Wd * s
    cv2.rectangle(img, (x0 - 24, y0 - 24), (int(x0 + w + 24), int(y0 + h + 24)), PANEL, -1)
    cv2.rectangle(img, (x0 - 24, y0 - 24), (int(x0 + w + 24), int(y0 + h + 24)), FRAME, 1)
    total = sum(len(l) for l in lines)
    budget = int(total * min(1.0, p * 1.4))
    for i, l in enumerate(lines):
        n = min(len(l), budget)
        budget -= n
        if n < 2:
            continue
        col = magma(0.45 + 0.5 * i / max(1, len(lines) - 1))
        pts = np.round((np.c_[x0 + l[:n, 0] * s, y0 + l[:n, 1] * s]) * S4).astype(np.int32)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA, 4)
    t.add((x0 - 24, y0 - 48), label, 22, TEXT, "Bold", "ls")
    t.add((x0 - 24, int(y0 + h + 56)), sub, 15, MUTED, "Medium", "ls")


def courts_card(p):
    img = np.full((H, W, 3), BG, np.uint8)
    t = Texts()
    t.add((96, 110), "THE SAME METHOD ON A COURT", 34, TEXT, "Bold", "ls")
    t.add((96, 146), "Every court has painted lines at known positions. That is the control: each frame resects "
                     "itself off the lines, and every player's feet land on the floor plan.", 18, MUTED, "Medium", "ls")
    bl, bsize, _ = basketball_lines()
    draw_court(img, t, bl, bsize, 120, 300, 900, "BASKETBALL",
               "High school court, 84 x 50 ft: lane, arcs and center circle as control.", p)
    vl, vsize, _ = volleyball_lines()
    draw_court(img, t, vl, vsize, 1180, 340, 620, "VOLLEYBALL",
               "18 x 9 m: sidelines, end lines, center and attack lines.", p)
    t.add((96, 1000), "A gym camera or a drone over an outdoor court works the same way; one calibration per court.",
          16, MUTED, "Regular", "ls")
    return t.paint(img)


def write_card(fn, n_frames, out: Path):
    tmp = out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    for j in range(n_frames):
        cv2.imwrite(str(tmp / f"{j:05d}.png"), fn(j / max(1, n_frames - 1)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)],
                   check=True)


def assemble(parts, out: Path):
    """Concatenate cuts, normalized to 1080p30 so clips from both sources join cleanly."""
    inputs, filters = [], []
    for i, p in enumerate(parts):
        inputs += ["-i", str(p)]
        filters.append(f"[{i}:v]fps=30,scale=1920:1080:force_original_aspect_ratio=decrease,"
                       f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x08080a,setsar=1[v{i}]")
    chain = "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(filters) + ";" + chain,
                    "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags",
                    "+faststart", str(out)], check=True)


if __name__ == "__main__":
    call = Path("data/call")
    what = sys.argv[1]
    if what == "cards":
        d = Data()
        from .cards import separation, top_speeds
        sep, board = separation(d), top_speeds(d)
        write_card(lambda p: numbers_card(p, d, sep, board), 210, call / "fieldscan_numbers.mp4")
        write_card(courts_card, 180, call / "fieldscan_courts.mp4")
        print("DONE cards")
    elif what == "reel":
        parts = [call / f for f in ("fieldscan_play92_v2.mp4", "fieldscan_firstdown.mp4", "fieldscan_birdseye.mp4",
                                    "fieldscan_positions_lines.mp4", "fieldscan_numbers.mp4", "fieldscan_pursuit.mp4",
                                    "fieldscan_playbook.mp4", "fieldscan_cards.mp4", "fieldscan_retro.mp4",
                                    "fieldscan_creekview.mp4", "fieldscan_timing.mp4", "fieldscan_courts.mp4")]
        assemble(parts, call / "fieldscan_demo_reel.mp4")
        print("DONE reel")
    elif what == "preview":
        cv2.imwrite(sys.argv[2], courts_card(1.0))
