"""Straight-down video of the play: every drone frame unwarped onto the field plane and stitched,
with the tracked players drawn on top.

Each frame lands where its solved camera says it looks; turf the drone has already seen stays,
dimmed, so the field fills in as the drone pans. Players stand up out of the plane, so in the
unwarped image they smear away from the camera; the dots mark where their feet are.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .register import UI_BANDS
from .render import (BG, FPS, LOCKWOOD, MUTED, NAMED, PAYNE, OFFENSE, DEFENSE, S4, TEXT, Data, Texts, speed_trail,
                     FRAME)

PX_PER_YD = 16  # 84 x 55 yd (field plus sideline margin) fits under the title at 1080p
MARGIN_Y = 3.0  # yards beyond each sideline, so players near the sideline stay on the canvas
XMIN, XMAX = -12.0, 72.0
OUT_W, OUT_H = 1920, 1080


class Canvas:
    """Field (X, Y) yards -> canvas pixels, BVSD end zone on the left, as the coach's board."""

    def __init__(self, width):
        self.width = width
        self.w = int((XMAX - XMIN) * PX_PER_YD)
        self.top = width + MARGIN_Y
        self.h = int((width + 2 * MARGIN_Y) * PX_PER_YD)
        # canvas (u, v) = A @ (X, Y, 1); X grows to the right, Y grows upward
        self.A = np.array([[PX_PER_YD, 0, -XMIN * PX_PER_YD], [0, -PX_PER_YD, self.top * PX_PER_YD], [0, 0, 1]], float)

    def pt(self, X, Y, ox, oy):
        u = (X - XMIN) * PX_PER_YD + ox
        v = (self.top - Y) * PX_PER_YD + oy
        return int(round(u * S4)), int(round(v * S4))


def draw_players(frame, td, d, k, c):
    for p in d.players:
        if p["name"]:
            continue
        col = OFFENSE if p["team"] == "O" else DEFENSE
        if not -MARGIN_Y < p["xy"][k][1] < d.field.width + MARGIN_Y:
            continue  # beyond the canvas edge
        ctr = td.pt(*p["xy"][k])
        if p["seen"][k]:
            cv2.circle(frame, ctr, 7 * S4, col, -1, cv2.LINE_AA, 4)
            cv2.circle(frame, ctr, 7 * S4, BG, 1, cv2.LINE_AA, 4)
        else:
            cv2.circle(frame, ctr, 7 * S4, col, 2, cv2.LINE_AA, 4)
    for name in (PAYNE, LOCKWOOD):
        p = d.named[name]
        kk = min(k, d.lock_last) if name == LOCKWOOD else k
        speed_trail(td, frame, p["xy"], p["mph"], max(0, kk - 300), kk, th=4)
        ctr = td.pt(*p["xy"][kk])
        cv2.circle(frame, ctr, 9 * S4, NAMED[name], -1, cv2.LINE_AA, 4)
        cv2.circle(frame, ctr, 14 * S4, NAMED[name], 2, cv2.LINE_AA, 4)


def labels(t, td, d, k):
    for name in (LOCKWOOD, PAYNE):
        p = d.named[name]
        kk = min(k, d.lock_last) if name == LOCKWOOD else k
        u, v = td.pt(*p["xy"][kk])
        t.add((u / S4 + 20, v / S4 - 18), f"{name.upper()}  {p['mph'][kk]:.1f} MPH", 16, NAMED[name], "Bold", "ls")


class TD:
    """Adapter so render.speed_trail can draw on the canvas."""

    def __init__(self, c, ox, oy):
        self.c, self.ox, self.oy = c, ox, oy

    def pt(self, X, Y):
        return self.c.pt(X, Y, self.ox, self.oy)


def field_lines(frame, td, width, alpha):
    """Faint field markings for the positions-only cut: yard lines, sidelines, end zone, hashes."""
    from .render import LINE, blend

    def draw(layer):
        for x in range(0, 101, 5):
            if XMIN <= x <= XMAX:
                cv2.line(layer, td.pt(x, 0), td.pt(x, width), LINE, 2 if x % 10 == 0 else 1, cv2.LINE_AA, 4)
        for y in (0.0, width):
            cv2.line(layer, td.pt(-10, y), td.pt(XMAX, y), LINE, 2, cv2.LINE_AA, 4)
        cv2.line(layer, td.pt(-10, 0), td.pt(-10, width), LINE, 2, cv2.LINE_AA, 4)
    blend(frame, draw, alpha)


def run(out: Path, preview_k=None, background="photo"):
    """background: "photo" stitches the drone frames; "lines" is faint field markings only; "blank" is nothing."""
    d = Data()
    c = Canvas(d.field.width)
    ox, oy = (OUT_W - c.w) // 2, 150
    acc = np.zeros((c.h, c.w, 3), np.float32)
    seen = np.zeros((c.h, c.w), np.float32)
    y0, y1 = UI_BANDS[0][1], UI_BANDS[1][0]
    tmp = out.with_suffix(".frames") if out else None
    if tmp:
        tmp.mkdir(parents=True, exist_ok=True)
    last = preview_k if preview_k is not None else len(d.frames) - 1
    photo = background == "photo"
    for k in range(0, last + 1):
        fr = d.frames[k]
        if not photo:
            if preview_k is not None and k < preview_k:
                continue
            frame = np.full((OUT_H, OUT_W, 3), BG, np.uint8)
            td = TD(c, ox, oy)
            if background == "lines":
                field_lines(frame, td, d.field.width, 0.16)
            draw_players(frame, td, d, k, c)
            t = Texts()
            t.add((ox, 64), "PLAY 92, POSITIONS ONLY", 30, TEXT, "Bold", "ls")
            t.add((ox, 96), "All 22 from straight above, from the tracked positions. Hollow rings are players "
                            "outside the drone's view at that moment.", 16, MUTED, "Medium", "ls")
            labels(t, td, d, k)
            lx = ox
            for label, col, filled in (("OFFENSE", OFFENSE, True), ("DEFENSE", DEFENSE, True),
                                       ("OUT OF VIEW", MUTED, False)):
                cv2.circle(frame, (int((lx + 7) * S4), int(1040 * S4)), 6 * S4, col, -1 if filled else 2, cv2.LINE_AA, 4)
                t.add((lx + 22, 1040), label, 14, MUTED, "Semibold", "lm")
                lx += 150
            t.add((ox + c.w, 1040), "TRAIL COLOR = SPEED", 14, MUTED, "Semibold", "rm")
            frame = t.paint(frame)
            if preview_k is not None:
                return frame
            cv2.imwrite(str(tmp / f"{k:05d}.png"), frame)
            continue
        img = cv2.imread(f"data/frames/{fr}.png")
        valid = np.zeros(img.shape[:2], np.uint8)
        valid[y0:y1] = 255
        M = c.A @ np.linalg.inv(d.H(fr))
        warped = cv2.warpPerspective(img, M, (c.w, c.h), flags=cv2.INTER_LINEAR)
        wv = cv2.warpPerspective(valid, M, (c.w, c.h), flags=cv2.INTER_NEAREST) > 0
        acc[wv] = warped[wv]
        seen = np.where(wv, 1.0, seen * 0.995)  # turf seen earlier stays, slowly dimming
        if preview_k is not None and k < preview_k:
            continue
        frame = np.full((OUT_H, OUT_W, 3), BG, np.uint8)
        shade = np.where(wv[..., None], 1.0, 0.35 + 0.25 * seen[..., None])
        view = (acc * shade).clip(0, 255).astype(np.uint8)
        frame[oy:oy + c.h, ox:ox + c.w] = view
        cv2.rectangle(frame, (ox - 1, oy - 1), (ox + c.w, oy + c.h), FRAME, 1)
        td = TD(c, ox, oy)
        draw_players(frame, td, d, k, c)
        t = Texts()
        t.add((ox, 64), "PLAY 92 FROM STRAIGHT ABOVE", 30, TEXT, "Bold", "ls")
        t.add((ox, 96), "Every drone frame unwarped onto the field through its solved camera. "
                        "Turf seen earlier stays, dimmed; players smear because they stand out of the plane.",
              16, MUTED, "Medium", "ls")
        labels(t, td, d, k)
        frame = t.paint(frame)
        if preview_k is not None:
            return frame
        cv2.imwrite(str(tmp / f"{k:05d}.png"), frame)
        if k % 50 == 0:
            print(f"{k}/{len(d.frames)}", flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)],
                   check=True)
    print("DONE", out)


if __name__ == "__main__":
    # birdseye.py OUT [--background photo|lines|blank] [--preview FRAME_INDEX]
    args = sys.argv[1:]
    bg = args[args.index("--background") + 1] if "--background" in args else "photo"
    if "--preview" in args:
        cv2.imwrite(args[0], run(None, int(args[args.index("--preview") + 1]), bg))
    else:
        run(Path(args[0]), background=bg)
