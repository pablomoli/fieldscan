"""Mapping-flight demo on a second stadium: the Creekview flyover with the solved field model locked
onto every frame, beside a straight-down map of the field painted from the same frames.

Different drone, different field, nothing shared with the Play 92 clip but the method.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .field import Field
from .register import Camera
from .render import BG, FRAME, MUTED, S4, TEXT, Texts, magma

ROOT = Path("data/creekview")
OUT_W, OUT_H = 1920, 1080
FPS = 24000 / 1001
MAP_S = 7.4  # px per yard on the map
MAP_XMIN, MAP_XMAX = -10.0, 110.0


def run(out: Path | None, preview_k=None):
    cam_json = json.loads((ROOT / "camera.json").read_text())
    fld = Field(cam_json["field"]["width"], cam_json["field"]["hash_gap"], cam_json["field"]["hash_left"])
    cam = Camera(cam_json["w"], cam_json["h"], cam_json["f"])
    frames = sorted(cam_json["poses"])
    stats = cam_json["stats"]
    med_all = np.median([s["model_med_px"] for s in stats.values() if s["model_med_px"] is not None])
    mw, mh = int(fld.width * MAP_S), int((MAP_XMAX - MAP_XMIN) * MAP_S)
    # map (u, v) seen from above, GRIZZLIES end zone at the top; u = width - Y keeps the field
    # right-handed (Y points left when X points up), so painted letters read the right way round
    A = np.array([[0, -MAP_S, fld.width * MAP_S], [-MAP_S, 0, MAP_XMAX * MAP_S], [0, 0, 1]], float)
    acc = np.zeros((mh, mw, 3), np.float32)
    have = np.zeros((mh, mw), bool)
    vx, vy, vw, vh = 64, 150, 1200, 675
    mx, my = 1340 + (480 - mw) // 2, 120
    tmp = out.with_suffix(".frames") if out else None
    if tmp:
        tmp.mkdir(parents=True, exist_ok=True)
    stop = len(frames) - 1 if preview_k is None else preview_k
    for k, fr in enumerate(frames[:stop + 1]):
        img = cv2.imread(str(ROOT / "frames" / f"{fr}.png"))
        H = cam.H(np.array(cam_json["poses"][fr]))
        M = A @ np.linalg.inv(H)
        # only the near part of the frame paints the map: far turf is too foreshortened to be sharp
        src_valid = np.zeros(img.shape[:2], np.uint8)
        src_valid[int(img.shape[0] * 0.25):] = 255
        warped = cv2.warpPerspective(img, M, (mw, mh))
        wv = cv2.warpPerspective(src_valid, M, (mw, mh), flags=cv2.INTER_NEAREST) > 0
        fresh = wv & ~have
        acc[fresh] = warped[fresh]  # first good look wins: the map fills in as the drone flies
        have |= wv
        if preview_k is not None and k < preview_k:
            continue
        canvas = np.full((OUT_H, OUT_W, 3), BG, np.uint8)
        big = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA)
        Hb = np.diag([vw / img.shape[1], vh / img.shape[0], 1.0]) @ H
        grid = big.copy()
        for pl in fld.polylines():
            p = cv2.perspectiveTransform(pl.reshape(-1, 1, 2).astype(np.float64), Hb).reshape(-1, 2)
            if np.isfinite(p).all() and np.abs(p).max() < 1e5:
                cv2.polylines(grid, [np.round(p * S4).astype(np.int32)], False, magma(0.6), 2, cv2.LINE_AA, 4)  # red reads against white paint
        cv2.addWeighted(grid, 0.85, big, 0.15, 0, big)
        canvas[vy:vy + vh, vx:vx + vw] = big
        cv2.rectangle(canvas, (vx - 1, vy - 1), (vx + vw, vy + vh), FRAME, 1)
        mp = np.where(have[..., None], acc, 0).astype(np.uint8)
        canvas[my:my + mh, mx:mx + mw] = mp
        cv2.rectangle(canvas, (mx - 1, my - 1), (mx + mw, my + mh), FRAME, 1)
        # current view footprint on the map
        corners = np.array([[[0, img.shape[0] * 0.25]], [[img.shape[1], img.shape[0] * 0.25]],
                            [[img.shape[1], img.shape[0]]], [[0, img.shape[0]]]], float)
        fp = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
        if np.isfinite(fp).all() and np.abs(fp).max() < 1e5:
            sub = canvas[my:my + mh, mx:mx + mw]  # drawing into the map's own view clips at its edges
            cv2.polylines(sub, [np.round(fp * S4).astype(np.int32)], True, magma(0.97), 2, cv2.LINE_AA, 4)
        t = Texts()
        t.add((64, 64), "ANOTHER FIELD, ANOTHER DRONE", 30, TEXT, "Bold", "ls")
        t.add((64, 100), "Creekview High School, Georgia, from a public DJI Mini 2 flyover. "
                          "One empty-field pass calibrates the field; after that every clip registers itself.",
              17, MUTED, "Medium", "ls")
        s = stats[fr]["model_med_px"]
        t.add((vx + 16, vy + vh - 16), f"FIELD MODEL THROUGH THE SOLVED CAMERA  ·  FIT {s:.2f} PX THIS FRAME", 14,
              magma(0.97), "Semibold", "ls", 235)
        t.add((mx + mw / 2, my + mh + 30), "FIELD MAP FROM THE SAME FRAMES", 14, MUTED, "Semibold", "mt")
        t.add((vx, vy + vh + 50), f"Focal length solved from the field: {cam_json['f']:.0f} px.  "
                                  f"Median fit over {len(frames)} frames: {med_all:.2f} px.", 16, MUTED, "Medium", "ls")
        frame = t.paint(canvas)
        if preview_k is not None:
            return frame
        cv2.imwrite(str(tmp / f"{k:05d}.png"), frame)
        if k % 50 == 0:
            print(f"{k}/{len(frames)}", flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{FPS:.5f}", "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)],
                   check=True)
    print("DONE", out)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        cv2.imwrite(sys.argv[1], run(None, int(sys.argv[2])))
    else:
        run(Path(sys.argv[1]))
