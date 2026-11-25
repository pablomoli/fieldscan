"""Register any drone clip of a field from one seeded frame, tracking outward in both directions.

Used for the mapping-flight demo: an empty-field clip from a different drone and stadium, where the
focal length is unknown and gets fitted on the seed frame first.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .camera_track import fit_stats
from .field import Field
from .register import Camera, FrameData, init_pose, line_mask, refine, residuals

SMOOTH = 13


def clip_mask(img):
    return line_mask(img, relative=True, ui_bands=[])


def valid_all(shape):
    return np.ones(shape[:2], np.uint8)


def cost(r):
    return float(np.sum(np.log1p((r / 3) ** 2)))


def fit_focal(img, field, seed_field, seed_image, f_grid):
    h, w = img.shape[:2]
    mask, valid = clip_mask(img), valid_all(img.shape)
    best = None
    for f in f_grid:
        cam = Camera(w, h, f)
        pose, r = refine(cam, field, init_pose(cam, seed_field, seed_image), mask, valid)
        c = cost(r)
        if best is None or c < best[0]:
            best = (c, f, pose)
    # refine f around the best grid value
    for f in np.linspace(best[1] * 0.92, best[1] * 1.08, 9):
        cam = Camera(w, h, f)
        pose, r = refine(cam, field, best[2], mask, valid)
        c = cost(r)
        if c < best[0]:
            best = (c, f, pose)
    return best[1], best[2]


def track(files, k0, pose0, cam, field):
    poses = {}
    valid = None
    for order in (range(k0, len(files)), range(k0, -1, -1)):
        prev = prev2 = None
        for k in order:
            img = cv2.imread(str(files[k]))
            valid = valid_all(img.shape) if valid is None else valid
            mask = clip_mask(img)
            if prev is None:
                guess = pose0
            else:
                guess = prev + (prev - prev2) if prev2 is not None else prev
            pose, r = refine(cam, field, guess, mask, valid)
            if prev2 is not None:
                pb, rb = refine(cam, field, prev, mask, valid)
                if cost(rb) < cost(r):
                    pose, r = pb, rb
            poses[k] = pose
            prev2, prev = prev, pose
            if k % 50 == 0:
                print(files[k].stem, fit_stats(r, len(field.samples())), flush=True)
    return np.array([poses[k] for k in range(len(files))])


def run(cfg_path: Path):
    cfg = json.loads(cfg_path.read_text())
    root = cfg_path.parent
    files = sorted((root / cfg["frames"]).glob("*.png"))
    files = [f for f in files if cfg["first"] <= int(f.stem) <= cfg["last"]]
    field = Field(cfg.get("width", 160 / 3), cfg.get("hash_gap", 160 / 9), cfg.get("hash_left"))
    k0 = [f.stem for f in files].index(cfg["seed_frame"])
    img0 = cv2.imread(str(files[k0]))
    h, w = img0.shape[:2]
    if "f" in cfg:
        f = cfg["f"]
        cam = Camera(w, h, f)
        pose0, _ = refine(cam, field, init_pose(cam, cfg["seed_field"], cfg["seed_image"]), clip_mask(img0),
                          valid_all(img0.shape))
    else:
        f, pose0 = fit_focal(img0, field, cfg["seed_field"], cfg["seed_image"], cfg.get("f_grid", [700, 900, 1100, 1300]))
    print(f"focal length {f:.1f} px", flush=True)
    cam = Camera(w, h, f)
    raw = track(files, k0, pose0, cam, field)
    sm = savgol_filter(raw, SMOOTH, 2, axis=0)
    stats = {}
    samples = field.samples()
    for k, fp in enumerate(files):
        fd = FrameData(clip_mask(cv2.imread(str(fp))), valid_all((h, w)))
        stats[fp.stem] = fit_stats(residuals(cam, field, sm[k], f, fd, samples), len(samples))
    out = root / cfg["out"]
    out.write_text(json.dumps({"f": f, "w": w, "h": h,
                               "field": {"width": field.width, "hash_gap": field.hash_gap, "hash_left": field.hash_left},
                               "poses": {fp.stem: sm[k].tolist() for k, fp in enumerate(files)},
                               "raw_poses": {fp.stem: raw[k].tolist() for k, fp in enumerate(files)},
                               "stats": stats}))
    med = np.median([s["model_med_px"] for s in stats.values() if s["model_med_px"] is not None])
    print(f"grid fit median {med:.2f} px over {len(files)} frames")
    print("DONE", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
