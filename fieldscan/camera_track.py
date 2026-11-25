"""Register every frame: seed the first frame, predict each next pose, snap to the paint, then smooth.

The drone moves smoothly, so per-frame jitter in the solved pose is noise; a 0.5 s smoothing pass
removes the flicker and the fit is re-scored on the smoothed poses.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .field import FIT_PATH, Field
from .register import Camera, FrameData, init_pose, line_mask, refine, residuals, valid_region

# Seed for frame 0450, read off the frame: the orange 50 line is at image row 228, hash rows on the 40 and 65.
SEED_FRAME = "0450"
SEED_IMAGE = [(360, 145), (681, 145), (271, 462), (804, 462)]
SMOOTH = 15  # frames


def fit_stats(r, n_model):
    m = r[:n_model]
    m = m[m > 0]
    paint = r[n_model:]
    return {"model_med_px": float(np.median(m)) if len(m) else None,
            "paint_within3": float(np.mean(paint < 3)) if len(paint) else None}


def run(frames: Path, out: Path, dets_path: Path) -> None:
    field = Field.fitted()
    f = json.loads(FIT_PATH.read_text())["f"] if FIT_PATH.exists() else 891.6
    dets = json.loads(dets_path.read_text())
    files = sorted(frames.glob("*.png"))
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    cam = Camera(w, h, f)
    valid = valid_region(first.shape)
    seed_field = [(40, field.hash_y[0]), (40, field.hash_y[1]), (65, field.hash_y[0]), (65, field.hash_y[1])]
    n_model = len(field.samples())
    raw, masks = [], {}
    prev = prev2 = None
    for k, fp in enumerate(files):
        img = cv2.imread(str(fp))
        mask = line_mask(img, [d["box"] for d in dets.get(fp.stem, [])])
        masks[fp.stem] = mask
        if prev is None:
            guess = init_pose(cam, seed_field, SEED_IMAGE)
        else:
            guess = prev + (prev - prev2) if prev2 is not None else prev
        pose, r = refine(cam, field, guess, mask, valid)
        if prev2 is not None:  # constant velocity can overshoot after a jerk; keep the better start
            pose_b, r_b = refine(cam, field, prev, mask, valid)
            if np.sum(np.log1p((r_b / 3) ** 2)) < np.sum(np.log1p((r / 3) ** 2)):
                pose, r = pose_b, r_b
        raw.append(pose)
        prev2, prev = prev, pose
        if k % 50 == 0:
            print(fp.stem, fit_stats(r, n_model), flush=True)
    raw = np.array(raw)
    smooth = savgol_filter(raw, SMOOTH, 2, axis=0)
    poses, stats, raw_stats = {}, {}, {}
    samples = field.samples()
    for k, fp in enumerate(files):
        fd = FrameData(masks[fp.stem], valid)
        stats[fp.stem] = fit_stats(residuals(cam, field, smooth[k], f, fd, samples), n_model)
        raw_stats[fp.stem] = fit_stats(residuals(cam, field, raw[k], f, fd, samples), n_model)
        poses[fp.stem] = smooth[k].tolist()
    out.write_text(json.dumps({"f": f, "w": w, "h": h, "field": {"width": field.width, "hash_gap": field.hash_gap},
                               "poses": poses, "raw_poses": {fp.stem: raw[k].tolist() for k, fp in enumerate(files)},
                               "stats": stats, "raw_stats": raw_stats}))
    med = lambda s: np.median([v["model_med_px"] for v in s.values()])
    print(f"grid fit median px: raw {med(raw_stats):.2f}, smoothed {med(stats):.2f}")
    print("DONE", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
