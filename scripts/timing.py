"""Per-frame cost of each pipeline step on this Mac, measured on Play 92 frames.

Camera solve and detection are timed directly; the roster tracker over the whole clip.
"""
import json
import time

import cv2
import numpy as np
from ultralytics import YOLO

from fieldscan.detect import MODEL
from fieldscan.field import Field
from fieldscan.register import Camera, line_mask, refine, valid_region
from fieldscan.roster import build

c = json.load(open("data/camera.json"))
dets = json.load(open("data/detections.json"))
field = Field.fitted()
cam = Camera(c["w"], c["h"], c["f"])
frames = sorted(c["poses"])[::12][:40]
imgs = [cv2.imread(f"data/frames/{f}.png") for f in frames]
valid = valid_region(imgs[0].shape)

t = time.perf_counter()
masks = [line_mask(im, [d["box"] for d in dets[f]]) for im, f in zip(imgs, frames)]
t_mask = (time.perf_counter() - t) / len(frames)

t = time.perf_counter()
for m, f in zip(masks, frames):
    # one refine from the previous pose, as tracking does on a smooth drone
    refine(cam, field, np.array(c["raw_poses"][f]), m, valid)
t_cam = (time.perf_counter() - t) / len(frames)

model = YOLO(str(MODEL))
model.predict(imgs[0], classes=[0], imgsz=1280, device="mps", verbose=False)  # warm-up
t = time.perf_counter()
for im in imgs:
    model.predict(im, classes=[0], imgsz=1280, device="mps", verbose=False)
t_det = (time.perf_counter() - t) / len(frames)

t = time.perf_counter()
build("data/players.json", field.width)
t_roster = (time.perf_counter() - t) / len(c["poses"])

total = t_mask + t_cam + t_det + t_roster
n = len(c["poses"])
print(json.dumps({
    "per_frame_ms": {"paint_mask": round(t_mask * 1e3, 1), "camera_solve": round(t_cam * 1e3, 1),
                     "detect_players": round(t_det * 1e3, 1), "roster": round(t_roster * 1e3, 2),
                     "total": round(total * 1e3, 1)},
    "clip_frames": n, "clip_seconds": round(n / 30, 1),
    "clip_compute_seconds": round(total * n, 1),
    "realtime_factor": round(total * 30, 2),
}, indent=1))
