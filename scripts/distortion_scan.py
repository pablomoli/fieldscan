"""Scan radial lens distortion k1 against field width: undistort each key frame's paint mask, refit, sum cost."""
import json
import sys

import cv2
import numpy as np

from fieldscan.field import Field
from fieldscan.register import Camera, line_mask, refine, valid_region

c = json.load(open("data/camera.json"))
dets = json.load(open("data/detections.json"))
cam = Camera(c["w"], c["h"], c["f"])
frames = ["0450", "0510", "0570", "0630", "0690", "0750", "0810", "0870", "0930", "1000"]
masks = {}
for fr in frames:
    img = cv2.imread(f"data/frames/{fr}.png")
    masks[fr] = line_mask(img, [d["box"] for d in dets[fr]])
valid0 = valid_region((c["h"], c["w"]))
for k1 in [float(v) for v in sys.argv[1].split(",")]:
    dist = np.array([k1, 0, 0, 0], float)
    for W in [float(v) for v in sys.argv[2].split(",")]:
        fld = Field(W, 160 / 9)
        per = []
        for fr in frames:
            m = (cv2.undistort(masks[fr].astype(np.float32), cam.K(), dist) > 0.3).astype(np.uint8)
            v = (cv2.undistort(valid0.astype(np.float32), cam.K(), dist) > 0.5).astype(np.uint8)
            _, r = refine(cam, fld, np.array(c["poses"][fr]), m, v)
            per.append(np.sum(np.log1p((r / 3) ** 2)))
        print(f"k1 {k1:+.2f} W {W:5.2f} total {sum(per):8.0f}  " + " ".join(f"{q:6.0f}" for q in per), flush=True)
