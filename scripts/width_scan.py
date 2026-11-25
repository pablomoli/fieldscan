"""Score field widths and hash spacings by refitting key frames under each, summed robust cost."""
import json

import cv2
import numpy as np

from fieldscan.field import Field
from fieldscan.register import Camera, line_mask, refine, valid_region

c = json.load(open("data/camera.json"))
dets = json.load(open("data/detections.json"))
cam = Camera(c["w"], c["h"], c["f"])
frames = ["0450", "0510", "0570", "0630", "0690", "0750", "0810", "0870", "0930", "1000"]
data = {}
for fr in frames:
    img = cv2.imread(f"data/frames/{fr}.png")
    data[fr] = (line_mask(img, [d["box"] for d in dets[fr]]), valid_region(img.shape))
rows = []
for W in (48.0, 49.0, 50.0, 51.0, 52.0, 53.33):
    for gap_name, gap in (("W/3", W / 3), ("NFHS 53ft4", 160 / 9)):
        fld = Field(W, gap)
        per = []
        for fr in frames:
            m, v = data[fr]
            _, r = refine(cam, fld, np.array(c["raw_poses" if "raw_poses" in c else "poses"][fr]), m, v)
            per.append(np.sum(np.log1p((r / 3) ** 2)))
        rows.append((W, gap_name, sum(per), per))
        print(f"W {W:5.2f} gap {gap_name:10s} total {sum(per):8.0f}  " + " ".join(f"{p:6.0f}" for p in per), flush=True)
