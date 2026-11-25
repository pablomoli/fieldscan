"""Joint scan of focal length and field width: refit key frames under each pair, summed robust cost."""
import json
import sys

import cv2
import numpy as np

from fieldscan.field import Field
from fieldscan.register import Camera, line_mask, refine, valid_region

c = json.load(open("data/camera.json"))
dets = json.load(open("data/detections.json"))
frames = ["0450", "0510", "0570", "0630", "0690", "0750", "0810", "0870", "0930", "1000"]
data = {}
for fr in frames:
    img = cv2.imread(f"data/frames/{fr}.png")
    data[fr] = (line_mask(img, [d["box"] for d in dets[fr]]), valid_region(img.shape))
fs = [float(v) for v in sys.argv[1].split(",")]
Ws = [float(v) for v in sys.argv[2].split(",")]
for f in fs:
    cam = Camera(c["w"], c["h"], f)
    for W in Ws:
        fld = Field(W, W / 3)
        per = []
        for fr in frames:
            m, v = data[fr]
            # Re-seed from the stored pose scaled to the new focal length: same rotation, camera moved along its axis.
            p = np.array(c["poses"][fr], float)
            p[3:] *= f / c["f"]
            _, r = refine(cam, fld, p, m, v)
            per.append(np.sum(np.log1p((r / 3) ** 2)))
        print(f"f {f:6.0f} W {W:5.2f} total {sum(per):8.0f}  " + " ".join(f"{q:6.0f}" for q in per), flush=True)
