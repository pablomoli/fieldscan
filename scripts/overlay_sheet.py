"""Contact sheet of frames with the registered field grid and yard labels drawn on top."""
import json
import sys

import cv2
import numpy as np

from fieldscan.draw import overlay_grid
from fieldscan.register import Camera

cam_path, out, *frames = sys.argv[1:]
cam = json.load(open(cam_path))
c = Camera(cam["w"], cam["h"], cam["f"])
tiles = []
for fr in frames:
    img = cv2.imread(f"data/frames/{fr}.png")
    H = c.H(np.array(cam["poses"][fr]))
    o = overlay_grid(img, H)
    for x in range(0, 101, 10):
        label = str(x if x <= 50 else 100 - x)
        for y in (8.0, 26.7, 45.0):
            p = cv2.perspectiveTransform(np.array([[[x, y]]], np.float64), H)[0, 0]
            if 0 <= p[0] < o.shape[1] and 0 <= p[1] < o.shape[0]:
                cv2.putText(o, label, (int(p[0]) + 3, int(p[1]) - 3), 0, 0.6, (0, 255, 255), 2)
    s = cam["stats"][fr]
    cv2.putText(o, f"{fr} med {s['model_med_px']:.2f}px", (10, 30), 0, 0.9, (0, 0, 255), 2)
    tiles.append(cv2.resize(o, (702, 395)))
while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
