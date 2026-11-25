"""Team per tracker id from jersey color: one side wears white with red helmets, the other black."""
from collections import defaultdict

import cv2
import numpy as np


def box_score(hsv, box):
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    torso = hsv[int(y0 + 0.12 * h):int(y0 + 0.45 * h), int(x0 + 0.2 * w):int(x1 - 0.2 * w)].reshape(-1, 3)
    head = hsv[int(y0):int(y0 + 0.2 * h), int(x0 + 0.2 * w):int(x1 - 0.2 * w)].reshape(-1, 3)
    if len(torso) < 4 or len(head) < 2:
        return None
    white = np.mean((torso[:, 2] > 160) & (torso[:, 1] < 60))
    dark = np.mean(torso[:, 2] < 75)
    red = np.mean(((head[:, 0] < 8) | (head[:, 0] > 170)) & (head[:, 1] > 110) & (head[:, 2] > 90))
    return white - dark + red


def track_scores(frames_dir, players, step=2):
    acc = defaultdict(list)
    for f in players["frames"][::step]:
        img = cv2.imread(f"{frames_dir}/{f['frame']}.png")
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for p in f["people"]:
            if p["id"] < 0:
                continue
            s = box_score(hsv, p["box"])
            if s is not None:
                acc[p["id"]].append(s)
    return {k: (float(np.median(v)), len(v)) for k, v in acc.items()}
