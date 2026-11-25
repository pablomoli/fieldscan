import cv2
import numpy as np

from .field import Field


def overlay_grid(img, H, field: Field, color=(255, 0, 255), thick=1):
    out = img.copy()
    for pl in field.polylines():
        p = cv2.perspectiveTransform(pl.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        if not np.isfinite(p).all() or np.abs(p).max() > 1e5:
            continue
        cv2.polylines(out, [np.round(p).astype(np.int32)], False, color, thick, cv2.LINE_AA)
    return out
