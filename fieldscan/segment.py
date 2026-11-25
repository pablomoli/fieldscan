"""Person masks for every frame (union of all people), so painted-on graphics can pass behind players."""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .detect import MODEL


def run(frames: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    files = sorted(frames.glob("*.png"))
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        r = model.predict(img, classes=[0], imgsz=1280, conf=0.15, retina_masks=True, device="mps", verbose=False)[0]
        m = np.zeros(img.shape[:2], np.uint8)
        if r.masks is not None:
            m = (r.masks.data.cpu().numpy().max(axis=0) > 0.5).astype(np.uint8) * 255
        cv2.imwrite(str(out / f"{f.stem}.png"), m)
        if i % 50 == 0:
            print(f"{i}/{len(files)}", flush=True)
    print("DONE", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
