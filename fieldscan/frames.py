"""Pull the drone segment out of the reel: crop the app's video area and turn it upright."""
import sys
from pathlib import Path

import cv2

# Reel geometry, measured from the black borders of frame 600.
CROP = (53, 1106, 65, 657)  # y0, y1, x0, x1 of the in-app video
# First continuous pass of the play (app clock 0:02 to 0:21); frame 1036 jumps back to 0:12.
FIRST, LAST = 440, 1035
FPS = 30.0


def extract(reel: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(reel))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FIRST)
    for i in range(FIRST, LAST + 1):
        ok, f = cap.read()
        if not ok:
            break
        y0, y1, x0, x1 = CROP
        up = cv2.rotate(f[y0:y1, x0:x1], cv2.ROTATE_90_COUNTERCLOCKWISE)
        cv2.imwrite(str(out / f"{i:04d}.png"), up)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
