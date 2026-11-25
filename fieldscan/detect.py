"""Person boxes and tracker ids for every frame, saved as one JSON file."""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

MODEL = Path.home() / "Developer/cagescan/yolo11l-seg.pt"


def run(frames: Path, out: Path) -> None:
    model = YOLO(str(MODEL))
    files = sorted([*frames.glob("*.png"), *frames.glob("*.jpg")])
    result = {}
    # imgsz above the native 1053 px: players are ~15 px wide at the far side.
    for i, f in enumerate(files):
        # One frame per call: a list input is batched whole and exhausts memory.
        r = model.track(str(f), persist=True, classes=[0], imgsz=1280, conf=0.15,
                        tracker="bytetrack.yaml", device="mps", verbose=False)[0]
        boxes = r.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [-1] * len(boxes)
        result[files[i].stem] = [
            {"box": [round(v, 1) for v in b], "conf": round(c, 3), "id": tid}
            for b, c, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), ids)
        ]
        if i % 50 == 0:
            print(f"{i}/{len(files)} frames, {len(boxes)} people", flush=True)
    out.write_text(json.dumps(result))
    print("DONE", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
