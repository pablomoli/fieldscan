"""Find when the phone footage happens on the drone clock.

The phone's feet (detections through the hand-clicked frame-0000 camera, valid while the tripod is still)
are compared with the drone roster's positions under a time offset and playback rate. The score is a
truncated two-way nearest distance in yards, so missed detections and extra people cost a bounded amount.

  uv run python scripts/phone_sync.py
"""
import json

import cv2
import numpy as np

STATIC_LAST = 117  # tripod still from frame 0000 through this one
W_IMG, H_IMG = 720, 1280
TRUNC = 3.0  # yards
CAPTION_TOP = 150  # the reel's captions and the stands sit above this row


def camera0():
    c = json.loads(open("data/phone/clicks.json").read())["0000"]
    c = [p for p in c if p.get("img") and p.get("fld")]
    H, _ = cv2.findHomography(np.array([p["fld"] for p in c], float), np.array([p["img"] for p in c], float), 0)
    return H


def phone_feet(H, width):
    det = json.loads(open("data/phone/detections.json").read())
    Hi = np.linalg.inv(H)
    out = {}
    for fr, boxes in det.items():
        j = int(fr)
        if j > STATIC_LAST:
            continue
        b = np.array([d["box"] for d in boxes if d["conf"] >= 0.3]).reshape(-1, 4)
        feet = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
        feet = feet[feet[:, 1] > CAPTION_TOP]
        xy = cv2.perspectiveTransform(feet.reshape(-1, 1, 2), Hi).reshape(-1, 2) if len(feet) else feet
        on = (xy[:, 1] > -1) & (xy[:, 1] < width + 1) & (xy[:, 0] > -12) & (xy[:, 0] < 112)  # drops the sideline crowd
        out[j] = xy[on]
    return out


def main():
    from fieldscan.field import Field
    width = Field.fitted().width
    H = camera0()
    feet = phone_feet(H, width)
    R = json.loads(open("data/roster.json").read())
    P = np.array([p["xy"] for p in R["players"]], float)  # players x frames x 2
    n = P.shape[1]
    # the part of the field the still phone sees
    poly = cv2.perspectiveTransform(np.array([[[0, CAPTION_TOP]], [[W_IMG, CAPTION_TOP]], [[W_IMG, H_IMG]], [[0, H_IMG]]],
                                             float), np.linalg.inv(H)).reshape(-1, 2).astype(np.float32)

    def score(a, r):
        tot, cnt = 0.0, 0
        for j, ph in feet.items():
            t = a + r * j
            if t < 0 or t > n - 1 or not len(ph):
                continue
            k0 = int(t)
            k1 = min(k0 + 1, n - 1)
            dr = P[:, k0] + (P[:, k1] - P[:, k0]) * (t - k0)
            dr = dr[np.isfinite(dr).all(1)]
            inside = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in dr])
            dr = dr[inside]
            if not len(dr):
                continue
            D = np.linalg.norm(ph[:, None] - dr[None], axis=2)
            tot += np.minimum(D.min(1), TRUNC).mean() + np.minimum(D.min(0), TRUNC).mean()
            cnt += 1
        return tot / cnt if cnt > 20 else np.inf, cnt

    rows = []
    for r in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
        for a in range(-int(117 * r), n):
            s, c = score(a, r)
            rows.append((s, a, r, c))
    rows.sort()
    best = rows[0]
    print("best: phone frame j = drone frame index %d + %.2f * j  (score %.2f yd over %d frames)" % (best[1], best[2], best[0], best[3]))
    snap = R["frames"].index("0672")
    print("  phone frame 0000 is drone reel frame %s; the snap (0672) is %.1f s %s it"
          % (R["frames"][best[1]] if 0 <= best[1] < n else "outside the clip", abs(best[1] - snap) / 30,
             "after" if snap > best[1] else "before"))
    print("next best, at least 15 frames or a different rate away:")
    shown = 0
    for s, a, r, c in rows[1:]:
        if abs(a - best[1]) >= 15 or r != best[2]:
            print("  offset %d rate %.2f score %.2f yd (%d frames)" % (a, r, s, c))
            shown += 1
            if shown == 4:
                break
    # finer search around the best
    fine = sorted((score(a, r)[0], a, r) for r in np.arange(best[2] - 0.1, best[2] + 0.101, 0.02)
                  for a in range(best[1] - 10, best[1] + 11))
    print("refined: offset %d, rate %.2f, score %.2f yd" % (fine[0][1], fine[0][2], fine[0][0]))
    json.dump({"offset": int(fine[0][1]), "rate": float(fine[0][2]), "score_yd": float(fine[0][0])},
              open("data/phone/sync.json", "w"))


if __name__ == "__main__":
    main()
