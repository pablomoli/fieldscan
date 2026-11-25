"""Football field model in yards.

X runs along the field: 0 and 100 are the goal lines, 50 is midfield, end lines at -10 and 110.
Y runs across from the sideline at Y=0 to the one at Y=width.

Width and hash positions are parameters. On the BVSD field the painted sidelines sit inside where
NFHS proportions put them relative to the hash marks; field_fit.json holds the measured values.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NFHS_W = 160 / 3  # 160 ft
NFHS_HASH_GAP = NFHS_W / 3  # hashes split the NFHS width into thirds
HASH_LEN = 2 / 3  # 24 in, parallel to the yard lines
TICK_IN, TICK_LEN = 4 / 36, 2 / 3  # sideline yard ticks: 4 in inside the sideline, 24 in long
FIT_PATH = Path(__file__).resolve().parent.parent / "data" / "field_fit.json"


@dataclass(frozen=True)
class Field:
    width: float = NFHS_W
    hash_gap: float = NFHS_HASH_GAP
    hash_left: float | None = None  # hash row distance from the Y=0 sideline; None centers the hashes
    sideline_ticks: bool = False

    @property
    def hash_y(self):
        lo = (self.width - self.hash_gap) / 2 if self.hash_left is None else self.hash_left
        return (lo, lo + self.hash_gap)

    @classmethod
    def fitted(cls):
        if FIT_PATH.exists():
            d = json.loads(FIT_PATH.read_text())
            return cls(d["width"], d["hash_gap"], d.get("hash_left"))
        return cls()

    def samples(self, n_across: int = 108) -> np.ndarray:
        """Points along every painted line: columns X, Y, weight.

        The count does not depend on the width, so the width can be a fit parameter."""
        W = self.width
        pts = []
        for x in range(0, 101, 5):  # yard lines
            for y in np.linspace(0, W, n_across):
                pts.append((x, y, 1.0))
        for y in (0.0, W):  # sidelines
            for x in np.linspace(-10, 110, 241):
                pts.append((x, y, 1.0))
        for x in (-10.0, 110.0):  # end lines
            for y in np.linspace(0, W, n_across):
                pts.append((x, y, 1.0))
        for x in range(1, 100):
            if x % 5 == 0:
                continue
            for hy in self.hash_y:  # short marks, upweighted so they count against long lines
                for d in np.linspace(-HASH_LEN / 2, HASH_LEN / 2, 3):
                    pts.append((x, hy + d, 3.0))
            if self.sideline_ticks:
                for y0, sgn in ((0.0, 1), (W, -1)):
                    for d in np.linspace(TICK_IN, TICK_IN + TICK_LEN, 3):
                        pts.append((x, y0 + sgn * d, 3.0))
        return np.array(pts, dtype=np.float64)

    def nearest(self, xy):
        """Nearest painted-model point to each field point (yards)."""
        W = self.width
        X, Y = xy[:, 0], xy[:, 1]
        Yc = np.clip(Y, 0, W)
        Xc = np.clip(X, -10, 110)
        X1 = np.clip(np.round(X), 1, 99)
        cands = [
            np.c_[np.clip(np.round(X / 5) * 5, 0, 100), Yc],
            np.c_[Xc, np.zeros_like(X)],
            np.c_[Xc, np.full_like(X, W)],
            np.c_[np.where(X < 50, -10.0, 110.0), Yc],
        ]
        for hy in self.hash_y:
            cands.append(np.c_[X1, np.clip(Y, hy - HASH_LEN / 2, hy + HASH_LEN / 2)])
        if self.sideline_ticks:
            cands.append(np.c_[X1, np.clip(Y, TICK_IN, TICK_IN + TICK_LEN)])
            cands.append(np.c_[X1, np.clip(Y, W - TICK_IN - TICK_LEN, W - TICK_IN)])
        c = np.stack(cands)
        d = np.linalg.norm(c - xy[None], axis=2)
        return c[np.argmin(d, axis=0), np.arange(len(xy))]

    def polylines(self):
        W = self.width
        lines = []
        for x in range(0, 101, 5):
            lines.append(np.array([[x, y] for y in np.linspace(0, W, 40)]))
        for y in (0.0, W):
            lines.append(np.array([[x, y] for x in np.linspace(-10, 110, 120)]))
        for x in (-10.0, 110.0):
            lines.append(np.array([[x, y] for y in np.linspace(0, W, 40)]))
        for x in range(1, 100):
            if x % 5:
                for hy in self.hash_y:
                    lines.append(np.array([[x, hy - HASH_LEN / 2], [x, hy + HASH_LEN / 2]]))
                if self.sideline_ticks:
                    lines.append(np.array([[x, TICK_IN], [x, TICK_IN + TICK_LEN]]))
                    lines.append(np.array([[x, W - TICK_IN], [x, W - TICK_IN - TICK_LEN]]))
        return lines
