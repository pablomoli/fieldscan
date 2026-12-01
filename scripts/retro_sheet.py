"""Contact sheet of the retro reel's looks: one row per style, one column per moment of the play.

    uv run python scripts/retro_sheet.py out.jpg [style ...]
"""
import sys

import cv2
import numpy as np

from fieldscan.retro import STYLES, render_frame, setup

names = sys.argv[2:] or list(STYLES)
rows = []
for name in names:
    st = STYLES[name]
    d, cams, handoff, td_k, dist_walk = setup(st)
    moments = [d.ks, handoff + 20, d.ks + 110, d.ks + 200, td_k + 10]
    cells = []
    for k in moments:
        cell = cv2.resize(render_frame(k, d, cams[k], handoff, td_k, dist_walk, st), (640, 360),
                          interpolation=cv2.INTER_AREA)
        cv2.putText(cell, name, (8, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(cell)
    rows.append(np.hstack(cells))
cv2.imwrite(sys.argv[1], np.vstack(rows))
