"""Resect each frame off the painted field lines.

A pinhole camera (one focal length, principal point at the image center, no distortion)
is fitted so the projected field model lands on the white paint in the frame.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .field import Field

# App chrome painted over the video (upright frame coords): title bar, scrubber.
UI_BANDS = [(0, 70), (530, 592)]


def line_mask(img: np.ndarray, players: list | None = None, relative: bool = False,
              ui_bands=None) -> np.ndarray:
    """White paint: brighter than its surroundings and less saturated.

    relative=True compares saturation with the local turf instead of a fixed cap: on bright,
    saturated turf (Creekview) thin lines pick up the turf's color and fail the fixed cap."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    if relative:
        bg = cv2.medianBlur(sat, 15).astype(np.int16)
        m = ((th > 30) & ((bg - sat.astype(np.int16) > 25) | (sat < 70))).astype(np.uint8)
    else:
        m = ((th > 30) & (sat < 70)).astype(np.uint8)
    # Grass texture at the near edge passes the threshold in specks; paint is connected.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 12
    keep[0] = False
    m = keep[lab].astype(np.uint8)
    for y0, y1 in (UI_BANDS if ui_bands is None else ui_bands):
        m[y0:y1] = 0
    for x0, y0, x1, y1 in players or []:
        m[int(y0):int(y1), int(x0):int(x1)] = 0
    return m


def valid_region(shape) -> np.ndarray:
    v = np.ones(shape[:2], np.uint8)
    for y0, y1 in UI_BANDS:
        v[y0:y1] = 0
    return v


class Camera:
    def __init__(self, w: int, h: int, f: float):
        self.w, self.h, self.f = w, h, f

    def K(self, f=None):
        f = self.f if f is None else f
        return np.array([[f, 0, self.w / 2], [0, f, self.h / 2], [0, 0, 1]], np.float64)

    def project(self, pose, xy, f=None):
        """Field points (N, 2+) -> pixels; points behind the camera come back as NaN."""
        q = np.c_[xy[:, :2], np.ones(len(xy))] @ self.H(pose, f).T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = q[:, :2] / q[:, 2:3]
        uv[q[:, 2] <= 0] = np.nan
        return uv

    def H(self, pose, f=None):
        """Field (X, Y) yards -> image pixels."""
        R, _ = cv2.Rodrigues(np.asarray(pose[:3], np.float64))
        return self.K(f) @ np.c_[R[:, :2], np.asarray(pose[3:6]).reshape(3, 1)]


def init_pose(cam: Camera, field_xy, img_xy):
    obj = np.c_[np.asarray(field_xy, np.float64), np.zeros(len(field_xy))]
    ok, r, t = cv2.solvePnP(obj, np.asarray(img_xy, np.float64), cam.K(), None, flags=cv2.SOLVEPNP_IPPE)
    return np.r_[r.ravel(), t.ravel()]


def paint_points(mask, n=4000, seed=0):
    v, u = np.nonzero(mask)
    if len(u) > n:
        idx = np.random.default_rng(seed).choice(len(u), n, replace=False)
        u, v = u[idx], v[idx]
    return np.c_[u, v].astype(np.float64)


class FrameData:
    """Everything a frame contributes to the fit, computed once."""

    def __init__(self, mask, valid, cap=25.0):
        self.paint = paint_points(mask)
        self.dt = np.minimum(cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 5), cap)
        self.valid = valid
        self.cap = cap


def residuals(cam: Camera, field: Field, pose, f, fd: FrameData, samples=None):
    """Model samples onto the paint, then paint pixels onto the model, in pixels."""
    samples = field.samples() if samples is None else samples
    h, w = fd.dt.shape
    uv = cam.project(pose, samples, f)
    u, v = uv[:, 0], uv[:, 1]
    inside = np.isfinite(u) & (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
    ui = np.clip(np.nan_to_num(u), 1, w - 2)
    vi = np.clip(np.nan_to_num(v), 1, h - 2)
    d = cv2.remap(fd.dt, ui.astype(np.float32).reshape(-1, 1), vi.astype(np.float32).reshape(-1, 1),
                  cv2.INTER_LINEAR).ravel()
    ok = inside & (fd.valid[vi.astype(int), ui.astype(int)] > 0)
    r1 = np.where(ok, d * np.sqrt(samples[:, 2]), 0.0)
    Hm = cam.H(pose, f)
    xy = cv2.perspectiveTransform(fd.paint.reshape(-1, 1, 2), np.linalg.inv(Hm)).reshape(-1, 2)
    back = cv2.perspectiveTransform(field.nearest(xy).reshape(-1, 1, 2), Hm).reshape(-1, 2)
    r2 = np.minimum(np.linalg.norm(back - fd.paint, axis=1), fd.cap)
    # Paint off the field (coaching-box dashes, the white team-area band, track lanes) would otherwise
    # drag the sidelines and end lines outward; it gets a flat cost that pulls nothing.
    off = (xy[:, 1] < -0.7) | (xy[:, 1] > field.width + 0.7) | (xy[:, 0] < -10.7) | (xy[:, 0] > 110.7)
    r2[off] = fd.cap
    return np.r_[r1, r2]


def refine(cam: Camera, field: Field, pose, mask, valid, scale=3.0):
    """Best pose for one frame with the field and focal length held fixed."""
    fd = FrameData(mask, valid)
    samples = field.samples()
    res = least_squares(lambda p: residuals(cam, field, p, cam.f, fd, samples), np.asarray(pose, np.float64),
                        loss="cauchy", f_scale=scale, x_scale="jac", max_nfev=400)
    return res.x, residuals(cam, field, res.x, cam.f, fd, samples)
