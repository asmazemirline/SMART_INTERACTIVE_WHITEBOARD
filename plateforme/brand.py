"""brand.py - LAMSA logo assets (RGBA PNG, premultiplied blit written with NumPy)."""
import os
from functools import lru_cache

import cv2
import numpy as np

import gfx
from theme import T

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo")
NAVY, TEAL = (85, 35, 10), (170, 170, 38)           # BGR, from the logo sheet


def _area_weights(n_in, n_out):
    """Exact area-average weights (n_out x n_in): each output pixel = mean of the source it covers."""
    edges = np.arange(n_out + 1, dtype=np.float64) * (n_in / n_out)
    i = np.arange(n_in, dtype=np.float64)
    ov = np.clip(np.minimum(edges[1:, None], i[None, :] + 1) - np.maximum(edges[:-1, None], i[None, :]), 0, None)
    return (ov / ov.sum(axis=1, keepdims=True)).astype(np.float32)


def _shrink(src, w, h):
    """High-quality downscale (true area filter + a touch of sharpening): keeps thin strokes crisp."""
    ih, iw = src.shape[:2]
    if w >= iw or h >= ih:
        return gfx.resize(src, w, h).astype(np.float32)
    tmp = np.einsum("oh,hwc->owc", _area_weights(ih, h), src.astype(np.float32))
    out = np.einsum("pw,owc->opc", _area_weights(iw, w), tmp)
    blur = cv2.GaussianBlur(out, (0, 0), 0.9)
    return np.clip(out + 0.45 * (out - blur), 0, 255)


@lru_cache(maxsize=None)
def _load(name):
    return cv2.imread(os.path.join(DIR, name + ".png"), cv2.IMREAD_UNCHANGED)


@lru_cache(maxsize=64)
def _scaled(name, h, dark):
    src = _load(name)
    w = max(1, int(round(src.shape[1] * h / src.shape[0])))
    a = src[..., 3].astype(np.float32) / 255
    rgb = src[..., :3].astype(np.float32)
    if dark:                                        # navy ink -> near white, teal brighter
        isnavy = (rgb[..., 1] - rgb[..., 2]) < 45
        rgb = np.where(isnavy[..., None], np.array([245, 240, 236], np.float32), np.array([190, 200, 70], np.float32))
    pre = np.dstack([rgb * a[..., None], a * 255])  # premultiplied (alpha scaled to 0..255 for the filter)
    out = _shrink(pre, w, h)
    al = np.clip(out[..., 3] / 255, 0, 1)
    return np.minimum(out[..., :3], 255 * al[..., None]), al


def logo(f, name, x, y, h, anchor="l", alpha=1.0):
    """Draw logo `name` (hero | badge | lockup) with height h at (x, y=vertical centre). Returns width."""
    p, a = _scaled(name, int(h), T.name == "dark")
    w = p.shape[1]
    x = x - w / 2 if anchor == "c" else x - w if anchor == "r" else x
    x0, y0 = int(round(x)), int(round(y - h / 2))
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, f.shape[1]), min(y0 + int(h), f.shape[0])
    if X1 > X0 and Y1 > Y0:
        sp, sa = p[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * alpha
        roi = f[Y0:Y1, X0:X1].astype(np.float32)
        f[Y0:Y1, X0:X1] = np.clip(roi * (1 - sa[..., None]) + sp * alpha + 0.5, 0, 255).astype(np.uint8)
    return w
