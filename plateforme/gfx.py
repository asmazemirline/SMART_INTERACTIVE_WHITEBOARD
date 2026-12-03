"""gfx.py - 2D drawing primitives written with NumPy only.

Everything is drawn with anti-aliasing by evaluating a signed-distance function
on a small pixel grid around the shape and blending the colour with the
resulting coverage (0..1).

The ONLY OpenCV call in this module is cv2.putText (glyph rasterisation of the
Hershey vector font) - writing a font engine is out of scope for this project.
"""
from functools import lru_cache

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Low-level blending
# ----------------------------------------------------------------------------
def _blend(img, x0, y0, cov, color, alpha=1.0):
    """Blend a solid colour into img at (x0, y0) using a coverage mask (float32 HxW)."""
    h, w = cov.shape
    X0, Y0 = max(x0, 0), max(y0, 0)
    X1, Y1 = min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if X1 <= X0 or Y1 <= Y0:
        return
    c = cov[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if alpha < 1.0:
        c = c * alpha
    roi = img[Y0:Y1, X0:X1]
    col = np.asarray(color, np.float32)
    roi[:] = (roi + (col - roi) * c[..., None] + 0.5).astype(np.uint8)


def _blend_image(img, x0, y0, src, cov=None, alpha=1.0):
    """Blend an image (HxWx3 uint8) into img at (x0, y0), optionally through a mask."""
    h, w = src.shape[:2]
    X0, Y0 = max(x0, 0), max(y0, 0)
    X1, Y1 = min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if X1 <= X0 or Y1 <= Y0:
        return
    s = src[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    roi = img[Y0:Y1, X0:X1]
    if cov is None and alpha >= 1.0:
        roi[:] = s
        return
    c = np.ones(s.shape[:2], np.float32) if cov is None else cov[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    c = c * alpha
    roi[:] = (roi + (s.astype(np.float32) - roi) * c[..., None] + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------------
def fill_rect(img, x, y, w, h, color, alpha=1.0):
    _blend(img, int(x), int(y), np.ones((int(h), int(w)), np.float32), color, alpha)


@lru_cache(maxsize=512)
def _rrect_sdf(w, h, r):
    """Signed distance (px) to a rounded rectangle, sampled at pixel centres."""
    r = min(r, w / 2, h / 2)
    xs = np.abs(np.arange(w, dtype=np.float32) + 0.5 - w / 2)[None, :] - (w / 2 - r)
    ys = np.abs(np.arange(h, dtype=np.float32) + 0.5 - h / 2)[:, None] - (h / 2 - r)
    outside = np.hypot(np.maximum(xs, 0), np.maximum(ys, 0))
    inside = np.minimum(np.maximum(xs, ys), 0)
    return (outside + inside - r).astype(np.float32)


@lru_cache(maxsize=512)
def rrect_cov(w, h, r):
    return np.clip(0.5 - _rrect_sdf(w, h, r), 0, 1).astype(np.float32)


@lru_cache(maxsize=512)
def _ring_cov(w, h, r, width):
    d = _rrect_sdf(w, h, r)
    return (np.clip(0.5 - d, 0, 1) * np.clip(0.5 + d + width, 0, 1)).astype(np.float32)


def _fill_box(img, x0, y0, x1, y1, color):
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color


def fill_rrect(img, x, y, w, h, r, color, alpha=1.0):
    x, y, w, h = int(x), int(y), int(w), int(h)
    r = int(min(r, w // 2, h // 2))
    cov = rrect_cov(w, h, r)
    if alpha < 1.0 or r < 1 or w < 4 or h < 4:
        _blend(img, x, y, cov, color, alpha)
        return
    # opaque: slice-assign the interior, anti-alias only the four r x r corners
    _fill_box(img, x, y + r, x + w, y + h - r, color)
    _fill_box(img, x + r, y, x + w - r, y + r, color)
    _fill_box(img, x + r, y + h - r, x + w - r, y + h, color)
    _blend(img, x, y, cov[:r, :r], color)
    _blend(img, x + w - r, y, cov[:r, w - r:], color)
    _blend(img, x, y + h - r, cov[h - r:, :r], color)
    _blend(img, x + w - r, y + h - r, cov[h - r:, w - r:], color)


def stroke_rrect(img, x, y, w, h, r, color, width=1, alpha=1.0):
    x, y, w, h = int(x), int(y), int(w), int(h)
    cov = _ring_cov(w, h, int(r), float(width))
    k = int(min(r, w // 2, h // 2) + np.ceil(width) + 1)
    if 2 * k >= min(w, h):
        _blend(img, x, y, cov, color, alpha)
        return
    # the ring is non-zero only near the edges: blend four strips instead of the full area
    _blend(img, x, y, cov[:k, :], color, alpha)
    _blend(img, x, y + h - k, cov[h - k:, :], color, alpha)
    _blend(img, x, y + k, cov[k:h - k, :k], color, alpha)
    _blend(img, x + w - k, y + k, cov[k:h - k, w - k:], color, alpha)


def _grid(cx, cy, rad):
    x0 = int(np.floor(cx - rad)) - 1
    y0 = int(np.floor(cy - rad)) - 1
    n = int(np.ceil(2 * rad)) + 3
    xs = (np.arange(n, dtype=np.float32) + x0 + 0.5 - cx)[None, :]
    ys = (np.arange(n, dtype=np.float32) + y0 + 0.5 - cy)[:, None]
    return x0, y0, np.hypot(xs, ys)


def fill_circle(img, cx, cy, r, color, alpha=1.0):
    x0, y0, d = _grid(cx, cy, r)
    _blend(img, x0, y0, np.clip(0.5 - (d - r), 0, 1).astype(np.float32), color, alpha)


def ring(img, cx, cy, r, width, color, alpha=1.0):
    x0, y0, d = _grid(cx, cy, r + width)
    cov = np.clip(0.5 - (np.abs(d - r) - width / 2), 0, 1).astype(np.float32)
    _blend(img, x0, y0, cov, color, alpha)


def capsule_cov(p0, p1, width):
    """Coverage of a thick segment with round caps. Returns (x0, y0, cov)."""
    (ax, ay), (bx, by) = p0, p1
    pad = width / 2 + 1.5
    x0, y0 = int(np.floor(min(ax, bx) - pad)), int(np.floor(min(ay, by) - pad))
    x1, y1 = int(np.ceil(max(ax, bx) + pad)), int(np.ceil(max(ay, by) + pad))
    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :]
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None]
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    t = 0.0 if l2 < 1e-6 else np.clip(((xs - ax) * vx + (ys - ay) * vy) / l2, 0, 1)
    d = np.hypot(xs - (ax + t * vx), ys - (ay + t * vy)) - width / 2
    return x0, y0, np.clip(0.5 - d, 0, 1).astype(np.float32)


def line(img, p0, p1, width, color, alpha=1.0):
    x0, y0, cov = capsule_cov(p0, p1, width)
    _blend(img, x0, y0, cov, color, alpha)


def polyline(img, pts, width, color, alpha=1.0):
    for a, b in zip(pts[:-1], pts[1:]):
        line(img, a, b, width, color, alpha)


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def blit_rounded(img, src, x, y, r=12):
    h, w = src.shape[:2]
    _blend_image(img, int(x), int(y), src, rrect_cov(w, h, int(r)))


def blit(img, src, x, y):
    _blend_image(img, int(x), int(y), src)


def sample(src, x0, y0, x1, y1, out_w, out_h, nearest=False):
    """Bilinear resampling of the box [x0,x1) x [y0,y1) (float, in src pixels)
    into an out_w x out_h image. Pure NumPy (separable: rows, then columns)."""
    h, w = src.shape[:2]
    out_w, out_h = max(int(out_w), 1), max(int(out_h), 1)
    xs = np.clip(x0 + (np.arange(out_w) + 0.5) * (x1 - x0) / out_w - 0.5, 0, w - 1)
    ys = np.clip(y0 + (np.arange(out_h) + 0.5) * (y1 - y0) / out_h - 0.5, 0, h - 1)
    xi, yi = np.floor(xs + (0.5 if nearest else 0)).astype(np.int32), np.floor(ys + (0.5 if nearest else 0)).astype(np.int32)
    if nearest:                                    # fast preview (used while animating)
        return src[yi][:, xi]
    xj, yj = np.minimum(xi + 1, w - 1), np.minimum(yi + 1, h - 1)
    fx, fy = (xs - xi).astype(np.float32), (ys - yi).astype(np.float32)
    # work on the needed crop only (fast when zoomed in)
    cx0, cx1, cy0, cy1 = xi.min(), xj.max() + 1, yi.min(), yj.max() + 1
    sub = src[cy0:cy1, cx0:cx1].astype(np.float32)
    top, bot = sub[yi - cy0], sub[yj - cy0]
    v = top + (bot - top) * fy[:, None, None]
    left, right = v[:, xi - cx0], v[:, xj - cx0]
    out = left + (right - left) * fx[None, :, None]
    return (out + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# Background
# ----------------------------------------------------------------------------
def make_background(w, h, top, bottom, glow, strength=0.10):
    """Vertical gradient with a soft coloured glow in the top-left corner."""
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    base = np.asarray(top, np.float32) * (1 - t) + np.asarray(bottom, np.float32) * t
    base = np.broadcast_to(base, (h, w, 3)).copy()
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    d = np.hypot(xs - 0.12 * w, ys + 0.1 * h) / (0.75 * w)
    g = (np.exp(-3.0 * d * d) * strength)[..., None]
    base = base * (1 - g) + np.asarray(glow, np.float32) * g
    return base.astype(np.uint8)


# ----------------------------------------------------------------------------
# Text (Hershey font through cv2.putText - the single OpenCV call here)
# ----------------------------------------------------------------------------
FONT = cv2.FONT_HERSHEY_DUPLEX


def _thick(scale):
    return 1 if scale < 0.95 else 2


def text_size(s, scale=0.6):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, _thick(scale))
    return w, h


def text(img, s, x, y, scale=0.6, color=(255, 255, 255), anchor="l", bold=False):
    """Draw text vertically centred on y. anchor: 'l' | 'c' | 'r' for x."""
    th = _thick(scale) + (1 if bold else 0)
    (w, h), _ = cv2.getTextSize(s, FONT, scale, th)
    if anchor == "c":
        x -= w / 2
    elif anchor == "r":
        x -= w
    cv2.putText(img, s, (int(round(x)), int(round(y + h / 2))), FONT, scale,
                tuple(int(c) for c in color), th, cv2.LINE_AA)
    return w


def wrap(s, max_w, scale=0.6):
    """Greedy word-wrap using real glyph widths."""
    lines, cur = [], ""
    for word in s.split():
        test = (cur + " " + word).strip()
        if text_size(test, scale)[0] <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines
