"""media.py - procedurally generated demo images (NumPy only) + user image loading.

Built-in gallery: Aurora (landscape), Fractal (Mandelbrot - ideal to test zoom),
Colour wheel (HSV -> BGR conversion written by hand).
Drop your own .png/.jpg files in assets/images/ and they appear in the gallery.
"""
import os

import cv2
import numpy as np

import gfx


def hsv_to_bgr(h, s, v):
    """Hand-written HSV -> BGR conversion. h, s, v are float arrays in [0, 1]."""
    i = np.floor(h * 6).astype(np.int32) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([b, g, r], -1)


def aurora(w=960, h=640):
    rng = np.random.default_rng(7)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    c0, c1 = np.array([48, 22, 14], np.float32), np.array([120, 150, 30], np.float32)
    t = (y ** 1.2)[..., None]
    img = c0 * (1 - t) + c1 * t                                    # sky
    img = np.broadcast_to(img, (h, w, 3)).copy()
    band = np.exp(-(((y - 0.30 - 0.07 * np.sin(5 * x + 1)) / 0.10) ** 2)) * (0.65 + 0.35 * np.sin(13 * x))
    img += band[..., None] * np.array([110, 235, 90], np.float32) * 0.75   # aurora
    stars = (rng.random((h, w)) > 0.9985) & (y < 0.55)
    img[stars] = 255
    layers = [(0.62, 0.05, 5.0, (96, 70, 52)), (0.72, 0.06, 3.3, (60, 42, 30)), (0.84, 0.05, 2.1, (28, 20, 14))]
    for k, (base, amp, fr, col) in enumerate(layers):
        ridge = base + amp * np.sin(fr * x * 6 + k * 1.7) + 0.5 * amp * np.sin(2.3 * fr * x * 6 + k)
        img[y > ridge] = np.array(col, np.float32)            # mountain layer
    return np.clip(img, 0, 255).astype(np.uint8)


def mandelbrot(w=1200, h=800, iters=90):
    xs = np.linspace(-2.2, 0.9, w, dtype=np.float32)
    span_y = 3.1 * h / w
    ys = np.linspace(-span_y / 2, span_y / 2, h, dtype=np.float32)
    c = xs[None, :] + 1j * ys[:, None]
    z = np.zeros_like(c)
    n = np.zeros(c.shape, np.float32)
    alive = np.ones(c.shape, bool)
    for i in range(iters):
        z[alive] = z[alive] ** 2 + c[alive]
        mag = np.abs(z)
        esc = alive & (mag > 4)
        n[esc] = i + 1 - np.log(np.log(mag[esc])) / np.log(2)      # smooth colouring
        alive &= ~esc
    a = np.sqrt(np.maximum(n, 0)) * 0.42
    col = 0.5 + 0.5 * np.cos(6.2832 * (a[..., None] + np.array([0.62, 0.36, 0.05], np.float32)))
    col[alive] = (0.07, 0.05, 0.04)
    return (np.clip(col, 0, 1) * 255).astype(np.uint8)


def color_wheel(w=900, h=600):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xs - w / 2, ys - h / 2
    r = min(w, h) * 0.45
    dist = np.hypot(dx, dy)
    hue = (np.arctan2(dy, dx) / (2 * np.pi)) % 1.0
    wheel = hsv_to_bgr(hue, np.clip(dist / r, 0, 1), np.ones_like(hue))
    cov = np.clip(r - dist + 0.5, 0, 1)[..., None]
    bg = np.array([30, 24, 20], np.float32)
    return (wheel * 255 * cov + bg * (1 - cov)).clip(0, 255).astype(np.uint8)


def thumb(img, w, h):
    """Centre-crop `img` to the aspect ratio w:h and resample to w x h."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    vw, vh = w / s, h / s
    x0, y0 = (iw - vw) / 2, (ih - vh) / 2
    return gfx.sample(img, x0, y0, x0 + vw, y0 + vh, w, h)


def thumb_contain(img, w, h, bg):
    """Fit the WHOLE image inside w x h (no cropping), centred on a `bg` coloured tile."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.empty((h, w, 3), np.uint8)
    out[:] = bg
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = gfx.resize(img, nw, nh)
    return out


class GalleryItem:
    """Lazy image: generated or loaded the first time it is needed."""

    def __init__(self, name, loader):
        self.name, self._loader, self._img = name, loader, None

    def get(self):
        if self._img is None:
            self._img = self._loader()
        return self._img


def build_gallery(folder):
    items = [GalleryItem("Aurora", aurora),
             GalleryItem("Fractal", mandelbrot),
             GalleryItem("Colour wheel", color_wheel)]
    if os.path.isdir(folder):
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                path = os.path.join(folder, fn)
                items.append(GalleryItem(os.path.splitext(fn)[0][:22],
                                         lambda p=path: cv2.imread(p, cv2.IMREAD_COLOR)))
    return items[:6]
