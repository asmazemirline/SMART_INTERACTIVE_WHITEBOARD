"""icons.py - tiny line icons built from gfx primitives (no image files needed)."""
import numpy as np

import gfx


def draw_icon(f, name, cx, cy, s, color, lw=2.0):
    """Draw icon `name` centred on (cx, cy); `s` is the half-size in pixels."""

    def L(a, b):
        gfx.line(f, (cx + a[0] * s, cy + a[1] * s), (cx + b[0] * s, cy + b[1] * s), lw, color)

    def P(pts):
        for a, b in zip(pts[:-1], pts[1:]):
            L(a, b)

    if name == "home":
        P([(-1, -0.1), (0, -0.95), (1, -0.1)])
        P([(-0.7, -0.2), (-0.7, 0.9), (0.7, 0.9), (0.7, -0.2)])
    elif name == "save":
        P([(-0.9, 0.15), (-0.9, 0.9), (0.9, 0.9), (0.9, 0.15)])
        L((0, -0.9), (0, 0.45))
        P([(-0.45, 0.0), (0, 0.5), (0.45, 0.0)])
    elif name == "cursor":
        P([(-0.5, -0.9), (-0.5, 0.65), (-0.12, 0.32), (0.18, 0.95), (0.42, 0.85), (0.12, 0.25),
           (0.62, 0.2), (-0.5, -0.9)])
    elif name == "back":
        P([(0.4, -0.9), (-0.5, 0), (0.4, 0.9)])
    elif name == "next":
        P([(-0.4, -0.9), (0.5, 0), (-0.4, 0.9)])
    elif name == "plus":
        L((-0.9, 0), (0.9, 0)); L((0, -0.9), (0, 0.9))
    elif name == "minus":
        L((-0.9, 0), (0.9, 0))
    elif name == "fit":
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            L((sx * 0.9, sy * 0.9), (sx * 0.9, sy * 0.35))
            L((sx * 0.9, sy * 0.9), (sx * 0.35, sy * 0.9))
    elif name == "check":
        P([(-0.8, 0.05), (-0.25, 0.65), (0.85, -0.6)])
    elif name == "undo":
        a0, a1 = np.radians(-20), np.radians(-255)
        angs = np.linspace(a0, a1, 18)
        pts = [(0.8 * np.cos(a), 0.1 + 0.8 * np.sin(a)) for a in angs]
        P(pts)
        ex, ey = pts[-1]
        dx, dy = np.sin(a1), -np.cos(a1)          # heading at the arc end
        tip = (ex + dx * 0.3, ey + dy * 0.3)
        nx, ny = -dy, dx
        L(tip, (ex + nx * 0.38, ey + ny * 0.38))
        L(tip, (ex - nx * 0.38, ey - ny * 0.38))
    elif name == "trash":
        L((-0.9, -0.5), (0.9, -0.5))
        P([(-0.3, -0.5), (-0.3, -0.85), (0.3, -0.85), (0.3, -0.5)])
        P([(-0.7, -0.5), (-0.55, 0.9), (0.55, 0.9), (0.7, -0.5)])
    elif name == "eraser":
        gfx.stroke_rrect(f, cx - s * 0.95, cy - s * 0.55, s * 1.9, s * 1.1, s * 0.3, color, lw)
        L((-0.25, -0.55), (-0.25, 0.55))
    elif name == "book":
        P([(-1, -0.65), (0, -0.45), (1, -0.65)])
        P([(-1, 0.75), (0, 0.95), (1, 0.75)])
        L((-1, -0.65), (-1, 0.75)); L((0, -0.45), (0, 0.95)); L((1, -0.65), (1, 0.75))
    elif name == "pen":
        xs = np.linspace(-1, 1, 24)
        P([(x, -0.45 * np.sin(x * 5.2)) for x in xs])
    elif name == "image":
        gfx.stroke_rrect(f, cx - s, cy - 0.8 * s, 2 * s, 1.6 * s, 0.25 * s, color, lw)
        gfx.fill_circle(f, cx - 0.42 * s, cy - 0.25 * s, 0.17 * s, color)
        P([(-0.8, 0.55), (-0.3, 0.05), (0.05, 0.4), (0.4, 0.1), (0.8, 0.55)])
    elif name == "sparkle":                      # Magic Ink
        P([(0, -0.95), (0.22, -0.22), (0.95, 0), (0.22, 0.22), (0, 0.95), (-0.22, 0.22), (-0.95, 0), (-0.22, -0.22), (0, -0.95)])
        L((0.62, -0.95), (0.62, -0.55)); L((0.42, -0.75), (0.82, -0.75))
    elif name == "note":                         # sticky note with a folded corner
        P([(-0.85, -0.85), (0.85, -0.85), (0.85, 0.3), (0.3, 0.85), (-0.85, 0.85), (-0.85, -0.85)])
        P([(0.85, 0.3), (0.3, 0.3), (0.3, 0.85)])
    elif name == "gear":
        gfx.ring(f, cx, cy, s * 0.48, lw, color)
        for k in range(8):
            a = k * np.pi / 4
            L((0.72 * np.cos(a), 0.72 * np.sin(a)), (1.0 * np.cos(a), 1.0 * np.sin(a)))
        gfx.ring(f, cx, cy, s * 0.85, lw * 0.8, color)
