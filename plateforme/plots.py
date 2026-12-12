"""plots.py - study charts drawn from scratch with the gfx primitives (no matplotlib).

Every chart is a 560 x 360 "paper" card (always white, so it reads the same in both themes),
rendered at `scale` x that size (default 2 -> crisp when enlarged on the board) and returned
as a BGR uint8 image. Add a chart: write a function(scale) -> image and append it to PLOTS.
"""
import numpy as np

import gfx
import media

CW0, CH0 = 560, 360


def _h(hexstr):
    h = hexstr.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))       # RGB hex -> BGR


INK, MUTED, GRID, AXIS, WHITE = _h("242424"), _h("707070"), _h("E8E6E3"), _h("A19F9D"), (255, 255, 255)
COLORS = [_h("1B9AA4"), _h("F7630C"), _h("13A10E"), _h("0F6CBD"), _h("F7B500"), _h("E5484D")]


def nice_ticks(lo, hi, n=5):
    """Round tick values covering [lo, hi] (1, 2, 2.5, 5 x 10^k steps)."""
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag)
    return np.arange(np.ceil(lo / step) * step, hi + step * 0.5, step)


class Chart:
    """A white card with a title and a plot area; all coordinates are in 560 x 360 logical px."""

    def __init__(self, title, subtitle="", scale=2):
        self.s = scale
        self.img = np.full((CH0 * scale, CW0 * scale, 3), 255, np.uint8)
        self.L, self.R, self.T, self.B = 68, 28, 84, 56
        self.text(title, 28, 32, 0.8, INK, bold=True)
        if subtitle:
            self.text(subtitle, 28, 58, 0.5, MUTED)

    # -- primitives (logical px) ------------------------------------------------------
    def text(self, s, x, y, size=0.5, color=INK, anchor="l", bold=False):
        gfx.text(self.img, s, x * self.s, y * self.s, size * self.s, color, anchor, bold)

    def line(self, p0, p1, w, color):
        s = self.s
        gfx.line(self.img, (p0[0] * s, p0[1] * s), (p1[0] * s, p1[1] * s), w * s, color)

    def poly(self, pts, w, color):
        gfx.polyline(self.img, [(x * self.s, y * self.s) for x, y in pts], w * self.s, color)

    def circle(self, x, y, r, color):
        gfx.fill_circle(self.img, x * self.s, y * self.s, r * self.s, color)

    def rect(self, x, y, w, h, color):
        s = self.s
        gfx.fill_rect(self.img, round(x * s), round(y * s), max(1, round(w * s)), max(1, round(h * s)), color)

    def rrect(self, x, y, w, h, r, color):
        s = self.s
        gfx.fill_rrect(self.img, round(x * s), round(y * s), round(w * s), round(h * s), round(r * s), color)

    # -- axes -----------------------------------------------------------------------------
    def mx(self, v):
        return self.L + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (CW0 - self.L - self.R)

    def my(self, v):
        return CH0 - self.B - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (CH0 - self.T - self.B)

    def axes(self, xlim, ylim, xticks, yticks, xlabels=None, ylabels=None):
        self.xlim, self.ylim = xlim, ylim
        for i, v in enumerate(yticks):
            y = self.my(v)
            self.line((self.L, y), (CW0 - self.R, y), 1, GRID)
            self.text(ylabels[i] if ylabels else f"{v:g}", self.L - 10, y, 0.46, MUTED, "r")
        for i, v in enumerate(xticks):
            self.text(xlabels[i] if xlabels else f"{v:g}", self.mx(v), CH0 - self.B + 22, 0.46, MUTED, "c")

    def baseline(self):
        self.line((self.L, self.my(self.ylim[0])), (CW0 - self.R, self.my(self.ylim[0])), 1.5, AXIS)

    def legend(self, items):
        cx = CW0 - 28
        for label, col in reversed(items):
            tw = gfx.text_size(label, 0.5)[0]
            self.text(label, cx - tw, 32, 0.5, INK)
            self.line((cx - tw - 34, 32), (cx - tw - 10, 32), 3, col)
            cx -= tw + 52


# =============================================================================
# Charts
# =============================================================================
def line_plot(scale=2):
    c = Chart("Sine and cosine", "Two functions on one set of axes", scale)
    xs = np.linspace(0, 2 * np.pi, 160)
    c.axes((0, 2 * np.pi), (-1.2, 1.2), [k * np.pi / 2 for k in range(5)], [-1, -0.5, 0, 0.5, 1],
           ["0", "pi/2", "pi", "3pi/2", "2pi"])
    c.poly([(c.mx(x), c.my(np.sin(x))) for x in xs], 3, COLORS[0])
    c.poly([(c.mx(x), c.my(np.cos(x))) for x in xs], 3, COLORS[1])
    c.baseline()
    c.legend([("sin(x)", COLORS[0]), ("cos(x)", COLORS[1])])
    return c.img


def bar_chart(scale=2):
    c = Chart("Quiz scores", "Average per topic (%)", scale)
    names, vals = ["Pixels", "Colour", "Threshold", "Homography"], [72, 58, 85, 64]
    c.axes((0, len(vals)), (0, 100), [], [0, 25, 50, 75, 100])
    slot = (CW0 - c.L - c.R) / len(vals)
    for i, (n, v) in enumerate(zip(names, vals)):
        bw = slot * 0.52
        x, y = c.L + slot * i + (slot - bw) / 2, c.my(v)
        h = c.my(0) - y
        c.rrect(x, y, bw, h, 6, COLORS[i % len(COLORS)])
        c.rect(x, y + h / 2, bw, h / 2, COLORS[i % len(COLORS)])        # square the bottom corners
        c.text(f"{v}", x + bw / 2, y - 12, 0.55, INK, "c", True)
        c.text(n, x + bw / 2, CH0 - c.B + 22, 0.46, MUTED, "c")
    c.baseline()
    return c.img


def histogram(scale=2, threshold=110):
    img = media.aurora(480, 320)
    gray = 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]
    counts, _ = np.histogram(gray, bins=32, range=(0, 256))
    pct = counts / counts.sum() * 100
    ymax = float(np.ceil(pct.max() / 10) * 10)
    c = Chart("Pixel histogram", "Share of pixels (%) per brightness bin", scale)
    c.axes((0, 256), (0, ymax), [0, 64, 128, 192, 255], nice_ticks(0, ymax, 4))
    bw = (CW0 - c.L - c.R) / 32
    for i, p in enumerate(pct):
        col = COLORS[0] if i * 8 + 4 > threshold else _h("C8C6C4")     # white after thresholding vs black
        c.rect(c.L + i * bw + 1, c.my(p), bw - 2, c.my(0) - c.my(p), col)
    x = c.mx(threshold)
    for y0 in range(int(c.my(ymax)), int(c.my(0)), 12):                 # dashed threshold line
        c.line((x, y0), (x, min(y0 + 6, c.my(0))), 2, COLORS[1])
    c.text(f"T = {threshold}", x + 8, c.my(ymax) + 10, 0.5, COLORS[1], "l", True)
    c.baseline()
    return c.img


def _pie(img, cx, cy, R, values, colors):
    """Anti-aliased pie: radial coverage x angular coverage (distance to each slice boundary)."""
    x0, y0, n = int(cx - R) - 1, int(cy - R) - 1, int(2 * R) + 3
    ys, xs = np.mgrid[y0:y0 + n, x0:x0 + n].astype(np.float32)
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    r = np.hypot(dx, dy)
    th = (np.arctan2(dy, dx) + np.pi / 2) % (2 * np.pi)                 # 0 = 12 o'clock, clockwise
    radial = np.clip(R - r + 0.5, 0, 1)
    ang = np.cumsum([0] + list(values)) / float(sum(values)) * 2 * np.pi
    for i, col in enumerate(colors[:len(values)]):
        cov = np.clip(0.5 + np.minimum(th - ang[i], ang[i + 1] - th) * r, 0, 1)
        gfx._blend(img, x0, y0, (radial * cov).astype(np.float32), col)


def pie_chart(scale=2):
    c = Chart("Study time", "How the course time is shared", scale)
    labels, vals = ["Lessons", "Practice", "Review", "Quiz"], [40, 30, 20, 10]
    cx, cy, R, s = 168, 222, 108, c.s
    _pie(c.img, cx * s, cy * s, R * s, vals, COLORS)
    ang = np.cumsum([0] + vals) / float(sum(vals)) * 2 * np.pi
    for a in ang[:-1]:                                                  # white separators
        c.line((cx, cy), (cx + R * np.sin(a), cy - R * np.cos(a)), 2.5, WHITE)
    for i, v in enumerate(vals):                                        # % inside the slices
        a = (ang[i] + ang[i + 1]) / 2
        k = 0.62 if v > 10 else 0.74                                    # small slice: label further out
        c.text(f"{v}%", cx + k * R * np.sin(a), cy - k * R * np.cos(a), 0.7 if v > 10 else 0.55, WHITE, "c", True)
    for i, (lab, v) in enumerate(zip(labels, vals)):                    # legend
        y = 160 + i * 38
        c.rrect(330, y - 8, 16, 16, 4, COLORS[i])
        c.text(lab, 358, y, 0.62, INK)
        c.text(f"{v}%", 520, y, 0.62, MUTED, "r", True)
    return c.img


def scatter_fit(scale=2):
    rng = np.random.default_rng(3)
    x = rng.uniform(0.3, 9.7, 36)
    y = 1.8 * x + 3 + rng.normal(0, 1.7, 36)
    m, b = np.polyfit(x, y, 1)                                          # least-squares line
    c = Chart("Line fitting", f"Least squares:  y = {m:.2f} x + {b:.2f}", scale)
    c.axes((0, 10), (0, 24), [0, 2, 4, 6, 8, 10], [0, 6, 12, 18, 24])
    c.line((c.mx(0), c.my(b)), (c.mx(10), c.my(m * 10 + b)), 3, COLORS[1])
    for xi, yi in zip(x, y):
        c.circle(c.mx(xi), c.my(yi), 4.5, COLORS[0])
    c.baseline()
    return c.img


PLOTS = [("Sine & cosine", line_plot), ("Bar chart", bar_chart), ("Histogram", histogram),
         ("Pie chart", pie_chart), ("Line fitting", scatter_fit)]


def render(i, scale=2):
    return PLOTS[i][1](scale)
