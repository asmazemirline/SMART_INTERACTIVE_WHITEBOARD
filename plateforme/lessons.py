"""lessons.py - lesson content. Each page = title + bullets + an illustration drawn with gfx.

To add a lesson: write a Page subclass (or reuse one) and append it to LESSONS.
`build()` may return extra widgets (e.g. a threshold selector); `draw()` paints the
illustration inside the rectangle `r` = (x, y, w, h).
"""
import numpy as np

import gfx
import media
from icons import draw_icon
from theme import T, mix
from ui import Button

_cache = {}


def _aurora_small():
    if "aurora" not in _cache:
        _cache["aurora"] = gfx.sample(media.aurora(720, 480), 0, 0, 720, 480, 232, 155)
    return _cache["aurora"]


def homography(src, dst):
    """3x3 matrix H mapping 4 source points to 4 destination points (DLT, 8 equations)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def apply_h(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


class Page:
    short, title, bullets = "", "", []

    def build(self, screen, r):
        return []

    def draw(self, f, r, screen):
        pass


# ---------------------------------------------------------------- lesson 1
class PixelsPage(Page):
    short = "Pixels"
    title = "An image is a grid of numbers"
    bullets = ["A grayscale image is a 2D array.",
               "Each pixel stores a brightness from 0 to 255.",
               "A computer 'sees' only these numbers."]
    yy, xx = np.mgrid[0:7, 0:10]
    data = np.clip(255 * np.exp(-((xx - 6.5) ** 2 / 9 + (yy - 3) ** 2 / 5)) + 14 * xx / 9, 0, 255).astype(int)

    def draw(self, f, r, screen):
        x, y, w, h = r
        cs = 46
        gx, gy = x + (w - cs * 10) // 2, y + 16
        peak = np.unravel_index(self.data.argmax(), self.data.shape)
        for i in range(7):
            for j in range(10):
                v = int(self.data[i, j])
                gfx.fill_rrect(f, gx + j * cs, gy + i * cs, cs - 3, cs - 3, 6, (v, v, v))
                if v > 200:                                   # keep bright cells visible on a white card
                    gfx.stroke_rrect(f, gx + j * cs, gy + i * cs, cs - 3, cs - 3, 6, T.border, 1)
                gfx.text(f, str(v), gx + j * cs + (cs - 3) / 2, gy + i * cs + (cs - 3) / 2, 0.4,
                         (20, 20, 20) if v > 130 else (235, 235, 235), "c")
        px, py = gx + peak[1] * cs, gy + peak[0] * cs
        gfx.stroke_rrect(f, px - 2, py - 2, cs + 1, cs + 1, 8, T.accent, 3)
        gfx.text(f, "One cell = one pixel  (0 = black, 255 = white)", x + w / 2, gy + 7 * cs + 26, 0.5, T.muted, "c")


class ChannelsPage(Page):
    short = "Channels"
    title = "Colour = three channels"
    bullets = ["A colour image stacks three arrays: Blue, Green, Red.",
               "Each channel is a grayscale image on its own.",
               "Mixing them gives every colour."]

    def draw(self, f, r, screen):
        x, y, w, h = r
        img = _aurora_small()
        tw, th = 232, 155
        gx, gy = x + (w - (2 * tw + 16)) // 2, y + 6
        tiles = [("Original", img)]
        for k, name in enumerate(("Blue", "Green", "Red")):
            t = np.zeros_like(img)
            t[..., k] = img[..., k]
            tiles.append((name + " channel", t))
        for n, (label, im) in enumerate(tiles):
            tx, ty = gx + (n % 2) * (tw + 16), gy + (n // 2) * (th + 36)
            gfx.blit_rounded(f, im, tx, ty, 12)
            gfx.text(f, label, tx + tw / 2, ty + th + 16, 0.5, T.muted, "c")


class ThresholdPage(Page):
    short = "Threshold"
    title = "Thresholding: find the object"
    bullets = ["Compare every pixel with a threshold T.",
               "Brighter than T becomes white, the rest black.",
               "This separates an object from the background."]

    def build(self, screen, r):
        screen.state.setdefault("T", 110)
        x, y, w, h = r
        out = []
        for i, t in enumerate((60, 110, 160)):
            out.append(Button((x + w / 2 - 170 + i * 118, y + h + 8, 106, 36), f"T = {t}",
                              on_click=lambda t=t: screen.state.__setitem__("T", t),
                              active=lambda t=t: screen.state["T"] == t, scale=0.55))
        return out

    def draw(self, f, r, screen):
        x, y, w, h = r
        img = _aurora_small()
        gray = 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]     # BGR -> gray
        t = screen.state["T"]
        binary = np.where(gray > t, 255, 0).astype(np.uint8)
        g3 = np.repeat(gray.astype(np.uint8)[..., None], 3, 2)
        b3 = np.repeat(binary[..., None], 3, 2)
        tw, th = 250, 167
        sx = x + (w - (2 * tw + 24)) // 2
        for n, (label, im) in enumerate((("Grayscale", g3), (f"Binary  (pixel > {t})", b3))):
            tx = sx + n * (tw + 24)
            big = gfx.sample(im, 0, 0, im.shape[1], im.shape[0], tw, th)
            gfx.blit_rounded(f, big, tx, y + 40, 12)
            gfx.text(f, label, tx + tw / 2, y + 40 + th + 18, 0.5, T.muted, "c")
        draw_icon(f, "next", x + w / 2, y + 40 + th / 2, 9, T.accent, 3)
        gfx.text(f, "mask = gray > T", x + w / 2, y + 12, 0.55, T.accent, "c")


# ---------------------------------------------------------------- lesson 2
QUAD = [(0.13, 0.20), (0.90, 0.08), (0.96, 0.88), (0.05, 0.80)]      # board as seen by the camera
CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]                            # board unit square (A B C D)


class CoordPage(Page):
    short = "Coordinates"
    title = "Two coordinate systems"
    bullets = ["The camera sees the board at an angle.",
               "Board origin: its upper-left corner, y pointing down.",
               "We need to map a pixel (u, v) to a board point (x, y)."]

    def draw(self, f, r, screen):
        x, y, w, h = r
        fw, fh = 218, 168
        lx, ly, rx, ry = x + 8, y + 40, x + w - fw - 8, y + 40
        gfx.text(f, "Camera image  (u, v)", lx + fw / 2, ly - 18, 0.52, T.muted, "c")
        gfx.text(f, "Board  (x, y)", rx + fw / 2, ry - 18, 0.52, T.muted, "c")
        gfx.fill_rrect(f, lx, ly, fw, fh, 12, T.surface2)
        gfx.fill_rrect(f, rx, ry, fw, fh, 12, T.surface2)
        quad = [(lx + qx * fw, ly + qy * fh) for qx, qy in QUAD]
        bx0, by0, bw, bh = rx + 26, ry + 24, fw - 52, fh - 48
        board = [(bx0 + cx * bw, by0 + cy * bh) for cx, cy in CORNERS]
        gfx.polyline(f, quad + [quad[0]], 3, T.accent)
        gfx.polyline(f, board + [board[0]], 3, T.accent)
        for i, name in enumerate("ABCD"):
            for pts, dx, dy in ((quad, 13 if i in (1, 2) else -13, -12 if i < 2 else 12),
                                (board, 13 if i in (1, 2) else -13, -12 if i < 2 else 12)):
                gfx.fill_circle(f, pts[i][0], pts[i][1], 5, T.accent2)
                gfx.text(f, name, pts[i][0] + dx, pts[i][1] + dy, 0.45, T.text, "c")
        # pointer example: a board point (0.55, 0.45) and where the camera sees it
        H = homography(CORNERS, QUAD)
        u, v = apply_h(H, [(0.55, 0.45)])[0]
        gfx.fill_circle(f, lx + u * fw, ly + v * fh, 6, T.danger)
        gfx.fill_circle(f, bx0 + 0.55 * bw, by0 + 0.45 * bh, 6, T.danger)
        # board axes
        gfx.line(f, (bx0, by0), (bx0 + 40, by0), 2, T.accent2)
        gfx.line(f, (bx0, by0), (bx0, by0 + 40), 2, T.accent2)
        gfx.text(f, "x", bx0 + 52, by0, 0.45, T.accent2, "c")
        gfx.text(f, "y", bx0, by0 + 52, 0.45, T.accent2, "c")
        draw_icon(f, "next", x + w / 2, ly + fh / 2, 10, T.accent, 3)
        gfx.text(f, "same point, two views", x + w / 2, ly + fh + 42, 0.52, T.muted, "c")


class HomographyPage(Page):
    short = "Homography"
    title = "Homography: pixels to board"
    bullets = ["A 3x3 matrix H maps camera pixels to the board.",
               "Four point pairs give eight equations.",
               "NumPy solves them: np.linalg.solve."]

    def draw(self, f, r, screen):
        x, y, w, h = r
        fw, fh = 218, 168
        lx, rx, gy = x + 8, x + w - fw - 8, y + 30
        gfx.fill_rrect(f, lx, gy, fw, fh, 12, T.surface2)
        gfx.fill_rrect(f, rx, gy, fw, fh, 12, T.surface2)
        H = homography(CORNERS, QUAD)
        bx0, by0, bw, bh = rx + 26, gy + 24, fw - 52, fh - 48
        n_x, n_y = 6, 4
        for i in range(n_x + 1):                       # vertical grid lines
            t = i / n_x
            a, b = (bx0 + t * bw, by0), (bx0 + t * bw, by0 + bh)
            gfx.line(f, a, b, 2, mix(T.muted, T.surface2, 0.35) if 0 < i < n_x else T.accent)
            p = apply_h(H, [(t, 0), (t, 1)])
            gfx.line(f, (lx + p[0][0] * fw, gy + p[0][1] * fh), (lx + p[1][0] * fw, gy + p[1][1] * fh), 2,
                     mix(T.muted, T.surface2, 0.35) if 0 < i < n_x else T.accent)
        for j in range(n_y + 1):                       # horizontal grid lines
            t = j / n_y
            a, b = (bx0, by0 + t * bh), (bx0 + bw, by0 + t * bh)
            gfx.line(f, a, b, 2, mix(T.muted, T.surface2, 0.35) if 0 < j < n_y else T.accent)
            p = apply_h(H, [(0, t), (1, t)])
            gfx.line(f, (lx + p[0][0] * fw, gy + p[0][1] * fh), (lx + p[1][0] * fw, gy + p[1][1] * fh), 2,
                     mix(T.muted, T.surface2, 0.35) if 0 < j < n_y else T.accent)
        gfx.text(f, "Camera view", lx + fw / 2, gy + fh + 18, 0.5, T.muted, "c")
        gfx.text(f, "Rectified board", rx + fw / 2, gy + fh + 18, 0.5, T.muted, "c")
        draw_icon(f, "back", x + w / 2, gy + fh / 2, 10, T.accent, 3)
        gfx.text(f, "H", x + w / 2, gy + fh / 2 - 26, 0.7, T.accent2, "c")
        gfx.fill_rrect(f, x + 8, gy + fh + 50, w - 16, 76, 12, T.surface2)
        gfx.text(f, "x = (h11 u + h12 v + h13) / (h31 u + h32 v + h33)", x + w / 2, gy + fh + 76, 0.5, T.text, "c")
        gfx.text(f, "y = (h21 u + h22 v + h23) / (h31 u + h32 v + h33)", x + w / 2, gy + fh + 102, 0.5, T.text, "c")


LESSONS = [
    dict(title="How a computer sees", subtitle="Pixels, colour channels and thresholding",
         pages=[PixelsPage(), ChannelsPage(), ThresholdPage()]),
    dict(title="From camera to board", subtitle="Coordinate systems and homography",
         pages=[CoordPage(), HomographyPage()]),
]
