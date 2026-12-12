"""drawing.py - free-drawing engine: pen state, stroke layer, pen toolbar.

A DrawingLayer keeps a premultiplied-colour buffer P (HxWx3) and an alpha buffer A (HxW),
both uint8. Segments are painted as anti-aliased capsules (gfx.capsule_cov) with the
"over" operator; the eraser removes alpha. Strokes are also kept as point lists so that
undo (and a theme change) can simply repaint everything.
"""
import numpy as np

import gfx
import magic
from icons import draw_icon
from theme import T, mix
from ui import CustomButton, IconButton, elevate


class PenState:
    COLORS = ["ink", "red", "blue", "green", "amber"]
    WIDTHS = [3, 6, 12]
    ERASER_WIDTH = 30

    def __init__(self):
        self.color, self.width, self.erase = "ink", 6, False
        self.magic = True                    # Magic Ink: clean up shapes when the pen is lifted


class DrawingLayer:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.strokes, self.cur = [], None
        self._restore = None                 # strokes removed by the last scribble (right click = undo)
        self.magic_seq, self.magic_info = 0, None
        self._reset_buffers()

    def _reset_buffers(self):
        self.P = np.zeros((self.h, self.w, 3), np.uint8)
        self.A = np.zeros((self.h, self.w), np.uint8)
        self.bbox = None

    # -- painting ----------------------------------------------------------
    def _paint(self, s, p0, p1):
        width = PenState.ERASER_WIDTH if s["erase"] else s["w"]
        x0, y0, cov = gfx.capsule_cov(p0, p1, width)
        X0, Y0 = max(x0, 0), max(y0, 0)
        X1, Y1 = min(x0 + cov.shape[1], self.w), min(y0 + cov.shape[0], self.h)
        if X1 <= X0 or Y1 <= Y0:
            return
        c = cov[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        P, A = self.P[Y0:Y1, X0:X1], self.A[Y0:Y1, X0:X1]
        if s["erase"]:
            P[:] = (P * (1 - c[..., None])).astype(np.uint8)
            A[:] = (A * (1 - c)).astype(np.uint8)
        else:
            col = np.asarray(T.pen[s["key"]], np.float32)
            P[:] = (col * c[..., None] + P * (1 - c[..., None]) + 0.5).astype(np.uint8)
            A[:] = (255 * c + A * (1 - c) + 0.5).astype(np.uint8)
        bb = (X0, Y0, X1, Y1)
        self.bbox = bb if self.bbox is None else (min(self.bbox[0], bb[0]), min(self.bbox[1], bb[1]),
                                                  max(self.bbox[2], bb[2]), max(self.bbox[3], bb[3]))

    def begin(self, p, pen):
        self._restore = None
        self.cur = {"pts": [tuple(p)], "key": pen.color, "w": pen.width, "erase": pen.erase,
                    "magic": pen.magic and not pen.erase}
        self.strokes.append(self.cur)
        self._paint(self.cur, p, p)

    def extend(self, p):
        if self.cur is None:
            return
        last = self.cur["pts"][-1]
        if (p[0] - last[0]) ** 2 + (p[1] - last[1]) ** 2 < 2.0:
            return
        self.cur["pts"].append(tuple(p))
        self._paint(self.cur, last, p)

    def end(self):
        s, self.cur = self.cur, None
        if s is not None and s.get("magic") and len(s["pts"]) >= 8:
            self._magic(s)

    def _magic(self, s):
        """Magic Ink: replace a rough shape by the clean one (or erase ink under a scribble)."""
        res = magic.analyse(s["pts"])
        if res is None:
            return
        if res["kind"] == "scribble":
            gone = [o for o in self.strokes if o is not s and not o["erase"] and magic.covered(o["pts"], res["bbox"])]
            if not gone:
                return                                   # a scribble over nothing stays ink
            self.strokes = [o for o in self.strokes if o is not s and not any(o is g for g in gone)]
            self._restore = gone
            self.rerender()
            self.magic_info = {"kind": "scribble", "pts": [], "w": s["w"], "key": s["key"]}
        else:
            s["pts"] = res["pts"]
            self.rerender()
            self.magic_info = {"kind": res["kind"], "pts": res["pts"], "w": s["w"], "key": s["key"]}
        self.magic_seq += 1

    def undo(self):
        self.cur = None
        if self._restore:                                # undo a scribble-erase first
            self.strokes.extend(self._restore)
            self._restore = None
            self.rerender()
            return
        if self.strokes:
            self.strokes.pop()
            self.rerender()

    def clear(self):
        self.cur, self.strokes, self._restore = None, [], None
        self._reset_buffers()

    def rerender(self):
        """Repaint every stroke (after undo or a theme change)."""
        self._reset_buffers()
        for s in self.strokes:
            pts = s["pts"]
            if len(pts) == 1:
                self._paint(s, pts[0], pts[0])
            for a, b in zip(pts[:-1], pts[1:]):
                self._paint(s, a, b)

    def composite(self, frame, x, y):
        if self.bbox is None:
            return
        X0, Y0, X1, Y1 = self.bbox
        roi = frame[y + Y0:y + Y1, x + X0:x + X1]
        inv = 255 - self.A[Y0:Y1, X0:X1].astype(np.uint16)
        out = self.P[Y0:Y1, X0:X1].astype(np.uint16) + (roi.astype(np.uint16) * inv[..., None] + 127) // 255
        roi[:] = np.minimum(out, 255).astype(np.uint8)


def pen_toolbar(pen, layer, x, y, vertical=True, compact=False, size=38, gap=8):
    """Build the pen widgets. Returns (widgets, total_length_along_the_axis)."""
    items = []                                     # (kind, arg)
    items += [("color", k) for k in PenState.COLORS]
    if not compact:
        items += [("sep", None)] + [("width", w) for w in PenState.WIDTHS] + [("sep", None), ("eraser", None)]
    items += [("undo", None), ("clear", None)]
    widgets, pos = [], 0
    for kind, arg in items:
        if kind == "sep":
            pos += 10
            continue
        rect = (x, y + pos, size, size) if vertical else (x + pos, y, size, size)
        pos += size + gap
        widgets.append(_make_tool(kind, arg, rect, pen, layer))
    return widgets, pos - gap


def _make_tool(kind, arg, rect, pen, layer):
    if kind == "color":
        def paint(f, w, act, key=arg):
            x, y, ww, hh = w.rect
            cx, cy = x + ww / 2, y + hh / 2
            if w.hover or act:
                gfx.ring(f, cx, cy, 16, 2.5, T.accent if act else T.muted)
            gfx.fill_circle(f, cx, cy, 11, T.pen[key])

        def click(key=arg):
            layer.end(); pen.color, pen.erase = key, False
        return CustomButton(rect, paint, click, active=lambda key=arg: pen.color == key and not pen.erase)
    if kind == "width":
        def paint(f, w, act, wd=arg):
            x, y, ww, hh = w.rect
            gfx.fill_rrect(f, x, y, ww, hh, 12, T.surface2)
            gfx.stroke_rrect(f, x, y, ww, hh, 12, T.accent if act else T.border, 2 if act else 1)
            gfx.fill_circle(f, x + ww / 2, y + hh / 2, wd / 2 + 1, T.accent if act else T.text)

        def click(wd=arg):
            layer.end(); pen.width, pen.erase = wd, False
        return CustomButton(rect, paint, click, active=lambda wd=arg: pen.width == wd and not pen.erase)
    icon = {"eraser": "eraser", "undo": "undo", "clear": "trash"}[kind]

    def click():
        layer.end()
        if kind == "eraser":
            pen.erase = not pen.erase
        elif kind == "undo":
            layer.undo()
        else:
            layer.clear()
    return IconButton(rect, icon, click, active=(lambda: pen.erase) if kind == "eraser" else False, size=10)


# =============================================================================
# Floating pen tray (reference look): pen glyphs with the active one raised
# =============================================================================
def _pen_glyph(f, cx, top, color):
    """A pen seen from the front, tip up: tip cone, metal ferrule, coloured body."""
    gfx.fill_rrect(f, cx - 8, top + 21, 16, 28, 5, color)                       # body
    gfx.fill_rect(f, cx - 7, top + 14, 14, 8, mix(T.border, T.muted, 0.35))     # ferrule
    gfx.fill_convex(f, [(cx - 7, top + 15), (cx + 7, top + 15), (cx, top)], color)   # tip


def _eraser_glyph(f, cx, top):
    pink = mix(T.danger, (255, 255, 255), 0.55)
    gfx.fill_rrect(f, cx - 9, top + 8, 18, 40, 6, pink)
    gfx.fill_rect(f, cx - 9, top + 8, 18, 10, mix(T.border, T.muted, 0.2))
    gfx.fill_rrect(f, cx - 9, top + 8, 18, 6, 4, mix(T.border, T.muted, 0.2))


def pen_tray(pen, layer, cx, y, h=64):
    """Build the floating top tray. Returns (widgets, rect). Widget order (used by selftest):
    0-4 pens, 5 eraser, 6-8 widths, 9 undo, 10 clear."""
    slot, wbtn, gap = 50, 40, 6
    total = 6 * slot + 20 + 3 * wbtn + 2 * gap + 20 + 2 * wbtn + gap
    x0 = int(cx - total / 2) + 0
    widgets, x = [], x0
    for key in PenState.COLORS:
        def paint(f, w, act, key=key):
            rx, ry, rw, rh = w.rect
            top = ry + (5 if act else (9 if w.hover else 13))
            _pen_glyph(f, rx + rw / 2, top, T.pen[key])

        def click(key=key):
            layer.end(); pen.color, pen.erase = key, False
        widgets.append(CustomButton((x, y, slot, h), paint, click,
                                    active=lambda key=key: pen.color == key and not pen.erase))
        x += slot

    def paint_e(f, w, act):
        rx, ry, rw, rh = w.rect
        _eraser_glyph(f, rx + rw / 2, ry + (5 if act else (9 if w.hover else 13)))

    def click_e():
        layer.end(); pen.erase = not pen.erase
    widgets.append(CustomButton((x, y, slot, h), paint_e, click_e, active=lambda: pen.erase))
    x += slot + 20
    by = y + (h - wbtn) // 2
    for wd in PenState.WIDTHS:
        widgets.append(_make_tool("width", wd, (x, by, wbtn, wbtn), pen, layer))
        x += wbtn + gap
    x += 20 - gap
    widgets.append(_make_tool("undo", None, (x, by, wbtn, wbtn), pen, layer)); x += wbtn + gap
    widgets.append(_make_tool("clear", None, (x, by, wbtn, wbtn), pen, layer))
    rect = (x0 - 16, y, total + 32, h)
    return widgets, rect
