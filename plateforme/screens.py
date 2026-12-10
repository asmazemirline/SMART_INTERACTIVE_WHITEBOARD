"""screens.py - every screen of the educational platform.

Navigation tree:
    Home (main menu)
     |- Lessons (submenu) -> Lesson viewer (page list + annotate)   | Practice -> Whiteboard
     |- Whiteboard (free drawing)
     |- Gallery (submenu) -> Image viewer (zoom)
     '- Settings

Interaction model (two remote buttons => two clicks):
    LEFT click  = activate whatever is under the pointer
    RIGHT click = "back" (contextual: previous page, zoom out, undo, ...)
"""
import os
import time

import numpy as np

import boards
import brand
import gfx
import lessons as L
import media
import notes
import plots
from drawing import pen_toolbar, pen_tray
from icons import draw_icon
from theme import T, mix
from ui import (Button, Card, CustomButton, IconButton, panel, elevate, dots, W, H, HEADER, FOOTER)


class Screen:
    crumb = ""

    def __init__(self, app):
        self.app = app
        self.widgets = []

    def hints(self):
        return "Select", "Back"

    def update(self, dt):
        pass

    def draw(self, f):
        pass

    def draw_widgets(self, f, widgets=None):
        for w in (self.widgets if widgets is None else widgets):
            w.hover = w.hit(self.app.pointer)
            w.draw(f)

    def click_widgets(self, pos, widgets=None):
        for w in reversed(self.widgets if widgets is None else widgets):
            if w.hit(pos):
                w.on_click()
                return True
        return False

    def click(self, button, pos):
        if button == "left":
            self.click_widgets(pos)
        else:
            self.app.back()


def _dots(f):
    dots(f, HEADER)


def _title(f, text, sub=""):
    gfx.text(f, text, 64, 118, 1.15, T.text)
    if sub:
        gfx.text(f, sub, 64, 152, 0.6, T.muted)


# =============================================================================
# Home
# =============================================================================
class Home(Screen):
    crumb = "Home"

    def __init__(self, app):
        super().__init__(app)
        cards = [("Lessons", "Guided lessons with pages and annotations", "book", lambda: app.go("lessons")),
                 ("Whiteboard", "Free drawing, sticky notes and Magic Ink", "pen", lambda: app.go("whiteboard")),
                 ("Gallery", "Show images and zoom into details", "image", lambda: app.go("gallery")),
                 ("Settings", "Theme, pointer and remote keys", "gear", lambda: app.go("settings"))]
        cw, ch, gap = 262, 290, 24
        x0 = (W - (4 * cw + 3 * gap)) // 2
        self.widgets = [Card((x0 + i * (cw + gap), 296, cw, ch), t, s, icon=ic, layout="v", on_click=cb)
                        for i, (t, s, ic, cb) in enumerate(cards)]

    def hints(self):
        return "Open", ""

    def draw(self, f):
        brand.logo(f, "hero", W / 2, 128, 104, "c")
        gfx.text(f, "SMART INTERACTIVE WHITEBOARD", W / 2, 202, 0.5, T.accent, "c", bold=True)
        gfx.text(f, "What shall we teach today?", W / 2, 244, 1.15, T.text, "c", bold=True)
        xs = np.linspace(W / 2 - 226, W / 2 + 226, 44)                    # hand-drawn gold underline
        gfx.polyline(f, [(x, 270 + 2.2 * np.sin(x * 0.045) - (x - W / 2) * 0.012) for x in xs], 3.5, T.accent, 0.9)
        self.draw_widgets(f)

    def click(self, button, pos):
        if button == "left":
            self.click_widgets(pos)


# =============================================================================
# Lessons list (submenu level 1)
# =============================================================================
class LessonsList(Screen):
    crumb = "Lessons"

    def __init__(self, app):
        super().__init__(app)
        x, w, h, gap, y0 = 64, W - 128, 112, 16, 190
        for i, ls in enumerate(L.LESSONS):
            self.widgets.append(Card((x, y0 + i * (h + gap), w, h), ls["title"], ls["subtitle"], layout="h",
                                     badge=i + 1, meta=f"{len(ls['pages'])} pages",
                                     on_click=lambda i=i: app.go("lesson", lesson_id=i)))
        n = len(L.LESSONS)
        self.widgets.append(Card((x, y0 + n * (h + gap), w, h), "Practice on the board",
                                 "Try it yourself with the free-drawing whiteboard", icon="pen", layout="h",
                                 meta="open", on_click=lambda: app.go("whiteboard")))

    def draw(self, f):
        _title(f, "Lessons", "Pick a lesson to start")
        self.draw_widgets(f)


# =============================================================================
# Lesson viewer
# =============================================================================
class LessonScreen(Screen):
    """Lesson page as floating cards on the dotted canvas:
    [page strip] [text card] [illustration card]      [prev | 1/3 | next]   (+ pen tray when annotating)"""
    CANVAS = (0, HEADER, W, H - HEADER)
    TEXT = (112, 112, 400, 476)
    ILLUS_CARD = (536, 112, 712, 476)
    NAV = (W - 240, 600, 216, 48)

    def __init__(self, app, lesson_id=0):
        super().__init__(app)
        self.lesson = L.LESSONS[lesson_id]
        self.lid = lesson_id
        self.crumb = self.lesson["title"]
        self.page_i = 0
        self.state = {}
        self.annotate = False
        ix, iy, iw, ih = self.ILLUS_CARD
        self.illus = (ix + (iw - 532) // 2, iy + 40, 532, 372)
        self._build()

    # -- structure -----------------------------------------------------------
    @property
    def pages(self):
        return self.lesson["pages"]

    @property
    def layer(self):
        return self.app.layer(("lesson", self.lid, self.page_i), W, H - HEADER)

    def goto(self, i):
        if 0 <= i < len(self.pages):
            self.layer.end()
            self.page_i = i
            self._build()

    def _build(self):
        """Widget order (selftest relies on it): page buttons, pen, prev, next, page widgets."""
        n = len(self.pages)
        sx, sy = 20, 112
        ws = []
        for i, pg in enumerate(self.pages):
            def paint(f, w, act, i=i, pg=pg):
                x, y, ww, hh = w.rect
                cx, cy = x + ww / 2, y + hh / 2
                if act:
                    gfx.fill_circle(f, cx, cy, 20, T.accent)
                elif w.hover:
                    gfx.fill_circle(f, cx, cy, 20, T.surface2)
                gfx.text(f, str(i + 1), cx, cy, 0.62, T.on_accent if act else T.text, "c", bold=act)
                if w.hover:                                   # tooltip with the page name
                    tw = gfx.text_size(pg.short, 0.5)[0] + 28
                    elevate(f, x + ww + 16, cy - 16, tw, 32, 16, 2)
                    gfx.fill_rrect(f, x + ww + 16, cy - 16, tw, 32, 16, T.text)
                    gfx.text(f, pg.short, x + ww + 30, cy, 0.5, T.surface)
            ws.append(CustomButton((sx + 10, sy + 10 + i * 50, 44, 44), paint,
                                   on_click=lambda i=i: self.goto(i), active=lambda i=i: self.page_i == i))
        y_end = sy + 10 + n * 50
        self.strip_rect = (sx, sy, 64, y_end + 10 + 44 + 10 - sy)
        ws.append(IconButton((sx + 10, y_end + 10, 44, 44), "pen", self._toggle_annotate,
                             active=lambda: self.annotate, size=11))
        nx, ny, nw, nh = self.NAV
        prev = IconButton((nx + 6, ny + 4, 40, 40), "back", lambda: self.goto(self.page_i - 1), size=10)
        prev.enabled = self.page_i > 0
        ws.append(prev)
        ws.append(Button((nx + nw - 46, ny + 4, 40, 40), icon="next", kind="solid", radius=20,
                         on_click=lambda: self.goto(self.page_i + 1)))
        ws += self.pages[self.page_i].build(self, self.illus)
        self.widgets = ws
        self.tools, self.tray_rect = pen_tray(self.app.pen, self.layer, W / 2, HEADER + 10)

    def _toggle_annotate(self):
        self.layer.end()
        self.annotate = not self.annotate

    # -- interaction ---------------------------------------------------------
    def hints(self):
        if self.annotate:
            return ("Lift pen" if self.layer.cur is not None else "Pen down"), \
                   ("Lift pen" if self.layer.cur is not None else "Undo")
        return "Select", "Previous page"

    def _local(self, p):
        return (p[0], p[1] - HEADER)

    @staticmethod
    def _inside(p, r):
        return r[0] <= p[0] < r[0] + r[2] and r[1] <= p[1] < r[1] + r[3]

    def _on_canvas(self, p):
        return (self._inside(p, self.CANVAS) and not self._inside(p, self.tray_rect)
                and not self._inside(p, self.strip_rect) and not self._inside(p, self.NAV))

    def update(self, dt):
        if self.layer.cur is not None:
            if self._inside(self.app.pointer, self.CANVAS):
                self.layer.extend(self._local(self.app.pointer))
            else:
                self.layer.end()

    def click(self, button, pos):
        if button == "left":
            if self.annotate and self.click_widgets(pos, self.tools):
                return
            if self.click_widgets(pos):
                return
            if self.annotate and self._on_canvas(pos):
                if self.layer.cur is None:
                    self.layer.begin(self._local(pos), self.app.pen)
                else:
                    self.layer.end()
        else:
            if self.layer.cur is not None:
                self.layer.end()
            elif self.annotate:
                self.layer.undo()
            elif self.page_i > 0:
                self.goto(self.page_i - 1)
            else:
                self.app.back()

    # -- drawing ---------------------------------------------------------------
    def _pill(self, f, r, rad):
        elevate(f, *r, rad, 2)
        gfx.fill_rrect(f, *r, rad, T.surface)
        gfx.stroke_rrect(f, *r, rad, T.border, 1)

    def draw(self, f):
        _dots(f)
        pg = self.pages[self.page_i]
        # text card
        tx, ty, tw, th = self.TEXT
        panel(f, tx, ty, tw, th, r=22)
        y = ty + 40
        gfx.text(f, f"LESSON {self.lid + 1}  /  PAGE {self.page_i + 1} OF {len(self.pages)}", tx + 32, y, 0.42,
                 T.accent, bold=True)
        y += 34
        for ln in gfx.wrap(self.lesson["title"], tw - 64, 0.56)[:2]:
            gfx.text(f, ln, tx + 32, y, 0.56, T.muted)
            y += 24
        y += 24
        for ln in gfx.wrap(pg.title, tw - 64, 0.95)[:3]:
            gfx.text(f, ln, tx + 32, y, 0.95, T.text)
            y += 36
        gfx.fill_rect(f, tx + 32, y - 8, 56, 3, T.accent)
        y += 34
        for b in pg.bullets:
            gfx.fill_circle(f, tx + 38, y, 5, T.accent)
            for ln in gfx.wrap(b, tw - 96, 0.7):
                gfx.text(f, ln, tx + 58, y, 0.7, T.text)
                y += 30
            y += 18
        # illustration card
        ix, iy, iw, ih = self.ILLUS_CARD
        panel(f, ix, iy, iw, ih, r=22)
        pg.draw(f, self.illus, self)
        # annotations sit on top of the cards, under the floating tools
        self.layer.composite(f, 0, HEADER)
        # floating tools
        self._pill(f, self.strip_rect, 20)
        gfx.fill_rect(f, 34, self.strip_rect[1] + self.strip_rect[3] - 76, 36, 1, T.border)
        self._pill(f, self.NAV, 24)
        nx, ny, nw, nh = self.NAV
        gfx.text(f, f"{self.page_i + 1} / {len(self.pages)}", nx + nw / 2 - 2, ny + nh / 2, 0.6, T.text, "c")
        self.draw_widgets(f)
        if self.annotate:
            self._pill(f, self.tray_rect, 22)
            self.draw_widgets(f, self.tools)
            self.app.pointer_tint = T.pen[self.app.pen.color] if self.layer.cur is not None else None


# =============================================================================
# Whiteboard
# =============================================================================
class Whiteboard(Screen):
    """Open canvas: screenshots/plots (scene) under the ink, floating pen tray (top), tool card (left).
    Widget order (selftest relies on it): tray 0-10, pointer 11, pen 12, insert 13, save 14."""
    crumb = "Whiteboard"
    CANVAS = (0, HEADER, W, H - HEADER)

    def __init__(self, app):
        super().__init__(app)
        cx, cy, cw, ch = self.CANVAS
        self.layer = app.layer("board", cw, ch)
        self.scene = app.scene
        self.mode = "pen"                                   # "pen" | "point" (select / move objects)
        tray, self.tray_rect = pen_tray(app.pen, self.layer, W / 2, cy + 18)
        lx, ly = 20, cy + 90
        self.left_rect = (lx, ly, 64, 10 + 6 * 48 - 4 + 10)
        bx = lx + 10
        left = [IconButton((bx, ly + 10, 44, 44), "cursor", lambda: self._set_mode("point"),
                           active=lambda: self.mode == "point", size=11),
                IconButton((bx, ly + 58, 44, 44), "pen", lambda: self._set_mode("pen"),
                           active=lambda: self.mode == "pen", size=11),
                IconButton((bx, ly + 106, 44, 44), "plus", self._insert, size=11),
                IconButton((bx, ly + 154, 44, 44), "save", self._save, size=11),
                IconButton((bx, ly + 202, 44, 44), "sparkle", self._toggle_magic,
                           active=lambda: self.app.pen.magic, size=11),
                IconButton((bx, ly + 250, 44, 44), "note", self._toggle_notes,
                           active=lambda: self.note_menu_open, size=11)]
        self.widgets = tray + left
        self.ctx, self.ctx_rect = [], None
        self.note_menu_open, self.menu, self.menu_rect = False, [], None
        self._magic_seen, self._magic_fx = self.layer.magic_seq, None
        self._build_menu(lx + 74, ly + 10 + 6 * 48 - 4 + 10)

    # -- actions ---------------------------------------------------------------------------
    def _set_mode(self, m):
        self.layer.end()
        if m == "pen":
            self.scene.deselect()
        self.mode = m

    def _toggle_magic(self):
        self.layer.end()
        pen = self.app.pen
        pen.magic = not pen.magic
        self.app.toast("Magic Ink " + ("on: shapes are tidied when you lift the pen" if pen.magic else "off"))

    def _toggle_notes(self):
        self.layer.end()
        self.note_menu_open = not self.note_menu_open

    def _build_menu(self, x, bottom):
        """Sticky-note picker: one pastel chip per note type."""
        n, ch, gap = len(notes.NOTES), 46, 6
        h = 20 + n * (ch + gap) - gap
        self.menu_rect = (x, bottom - h, 196, h)
        self.menu = []
        for i, (label, colour) in enumerate(notes.NOTES):
            def paint(f, w, act, label=label, colour=colour):
                rx, ry, rw, rh = w.rect
                gfx.fill_rrect(f, rx, ry, rw, rh, 10, T.note[colour])
                gfx.stroke_rrect(f, rx, ry, rw, rh, 10, T.accent if w.hover else mix(T.note[colour], (0, 0, 0), 0.2),
                                 3 if w.hover else 1)
                gfx.text(f, label, rx + 16, ry + rh / 2, 0.95, notes.INK, hand=True)
            self.menu.append(CustomButton((x + 10, bottom - h + 10 + i * (ch + gap), 176, ch), paint,
                                          lambda l=label, c=colour: self._add_note(l, c)))

    def _add_note(self, label, colour):
        self.note_menu_open = False
        p = self._local(self.app.pointer)
        self.scene.add_new(label, "note", notes.make_note(label, colour), p, width=210)

    def _insert(self):
        self.layer.end()
        self.app.go("library")

    def _save(self):
        self.layer.end()
        folder = boards.save_board(self.app)
        self.app.toast("Board saved: saves/" + os.path.basename(folder))

    # -- helpers -----------------------------------------------------------------------------
    def hints(self):
        sc = self.scene
        if self.mode == "point":
            if sc.grabbed:
                return "Drop here", "Cancel move"
            if sc.selected:
                return "Grab / select", "Deselect"
            return "Select / grab", "Back"
        down = self.layer.cur is not None
        return ("Lift pen" if down else "Pen down"), ("Lift pen" if down else "Undo")

    def _local(self, p):
        return (p[0] - self.CANVAS[0], p[1] - self.CANVAS[1])

    @staticmethod
    def _inside(p, r):
        return r is not None and r[0] <= p[0] < r[0] + r[2] and r[1] <= p[1] < r[1] + r[3]

    def _on_canvas(self, p):
        return (self._inside(p, self.CANVAS) and not self._inside(p, self.tray_rect)
                and not self._inside(p, self.left_rect)
                and not (self.note_menu_open and self._inside(p, self.menu_rect)))

    def _build_ctx(self):
        """Context bar (- / + / delete) next to the selected object."""
        o, sc = self.scene.selected, self.scene
        if o is None or sc.grabbed or self.mode != "point":
            self.ctx, self.ctx_rect = [], None
            return
        bw, bh = 160, 56
        x = min(max(o.x + o.w / 2 - bw / 2, 100), W - bw - 16)
        top = self.tray_rect[1] + self.tray_rect[3] + 8              # never cover the pen tray
        bottom = H - bh - 60
        above, below = o.y + HEADER - bh - 14, o.y + HEADER + o.h + 14
        if above >= top:
            y = above
        elif below <= bottom:
            y = below
        else:                                                        # object fills the canvas: sit inside it
            y = min(max(o.y + HEADER + 14, top), bottom)
        x, y = int(x), int(y)
        self.ctx_rect = (x, y, bw, bh)
        self.ctx = [IconButton((x + 10, y + 6, 44, 44), "minus", lambda: sc.scale_selected(1 / 1.18)),
                    IconButton((x + 58, y + 6, 44, 44), "plus", lambda: sc.scale_selected(1.18)),
                    IconButton((x + 106, y + 6, 44, 44), "trash", sc.remove_selected)]

    # -- interaction -----------------------------------------------------------------------------
    def update(self, dt):
        sc = self.scene
        if sc.grabbed and self.mode != "point":             # object just inserted from the Library
            self.layer.end()
            self.mode = "point"
        if sc.grabbed:
            sc.drag_to(self._local(self.app.pointer))
        if self.layer.cur is not None:
            if self._inside(self.app.pointer, self.CANVAS):
                self.layer.extend(self._local(self.app.pointer))
            else:
                self.layer.end()

    def click(self, button, pos):
        sc = self.scene
        if self.note_menu_open:
            if button != "left":
                self.note_menu_open = False               # right click closes the picker
                return
            if self.click_widgets(pos, self.menu):
                return
            if not self.widgets[16].hit(pos):         # click elsewhere: close it, the click still works
                self.note_menu_open = False
        if button == "left":
            if self.click_widgets(pos):
                return
            if self.mode == "pen":
                if self._on_canvas(pos):
                    if self.layer.cur is None:
                        self.layer.begin(self._local(pos), self.app.pen)
                    else:
                        self.layer.end()
                return
            if sc.grabbed:
                sc.drop()
                return
            if sc.selected and self.click_widgets(pos, self.ctx):
                return
            if self._on_canvas(pos):
                hit = sc.hit(self._local(pos))
                if hit is not None:
                    sc.grab(hit, self._local(pos))
                else:
                    sc.deselect()
        elif self.layer.cur is not None:
            self.layer.end()
        elif self.mode == "pen":
            self.layer.undo()
        elif sc.grabbed:
            sc.cancel()
        elif sc.selected:
            sc.deselect()
        else:
            self.app.back()

    # -- drawing -------------------------------------------------------------------------------------
    def _pill(self, f, r, rad):
        elevate(f, *r, rad, 2)
        gfx.fill_rrect(f, *r, rad, T.surface)
        gfx.stroke_rrect(f, *r, rad, T.border, 1)

    MAGIC_NAMES = {"line": "Straight line", "circle": "Circle", "ellipse": "Ellipse", "rect": "Rectangle",
                   "triangle": "Triangle", "scribble": "Scribble erased - right-click to undo"}

    def _draw_magic(self, f, cx, cy):
        """Gold glow on the shape Magic Ink just cleaned up + a small label."""
        lay = self.layer
        if lay.magic_seq != self._magic_seen:
            self._magic_seen = lay.magic_seq
            self._magic_fx = (lay.magic_info, self.app.t)
        if not self._magic_fx:
            return
        info, t0 = self._magic_fx
        e = (self.app.t - t0) / 1.6
        if e >= 1:
            self._magic_fx = None
            return
        pts = [(x + cx, y + cy) for x, y in info["pts"]]
        if len(pts) > 1 and e < 0.6:
            k = 1 - e / 0.6
            gfx.polyline(f, pts, info["w"] + 4 + 8 * k, T.accent, 0.26 * k)
        label = "Magic Ink  -  " + self.MAGIC_NAMES[info["kind"]]
        tw = gfx.text_size(label, 0.5)[0] + 54
        if pts:
            ax, ay = np.mean([p[0] for p in pts]), min(p[1] for p in pts) - 34
        else:
            ax, ay = self.app.pointer[0], self.app.pointer[1] - 50
        x0 = int(min(max(ax - tw / 2, 100), W - tw - 16))
        y0 = int(min(max(ay, cy + 90), H - 120))
        self._pill(f, (x0, y0, tw, 32), 16)
        draw_icon(f, "sparkle", x0 + 20, y0 + 16, 8, T.accent, 2)
        gfx.text(f, label, x0 + 38, y0 + 16, 0.5, T.text)

    def draw(self, f):
        cx, cy, cw, ch = self.CANVAS
        _dots(f)
        if not self.layer.strokes and self.scene.is_empty and self.mode == "pen":
            gfx.text(f, "Left-click to put the pen down, move, left-click to lift it.", W / 2, cy + ch / 2 - 22,
                     0.72, T.muted, "c")
            gfx.text(f, "Draw a circle, a box or a line: Magic Ink tidies it up.", W / 2, cy + ch / 2 + 22,
                     1.1, T.accent, "c", hand=True)
            gfx.text(f, "+ inserts a screenshot or a chart, the note button adds a sticky note.", W / 2, cy + ch / 2 + 62,
                     0.55, T.muted, "c")
        self.scene.draw(f, cy)
        self.layer.composite(f, cx, cy)
        self._build_ctx()
        self._pill(f, self.tray_rect, 22)
        self._pill(f, self.left_rect, 20)
        if self.note_menu_open:
            self._pill(f, self.menu_rect, 18)
        if self.ctx_rect:
            self._pill(f, self.ctx_rect, 20)
        self.draw_widgets(f)
        if self.note_menu_open:
            self.draw_widgets(f, self.menu)
        if self.ctx:
            self.draw_widgets(f, self.ctx)
        self._draw_magic(f, cx, cy)
        # state chip (top right)
        pen, down = self.app.pen, self.layer.cur is not None
        if self.mode == "pen":
            label = "PEN DOWN" if down else "PEN UP"
        else:
            label = "MOVING" if self.scene.grabbed else "POINTER"
        pw = gfx.text_size(label, 0.45)[0] + 48
        px = W - pw - 24
        self._pill(f, (px, cy + 20, pw, 32), 16)
        gfx.fill_circle(f, px + 20, cy + 36, 6, (T.pen[pen.color] if down and not pen.erase else T.muted))
        gfx.text(f, label, px + 36, cy + 36, 0.45, T.text if (down or self.scene.grabbed) else T.muted)
        if down:
            self.app.pointer_tint = T.muted if pen.erase else T.pen[pen.color]


# =============================================================================
# Gallery (submenu) + image viewer with zoom
# =============================================================================
class Gallery(Screen):
    crumb = "Gallery"

    def __init__(self, app):
        super().__init__(app)
        items = app.gallery()
        cw, ch, gap = 352, 236, 24
        rows = 1 if len(items) <= 3 else 2
        y0 = 190 if rows == 1 else 168
        for i, it in enumerate(items):
            r, c = divmod(i, 3)
            n_in_row = min(3, len(items) - r * 3)
            x0 = (W - (n_in_row * cw + (n_in_row - 1) * gap)) // 2
            img = it.get()
            ih, iw = img.shape[:2]
            self.widgets.append(Card((x0 + c * (cw + gap), y0 + r * (ch + 18), cw, ch), it.name, layout="thumb",
                                     meta=f"{iw} x {ih}", thumb=media.thumb(img, cw - 24, ch - 24 - 40),
                                     on_click=lambda i=i: app.go("viewer", index=i)))

    def draw(self, f):
        _title(f, "Gallery", "Choose an image, then click on it to zoom in")
        self.draw_widgets(f)


class ImageViewer(Screen):
    PANEL = (32, 84, 1216, 520)

    def __init__(self, app, index=0):
        super().__init__(app)
        self.items = app.gallery()
        self.index = index % len(self.items)
        item = self.items[self.index]
        self.crumb = item.name
        self.img = item.get()
        ih, iw = self.img.shape[:2]
        px, py, pw, ph = self.PANEL
        self.s0 = min(pw / iw, ph / ih)                      # scale that fits the whole image
        self.z, self.tz = 1.0, 1.0
        self.cx = self.tcx = iw / 2
        self.cy = self.tcy = ih / 2
        self._key, self._out = None, None
        by = py + ph + 16
        x = (W - 640) // 2                                   # 640 = total width of the control row
        self.zoom_label_x = x + 130 + 12 + 56 + 12 + 42
        self.widgets = [
            Button((x, by, 130, 44), "Image", icon="back", on_click=lambda: self.other(-1)),
            Button((x + 142, by, 56, 44), icon="minus", on_click=lambda: self.zoom_by(1 / 1.6)),
            Button((x + 142 + 56 + 12 + 84 + 12, by, 56, 44), icon="plus", on_click=lambda: self.zoom_by(1.6)),
            Button((x + 142 + 56 + 12 + 84 + 12 + 68, by, 124, 44), "Reset", icon="fit", on_click=self.reset),
            Button((x + 640 - 130, by, 130, 44), "Image", icon="next", on_click=lambda: self.other(1)),
        ]

    # -- view maths ------------------------------------------------------------
    def _view(self, z, cx, cy):
        ih, iw = self.img.shape[:2]
        px, py, pw, ph = self.PANEL
        s = self.s0 * z
        vw, vh = pw / s, ph / s
        cx = iw / 2 if vw >= iw else min(max(cx, vw / 2), iw - vw / 2)
        cy = ih / 2 if vh >= ih else min(max(cy, vh / 2), ih - vh / 2)
        return s, cx, cy, vw, vh

    def zoom_by(self, k):
        self.tz = float(np.clip(self.tz * k, 1.0, 16.0))
        if self.tz <= 1.001:
            self.reset()

    def reset(self):
        ih, iw = self.img.shape[:2]
        self.tz, self.tcx, self.tcy = 1.0, iw / 2, ih / 2

    def other(self, d):
        self.app.replace("viewer", index=self.index + d)

    # -- interaction -------------------------------------------------------------
    def hints(self):
        return "Zoom in here", ("Zoom out" if self.tz > 1.001 else "Back")

    def click(self, button, pos):
        px, py, pw, ph = self.PANEL
        if button == "left":
            if self.click_widgets(pos):
                return
            if px <= pos[0] < px + pw and py <= pos[1] < py + ph:
                s, cx, cy, vw, vh = self._view(self.z, self.cx, self.cy)
                self.tcx = cx - vw / 2 + (pos[0] - px) / s            # clicked image point becomes the centre
                self.tcy = cy - vh / 2 + (pos[1] - py) / s
                self.tz = float(min(self.tz * 1.6, 16.0))
        else:
            if self.tz > 1.001:
                self.zoom_by(1 / 1.6)
            else:
                self.app.back()

    def update(self, dt):
        a = 1 - np.exp(-dt * 12)
        self.z += (self.tz - self.z) * a
        self.cx += (self.tcx - self.cx) * a
        self.cy += (self.tcy - self.cy) * a
        if abs(self.tz - self.z) < 0.003 and abs(self.tcx - self.cx) < 0.3 and abs(self.tcy - self.cy) < 0.3:
            self.z, self.cx, self.cy = self.tz, self.tcx, self.tcy

    # -- drawing -------------------------------------------------------------------
    def draw(self, f):
        px, py, pw, ph = self.PANEL
        panel(f, px, py, pw, ph, r=18, fill=T.canvas)
        s, cx, cy, vw, vh = self._view(self.z, self.cx, self.cy)
        moving = abs(self.tz - self.z) > 0.003 or abs(self.tcx - self.cx) > 0.3 or abs(self.tcy - self.cy) > 0.3
        key = (round(s, 4), round(cx, 2), round(cy, 2), moving)
        if key != self._key:
            ih, iw = self.img.shape[:2]
            x0, y0 = cx - vw / 2, cy - vh / 2
            sx0, sx1, sy0, sy1 = max(x0, 0), min(x0 + vw, iw), max(y0, 0), min(y0 + vh, ih)
            dx0, dx1 = int(round((sx0 - x0) * s)), int(round((sx1 - x0) * s))
            dy0, dy1 = int(round((sy0 - y0) * s)), int(round((sy1 - y0) * s))
            self._out = (dx0, dy0, gfx.sample(self.img, sx0, sy0, sx1, sy1, dx1 - dx0, dy1 - dy0, nearest=moving))
            self._key = key
        dx, dy, out = self._out
        gfx.blit(f, out, px + dx, py + dy)
        gfx.stroke_rrect(f, px, py, pw, ph, 18, T.border, 1)
        ih, iw = self.img.shape[:2]
        chip = f"{self.items[self.index].name}   {iw} x {ih} px"
        cw = gfx.text_size(chip, 0.5)[0] + 32
        gfx.fill_rrect(f, px + 16, py + 16, cw, 32, 16, T.surface, 0.85)
        gfx.text(f, chip, px + 32, py + 32, 0.5, T.text)
        self.draw_widgets(f)
        gfx.text(f, f"{int(round(self.z * 100))}%", self.zoom_label_x, py + ph + 38, 0.66, T.accent, "c")


# =============================================================================
# Settings
# =============================================================================
class Settings(Screen):
    crumb = "Settings"
    L1, L2, CW = 64, 656, 560

    def __init__(self, app):
        super().__init__(app)
        self.confirm_until = 0.0
        L1, L2 = self.L1, self.L2

        def chip(x, y, label, cb, act, cw=128):
            return Button((x, y, cw, 44), label, on_click=cb, active=act)

        self.widgets = [
            chip(L1 + 24, 168, "Dark", lambda: app.set_theme("dark"), lambda: T.name == "dark"),
            chip(L1 + 164, 168, "Light", lambda: app.set_theme("light"), lambda: T.name == "light"),
        ]
        for i, (label, k) in enumerate((("Off", 1.0), ("Light", 0.6), ("Strong", 0.25))):
            self.widgets.append(chip(L1 + 24 + i * 140, 342, label, lambda k=k: app.set_smoothing(k),
                                     lambda k=k: abs(app.cfg["smoothing"] - k) < 0.01))
        self.reset_btn = Button((L1 + 24, 518, 270, 46), "Reset application", icon="undo", on_click=self._reset)
        self.widgets += [
            self.reset_btn,
            Button((L1 + 310, 518, 140, 46), "Quit", on_click=app.request_quit),
            Button((L2 + 24, 392, 240, 44), "Learn NEXT key", on_click=lambda: app.learn("left"),
                   active=lambda: app.learning == "left"),
            Button((L2 + 280, 392, 256, 44), "Learn PREVIOUS key", on_click=lambda: app.learn("right"),
                   active=lambda: app.learning == "right"),
        ]

    def _reset(self):
        if self.app.t < self.confirm_until:
            self.app.reset()
        else:
            self.confirm_until = self.app.t + 3.0

    def draw(self, f):
        L1, L2, w, app = self.L1, self.L2, self.CW, self.app
        self.reset_btn.label = "Click again to confirm" if app.t < self.confirm_until else "Reset application"
        for (y, h, title, note) in ((96, 150, "Appearance", "Dark glows on the board; light looks like paper."),
                                    (270, 150, "Pointer smoothing", "Steadier dot, slightly slower response."),
                                    (444, 150, "System", "Reset clears drawings and returns home.")):
            panel(f, L1, y, w, h)
            gfx.text(f, title.upper(), L1 + 24, y + 28, 0.42, T.accent, bold=True)
            gfx.text(f, note, L1 + 24, y + h - 20, 0.48, T.muted)
        panel(f, L2, 96, w, 498)
        gfx.text(f, "REMOTE CONTROL", L2 + 24, 124, 0.42, T.accent, bold=True)
        gfx.text(f, "Press a remote button to read its key code.", L2 + 24, 156, 0.58, T.muted)
        code = "-" if app.last_key is None else str(app.last_key)
        gfx.text(f, "LAST KEY CODE", L2 + 24, 208, 0.42, T.muted, bold=True)
        gfx.text(f, code, L2 + 24, 256, 1.6, T.text)
        act = app.action_for(app.last_key)
        gfx.text(f, {"left": "-> LEFT click", "right": "-> RIGHT click"}.get(act, "not mapped"),
                 L2 + 24, 306, 0.7, T.accent if act else T.muted)
        st = "on" if (app.remote and app.remote.available) else "off (pip install pynput)"
        gfx.text(f, f"Global listener: {st} last VK: {'-' if app.last_vk is None else app.last_vk}",
                 L2 + 24, 336, 0.44, T.muted)
        if app.learning:
            gfx.text(f, "Now press the remote button ...   (Esc = cancel)", L2 + 24, 356, 0.55, T.accent2)
        keys = app.cfg["keys"]
        gfx.text(f, "NEXT      = left click    " + ", ".join(map(str, keys["left"][:3])), L2 + 24, 478, 0.52, T.text)
        gfx.text(f, "PREVIOUS  = right click   " + ", ".join(map(str, keys["right"][:3])), L2 + 24, 512, 0.52, T.text)
        gfx.text(f, "Saved in config.json", L2 + 24, 566, 0.46, T.muted)
        self.draw_widgets(f)


# =============================================================================
# Library: insert screenshots / charts, open saved boards
# =============================================================================
class Library(Screen):
    crumb = "Insert"
    PER_PAGE = 8
    CW, CH, GAP = 272, 200, 24
    TABS = [("images", "Images"), ("plots", "Charts"), ("boards", "Saved boards")]

    def __init__(self, app, tab="images"):
        super().__init__(app)
        self.tab, self.page = tab, 0
        self._build()

    def hints(self):
        return "Choose", "Back"

    # -- data -----------------------------------------------------------------------------
    def _entries(self):
        if self.tab == "images":
            return [("img", p, os.path.splitext(os.path.basename(p))[0][:24]) for p, _ in boards.inbox_files()]
        if self.tab == "plots":
            return [("plot", i, name) for i, (name, _) in enumerate(plots.PLOTS)]
        return [("board", d, label[:24]) for d, label, _ in boards.list_boards()]

    def _thumb(self, kind, ident):
        """(thumbnail, caption) - cached per file stamp and theme."""
        tw, th = self.CW - 24, self.CH - 24 - 40
        stamp = 0
        if kind == "img":
            stamp = os.path.getmtime(ident)
        elif kind == "board":
            stamp = os.path.getmtime(os.path.join(ident, "board.json"))
        key = (kind, ident, stamp, T.name)
        cache = self.app.thumbs
        if key not in cache:
            ent = None
            if kind == "img":
                img = boards.load_image(ident)
                if img is not None:
                    ent = (media.thumb_contain(img, tw, th, T.surface2), f"{img.shape[1]} x {img.shape[0]}")
            elif kind == "plot":
                ent = (media.thumb_contain(plots.render(ident, 1), tw, th, T.surface2), "chart")
            else:
                img = boards.load_image(os.path.join(ident, "board.png"))
                if img is not None:
                    ent = (media.thumb_contain(img, tw, th, T.surface2), time.strftime("%d %b %Y", time.localtime(stamp)))
            cache[key] = ent
        return cache[key]

    # -- layout --------------------------------------------------------------------------------
    def _build(self):
        app = self.app
        entries = self._entries()
        self.pages = max(1, -(-len(entries) // self.PER_PAGE))
        self.page = min(self.page, self.pages - 1)
        ws = [Button((64 + i * 136 + (24 if i == 2 else 0), 88, 124 + (24 if i == 2 else 0), 40), label,
                     active=lambda t=t: self.tab == t, on_click=lambda t=t: self._set_tab(t))
              for i, (t, label) in enumerate(self.TABS)]
        self.tabs = ws[:]
        ws.append(Button((W - 64 - 124, 88, 124, 40), "Refresh", icon="undo", on_click=self._refresh))
        if self.pages > 1:
            prev = IconButton((W - 64 - 124 - 150, 88, 40, 40), "back", lambda: self._flip(-1))
            nxt = IconButton((W - 64 - 124 - 50, 88, 40, 40), "next", lambda: self._flip(1))
            prev.enabled, nxt.enabled = self.page > 0, self.page < self.pages - 1
            ws += [prev, nxt]
        self.cards = []
        x0 = (W - (4 * self.CW + 3 * self.GAP)) // 2
        for n, (kind, ident, title) in enumerate(entries[self.page * self.PER_PAGE:(self.page + 1) * self.PER_PAGE]):
            ent = self._thumb(kind, ident)
            if ent is None:
                continue
            r, c = divmod(len(self.cards), 4)
            rect = (x0 + c * (self.CW + self.GAP), 184 + r * (self.CH + 16), self.CW, self.CH)
            self.cards.append(Card(rect, title, layout="thumb", meta=ent[1], thumb=ent[0],
                                   on_click=lambda k=kind, i=ident, t=title: self._choose(k, i, t)))
        self.widgets = ws + self.cards

    def _set_tab(self, t):
        self.tab, self.page = t, 0
        self._build()

    def _flip(self, d):
        self.page += d
        self._build()

    def _refresh(self):
        self._build()

    # -- actions -----------------------------------------------------------------------------------
    def _center(self):
        return (float(self.app.pointer[0]), float(self.app.pointer[1]) - HEADER)

    def _choose(self, kind, ident, title):
        app = self.app
        if kind == "img":
            img = boards.load_image(ident)
            if img is None:
                app.toast("Could not read this image")
                return
            app.scene.add_new(title, "image", img, self._center())
        elif kind == "plot":
            app.scene.add_new(title, "plot", plots.render(ident, 2), self._center())
        else:
            boards.load_board(app, ident)
            app.toast("Board opened")
        app.back()

    # -- drawing ---------------------------------------------------------------------------------------
    def draw(self, f):
        _dots(f)
        notes = {"images": "Drop screenshots into the inbox folder, then press Refresh.",
                 "plots": "Ready-made charts, drawn from scratch with NumPy.",
                 "boards": "Open a saved board (the current one is autosaved first)."}
        gfx.text(f, notes[self.tab], 64, 158, 0.58, T.muted)
        if self.pages > 1:
            gfx.text(f, f"page {self.page + 1} / {self.pages}", W - 64 - 124 - 164, 108, 0.5, T.muted, "r")
        if not self.cards:
            panel(f, 64, 184, W - 128, 200, r=22)
            if self.tab == "images":
                gfx.text(f, "No images yet", W / 2, 250, 0.95, T.text, "c")
                gfx.text(f, "Copy your course screenshots into:", W / 2, 296, 0.6, T.muted, "c")
                gfx.text(f, boards.INBOX[-70:], W / 2, 330, 0.55, T.accent, "c")
            else:
                gfx.text(f, "No saved boards yet", W / 2, 270, 0.95, T.text, "c")
                gfx.text(f, "Use the save button on the whiteboard.", W / 2, 316, 0.6, T.muted, "c")
        self.draw_widgets(f)


REGISTRY = {"home": Home, "lessons": LessonsList, "lesson": LessonScreen, "whiteboard": Whiteboard,
            "gallery": Gallery, "library": Library, "viewer": ImageViewer, "settings": Settings}
