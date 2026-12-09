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
import numpy as np

import gfx
import lessons as L
import media
from drawing import pen_toolbar
from icons import draw_icon
from theme import T, mix
from ui import (Button, Card, CustomButton, panel, W, H, HEADER, FOOTER)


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
                 ("Whiteboard", "Free drawing: pens, colours, eraser", "pen", lambda: app.go("whiteboard")),
                 ("Gallery", "Show images and zoom into details", "image", lambda: app.go("gallery")),
                 ("Settings", "Theme, pointer and remote keys", "gear", lambda: app.go("settings"))]
        cw, ch, gap = 262, 290, 24
        x0 = (W - (4 * cw + 3 * gap)) // 2
        self.widgets = [Card((x0 + i * (cw + gap), 296, cw, ch), t, s, icon=ic, layout="v", on_click=cb)
                        for i, (t, s, ic, cb) in enumerate(cards)]

    def hints(self):
        return "Open", ""

    def draw(self, f):
        gfx.text(f, "SMART INTERACTIVE WHITEBOARD", W / 2, 150, 0.6, T.accent, "c", bold=True)
        gfx.text(f, "What shall we teach today?", W / 2, 212, 1.6, T.text, "c")
        gfx.text(f, "Point at a card and press the remote.", W / 2, 258, 0.62, T.muted, "c")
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
    SIDE = (32, 88, 240, 560)
    MAIN = (296, 88, 952, 560)

    def __init__(self, app, lesson_id=0):
        super().__init__(app)
        self.lesson = L.LESSONS[lesson_id]
        self.lid = lesson_id
        self.crumb = self.lesson["title"]
        self.page_i = 0
        self.state = {}
        self.annotate = False
        mx, my, mw, mh = self.MAIN
        self.illus = (mx + 392, my + 80, 532, 372)
        self._layers = {}
        self._build()

    # -- structure -----------------------------------------------------------
    @property
    def pages(self):
        return self.lesson["pages"]

    @property
    def layer(self):
        mx, my, mw, mh = self.MAIN
        return self.app.layer(("lesson", self.lid, self.page_i), mw, mh)

    def goto(self, i):
        if 0 <= i < len(self.pages):
            self.layer.end()
            self.page_i = i
            self._build()

    def _build(self):
        sx, sy, sw, sh = self.SIDE
        mx, my, mw, mh = self.MAIN
        ws = []
        for i, pg in enumerate(self.pages):
            def paint(f, w, act, i=i, pg=pg):
                x, y, ww, hh = w.rect
                gfx.fill_rrect(f, x, y, ww, hh, 12, mix(T.surface, T.accent, 0.16 if act else (0.08 if w.hover else 0)))
                if act:
                    gfx.stroke_rrect(f, x, y, ww, hh, 12, T.accent, 2)
                gfx.fill_circle(f, x + 28, y + hh / 2, 14, T.accent if act else T.surface2)
                gfx.text(f, str(i + 1), x + 28, y + hh / 2, 0.55, T.on_accent if act else T.muted, "c")
                gfx.text(f, pg.short, x + 56, y + hh / 2, 0.66, T.text if act else T.muted)
            ws.append(CustomButton((sx + 12, sy + 120 + i * 58, sw - 24, 50), paint,
                                   on_click=lambda i=i: self.goto(i), active=lambda i=i: self.page_i == i))
        ws.append(Button((sx + 16, sy + sh - 64, sw - 32, 46), "Annotate", icon="pen",
                         on_click=self._toggle_annotate, active=lambda: self.annotate))
        # navigation
        ny = my + mh - 62
        ws.append(Button((mx + mw - 32 - 124, ny, 124, 44), "Next", icon="next", kind="solid",
                         on_click=lambda: self.goto(self.page_i + 1)))
        ws.append(Button((mx + mw - 32 - 124 * 2 - 12, ny, 124, 44), "Prev", icon="back",
                         on_click=lambda: self.goto(self.page_i - 1)))
        ws += self.pages[self.page_i].build(self, self.illus)
        self.widgets = ws
        # annotate toolbar (only visible in annotate mode)
        tb, length = pen_toolbar(self.app.pen, self.layer, 0, 0, vertical=False, compact=True)
        ox = mx + mw - 20 - length
        self.tools, _ = pen_toolbar(self.app.pen, self.layer, ox, my + 14, vertical=False, compact=True)
        self.tools_rect = (ox - 12, my + 6, length + 24, 54)

    def _toggle_annotate(self):
        self.layer.end()
        self.annotate = not self.annotate

    # -- interaction ---------------------------------------------------------
    def hints(self):
        if self.annotate:
            return ("Pen down / up" if self.layer.cur is None else "Lift pen"), "Undo"
        return "Select", "Previous page"

    def _local(self, p):
        return (p[0] - self.MAIN[0], p[1] - self.MAIN[1])

    def _in_main(self, p):
        x, y, w, h = self.MAIN
        return x <= p[0] < x + w and y <= p[1] < y + h

    def update(self, dt):
        if self.layer.cur is not None:
            if self._in_main(self.app.pointer):
                self.layer.extend(self._local(self.app.pointer))
            else:
                self.layer.end()

    def click(self, button, pos):
        if button == "left":
            if self.annotate and self.click_widgets(pos, self.tools):
                return
            if self.click_widgets(pos):
                return
            if self.annotate and self._in_main(pos):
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
    def draw(self, f):
        sx, sy, sw, sh = self.SIDE
        mx, my, mw, mh = self.MAIN
        panel(f, sx, sy, sw, sh)
        gfx.text(f, "LESSON", sx + 24, sy + 34, 0.42, T.accent, bold=True)
        for i, ln in enumerate(gfx.wrap(self.lesson["title"], sw - 48, 0.72)[:2]):
            gfx.text(f, ln, sx + 24, sy + 66 + i * 28, 0.72, T.text)
        panel(f, mx, my, mw, mh)
        pg = self.pages[self.page_i]
        gfx.text(f, pg.title, mx + 32, my + 44, 0.95, T.text)
        gfx.fill_rect(f, mx + 32, my + 68, 56, 3, T.accent)
        y = my + 112
        for b in pg.bullets:
            lines = gfx.wrap(b, 316, 0.7)
            gfx.fill_circle(f, mx + 38, y, 5, T.accent)
            for ln in lines:
                gfx.text(f, ln, mx + 56, y, 0.7, T.text)
                y += 30
            y += 22
        pg.draw(f, self.illus, self)
        gfx.text(f, f"{self.page_i + 1} / {len(self.pages)}", mx + 32, my + mh - 40, 0.6, T.muted)
        self.layer.composite(f, mx, my)
        self.draw_widgets(f)
        if self.annotate:
            x, y, w, h = self.tools_rect
            gfx.fill_rrect(f, x, y, w, h, 16, T.surface2)
            gfx.stroke_rrect(f, x, y, w, h, 16, T.accent, 1)
            self.draw_widgets(f, self.tools)
            self.app.pointer_tint = T.pen[self.app.pen.color] if self.layer.cur is not None else None


# =============================================================================
# Whiteboard
# =============================================================================
class Whiteboard(Screen):
    crumb = "Whiteboard"
    TOOLS = (24, 84, 96, 566)
    CANVAS = (136, 84, 1120, 566)

    def __init__(self, app):
        super().__init__(app)
        cx, cy, cw, ch = self.CANVAS
        self.layer = app.layer("board", cw, ch)
        self.widgets, _ = pen_toolbar(app.pen, self.layer, self.TOOLS[0] + 29, self.TOOLS[1] + 14)

    def hints(self):
        return ("Lift pen" if self.layer.cur is not None else "Pen down"), ("Lift pen" if self.layer.cur is not None else "Undo")

    def _local(self, p):
        return (p[0] - self.CANVAS[0], p[1] - self.CANVAS[1])

    def _in_canvas(self, p):
        x, y, w, h = self.CANVAS
        return x <= p[0] < x + w and y <= p[1] < y + h

    def update(self, dt):
        if self.layer.cur is not None:
            if self._in_canvas(self.app.pointer):
                self.layer.extend(self._local(self.app.pointer))
            else:
                self.layer.end()

    def click(self, button, pos):
        if button == "left":
            if self.click_widgets(pos):
                return
            if self._in_canvas(pos):
                if self.layer.cur is None:
                    self.layer.begin(self._local(pos), self.app.pen)
                else:
                    self.layer.end()
        else:
            if self.layer.cur is not None:
                self.layer.end()
            else:
                self.layer.undo()

    def draw(self, f):
        tx, ty, tw, th = self.TOOLS
        cx, cy, cw, ch = self.CANVAS
        panel(f, tx, ty, tw, th)
        panel(f, cx, cy, cw, ch, fill=T.canvas)
        if not self.layer.strokes:
            gfx.text(f, "Left-click to put the pen down, move, left-click to lift it.", cx + cw / 2, cy + ch / 2 - 10,
                     0.72, T.muted, "c")
            gfx.text(f, "Right-click undoes the last stroke.", cx + cw / 2, cy + ch / 2 + 26, 0.58, T.muted, "c")
        self.layer.composite(f, cx, cy)
        self.draw_widgets(f)
        down = self.layer.cur is not None
        pen = self.app.pen
        label = "PEN DOWN" if down else "PEN UP"
        pw = gfx.text_size(label, 0.45)[0] + 48
        px = cx + cw - pw - 18
        gfx.fill_rrect(f, px, cy + 16, pw, 32, 16, T.surface2)
        gfx.fill_circle(f, px + 20, cy + 32, 6, (T.pen[pen.color] if down and not pen.erase else T.muted))
        gfx.text(f, label, px + 36, cy + 32, 0.45, T.text if down else T.muted)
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
        st = "on" if (app.remote and app.remote.available) else "off (pip install pypnut)"
        gfx.text(f, f"Global listener: {st} last VK: {'-' if app.last_vk is None else app.last_vk}",
                 L2 + 24, 336, 0.44, T.muted)
        if app.learning:
            gfx.text(f, "Now press the remote button ...   (Esc = cancel)", L2 + 24, 356, 0.55, T.accent2)
        keys = app.cfg["keys"]
        gfx.text(f, "NEXT      = left click    " + ", ".join(map(str, keys["left"][:3])), L2 + 24, 478, 0.52, T.text)
        gfx.text(f, "PREVIOUS  = right click   " + ", ".join(map(str, keys["right"][:3])), L2 + 24, 512, 0.52, T.text)
        gfx.text(f, "Saved in config.json", L2 + 24, 566, 0.46, T.muted)
        self.draw_widgets(f)


REGISTRY = {"home": Home, "lessons": LessonsList, "lesson": LessonScreen, "whiteboard": Whiteboard,
            "gallery": Gallery, "viewer": ImageViewer, "settings": Settings}
