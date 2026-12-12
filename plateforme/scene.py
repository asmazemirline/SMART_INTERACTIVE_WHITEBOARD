"""scene.py - objects placed on the whiteboard (screenshots, plots) under the ink layer.

Coordinates are canvas-local (x: 0..1280, y: 0..656, i.e. screen y - HEADER).
Interaction model (2 buttons): left click on an object GRABS it (it follows the pointer),
left click again DROPS it. Right click while grabbed cancels the move; right click on a
selected object deselects it. A small context bar offers  - / + / delete.
"""
import gfx
from theme import T
from ui import elevate, W, H, HEADER

CW, CH = W, H - HEADER


class BoardObject:
    def __init__(self, name, kind, src, x, y, w):
        self.name, self.kind, self.src = name, kind, src          # src: BGR uint8 image (full resolution)
        self.aspect = src.shape[0] / src.shape[1]
        self.x, self.y, self.w = float(x), float(y), int(w)
        self.radius = 4 if kind == "note" else 12          # sticky notes have almost square corners
        self._key, self._img = None, None

    @property
    def h(self):
        return max(1, int(round(self.w * self.aspect)))

    def image(self):
        """Display-size pixels, cached until the size changes."""
        key = (self.w, self.h)
        if key != self._key:
            self._img, self._key = gfx.resize(self.src, self.w, self.h), key
        return self._img

    def contains(self, p):
        return self.x <= p[0] < self.x + self.w and self.y <= p[1] < self.y + self.h


class Scene:
    def __init__(self):
        self.objects = []
        self.selected = None
        self.grabbed = False
        self._off, self._orig, self._fresh = (0, 0), None, False

    # -- queries -----------------------------------------------------------------
    @property
    def is_empty(self):
        return not self.objects

    def hit(self, p):
        for o in reversed(self.objects):                    # top-most first
            if o.contains(p):
                return o
        return None

    # -- editing -------------------------------------------------------------------
    def clear(self):
        self.objects, self.selected, self.grabbed = [], None, False

    def add_new(self, name, kind, src, center, width=None):
        """Insert a new object centred on `center`; it starts grabbed so it follows the pointer."""
        aspect = src.shape[0] / src.shape[1]
        w = int(width or max(160, min(520, 420 / aspect)))
        o = BoardObject(name, kind, src, center[0] - w / 2, center[1] - w * aspect / 2, w)
        self.objects.append(o)
        self.selected, self.grabbed, self._fresh = o, True, True
        self._off, self._orig = (w / 2, o.h / 2), (o.x, o.y)
        self._clamp(o)
        return o

    def grab(self, o, p):
        self.objects.remove(o)
        self.objects.append(o)                              # bring to front
        self.selected, self.grabbed, self._fresh = o, True, False
        self._off, self._orig = (p[0] - o.x, p[1] - o.y), (o.x, o.y)

    def drag_to(self, p):
        if self.grabbed and self.selected:
            o = self.selected
            o.x, o.y = float(p[0] - self._off[0]), float(p[1] - self._off[1])
            self._clamp(o)

    def drop(self):
        self.grabbed, self._fresh = False, False

    def cancel(self):
        """Right click while grabbed: put it back (or discard a freshly inserted object)."""
        o = self.selected
        if o is not None:
            if self._fresh:
                self.objects.remove(o)
                self.selected = None
            else:
                o.x, o.y = self._orig
        self.grabbed, self._fresh = False, False

    def deselect(self):
        self.selected, self.grabbed = None, False

    def scale_selected(self, k):
        o = self.selected
        if o is None:
            return
        cx, cy = o.x + o.w / 2, o.y + o.h / 2
        w = int(min(max(o.w * k, 100), 1180))
        if w * o.aspect > CH - 20:
            w = int((CH - 20) / o.aspect)
        o.w = w
        o.x, o.y = cx - o.w / 2, cy - o.h / 2
        self._clamp(o)

    def remove_selected(self):
        if self.selected in self.objects:
            self.objects.remove(self.selected)
        self.deselect()

    def _clamp(self, o):
        o.x = min(max(o.x, -(o.w - 80)), CW - 80)
        o.y = min(max(o.y, -(o.h - 60)), CH - 60)

    # -- drawing ---------------------------------------------------------------------
    def draw(self, f, top, show_selection=True):
        for o in self.objects:
            x, y, w, h = int(o.x), int(o.y) + top, o.w, o.h
            lifted = show_selection and o is self.selected and self.grabbed
            elevate(f, x, y, w, h, o.radius, 2 if lifted else 1)
            gfx.blit_rounded(f, o.image(), x, y, o.radius)
            if o.kind != "note":
                gfx.stroke_rrect(f, x, y, w, h, o.radius, T.border, 1)
            if show_selection and o is self.selected:
                gfx.stroke_rrect(f, x - 3, y - 3, w + 6, h + 6, 14, T.accent, 3)
                for hx, hy in ((x - 3, y - 3), (x + w + 3, y - 3), (x - 3, y + h + 3), (x + w + 3, y + h + 3)):
                    gfx.fill_circle(f, hx, hy, 6, T.surface)
                    gfx.ring(f, hx, hy, 6, 2.5, T.accent)
