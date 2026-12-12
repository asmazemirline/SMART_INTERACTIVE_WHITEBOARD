"""ui.py - layout constants and the small widget set (Button, Card, ...).

Widgets only know their rectangle, how to draw themselves and what to call when
clicked. The pointer position (hover) is injected by the owning screen.
"""
import gfx
from icons import draw_icon
from theme import T, mix

W, H = 1280, 720          # board resolution = projected interface resolution
HEADER, FOOTER = 64, 36   # content area is y in [HEADER, H - FOOTER]


def elevate(f, x, y, w, h, r, level=1):
    """Soft shadow under a card. level 1 = resting card, 2 = floating (toolbars, hovered cards)."""
    if T.shadow > 0:
        blur, dy, k = (8, 3, 1.0) if level == 1 else (14, 7, 1.5)
        gfx.shadow(f, x, y, w, h, r, blur=blur, dy=dy, alpha=min(T.shadow * k, 0.6))


def dots(f, top=HEADER):
    """Dotted page background (36 px grid) drawn with 2x2 slice assignments. `top` = y of the canvas."""
    dot = mix(T.bg, T.muted, 0.22)
    for dy in (0, 1):
        for dx in (0, 1):
            f[top + 20 + dy:f.shape[0]:36, 22 + dx:f.shape[1]:36] = dot


def panel(f, x, y, w, h, r=18, fill=None, border=None, level=1):
    elevate(f, x, y, w, h, r, level)
    gfx.fill_rrect(f, x, y, w, h, r, fill if fill is not None else T.surface)
    gfx.stroke_rrect(f, x, y, w, h, r, border if border is not None else T.border, 1)


class Widget:
    def __init__(self, rect, on_click=None):
        self.rect = tuple(int(v) for v in rect)
        self.on_click = on_click or (lambda: None)
        self.enabled = True
        self.hover = False

    def hit(self, p):
        x, y, w, h = self.rect
        return self.enabled and x <= p[0] < x + w and y <= p[1] < y + h

    def draw(self, f):
        pass


class Button(Widget):
    """kind: 'ghost' (neutral) | 'solid' (accent). `active` can be a bool or a callable."""

    def __init__(self, rect, label="", icon=None, kind="ghost", on_click=None,
                 active=False, scale=0.58, radius=12):
        super().__init__(rect, on_click)
        self.label, self.icon, self.kind = label, icon, kind
        self.active, self.scale, self.radius = active, scale, radius

    def draw(self, f):
        x, y, w, h = self.rect
        act = self.active() if callable(self.active) else self.active
        if self.kind == "solid":
            bg = mix(T.accent, (255, 255, 255), 0.14) if self.hover else T.accent
            fg, bd = T.on_accent, None
        else:
            bg = mix(T.surface2, T.accent, 0.16 if self.hover else (0.10 if act else 0))
            fg, bd = (T.accent if act else T.text), (T.accent if act else T.border)
        gfx.fill_rrect(f, x, y, w, h, self.radius, bg)
        if bd:
            gfx.stroke_rrect(f, x, y, w, h, self.radius, bd, 2 if (act or self.hover) else 1)
        tw = gfx.text_size(self.label, self.scale)[0] if self.label else 0
        iw = 18 if self.icon else 0
        gap = 8 if (self.icon and self.label) else 0
        cx = x + (w - (iw + gap + tw)) / 2
        if self.icon:
            draw_icon(f, self.icon, cx + iw / 2, y + h / 2, 8 if self.label else 11, fg, 2)
        if self.label:
            gfx.text(f, self.label, cx + iw + gap, y + h / 2, self.scale, fg)


class CustomButton(Widget):
    """Button whose face is drawn by painter(f, widget, active)."""

    def __init__(self, rect, painter, on_click=None, active=False):
        super().__init__(rect, on_click)
        self.painter, self.active = painter, active

    def draw(self, f):
        act = self.active() if callable(self.active) else self.active
        self.painter(f, self, act)


class IconButton(Widget):
    """Flat icon-only button (no border): hover = soft tint, active = accent tint."""

    def __init__(self, rect, icon, on_click=None, active=False, size=10):
        super().__init__(rect, on_click)
        self.icon, self.active, self.size = icon, active, size

    def draw(self, f):
        x, y, w, h = self.rect
        act = self.active() if callable(self.active) else self.active
        if act:
            gfx.fill_rrect(f, x, y, w, h, 12, mix(T.surface, T.accent, 0.16))
        elif self.hover and self.enabled:
            gfx.fill_rrect(f, x, y, w, h, 12, T.surface2)
        col = T.accent if act else (T.text if self.enabled else mix(T.surface, T.muted, 0.45))
        draw_icon(f, self.icon, x + w / 2, y + h / 2, self.size, col, 2)


class Card(Widget):
    """Big selectable tile. layout: 'v' (icon on top), 'h' (row), 'thumb' (image on top)."""

    def __init__(self, rect, title, subtitle="", icon=None, layout="v", badge=None,
                 meta="", thumb=None, on_click=None):
        super().__init__(rect, on_click)
        self.title, self.subtitle, self.icon = title, subtitle, icon
        self.layout, self.badge, self.meta, self.thumb = layout, badge, meta, thumb

    def draw(self, f):
        x, y, w, h = self.rect
        elevate(f, x, y, w, h, 20, 2 if self.hover else 1)
        gfx.fill_rrect(f, x, y, w, h, 20, mix(T.surface, T.accent, 0.07) if self.hover else T.surface)
        gfx.stroke_rrect(f, x, y, w, h, 20, T.accent if self.hover else T.border, 2 if self.hover else 1)
        if self.layout == "v":
            cx, cy = x + w / 2, y + 100
            gfx.fill_circle(f, cx, cy, 50, mix(T.surface, T.accent, 0.18))
            draw_icon(f, self.icon, cx, cy, 22, T.accent, 3)
            gfx.text(f, self.title, cx, y + 196, 0.85, T.text, "c")
            for i, ln in enumerate(gfx.wrap(self.subtitle, w - 56, 0.52)[:3]):
                gfx.text(f, ln, cx, y + 232 + i * 22, 0.52, T.muted, "c")
        elif self.layout == "h":
            cy = y + h / 2
            gfx.fill_circle(f, x + 60, cy, 32, mix(T.surface, T.accent, 0.18))
            if self.icon:
                draw_icon(f, self.icon, x + 60, cy, 15, T.accent, 3)
            else:
                gfx.text(f, str(self.badge), x + 60, cy, 0.95, T.accent, "c")
            gfx.text(f, self.title, x + 116, cy - 16, 0.85, T.text)
            gfx.text(f, self.subtitle, x + 116, cy + 20, 0.55, T.muted)
            if self.meta:
                gfx.text(f, self.meta, x + w - 70, cy, 0.55, T.muted, "r")
            draw_icon(f, "next", x + w - 40, cy, 10, T.accent if self.hover else T.muted, 3)
        else:  # thumb
            if self.thumb is not None:
                gfx.blit_rounded(f, self.thumb, x + 12, y + 12, 12)
            gfx.text(f, self.title, x + 22, y + h - 28, 0.68, T.text)
            gfx.text(f, self.meta, x + w - 22, y + h - 28, 0.5, T.muted, "r")


def key_chip(f, x, y, label, desc):
    """Footer hint: [LEFT CLICK] Select. Returns the x position after the hint."""
    tw = gfx.text_size(label, 0.38)[0]
    gfx.fill_rrect(f, x, y - 11, tw + 18, 22, 8, T.surface2)
    gfx.stroke_rrect(f, x, y - 11, tw + 18, 22, 8, T.border, 1)
    gfx.text(f, label, x + 9, y, 0.38, T.muted)
    dw = gfx.text(f, desc, x + tw + 28, y, 0.52, T.text)
    return x + tw + 28 + dw + 28
