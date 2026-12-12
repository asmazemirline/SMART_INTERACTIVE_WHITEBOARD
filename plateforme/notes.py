"""notes.py - sticky notes for the whiteboard (a pastel paper with a handwritten label, tape and a
folded corner). A note is an ordinary board object (kind="note"): grab it, move it, resize it,
delete it, and write on it with the pen (the faint lines are there for that).
"""
import numpy as np

import gfx
from theme import T, mix

NOTES = [("Idea", "yellow"), ("Question", "pink"), ("To do", "mint"), ("Key point", "blue")]
SIZE = (240, 210)                                    # w, h of the stored image
INK = (50, 42, 38)                                   # handwriting colour (BGR), same on every theme


def make_note(label, colour):
    w, h = SIZE
    base = np.asarray(T.note[colour], np.float32)
    # paper: slightly lighter at the top, darker at the bottom
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = (base * (1.06 - 0.12 * t) * np.ones((1, w, 1), np.float32)).clip(0, 255).astype(np.uint8)
    dark = mix(tuple(int(c) for c in base), (0, 0, 0), 0.28)
    # ruled lines to write on
    for y in (92, 128, 164):
        gfx.fill_rect(img, 22, y, w - 44, 1, mix(tuple(int(c) for c in base), (0, 0, 0), 0.16))
    # tape
    tape = mix((255, 255, 255), tuple(int(c) for c in base), 0.25)
    gfx.fill_rect(img, w // 2 - 36, 0, 72, 20, tape, 0.75)
    # handwritten label + wobbly underline
    gfx.text(img, label, 24, 56, 1.55, INK, hand=True)
    tw = gfx.text_size(label, 1.55)[0]
    xs = np.linspace(24, 24 + min(tw, w - 48), 22)
    gfx.polyline(img, [(x, 76 + 1.6 * np.sin(x * 0.35)) for x in xs], 2.2, mix(INK, (255, 255, 255), 0.35))
    # folded corner
    c = 40
    gfx.fill_convex(img, [(w - c, h), (w, h), (w, h - c)], mix(T.bg, (0, 0, 0), 0.05) if T.name == "light" else T.bg)
    gfx.fill_convex(img, [(w - c, h), (w, h - c), (w - c, h - c)], dark)
    return img
