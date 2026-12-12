"""selftest.py - headless run: drives the app with simulated pointer/clicks and saves screenshots.

    python selftest.py [output_dir]

Useful as a smoke test before a demo: it walks through every screen using the same
pointer + left/right click path as the real remote.
"""
import math
import os
import sys
import time

import cv2

from app import App

out = sys.argv[1] if len(sys.argv) > 1 else "shots"
os.makedirs(out, exist_ok=True)
app = App(cfg_path=os.path.join(out, "_cfg.json"))
app.cfg["smoothing"] = 1.0

import boards
import media
boards.INBOX, boards.SAVES = os.path.join(out, "inbox"), os.path.join(out, "saves")
boards.ensure_dirs()
boards.write_png(os.path.join(boards.INBOX, "slide_aurora.png"), media.aurora(1280, 720))
boards.write_png(os.path.join(boards.INBOX, "colour_wheel.png"), media.color_wheel(900, 600))
boards.write_png(os.path.join(boards.INBOX, "fractal.png"), media.mandelbrot(1200, 800))


def settle(n=3, dt=0.05):
    for _ in range(n):
        app.tick(dt)


def snap(name):
    t = time.perf_counter()
    cv2.imwrite(os.path.join(out, name + ".png"), app.render())
    print(f"{name:24s} render {1000 * (time.perf_counter() - t):6.1f} ms")


def point(x, y):
    app.feed_pointer(x, y)
    settle(1)


def click(x, y, b="left"):
    point(x, y)
    app.click(b)
    settle(2)


def click_w(i, widgets=None):
    """Click the centre of the i-th widget of the current screen."""
    x, y, w, h = (widgets or app.screen.widgets)[i].rect
    click(x + w / 2, y + h / 2)


def stroke(points):
    point(*points[0]); app.click("left")
    for p in points[1:]:
        point(*p)
    app.click("left")


# Lesson widget order: pages 0-2, pen 3, prev 4, next 5, then page widgets (6..)
point(300, 400); settle(); snap("01_home")
click_w(0); snap("02_lessons")
click_w(0); snap("03_lesson_pixels")
click_w(5); snap("04_lesson_channels")
click_w(5); snap("05_lesson_threshold")      # Next twice -> threshold page
click_w(8); snap("05b_threshold_160")         # chip T = 160
click_w(3)                                                    # Annotate on
pts = [(700 + k * 9, 470 + 40 * math.sin(k / 3)) for k in range(30)]
stroke(pts)
click_w(1, app.screen.tools)                                  # red
stroke([(700 + k * 9, 540 + 20 * math.sin(k / 2)) for k in range(24)])
snap("06_lesson_annotated")
click(640, 640, "right"); snap("06b_after_undo")             # right-click = undo in annotate mode
click_w(3)                                                    # Annotate off
app.home()

# Whiteboard widgets: 0-4 pens (ink, red, blue, green, amber), 5 eraser, 6-8 widths, 9 undo, 10 clear,
# 11 pointer mode, 12 pen mode
click_w(1)
stroke([(300 + k * 12, 300 + 80 * math.sin(k / 4)) for k in range(45)])
click_w(1)                                                    # red pen
stroke([(300 + k * 14, 520 - k * 5) for k in range(30)])
click_w(8)                                                    # thick
click_w(2)                                                    # blue pen
stroke([(900 + 100 * math.cos(k / 3.8), 330 + 100 * math.sin(k / 3.8)) for k in range(26)])
click_w(3)                                                    # green pen
stroke([(560 + k * 10, 560 + 25 * math.sin(k / 2)) for k in range(30)])
point(1000, 400); snap("08_whiteboard")
click_w(5)                                                    # eraser
stroke([(250 + k * 20, 330) for k in range(10)])
click_w(11); snap("08b_pointer_mode")

# --- insert a screenshot from the inbox, drop it, resize it, annotate it ---------------
n_strokes = len(app.screen.layer.strokes)
click_w(13); snap("09_library_images")                        # "+" -> Library
click_w(0, app.screen.cards)                                  # newest image
snap("09b_inserted_grabbed")
point(640, 380); settle(2)
app.click("left"); settle(2)                                  # drop
snap("09c_dropped_context_bar")
click_w(1, app.screen.ctx); click_w(1, app.screen.ctx)        # context bar: "+" twice
snap("09d_scaled")
click(300, 600, "right")                                      # right click: deselect
click_w(12)                                                   # pen mode
click_w(1)                                                    # red pen
stroke([(640 + 140 * math.cos(k / 4), 380 + 90 * math.sin(k / 4)) for k in range(26)])
snap("09e_annotated_screenshot")

# --- insert a chart --------------------------------------------------------------------------
click_w(13); click_w(1, app.screen.tabs); snap("09f_library_charts")
click_w(3, app.screen.cards)                                  # pie chart
point(900, 330); settle(2); app.click("left"); settle(2)
snap("09g_chart_placed")

# --- save, wipe, reopen -----------------------------------------------------------------------
objs, strokes = len(app.scene.objects), len(app.screen.layer.strokes)
click_w(14); snap("09h_saved_toast")
saved = [d for d in os.listdir(boards.SAVES)]
assert saved and os.path.exists(os.path.join(boards.SAVES, saved[0], "board.png")), "save failed"
app.reset(); assert app.scene.is_empty
click_w(1); click_w(13); click_w(2, app.screen.tabs); snap("09i_library_boards")
click_w(0, app.screen.cards); settle(3)
assert len(app.scene.objects) == objs and len(app.screen.layer.strokes) == strokes, "reload mismatch"
print("saved/reloaded:", objs, "objects,", strokes, "strokes ->", saved[0])
snap("09j_reopened")
app.home()

# --- Magic Ink: shaky shapes are tidied when the pen is lifted; scribble erases; sticky notes ----------
import numpy as np
rng = np.random.default_rng(5)
jit = lambda pts, s=2.0: [(x + rng.normal(0, s), y + rng.normal(0, s)) for x, y in pts]
app.reset(); click_w(1); lay = app.screen.layer
circle = [(250 + 90 * math.cos(t), 260 + 90 * math.sin(t)) for t in np.linspace(0, 2 * math.pi * 1.1, 60)]
stroke(jit(circle)); assert lay.magic_info["kind"] == "circle", lay.magic_info["kind"]
click_w(2)                                                    # blue pen
box = [(430, 190), (700, 194), (698, 330), (432, 326), (431, 190)]
stroke(jit([(box[i][0] + (box[i + 1][0] - box[i][0]) * k / 14, box[i][1] + (box[i + 1][1] - box[i][1]) * k / 14)
            for i in range(4) for k in range(14)]))
assert lay.magic_info["kind"] == "rect", lay.magic_info["kind"]
click_w(3)                                                    # green pen
tri = [(850, 330), (960, 150), (1070, 330), (850, 330)]
stroke(jit([(tri[i][0] + (tri[i + 1][0] - tri[i][0]) * k / 16, tri[i][1] + (tri[i + 1][1] - tri[i][1]) * k / 16)
            for i in range(3) for k in range(16)]))
assert lay.magic_info["kind"] == "triangle", lay.magic_info["kind"]
click_w(0)
stroke(jit([(250 + k * 16, 440 + 12 * (k % 3)) for k in range(30)], 1.0))   # nearly straight line
assert lay.magic_info["kind"] == "line", lay.magic_info["kind"]
point(1100, 600); settle(2); snap("16_magic_shapes")
settle(40, 0.05); n_before = len(lay.strokes)
stroke([(820 + (k % 2) * 90, 170 + k * 6) for k in range(26)])             # scribble over the triangle
assert lay.magic_info["kind"] == "scribble" and len(lay.strokes) == n_before - 1, "scribble should erase the triangle"
point(1100, 600); settle(2); snap("16b_scribble_erased")
click(640, 650, "right"); assert len(lay.strokes) == n_before, "right click should undo the scribble"
click_w(15); assert not app.pen.magic                            # Magic Ink off: the shape stays shaky
stroke(jit(circle, 3.0)); p = np.array(lay.strokes[-1]["pts"])
assert np.hypot(*(p - p.mean(axis=0)).T).std() > 1.0, "Magic Ink off must keep the raw (shaky) stroke"
click_w(15); assert app.pen.magic
click_w(16); assert app.screen.note_menu_open; point(300, 600); snap("16c_note_menu")
click_w(0, app.screen.menu); assert app.scene.grabbed and app.scene.objects[-1].kind == "note"
point(520, 560); settle(2); app.click("left"); settle(2)
click_w(16); click_w(1, app.screen.menu); point(880, 520); settle(2); app.click("left"); settle(2)
point(1100, 650); settle(2); snap("16d_sticky_notes")
folder = boards.save_board(app, "_magic_test"); app.reset(); click_w(1)
import boards as _b; _b.load_board(app, folder); assert len(app.scene.objects) == 2, "notes should survive save/load"
app.home()
print("magic ink + notes OK")

# Gallery
click_w(2); snap("10_gallery")
click_w(1); snap("11_viewer")                                  # Fractal
click(470, 300)
settle(40, 0.03); click(470, 300); settle(60, 0.03)
snap("12_viewer_zoomed")
click(640, 300, "right"); click(640, 300, "right"); settle(60, 0.03)
app.home()

# Settings
click_w(3)
app.on_key(65366); snap("13_settings")
app.set_theme("light"); snap("14_settings_light")
app.home(); snap("15_home_light")
app.set_theme("dark")
print("OK")
