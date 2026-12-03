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


# Lesson widget order: page items 0-2, Annotate 3, Next 4, Prev 5, then page widgets (6..)
point(300, 400); settle(); snap("01_home")
click_w(0); snap("02_lessons")
click_w(0); snap("03_lesson_pixels")
click_w(4); snap("04_lesson_channels")
click_w(4); snap("05_lesson_threshold")      # Next twice -> threshold page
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

# Whiteboard
click_w(1)
stroke([(300 + k * 12, 300 + 80 * math.sin(k / 4)) for k in range(45)])
click_w(1, app.screen.widgets)                                # red
stroke([(300 + k * 14, 520 - k * 5) for k in range(30)])
click_w(7)                                                    # thick
click_w(2)                                                    # blue
stroke([(900 + 100 * math.cos(k / 3.8), 330 + 100 * math.sin(k / 3.8)) for k in range(26)])
click_w(8)                                                    # eraser
stroke([(250 + k * 20, 330) for k in range(10)])
point(1000, 160); snap("08_whiteboard")
app.home()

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
