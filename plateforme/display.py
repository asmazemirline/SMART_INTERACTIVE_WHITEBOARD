"""display.py - presents the 1280x720 UI frame on the real window / screen.

Why this exists: the UI is rendered at a fixed 1280 x 720. If that frame is handed to
cv2.imshow in a fullscreen window, the OpenCV backend stretches it to the screen with a
cheap filter (blurry) and WITHOUT keeping the aspect ratio (ovals on 16:10 screens).
Here we scale it ourselves, once, to the exact window size:

    * aspect ratio preserved (bars in the theme background colour if needed)
    * smooth filter: bicubic when the machine is fast enough, bilinear otherwise
    * the mouse mapping is exposed (`view`) so clicks still land on the right board pixel

The window size is re-read every few frames, so resizing the window (or entering
fullscreen) is picked up automatically. `--size WxH` forces it if the backend cannot report it.
"""
import time

import cv2
import numpy as np

from theme import T
from ui import W, H


def _pick_upscale_filter(budget_ms=6.0):
    """Bicubic looks best but can be slow on weak machines: measure it once at start-up."""
    probe = np.zeros((H, W, 3), np.uint8)
    times = []
    for _ in range(3):
        t = time.perf_counter()
        cv2.resize(probe, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        times.append((time.perf_counter() - t) * 1000)
    return cv2.INTER_CUBIC if sorted(times)[1] < budget_ms else cv2.INTER_LINEAR


class Display:
    def __init__(self, window, forced_size=None):
        self.window = window
        self.forced = forced_size
        self.target = forced_size or (W, H)
        self.view = (1.0, 1.0, 0.0, 0.0)         # canvas = board * (sx, sy) + (ox, oy)
        self.interp_up = _pick_upscale_filter()
        self.bar_color = None                    # None = theme background ; set to (0,0,0) for camera calibration
        self._canvas, self._bar, self._n = None, None, 0

    # -- window size -------------------------------------------------------------
    def poll(self):
        """Call once per frame; re-reads the real image area of the window every 10 frames."""
        self._n += 1
        if self.forced or self._n % 10 != 1:
            return
        try:
            _, _, w, h = cv2.getWindowImageRect(self.window)
        except cv2.error:
            return
        if w > 0 and h > 0:
            self.target = (int(w), int(h))

    # -- scaling -----------------------------------------------------------------------
    def layout(self, tw, th):
        """Fit W x H inside tw x th. Returns (new_w, new_h, offset_x, offset_y)."""
        s = min(tw / W, th / H)
        nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
        return nw, nh, (tw - nw) // 2, (th - nh) // 2

    def present(self, frame):
        """Return the image to give to cv2.imshow; updates `view` for the mouse mapping."""
        tw, th = self.target
        nw, nh, ox, oy = self.layout(tw, th)
        self.view = (nw / W, nh / H, float(ox), float(oy))
        if (nw, nh) == (W, H) and (tw, th) == (W, H):
            return frame                                           # 1:1, nothing to do
        img = cv2.resize(frame, (nw, nh),
                         interpolation=self.interp_up if nw > W else cv2.INTER_AREA)
        if (nw, nh) == (tw, th):
            return img
        bar = self.bar_color or tuple(int(c) for c in T.bg)
        if self._canvas is None or self._canvas.shape[:2] != (th, tw) or self._bar != bar:
            self._canvas = np.empty((th, tw, 3), np.uint8)
            self._canvas[:] = bar
            self._bar = bar
        self._canvas[oy:oy + nh, ox:ox + nw] = img
        return self._canvas

    # -- mouse -----------------------------------------------------------------------------
    def to_board(self, x, y):
        sx, sy, ox, oy = self.view
        return (x - ox) / sx, (y - oy) / sy
