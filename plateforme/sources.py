"""sources.py - where pointer and click events come from.

InputHub is the single entry point for the platform. It is thread-safe, so the
computer-vision pipeline (camera + detection + homography) can run in its own thread
and simply call:

    hub.push_pointer(x_board, y_board)     # board pixel coordinates, 1280 x 720
    hub.push_lost()                        # marker / hand not found this frame
    hub.push_click("left" | "right")       # optional: clicks from a non-keyboard source

During development the mouse acts as pointer and buttons (--source mouse).
With --source external the mouse only clicks and a `tracker` module drives the pointer:
write tracker.py with a function  start(hub)  that spawns your CV thread.
"""
import threading
from collections import deque

import cv2


class InputHub:
    def __init__(self, mouse_moves=True):
        self._q = deque()
        self._lock = threading.Lock()
        self.mouse_moves = mouse_moves
        self.view = (1.0, 1.0, 0.0, 0.0)      # set by Display: board -> window mapping (scale + bars)
        self.name = "mouse" if mouse_moves else "camera"

    # -- producers (any thread) -------------------------------------------------
    def push_pointer(self, x, y):
        with self._lock:
            self._q.append(("move", float(x), float(y)))

    def push_lost(self):
        with self._lock:
            self._q.append(("lost",))

    def push_click(self, button):
        with self._lock:
            self._q.append(("click", button))

    # -- consumer (UI thread) ------------------------------------------------------
    def poll(self):
        with self._lock:
            ev = list(self._q)
            self._q.clear()
        return ev

    # -- OpenCV mouse callback ---------------------------------------------------------
    def attach(self, window):
        cv2.setMouseCallback(window, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, _):
        sx, sy, ox, oy = self.view                      # undo the fit-to-screen scaling
        x, y = (x - ox) / sx, (y - oy) / sy
        if event == cv2.EVENT_MOUSEMOVE and self.mouse_moves:
            self.push_pointer(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self.mouse_moves:
                self.push_pointer(x, y)
            self.push_click("left")
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.mouse_moves:
                self.push_pointer(x, y)
            self.push_click("right")
