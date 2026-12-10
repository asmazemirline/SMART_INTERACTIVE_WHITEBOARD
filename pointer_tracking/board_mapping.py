"""board_mapping.py - small helpers shared by the pointer trackers (cvzone / mediapipe)."""


def board_point(calibrator, x, y, board_w=1280, board_h=720):
    """Fingertip in camera pixels -> board pixels through the calibration.
    None while the board has not been found yet. A finger outside the board is kept on its edge."""
    pt = calibrator.to_board([(x, y)])
    if pt is None:
        return None
    return (int(max(0, min(pt[0][0], board_w - 1))),
            int(max(0, min(pt[0][1], board_h - 1))))


class StatusLog:
    """Prints the calibration state only when it changes (TRACKING / HELD / FROZEN / LOST ...)."""

    def __init__(self):
        self._last = None

    def __call__(self, calibrator):
        text, _ = calibrator.status()
        key = text.split(" ")[0]
        if key != self._last:
            self._last = key
            print("Calibration :", text)


import threading

from edge_tracker import corner_gap


class CalibrationWorker:
    """Runs the (slow) edge calibration in its OWN thread, on the latest camera frame only,
    so the pointer is never slowed down by it. Same small API as BoardCalibrator
    (update / to_board / status / toggle_freeze), so the trackers use it as a drop-in.

    Auto-freeze: as soon as `agree_n` successful measurements agree within `agree_px` camera px
    (failed frames in between do not matter), the calibration is frozen -> from then on the
    pointer costs nothing extra. G (toggle_freeze) resumes it, e.g. after moving the phone.
    """

    def __init__(self, calibrator, agree_px=3.0, agree_n=3):
        self.cal = calibrator
        self.agree_px, self.agree_n = agree_px, agree_n
        self._frame = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._last = None
        self._agree = 0
        threading.Thread(target=self._run, daemon=True).start()

    # -- called by the pointer thread, every frame (instant) ---------------------------------
    def update(self, frame):
        with self._lock:
            self._frame = frame
        self._new.set()
        return self.cal.H

    def to_board(self, pts):
        return self.cal.to_board(pts)

    def status(self):
        return self.cal.status()

    @property
    def frozen(self):
        return self.cal.frozen

    def toggle_freeze(self):
        self._last, self._agree = None, 0
        self.cal.toggle_freeze()

    # -- calibration thread --------------------------------------------------------------------
    def _run(self):
        while True:
            self._new.wait()
            self._new.clear()
            if self.cal.frozen:
                continue
            with self._lock:
                frame = self._frame
            if frame is None:
                continue
            self.cal.update(frame)
            if self.cal.measured:
                c = self.cal.corners.copy()
                if self._last is not None and corner_gap(c, self._last) < self.agree_px:
                    self._agree += 1
                else:
                    self._agree = 0
                self._last = c
                if self._agree >= self.agree_n:
                    self.cal.freeze(by="auto")
