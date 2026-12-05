"""cameras.py - camera sources for the calibration (same API for all of them).

Two classes, both read the camera in a background thread and always return the LATEST frame:
  Camera       Djalil's camera.py (unchanged code): webcam index (0, 1...) or any URL OpenCV can
               open, e.g. DroidCam  http://PHONE_IP:4747/video
  PhoneCamera  phone camera over Wi-Fi (written for the "IP Webcam" Android app,
               http://PHONE_IP:8080/video), reconnects automatically if the stream drops;
               --snapshot mode reads /shot.jpg one picture at a time.
Common API: read() -> BGR frame or None, .stamp (time of the last frame), size(), release().

    python3 board_calibration/cameras.py 192.168.1.15            # IP Webcam check (fps, delay)
    python3 board_calibration/cameras.py http://192.168.1.15:4747/video   # DroidCam check
"""
import argparse
import os
import threading
import time
import urllib.request

import cv2
import numpy as np


class Camera:
    """Djalil's camera.py, unchanged."""

    def __init__(self, index=0, width=1280, height=720, fps=30):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY   # DSHOW is faster to open on Windows
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                      # keep latency low
        self.frame, self.stamp = None, 0.0
        self._lock = threading.Lock()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._run:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self.frame, self.stamp = f, time.perf_counter()

    def read(self):
        """Latest BGR frame (HxWx3 uint8) or None if nothing received yet."""
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def size(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def lock_exposure(self, value=-6):
        """Try to switch auto-exposure off. Values/behaviour depend on driver and OS."""
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)                   # 1 = manual on most Linux/V4L2 drivers
        self.cap.set(cv2.CAP_PROP_EXPOSURE, value)

    def release(self):
        self._run = False
        self._thread.join(timeout=1)
        self.cap.release()


def build_url(addr, snapshot=False):
    """'192.168.1.15' or '192.168.1.15:8080' or a full URL -> stream URL (IP Webcam defaults)."""
    if addr.startswith("http"):
        return addr
    if ":" not in addr:
        addr += ":8080"
    return f"http://{addr}/" + ("shot.jpg" if snapshot else "video")


class PhoneCamera:
    """Background thread that always keeps the latest frame; reconnects if the stream drops.
    (teammate's code, unchanged except this docstring)"""

    def __init__(self, url, snapshot=False):
        self.url, self.snapshot = url, snapshot
        self.frame, self.stamp, self.error = None, 0.0, None
        self._lock = threading.Lock()
        self._run = True
        self._cap = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _grab_snapshot(self):
        with urllib.request.urlopen(self.url, timeout=3) as r:
            data = np.frombuffer(r.read(), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _loop(self):
        while self._run:
            try:
                if self.snapshot:                                   # one JPEG per request
                    f = self._grab_snapshot()
                    ok = f is not None
                else:                                               # MJPEG stream
                    if self._cap is None or not self._cap.isOpened():
                        self._cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, f = self._cap.read()
                if ok:
                    with self._lock:
                        self.frame, self.stamp, self.error = f, time.perf_counter(), None
                else:
                    raise RuntimeError("no frame")
            except Exception as e:                                  # network error: wait and retry
                self.error = str(e)
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                time.sleep(1.0)

    def read(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def read_stamped(self):
        with self._lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.stamp)

    def size(self):
        f = self.read()
        return (0, 0) if f is None else (f.shape[1], f.shape[0])

    def release(self):
        self._run = False
        self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()


def open_camera(source, phone=False, snapshot=False):
    """One entry point for the scripts:
      '0', '1'...                         -> Camera(index)               (USB webcam)
      'http://IP:4747/video' (DroidCam)   -> Camera(url)                 (Djalil's class)
      phone=True: 'IP', 'IP:port' or URL  -> PhoneCamera(build_url(...)) (IP Webcam, auto-reconnect)
    """
    if phone:
        return PhoneCamera(build_url(source, snapshot), snapshot)
    return Camera(int(source) if str(source).isdigit() else source)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check a camera source (fps, delay of the last frame).")
    ap.add_argument("address", help="phone IP, IP:port, full URL, or webcam index")
    ap.add_argument("--snapshot", action="store_true", help="IP Webcam: use /shot.jpg instead of the video stream")
    ap.add_argument("--djalil", action="store_true", help="use Camera (Djalil) instead of PhoneCamera")
    a = ap.parse_args()
    cam = open_camera(a.address, phone=not a.djalil and not a.address.isdigit(), snapshot=a.snapshot)
    print("Connecting to", getattr(cam, "url", a.address))
    t0, n, fps, last = time.perf_counter(), 0, 0, 0.0
    while True:
        f, stamp = cam.read(), cam.stamp
        if f is None:
            blank = np.zeros((240, 640, 3), np.uint8)
            cv2.putText(blank, "Waiting for the camera: " + str(getattr(cam, "error", "") or "")[:40], (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.imshow("camera", blank)
        else:
            if stamp != last:                                       # count only really new frames
                n, last = n + 1, stamp
            if time.perf_counter() - t0 >= 1:
                fps, n, t0 = n, 0, time.perf_counter()
            age = (time.perf_counter() - stamp) * 1000
            cv2.putText(f, f"{f.shape[1]}x{f.shape[0]}  {fps} fps  last frame {age:.0f} ms ago",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("camera", f)
        if cv2.waitKey(10) & 0xFF == 27:
            break
    cam.release()
    cv2.destroyAllWindows()
