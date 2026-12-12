"""camera_source.py - one way to open any camera for the pointer tracking.

    Camera(0)                          USB / built-in webcam
    Camera("192.168.1.20")             phone running "IP Webcam"  -> http://192.168.1.20:8080/video
    Camera("192.168.1.20:8080")        same, explicit port
    Camera("http://.../video")         full URL, used as is

Same small API as cv2.VideoCapture (isOpened / read / release), so the trackers barely change.
A background thread always keeps the LATEST frame, so the pointer never lags behind the
network buffer, and a Wi-Fi drop reconnects by itself.

Test your phone quickly:   python camera_source.py 192.168.1.20      (q = quit)
"""
import os
import sys
import threading
import time

import cv2

MAX_WIDTH = 960          # bigger phone frames are shrunk: faster detection, same result


def resolve_source(source=None):
    """int -> USB webcam index ; str -> IP Webcam / network stream URL."""
    if source is None:
        source = os.environ.get("CAMERA", "0")
    if isinstance(source, int):
        return source
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    if "://" not in s:
        s = "http://" + s
    scheme, rest = s.split("://", 1)
    host, _, path = rest.partition("/")
    if scheme == "http":
        if ":" not in host:
            host += ":8080"            # IP Webcam default port
        if not path:
            path = "video"             # IP Webcam MJPEG stream
    return f"{scheme}://{host}/{path}" if path else f"{scheme}://{host}"


class Camera:
    def __init__(self, source=None, width=None, height=None):
        self.source = resolve_source(source)
        self.is_network = not isinstance(self.source, int)
        self._size = (width, height)
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._frame = None
        self._stop = False
        self._cap = self._open()
        self._alive = self._cap.isOpened()
        if self._alive:
            threading.Thread(target=self._reader, daemon=True).start()
        elif self.is_network:
            print(f"Erreur : impossible d'ouvrir {self.source}\n"
                  "  -> telephone et PC sur le meme Wi-Fi ? 'Start server' lance dans IP Webcam ?")

    def _open(self):
        if self.is_network:
            cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap = (cv2.VideoCapture(self.source, cv2.CAP_DSHOW) if sys.platform == "win32"
               else cv2.VideoCapture(self.source))
        if self._size[0]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._size[1])
        return cap

    def _reader(self):
        while not self._stop:
            ok, frame = self._cap.read()
            if ok:
                h, w = frame.shape[:2]
                if w > MAX_WIDTH:
                    frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
                with self._lock:
                    self._frame = frame
                self._new.set()
            elif self.is_network:              # Wi-Fi hiccup: try again
                self._cap.release()
                time.sleep(1.0)
                self._cap = self._open()
            else:                              # USB camera unplugged
                self._alive = False
                return

    def isOpened(self):
        return self._alive

    def read(self):
        """Wait for a new frame (max 1 s). Returns (ok, frame) like cv2.VideoCapture."""
        if not self._alive:
            time.sleep(0.2)
            return False, None
        if not self._new.wait(1.0):
            return False, None
        self._new.clear()
        with self._lock:
            return True, self._frame.copy()

    def release(self):
        self._stop = True
        self._alive = False
        time.sleep(0.05)
        self._cap.release()


if __name__ == "__main__":
    cam = Camera(sys.argv[1] if len(sys.argv) > 1 else None)
    print("Source :", cam.source)
    while cam.isOpened():
        ok, img = cam.read()
        if ok:
            cv2.imshow("camera test (q = quit)", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()
