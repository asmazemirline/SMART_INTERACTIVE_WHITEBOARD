"""main.py - start the LAMSA platform.

    python main.py                      # window, mouse = pointer (development)
    python main.py --fullscreen         # projector mode (frame is fitted to the screen, aspect kept)
    python main.py --fullscreen --size 1920x1080   # if the screen size is not detected
    python main.py --source external    # pointer comes from tracker.start(hub)
    python main.py --fullscreen --source external --camera 192.168.1.20   # phone camera (IP Webcam / DroidCam)
    (G = freeze / resume the automatic board calibration)

Quit: Esc, or Settings > Quit.
"""
import argparse
import importlib
import time

import cv2

from app import App
from display import Display
from sources import InputHub
from ui import W, H

WINDOW = "LAMSA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--source", choices=["mouse", "external"], default="mouse")
    ap.add_argument("--camera", default=None,
                    help="0 = USB webcam ; 192.168.1.20[:port] = phone (IP Webcam / DroidCam) ; or a full URL")
    ap.add_argument("--size", help="force the output size, e.g. 1920x1080 (if the window size cannot be read)")
    args = ap.parse_args()

    app = App()
    hub = InputHub(mouse_moves=(args.source == "mouse"))
    app.source_name = hub.name

    forced = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, W, H)
    display = Display(WINDOW, forced)
    if args.fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    hub.attach(WINDOW)

    tracker = None
    if args.source == "external":
        tracker = importlib.import_module("tracker")     # camera + board calibration + pointer
        tracker.start(hub, args.camera, board_size=(W, H))
        if tracker.CALIBRATE:
            display.bar_color = (0, 0, 0)    # black bars: the camera must find the UI frame edges

    last = time.perf_counter()
    while not app.quit:
        now = time.perf_counter()
        dt, last = now - last, now
        for ev in hub.poll():
            if ev[0] == "move":
                app.feed_pointer(ev[1], ev[2])
            elif ev[0] == "lost":
                app.feed_lost()
            elif ev[0] == "click":
                app.click(ev[1])
        app.tick(dt)
        display.poll()
        img = display.present(app.render())
        hub.view = display.view
        cv2.imshow(WINDOW, img)
        spent = (time.perf_counter() - now) * 1000
        key = cv2.waitKeyEx(max(1, int(16 - spent)))
        if tracker and key in (ord("g"), ord("G")) and not app.learning:
            tracker.toggle_freeze()                      # G = freeze / resume the calibration
        else:
            app.on_key(key)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    app.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
