"""main.py - start the EduBoard platform.

    python main.py                      # window, mouse = pointer (development)
    python main.py --fullscreen         # projector mode
    python main.py --source external    # pointer comes from tracker.start(hub)

Quit: Esc, or Settings > Quit.
"""
import argparse
import importlib
import time

import cv2

from app import App
from sources import InputHub
from ui import W, H


WINDOW = "EduBoard"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--source", choices=["mouse", "external"], default="mouse")
    args = ap.parse_args()

    app = App()
    hub = InputHub(mouse_moves=(args.source == "mouse"))
    app.source_name = hub.name

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, W, H)
    if args.fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    hub.attach(WINDOW)

    tracker = None
    if args.source == "external":
        tracker = importlib.import_module("tracker")     # your module: def start(hub): ...
        tracker.start(hub)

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
        cv2.imshow(WINDOW, app.render())
        spent = (time.perf_counter() - now) * 1000
        app.on_key(cv2.waitKeyEx(max(1, int(16 - spent))))
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    if tracker:
        tracker.stop_event.set()

    app.close()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()
