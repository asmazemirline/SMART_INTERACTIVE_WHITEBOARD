"""main.py - start the LAMSA platform (new UI, branch Yuba) + board calibration test options.

    python main.py                      # window, mouse = pointer (development)
    python main.py --fullscreen         # projector mode (frame is fitted to the screen, aspect kept)
    python main.py --fullscreen --size 1920x1080   # if the screen size is not detected
    python main.py --source external    # pointer comes from tracker.start(hub)
    python main.py --fullscreen --source external --camera 192.168.1.20   # phone camera (IP Webcam / DroidCam)

Test options added for the TV (the UI itself is the Yuba version, untouched):
    --display-x 1920    put the platform window on the 2nd screen (TV on the right of the PC)
    --overscan 0        part of the picture the screen cuts on each side (0.017 = test TV, 0 = projector)
    --vue-camera        2nd window on the PC: camera image + detected frame + finger, and the
                        straightened view of the board
Keys: G = freeze / resume the board calibration, Esc = quit.
The original Yuba main.py is kept next to this file as main_origine_yuba.py.
"""
# -------------------------------------------------------------------------------------------------
# Ce fichier = main.py de Yuba (plateforme) + quelques AJOUTS pour la calibration et le test sur tele,
# reperes par "AJOUT CALIBRATION". L'original de Yuba est garde a cote : main_origine_yuba.py.
# -------------------------------------------------------------------------------------------------
import argparse
import importlib
import inspect
import re
import subprocess
import time

import cv2

from app import App
from display import Display
from sources import InputHub
from ui import W, H

WINDOW = "LAMSA"
CAM_WIN = "Camera (controle)"


# AJOUT CALIBRATION : taille reelle de l'ecran (la tele) lue avec la commande xrandr. Sans ca, la
# plateforme restait en 1280 x 720 au milieu de la tele, et la camera trouvait mal ses bords.
def screen_size_at(x):
    """Size of the monitor that contains the x position (xrandr), e.g. (1920, 1080) for the TV.
    Needed because OpenCV's Qt window reports the size of the IMAGE, not of the screen: the UI then
    stayed at 1280 x 720 in the middle of the TV (seen on the 12/12 test)."""
    try:
        out = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return None
    best = None
    for m in re.finditer(r" connected (primary )?(\d+)x(\d+)\+(\d+)\+(\d+)", out):
        w, h, mx = int(m.group(2)), int(m.group(3)), int(m.group(4))
        if mx <= x < mx + w:
            return w, h
        if m.group(1):
            best = (w, h)
    return best


# AJOUT CALIBRATION : apres le passage en plein ecran, on note OU est l'image de la plateforme sur
# l'ecran (image_rect) : la calibration en a besoin pour que le pointeur tombe juste.
def settle_fullscreen(window, display, app, timeout=2.0):
    """After entering full screen, wait until the window size is stable, give it to Display,
    and return where the platform image sits on the screen: ((x0, y0, x1, y1) in fractions,
    (screen w, screen h)). Display scales the UI itself, so the image fills the screen (16:9)."""
    size, stable, t0 = None, 0, time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        cv2.imshow(window, display.present(app.render()))
        cv2.waitKey(50)
        try:
            _, _, w, h = cv2.getWindowImageRect(window)
        except cv2.error:
            break
        stable = stable + 1 if (w, h) == size else 0
        size = (w, h)
        if stable >= 5 and time.perf_counter() - t0 > 0.5:
            break
    if not display.forced and size and size[0] > 0 and size[1] > 0:
        display.target = (int(size[0]), int(size[1]))
    tw, th = display.target
    nw, nh, ox, oy = display.layout(tw, th)
    return (ox / tw, oy / th, (ox + nw) / tw, (oy + nh) / th), (tw, th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--source", choices=["mouse", "external"], default="mouse")
    ap.add_argument("--camera", default=None,
                    help="0 = USB webcam ; 192.168.1.20[:port] = phone (IP Webcam / DroidCam) ; or a full URL")
    ap.add_argument("--size", help="force the output size, e.g. 1920x1080 (if the window size cannot be read)")
    # AJOUTS CALIBRATION : options pour le test sur la tele
    ap.add_argument("--display-x", type=int, default=None,
                    help="x position of the platform window (e.g. 1920 = 2nd screen on the right)")
    ap.add_argument("--overscan", type=float, default=None,
                    help="part de l'image coupee par l'ecran sur chaque bord : 0.017 = tele des tests, "
                         "0 = projecteur / moniteur (par defaut : TV_OVERSCAN de tracker.py)")
    ap.add_argument("--vue-camera", action="store_true",
                    help="2nd window on the PC: camera image + detected frame + finger")
    args = ap.parse_args()

    app = App()
    hub = InputHub(mouse_moves=(args.source == "mouse"))
    app.source_name = hub.name

    forced = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    if forced is None and args.fullscreen:
        # AJOUT CALIBRATION : taille de la tele
        forced = screen_size_at(args.display_x or 0)    # real screen size (Qt only reports the image)
        if forced:
            print("Ecran detecte par xrandr : %d x %d (sinon : --size LxH)" % forced)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, W, H)
    display = Display(WINDOW, forced)
    if args.source == "external":
        # AJOUT CALIBRATION : bandes noires (la camera trouve mieux les bords de l'image)
        display.bar_color = (0, 0, 0)        # black bars: the camera must find the UI frame edges
    cv2.imshow(WINDOW, display.present(app.render()))
    cv2.waitKey(1)
    if args.display_x is not None:
        # AJOUT : fenetre envoyee sur la tele (2e ecran a droite du PC)
        cv2.moveWindow(WINDOW, args.display_x, 0)        # on the TV (extended desktop)
        cv2.waitKey(50)
    image_rect, screen = None, None
    if args.fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # AJOUT CALIBRATION : position de l'image de la plateforme sur l'ecran
        image_rect, screen = settle_fullscreen(WINDOW, display, app)
        print("Plein ecran : ecran %d x %d, image de la plateforme (%.3f, %.3f) - (%.3f, %.3f)"
              % (tuple(screen) + tuple(image_rect)))
    hub.attach(WINDOW)

    tracker, debug = None, None
    if args.source == "external":
        # demarre camera + calibration + suivi du doigt (plateforme/tracker.py)
        tracker = importlib.import_module("tracker")     # camera + board calibration + pointer
        # AJOUT CALIBRATION : --overscan remplace TV_OVERSCAN sans modifier tracker.py a la main
        if args.overscan is not None and hasattr(tracker, "TV_OVERSCAN"):
            tracker.TV_OVERSCAN = args.overscan
            print("Overscan de l'ecran : %.3f" % args.overscan)
        params = inspect.signature(tracker.start).parameters
        kwargs = {"board_size": (W, H)}
        # AJOUT CALIBRATION : on donne a la calibration la forme de l'ecran et la place de l'image
        if "image_rect" in params:                       # new vision version (bands + overscan)
            kwargs["image_rect"] = image_rect
            kwargs["screen_aspect"] = screen[0] / screen[1] if screen else W / H
        tracker.start(hub, args.camera, **kwargs)
        # AJOUT : fenetre "Camera (controle)" sur le PC (cadre detecte + vue redressee)
        if args.vue_camera:
            import board_mapping
            debug = board_mapping.DEBUG
            debug["enabled"] = True
            cv2.namedWindow(CAM_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CAM_WIN, 1600, 450)
            cv2.moveWindow(CAM_WIN, 0, 0)

    try:
        loop(app, hub, display, tracker, debug)
    except KeyboardInterrupt:                             # Ctrl+C: quit cleanly (Esc is better)
        print("Arret (Ctrl+C)")
    if tracker:
        tracker.stop_event.set()
    app.close()
    cv2.destroyAllWindows()


def loop(app, hub, display, tracker, debug):
    last = time.perf_counter()
    shown = None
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
        # AJOUT : affiche la derniere image de controle de la calibration (si --vue-camera)
        if debug is not None and debug.get("frame") is not None:
            tag = debug.get("seq", id(debug["frame"]))
            if tag != shown:                              # only new camera images
                shown = tag
                cv2.imshow(CAM_WIN, debug["frame"])
        spent = (time.perf_counter() - now) * 1000
        key = cv2.waitKeyEx(max(1, int(16 - spent)))
        # AJOUT CALIBRATION : touche G = geler / degeler la calibration
        if tracker and key in (ord("g"), ord("G")) and not app.learning:
            tracker.toggle_freeze()                      # G = freeze / resume the calibration
            print("  (touche G : gel = camera supposee fixe ; degel = suivi temps reel)")
        else:
            app.on_key(key)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break


if __name__ == "__main__":
    main()
    # Leave without running the C++ destructors of OpenCV / MediaPipe threads still alive:
    # they printed "terminate called without an active exception" and a core dump at exit.
    import os
    os._exit(0)
