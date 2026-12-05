"""live_test.py - TEST VERSION: shows the platform, films it, calibrates in real time.

    python3 board_calibration/live_test.py --camera http://PHONE_IP:4747/video            # DroidCam
    python3 board_calibration/live_test.py --phone PHONE_IP                               # IP Webcam
    options: --scenario white-platform --switch 10 --theme dark --record --auto-freeze 3

What it does:
  * opens the "Board" window FULL SCREEN with what the projector would show: a white screen,
    then (after --switch seconds) the platform home screen rendered by plateforme/app.py
    (the platform settings file is NOT modified: it renders from a temporary config);
  * reads the camera, runs edge_tracker.BoardCalibrator on every new frame.
Keys:
  F    leave / come back to full screen. Out of full screen you get, live, the "Camera" window:
       camera image + detected rectangle (green tracking, orange held, blue frozen, red lost)
       + the board extracted with H (it should look like the Board window).
       Warning: on a laptop, out of full screen the edges found are those of the laptop SCREEN,
       not of the small window -> the rectangle is wrong. Measure in full screen only.
  G    freeze / resume the real-time calibration (camera fixed after the teacher's tests)
  P    save the current camera view (PNG) in the run folder
  Esc  quit (Ctrl+C works too)
--record keeps every camera frame (board_calibration/runs/<date>_<theme>/) for replay.py.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from cameras import open_camera  # noqa: E402
from edge_tracker import BoardCalibrator  # noqa: E402

W, H = 1280, 720                       # platform size (plateforme/ui.py)
BOARD_WINDOW, CAMERA_WINDOW = "Board", "Camera"
INTERVAL = 0.1                         # s between two measurements (the phone sends < 10 fps)


# ---------------------------------------------------------------- what is shown
def platform_image(theme=None):
    """Home screen of the platform (plateforme/app.py). theme: 'light' / 'dark' / None =
    the theme of plateforme/config.json. The config file is not touched."""
    sys.path.insert(1, os.path.join(ROOT, "plateforme"))
    from app import App
    if theme is None:
        try:
            with open(os.path.join(ROOT, "plateforme", "config.json"), encoding="utf-8") as fh:
                theme = json.load(fh).get("theme")
        except (OSError, ValueError):
            theme = None
    with tempfile.TemporaryDirectory() as folder:
        app = App(cfg_path=os.path.join(folder, "cfg.json"))
        if theme:
            app.set_theme(theme)
        return app.render().copy()


def scenario_boards(scenario, theme):
    white = np.full((H, W, 3), 255, np.uint8)
    if scenario == "white":
        return [("white", white)]
    platform = platform_image({"config": None, "light": "light", "dark": "dark"}[theme])
    if scenario == "platform":
        return [("platform", platform)]
    return [("white", white), ("platform", platform)]


# ---------------------------------------------------------------- what is checked
def similarity(a, b):
    """Correlation (-1..1) of two blurred gray images: 1 = identical, about 0 = unrelated."""
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)
    ga -= ga.mean()
    gb -= gb.mean()
    denom = float(np.sqrt((ga * ga).sum() * (gb * gb).sum()))
    return float((ga * gb).sum() / denom) if denom > 0 else 0.0


def camera_view(frame, shown, cal):
    """Camera + rectangle | extracted board, and a status line. Also used by replay.py."""
    cam = frame.copy()
    if cal.corners is not None:
        text, colour = cal.status()
        if not cal.live:
            colour = (0, 0, 255)
        cv2.polylines(cam, [cal.corners.astype(np.int32).reshape(-1, 1, 2)], True, colour, 3)
    if cal.H is not None:
        extracted = cv2.warpPerspective(frame, cal.H, (W, H))
        score = similarity(extracted, shown)
    else:
        extracted, score = np.zeros((H, W, 3), np.uint8), None
    top = np.hstack([cv2.resize(cam, (640, 360)), cv2.resize(extracted, (640, 360))])
    info = np.full((70, 1280, 3), 20, np.uint8)
    text, colour = cal.status()
    cv2.putText(info, text[:95], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2, cv2.LINE_AA)
    cv2.putText(info, "left: camera + rectangle   right: extracted board   similarity: %s" % (
        "-" if score is None else "%.2f" % score), (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([top, info]), score


# ---------------------------------------------------------------- recording
class Recorder:
    """Raw camera frames (JPEG) + frames.csv (image, t, shown, fullscreen, frozen) + shown boards."""

    def __init__(self, folder, boards, meta):
        self.folder = folder
        os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
        for name, image in boards:
            cv2.imwrite(os.path.join(folder, name + ".png"), image)
        with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        self.fh = open(os.path.join(folder, "frames.csv"), "w", encoding="utf-8", newline="")
        self.csv = csv.writer(self.fh)
        self.csv.writerow(["image", "t", "shown", "fullscreen", "frozen"])
        self.count = 0

    def add(self, frame, t, shown, fullscreen, frozen):
        self.count += 1
        name = "%05d.jpg" % self.count
        cv2.imwrite(os.path.join(self.folder, "frames", name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.csv.writerow([name, "%.4f" % t, shown, int(fullscreen), int(frozen)])

    def close(self):
        self.fh.close()


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="webcam index (0) or URL (DroidCam: http://IP:4747/video)")
    ap.add_argument("--phone", help="IP Webcam app: phone IP, IP:port or URL (uses PhoneCamera)")
    ap.add_argument("--snapshot", action="store_true", help="with --phone: /shot.jpg instead of the stream")
    ap.add_argument("--windowed", action="store_true", help="start out of full screen (the measure is wrong)")
    ap.add_argument("--scenario", choices=("white-platform", "platform", "white"), default="white-platform")
    ap.add_argument("--switch", type=float, default=10.0, help="seconds of white screen before the platform")
    ap.add_argument("--theme", choices=("config", "light", "dark"), default="config")
    ap.add_argument("--tolerance", type=float, default=0.3)
    ap.add_argument("--smoothing", type=float, default=0.5)
    ap.add_argument("--auto-freeze", type=float, default=None, help="freeze after N s without camera move")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--x", type=int, default=0, help="x of the Board window (e.g. 1920 = 2nd monitor)")
    ap.add_argument("--size", default="960x540", help="size of the Board window out of full screen")
    a = ap.parse_args()

    boards = scenario_boards(a.scenario, a.theme)
    cam = open_camera(a.phone, phone=True, snapshot=a.snapshot) if a.phone else open_camera(a.camera)
    cal = BoardCalibrator((W, H), a.tolerance, a.smoothing, auto_freeze=a.auto_freeze)
    run_dir = os.path.join(HERE, "runs", "%s_%s" % (time.strftime("%Y%m%d-%H%M%S"), a.theme))
    recorder = None
    if a.record:
        recorder = Recorder(run_dir, boards, {"scenario": a.scenario, "theme": a.theme, "switch": a.switch,
                                              "camera": a.phone or a.camera, "board_size": [W, H]})

    bw, bh = (int(v) for v in a.size.lower().split("x"))
    cv2.namedWindow(BOARD_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(BOARD_WINDOW, bw, bh)
    cv2.moveWindow(BOARD_WINDOW, a.x, 0)
    cv2.imshow(BOARD_WINDOW, boards[0][1])
    cv2.waitKey(200)                     # Linux: full screen is only applied once the window is shown
    camera_open = False

    def set_mode(full):
        nonlocal camera_open
        cv2.setWindowProperty(BOARD_WINDOW, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
        if full and camera_open:
            cv2.destroyWindow(CAMERA_WINDOW)
            camera_open = False
        elif not full:
            cv2.resizeWindow(BOARD_WINDOW, bw, bh)
            cv2.moveWindow(BOARD_WINDOW, a.x, 0)
            if not camera_open:
                cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(CAMERA_WINDOW, 900, 310)
                cv2.moveWindow(CAMERA_WINDOW, a.x + bw + 10, 0)
                camera_open = True
        cv2.waitKey(100)

    fullscreen = not a.windowed
    set_mode(fullscreen)
    print("Calibration: %s. F = camera view (out of full screen), G = freeze/resume, P = save view, "
          "Esc = quit." % cal.method.name)
    if not fullscreen:
        print("WARNING: out of full screen the edges found are those of the laptop screen.")

    start = time.perf_counter()
    index, last, last_stamp, was, view, saved = 0, 0.0, None, None, None, 0
    try:
        while True:
            now = time.perf_counter()
            if index + 1 < len(boards) and now - start >= a.switch:
                index += 1
                print("[SCENARIO] %.0f s: %s -> %s" % (now - start, boards[index - 1][0], boards[index][0]))
            name, board = boards[index]
            cv2.imshow(BOARD_WINDOW, board)
            frame, stamp = cam.read(), getattr(cam, "stamp", None)
            if frame is not None and stamp != last_stamp and now - last >= INTERVAL:
                last, last_stamp = now, stamp
                if recorder:
                    recorder.add(frame, now, name, fullscreen, cal.frozen)
                cal.update(frame, now)
                state = (cal.measured, cal.live, cal.frozen)
                if state != was:
                    print("[CALIBRATION] %s" % cal.status()[0])
                    was = state
                view, _ = camera_view(frame, board, cal)
                if camera_open:
                    cv2.imshow(CAMERA_WINDOW, view)
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                set_mode(fullscreen)
                print("[DISPLAY] %s" % ("full screen" if fullscreen else "windows: board + camera view"))
            if key in (ord("g"), ord("G")):
                cal.toggle_freeze()
                print("[CALIBRATION] %s" % cal.status()[0])
            if key in (ord("p"), ord("P")) and view is not None:
                os.makedirs(run_dir, exist_ok=True)
                saved += 1
                path = os.path.join(run_dir, "view_%03d.png" % saved)
                cv2.imwrite(path, view)
                print("[VIEW] saved", path)
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C).")
    finally:
        if recorder:
            recorder.close()
            print("%d frames recorded. Replay: python3 board_calibration/replay.py %s" % (recorder.count, run_dir))
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
