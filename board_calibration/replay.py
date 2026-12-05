"""replay.py - replay a recorded run: camera + rectangle + extracted board, frame by frame.

    python3 board_calibration/replay.py board_calibration/runs/<run>
    python3 board_calibration/replay.py <run> --video demo.mp4 --no-window     # export a video
Keys: Space pause/play, Right/Left (or D/A) one frame, + / - speed, Esc quit.

Reads runs made by live_test.py --record (frames.csv + frames/), and also the older recordings of
calibration_temps_reel (temps.csv + images/). The calibration is recomputed with edge_tracker.py,
so a replay shows exactly what the current code does on real frames.
"""
import argparse
import csv
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from edge_tracker import BoardCalibrator  # noqa: E402
from live_test import W, H, camera_view  # noqa: E402

WINDOW = "Replay"


def load(folder):
    """[(frame_path, t, shown_name, fullscreen or None)], {shown_name: board image}."""
    rows, boards = [], {}
    if os.path.exists(os.path.join(folder, "frames.csv")):          # live_test.py
        with open(os.path.join(folder, "frames.csv"), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append((os.path.join(folder, "frames", r["image"]), float(r["t"]), r["shown"],
                             r["fullscreen"] == "1"))
    elif os.path.exists(os.path.join(folder, "temps.csv")):         # calibration_temps_reel
        events = []
        path = os.path.join(folder, "plein_ecran.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                events = [(float(t), f == "1") for t, f in (line.strip().split(",") for line in list(fh)[1:])]
        with open(os.path.join(folder, "temps.csv"), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                t = float(r["t"])
                full = None
                for te, fe in events:
                    if te <= t:
                        full = fe
                rows.append((os.path.join(folder, "images", r["image"]), t, r.get("tableau") or "tableau", full))
    else:
        sys.exit("%s: no frames.csv / temps.csv" % folder)
    for _, _, name, _ in rows:
        if name not in boards:
            boards[name] = cv2.imread(os.path.join(folder, name + ".png"))
    return rows, boards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--video", help="also write the replay to this file (.mp4 or .avi)")
    ap.add_argument("--no-window", action="store_true", help="with --video: no display, just export")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.0, help="seconds from the beginning")
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--fullscreen-only", action="store_true", help="skip frames recorded out of full screen")
    a = ap.parse_args()

    rows, boards = load(a.run)
    t0 = rows[0][1]
    rows = [r for r in rows if r[1] - t0 >= a.start and (a.end is None or r[1] - t0 <= a.end)
            and not (a.fullscreen_only and r[3] is False)]
    cal = BoardCalibrator((W, H))
    writer = None
    show = not a.no_window
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 430)
    delay, playing, i, views = int(1000 / a.fps), True, 0, []
    print("%d frames. Space pause, arrows frame by frame, +/- speed, Esc quit." % len(rows))
    while True:
        while len(views) <= i < len(rows):                         # computed while playing
            path, t, name, full = rows[len(views)]
            frame = cv2.imread(path)
            cal.update(frame, t)
            view, _ = camera_view(frame, boards[name], cal)
            mode = "" if full is None else ("full screen" if full else "WINDOWED (edges not valid)")
            cv2.putText(view, "%d/%d  t=%.1f s  %s  %s" % (len(views) + 1, len(rows), t - t0, name, mode),
                        (660, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            views.append(view)
            if a.video:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if a.video.endswith(".mp4") else "MJPG"))
                    writer = cv2.VideoWriter(a.video, fourcc, a.fps, (view.shape[1], view.shape[0]))
                writer.write(view)
        if not show:
            if len(views) >= len(rows):
                break
            i += 1
            continue
        cv2.imshow(WINDOW, views[min(i, len(views) - 1)])
        key = cv2.waitKeyEx(delay if playing else 0)
        if key in (27, ord("q")):
            break
        if key == ord(" "):
            playing = not playing
        elif key in (ord("d"), 65363, 2555904):
            i, playing = min(i + 1, len(rows) - 1), False
        elif key in (ord("a"), 65361, 2424832):
            i, playing = max(i - 1, 0), False
        elif key in (ord("+"), ord("=")):
            delay = max(10, delay // 2)
        elif key == ord("-"):
            delay = min(2000, delay * 2)
        elif playing:
            i = min(i + 1, len(rows) - 1)
    if writer:
        writer.release()
        print("Video written:", a.video)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
