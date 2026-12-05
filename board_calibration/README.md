# Board calibration (real time, from the edges of the projected image)

Finds, on every camera frame, the homography **H** that maps a camera pixel to a platform pixel
(1280 x 720). With H, a fingertip seen by the camera at `(u, v)` becomes a point of the platform.

No markers are drawn on the board: the 4 known points are the **4 corners of the displayed image**,
found from its 4 edges. The homography itself is computed with Djalil's `fit_homography`
(least squares, from `calibration.py`), exactly like his `calibrate.py`.

**Status:** tested on real phone recordings of a laptop screen in full screen (light and dark
theme, camera moved by hand). **Not yet validated with the projector on the classroom board,
and not yet connected to the pointer (finger) tracking.** It is not plugged into the platform:
it is a standalone module, ready to be integrated (see "Integration" below).

## Files

| File | Version | What it is |
|---|---|---|
| `edge_tracker.py` | **integration** | The calibration itself. No window, no camera, no platform import: OpenCV + NumPy only. Contains `BoardCalibrator` (the class to use), `TrackedEdges` (tracking from one frame to the next), `EdgeDetectorV2` (full search of the screen edges) and the geometry helpers (`fit_homography`, `apply_h` from Djalil). |
| `cameras.py` | integration | Camera sources with the same API (`read()`, `.stamp`, `size()`, `release()`): `Camera` = Djalil's `camera.py` (webcam or DroidCam URL), `PhoneCamera` = teammate's class for the IP Webcam app (auto-reconnect, snapshot mode), `open_camera()` = one entry point. Run it alone to check a camera (fps, delay). |
| `live_test.py` | **test** | Test bench connected to the platform: shows a white screen then the platform home screen (rendered by `plateforme/app.py`) in full screen, films it, calibrates live. **F** = live view (rectangle + extracted board), **G** = freeze, **P** = save view, `--record` = keep the frames. |
| `replay.py` | test | Replays a recorded run frame by frame (camera + rectangle + extracted board), or exports it to a video. |
| `test_edge_tracker.py` | test | 9 simulated tests (synthetic images with a known perspective; not a hardware validation). |
| `videos/dark_theme_demo.mp4` | test | Real recording, dark theme, phone moved by hand: white screen, then platform. Left: camera + rectangle; right: extracted board. |
| `videos/light_theme_demo.mp4` | test | Same with the light theme. |

Recordings made with `live_test.py --record` go to `board_calibration/runs/` (ignored by git).

## How it works

1. **Full search** (`EdgeDetectorV2`): the brightest large quadrilateral is found with several
   thresholds (plus a "dark screen" fallback relative to the room level, for the dark theme).
   Each side is then re-fitted on the real brightness drop measured along 48 profiles
   perpendicular to it, with a RANSAC line: the halo of the screen in a dark room, text or
   content of the platform do not form a full straight line, the real edge does.
2. **Tracking** (`TrackedEdges`): the corners of the previous frame are predicted with optical
   flow (Lucas-Kanade), and each side is re-fitted only near the prediction (about 20 ms per
   frame instead of about 65 ms). A side that leaves the camera view is replaced by its predicted
   line. Every 10 tracked frames a full search checks that we did not stick to a wrong rectangle;
   rectangles with impossible proportions for a 16:9 screen are rejected.
3. **`BoardCalibrator`**: smoothing of the corners when the camera is still, tolerance of 0.3 s
   before saying "lost", and **freeze** (manual or automatic).

**Requirement:** the platform must fill the whole projection (full screen). On a laptop, out of
full screen (key F of `live_test.py`) the edges found are those of the laptop screen, not of the
window: the rectangle is then wrong. This never happens with the projector, where the projected
image *is* the platform.

## Calibration mode: real time, and stopping it (option / suggestion)

By default the calibration runs **in real time**: H is recomputed on every camera frame, so the
teacher can move the camera to test different angles and distances and the platform follows.

**Suggestion: stop the real-time calibration manually** once the camera is in its final place
(the teacher has finished the tests or changing the angles). In `live_test.py` this is the key
**G** (`cal.toggle_freeze()` in code): H is kept as it is and is no longer recomputed. Press G
again to resume (after moving the camera again).
Why it helps: a frozen H cannot be disturbed by a hand or a body covering an edge of the board,
and it saves the computation for the pointer tracking.

**Option: automatic freeze** with `--auto-freeze N` (`BoardCalibrator(auto_freeze=N)`): the
calibration freezes by itself when the corners have not moved for N seconds. Off by default,
because once frozen a camera move is not followed until G is pressed.

## Run the test version

```bash
# DroidCam (phone app; quit the DroidCam client of the PC first: pkill droidcam)
python3 board_calibration/live_test.py --camera http://PHONE_IP:4747/video --record
# IP Webcam (phone app), with the teammate's PhoneCamera
python3 board_calibration/live_test.py --phone PHONE_IP --record
# options
#   --theme light|dark|config   theme of the platform shown (config = plateforme/config.json)
#   --scenario white-platform|platform|white   --switch 10   (seconds of white screen)
#   --auto-freeze 3   --x 1920 (2nd monitor)   --windowed
```

Keys: **F** live view (rectangle + extracted board) / back to full screen, **G** freeze / resume,
**P** save the current view, **Esc** quit.
In the live view the rectangle is green when tracking, orange when held (< 0.3 s), blue when
frozen, red when lost. "similarity" compares the extracted board with what is shown
(1 = identical; it stays near 0 on a plain white screen, which has nothing to compare).

```bash
python3 board_calibration/replay.py board_calibration/runs/<run>             # replay
python3 board_calibration/replay.py board_calibration/runs/<run> --video out.mp4 --no-window
python3 -B board_calibration/test_edge_tracker.py                            # tests
```

## Phone camera: DroidCam or IP Webcam

Both apps stream MJPEG over Wi-Fi; phone and PC must be on the same network.

| | DroidCam | IP Webcam |
|---|---|---|
| Stream URL | `http://PHONE_IP:4747/video` | `http://PHONE_IP:8080/video` (snapshot: `/shot.jpg`) |
| In the scripts | `--camera http://PHONE_IP:4747/video` | `--phone PHONE_IP` (or `--phone PHONE_IP:8080`) |
| Class used | `cameras.Camera` (Djalil) | `cameras.PhoneCamera` (teammate), reconnects by itself |
| Note | only one client at a time: close the DroidCam PC client (`pkill droidcam`); the free version prints a "droidcam.app" watermark (ignored by the calibration) | `--snapshot` reads one JPEG per request (slower, but works on bad Wi-Fi) |

`Camera` also opens a USB webcam (`--camera 0`). Both classes have the same API, so the
calibration does not care which one is used. Check a stream alone:

```bash
python3 board_calibration/cameras.py PHONE_IP                                   # IP Webcam
python3 board_calibration/cameras.py http://PHONE_IP:4747/video --djalil        # DroidCam
```

The phone sends fewer than 10 new frames per second: the scripts use `.stamp` to process each
new frame only once.

## Integration in the platform (not done yet)

The platform contract (`plateforme/tracker.py`) is `start(hub)` + `hub.push_pointer(x, y)` /
`hub.push_lost()`. The calibration fits in the CV thread like this:

```python
from board_calibration.cameras import open_camera
from board_calibration.edge_tracker import BoardCalibrator

cam = open_camera("http://PHONE_IP:4747/video")       # or open_camera(ip, phone=True)
cal = BoardCalibrator(board_size=(1280, 720))
last = None
while running:
    frame = cam.read()
    if frame is None or cam.stamp == last:
        continue
    last = cam.stamp
    H = cal.update(frame)                              # None if lost
    tip = finger_tracker(frame)                        # (u, v) in camera pixels, or None
    if H is not None and tip is not None:
        x, y = cal.to_board([tip])[0]
        hub.push_pointer(x, y)
    else:
        hub.push_lost()
# a key / button of the platform can call cal.toggle_freeze()
```

To check before integrating: the platform must be shown in full screen on the projector, the
finger tracker must not run on the whole camera image but only inside the board (use H), and
the calibration must be validated on the real board with the projector (lights on and off).

## Limits (honest)

* Validated only on recordings of a laptop screen filmed by a phone, not with the projector.
* Not yet tested together with the finger tracking.
* Dark theme: works because the screen is brighter than a dark room; with a projector,
  projected black has the colour of the board, so a dark theme may give much weaker edges.
* If the board edges are hidden on more than one side, or the camera moves very fast, the
  calibration is held 0.3 s then reported lost (the last H is kept but flagged).
