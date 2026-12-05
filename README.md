# EduBoard - educational platform for the Smart Interactive Whiteboard

UI/UX layer of the project. 100 % Python + NumPy; OpenCV is used only for the window,
`imshow`, key/mouse events and glyph rendering (`cv2.putText`). Every shape, blend,
resampling and the free-drawing engine are written with NumPy (see `gfx.py`).

## Run
    pip install numpy opencv-python
    python main.py                    # development: mouse = pointer, buttons = clicks
    python main.py --fullscreen       # projector
    python main.py --source external  # pointer provided by tracker.start(hub)
    python selftest.py shots          # headless smoke test + screenshots

Resolution of the board interface: **1280 x 720** (constants `W, H` in `ui.py`).

## Interaction model (two remote buttons)

| Button | Click | Meaning |
|---|---|---|
| NEXT | left | activate what is under the pointer |
| PREVIOUS | right | back: previous page / zoom out / undo / lift pen |

Default key codes (OpenCV `waitKeyEx`): Page Down 65366 (Linux) / 2228224 (Windows) = left,
Page Up 65365 / 2162688 = right. **Settings > "Learn NEXT/PREVIOUS key"** records the real
codes of your remote into `config.json` - use it to document the codes in the report.
Dev keys: `d` = left click, `a` = right click. `Esc` quits.

## Integration contract with the CV team

The platform never touches the camera. The CV pipeline gives it board coordinates:

    # tracker.py
    def start(hub):
        # spawn a thread: camera -> detection -> homography -> board pixels
        hub.push_pointer(x_board, y_board)   # every frame
        hub.push_lost()                      # marker not found

Then `python main.py --source external`. Pointer smoothing is also available in Settings.

## Files

| File | Role |
|---|---|
| `main.py` | window loop, input polling |
| `app.py` | navigation stack, pointer, clicks, header/footer, key mapping, config |
| `screens.py` | Home, Lessons, Lesson viewer, Whiteboard, Gallery, Image viewer (zoom), Settings |
| `lessons.py` | lesson content + illustrations (incl. a small NumPy homography) |
| `drawing.py` | pen state, stroke layer (AA capsules, eraser, undo), pen toolbar |
| `ui.py` | layout constants, Button / Card / CustomButton |
| `gfx.py` | NumPy primitives: rounded rect, circle, line, bilinear resampling, text |
| `icons.py`, `theme.py`, `media.py` | line icons, dar

## Pointer Tracking – Implementation and Testing

Three pointer-tracking approaches were implemented and tested in the `pointer_tracking/` directory:

| Implementation | Description | Test results |
|---|---|---|
| `mediapipe_version.py` | Hand tracking using MediaPipe. The index fingertip (landmark 8) is used as the pointer position. | Good and relatively stable tracking. |
| `cvzone_version.py` | Hand tracking using CVZone's HandDetector, based on MediaPipe. The index fingertip is used as the pointer position. | Good and relatively stable tracking, with results similar to MediaPipe. |
| `skinsegmentation_version.py` | Hand detection using skin-color segmentation in the YCrCb color space. | Very unstable tracking, with frequent detection errors. |

### Current implementation

The platform is currently integrated with **CVZone** through `tracker.py`.

MediaPipe can also be used for integration testing. The corresponding instructions are already present in `tracker.py` as commented-out code. To switch to MediaPipe, simply uncomment the MediaPipe instructions and comment out the CVZone instructions.

No other changes to the platform integration are required.

### Requirements and compatibility

- **Python 3.12 is required** for the CVZone implementation. CVZone is not compatible with the other Python versions tested.
- All required Python libraries are listed in `requirements.txt`.
- Install the dependencies using:

      pip install -r requirements.txt
  

### Directory structure

    pointer_tracking/
        mediapipe_version.py
        cvzone_version.py
        skinsegmentation_version.py

    plateforme/
        tracker.py

The three implementation files are kept separately to allow testing and comparison without modifying the platform integration.

### Limitations and Testing Notes

- **Camera distance:** Pointer tracking works relatively well when the user is approximately 1 to 1.5 meters away from the camera. Beyond this distance, tracking becomes less reliable. This may be related to the quality and resolution of the computer's built-in camera.

  Some code modifications could be made to try to improve tracking at greater distances, but I decided to postpone them until testing with a mobile phone camera. If the tracking works well with the phone camera, there may be no need to introduce additional complexity into the code. Otherwise, the camera can simply be positioned closer to the user.

- **Choice of CVZone:** CVZone was selected for the current platform integration because it provides a higher-level hand-tracking interface while relying on OpenCV for image acquisition and processing operations. This was considered more suitable for the project's requirements, particularly given the professor's emphasis on OpenCV.

## Board Calibration – Real-time, Without Markers

The `board_calibration/` directory computes, on every camera frame, the homography that maps a camera pixel to a platform pixel. No markers are drawn on the board: the four corners of the projected platform are found from its edges, then the homography is fitted with Djalil's `fit_homography`.

| File | Role |
|---|---|
| `edge_tracker.py` | Integration version: `BoardCalibrator.update(frame)` returns H; `to_board()` converts camera points; `toggle_freeze()` stops / resumes the real-time calibration. OpenCV + NumPy only. |
| `cameras.py` | Camera sources: webcam / DroidCam (`Camera`) and IP Webcam (`PhoneCamera`, auto-reconnect). |
| `live_test.py` | Test version connected to the platform: full-screen platform, live view of the detected rectangle and of the extracted board (key F), freeze (key G), recording. |
| `replay.py`, `test_edge_tracker.py`, `videos/` | Replay of recorded runs, simulated tests, two demo videos (light and dark theme). |

By default the calibration runs in real time, so the teacher can move the camera to test different angles. **Suggested option:** once the camera is in its final place, stop the real-time calibration manually (key G, `toggle_freeze()`), or enable the automatic freeze (`--auto-freeze N`).

Status: tested on real phone recordings of a laptop screen (light and dark theme); not yet validated with the projector, and not yet connected to the pointer tracking. Details, commands and the DroidCam / IP Webcam setup: [`board_calibration/README.md`](board_calibration/README.md).
