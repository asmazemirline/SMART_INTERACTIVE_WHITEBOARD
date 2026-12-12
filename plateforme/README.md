# LAMSA (لمسة) - educational platform for the Smart Interactive Whiteboard

UI/UX layer of the project. 100 % Python + NumPy; OpenCV is used only for the window,
`imshow`, key/mouse events and file decode/encode. Every shape, blend, resampling, the
free-drawing engine and the **TrueType font renderer** (`font.py`) are written with NumPy.

## Run

    pip install numpy opencv-python
    python main.py                    # development: mouse = pointer, buttons = clicks
    python main.py --fullscreen       # projector: frame is fitted to the screen (aspect kept, smooth scaling)
    python main.py --fullscreen --size 1920x1080   # only if the screen size is not detected
    python main.py --fullscreen --source external --camera 192.168.1.20   # phone camera + calibration (see below)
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

## Screenshots, charts and saving (Whiteboard)

OpenCV windows cannot receive dropped files, so the workflow is a folder:

1. Drag your course screenshots into `inbox/` (file manager).
2. Whiteboard > **+** > **Images** > (Refresh) > click a thumbnail. The picture follows the pointer:
   left click = drop it. Left click on a placed picture = grab it again.
   Select it to get the `-  +  delete` bar; right click = cancel / deselect.
3. Pen mode (pen button) = annotate on top. Ink stays where it was drawn if you move the picture later,
   so place pictures first, then annotate.
4. **+** > **Charts**: sine/cosine, bars, histogram (with threshold), pie, line fitting
   (`plots.py`, drawn from scratch; add yours to `PLOTS`).
5. Save button = `saves/<board>/board.png` (picture for reports) + `board.json` (editable).
   **+** > **Saved boards** reopens one (the current board is autosaved first).

## Paper and ink look, Magic Ink, sticky notes

- **Paper and ink** is the default theme: warm paper canvas, ink-navy text, one gold accent (the logo gold),
  white floating cards. The dark theme is still in Settings. Handwriting font: Patrick Hand (OFL).
- **Magic Ink** (sparkle button, left tool rail, on by default): when the pen is lifted, a rough stroke is tidied:
  line (snaps to horizontal / vertical when close), circle, ellipse, rectangle, triangle. A zig-zag **scribble over
  existing ink erases it** (right click = undo). Handwriting and small loops are left alone. Pure geometry on the
  stroke points (`magic.py`, NumPy only, < 1 ms): no model, no network.
- **Sticky notes** (note button): pick Idea / Question / To do / Key point, it follows the pointer, left click drops it.
  Move, resize, delete like a screenshot; write on it with the pen. Saved and reloaded with the board.

## Phone camera + automatic board calibration (calibration part, details in `../README.md`)

The camera (phone with **DroidCam** or **IP Webcam**) finds the 4 edges of the screen / TV / projection by
itself (`pointer_tracking/edge_tracker.py`); the fingertip found by CVZone (`cvzone_version.py`) is converted
into the 1280 x 720 board coordinates with that homography. The platform never touches the camera:
`tracker.py` starts it.

    cd plateforme
    python main.py --fullscreen --source external --camera 192.168.1.20 --display-x 1920 --vue-camera

(or from the repository root: `bash presentation.sh 192.168.1.20` for the projector, `bash tests/test_tele.sh 192.168.1.20` for the TV test with the camera window; `--overscan 0` for a projector)

- The calibration is **real time, all the time**: it runs in its own process and follows the camera if the
  phone is moved (`AUTO_FREEZE = False` in `tracker.py`). **G** in the platform window freezes it (camera
  assumed fixed) / resumes it.
- `--display-x 1920` puts the platform on the 2nd screen (TV on the right of the PC); `--vue-camera` opens a
  control window on the PC: camera image + detected frame (green = real time, orange = frozen) + the
  straightened view of the board.
- The screen size is read with `xrandr` in full screen (`--size 1920x1080` if it is not detected).
- With `--source external` the bars around the interface are black, so that the camera finds the interface frame.
- `tracker.py` settings: `BACKEND = "cvzone"` (team choice), `TV_OVERSCAN` (0.017 for the test TV, 0 for a
  projector / monitor), `AUTO_FREEZE`, `CALIBRATE` (False = old mode: the whole camera image is the board).
- Tested on a TV with a phone camera (DroidCam). Not yet validated with the projector.

## Integration contract with the CV team

The platform never touches the camera. The CV pipeline (`pointer_tracking/`, started by `tracker.py`) gives it board coordinates:

    hub.push_pointer(x_board, y_board)   # every frame
    hub.push_lost()                      # hand not found

Pointer smoothing is also available in Settings.

## Files

| File | Role |
|---|---|
| `main.py` | window loop, input polling |
| `app.py` | navigation stack, pointer, clicks, header/footer, key mapping, config |
| `screens.py` | Home, Lessons, Lesson viewer, Whiteboard, Library (insert / open), Gallery, Image viewer (zoom), Settings |
| `lessons.py` | lesson content + illustrations (incl. a small NumPy homography) |
| `drawing.py` | pen state, stroke layer (AA capsules, eraser, undo), pen toolbar |
| `ui.py` | layout constants, Button / Card / CustomButton |
| `gfx.py` | NumPy primitives: rounded rect, circle, line, bilinear resampling, text (via `font.py`) |
| `font.py` | from-scratch TTF engine (glyf outlines, Beziers, scanline AA); fonts in `assets/fonts` (Poppins, OFL) |
| `brand.py` | LAMSA logos (`assets/logo/hero|badge|lockup.png`), light/dark recolouring |
| `icons.py`, `theme.py`, `media.py` | line icons, dark/light palettes, procedural images |
| `magic.py` | Magic Ink: shape / scribble recognition on a stroke (NumPy) |
| `notes.py` | sticky-note images (pastel paper, handwritten label) |
| `scene.py` | screenshots / charts as movable, resizable board objects (under the ink) |
| `plots.py` | charts drawn with gfx primitives |
| `boards.py` | inbox, image I/O, save / open boards |
| `sources.py` | thread-safe `InputHub` (mouse + external pointer) |
| `display.py` | fits the 1280x720 frame to the real window/screen (aspect ratio, filter, mouse mapping) |
| `tracker.py` | starts the camera + calibration + hand tracking thread (`--source external`) |
| `../pointer_tracking/` | `camera_source.py` (USB / phone stream), `edge_tracker.py` (board edges), `board_mapping.py` (real-time calibration process, G key, control view), `cvzone_version.py` / `mediapipe_version.py` (hand tracking), `calibration_preview.py` |

Add your own images in `assets/images/` (png/jpg): they appear in the Gallery.
Add a lesson: write a `Page` subclass in `lessons.py` and append it to `LESSONS`.