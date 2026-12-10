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

## Phone camera + automatic board calibration

The camera (a phone running **IP Webcam** on Android or **DroidCam** on iPhone) finds the 4 edges of the
screen / TV / projection by itself (`pointer_tracking/edge_tracker.py`) and the fingertip is converted
into the 1280 x 720 board coordinates. The platform never touches the camera: `tracker.py` starts it.

1. Phone and PC on the **same Wi-Fi**. IP Webcam: landscape, 1280x720 or 960x540, *Start server*; it shows an
   address such as `192.168.1.20:8080` (DroidCam shows `...:4747`).
2. Run the platform **fullscreen**, in the **light theme** (Settings), and put the phone on a stand where it sees
   the whole screen, edges included.
3. Check the detected frame (green = OK, `q` quits, `g` freezes):

       cd pointer_tracking
       python calibration_preview.py 192.168.1.20

4. Start:

       cd plateforme
       python main.py --fullscreen --source external --camera 192.168.1.20

`--camera 0` = USB webcam. A full URL (`http://IP:PORT/video`) also works; so does `CAMERA=192.168.1.20`.

- The calibration runs in its own thread and **freezes itself** as soon as 3 measurements agree (phone on a
  stand): then the pointer costs nothing extra. **G** in the platform window freezes / resumes it (do it
  after moving the phone).
- With `--source external` the bars around the interface (screens that are not 16:9) are black, so that the
  camera finds the interface frame, not the whole screen.
- A dark theme is detected more slowly and less reliably than the light one.
- `tracker.py` settings: `BACKEND = "cvzone" | "mediapipe"`, `CALIBRATE` (False = old mode: the whole camera
  image is the board), `FLIP`.
- Not yet validated with the projector (tested on phone recordings of a laptop screen).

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
| `../pointer_tracking/` | `camera_source.py` (USB / phone stream), `edge_tracker.py` (board edges), `board_mapping.py` (calibration thread), `cvzone_version.py` / `mediapipe_version.py` (hand tracking), `calibration_preview.py` |

Add your own images in `assets/images/` (png/jpg): they appear in the Gallery.
Add a lesson: write a `Page` subclass in `lessons.py` and append it to `LESSONS`.