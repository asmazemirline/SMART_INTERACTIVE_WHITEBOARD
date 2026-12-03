# EduBoard - educational platform for the Smart Interactive Whiteboard

UI/UX layer of the project. 100 % Python + NumPy; OpenCV is used only for the window,
`imshow`, key/mouse events and glyph rendering (`cv2.putText`). Every shape, blend,
resampling and the free-drawing engine are written with NumPy (see `gfx.py`).

## Run
you need python 3.12 to run, because cvzone doesn't work with earlier versions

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
| `icons.py`, `theme.py`, `media.py` | line icons, dark/light palettes, procedural images |
| `sources.py` | thread-safe `InputHub` (mouse + external pointer) |

Add your own images in `assets/images/` (png/jpg): they appear in the Gallery.
Add a lesson: write a `Page` subclass in `lessons.py` and append it to `LESSONS`.
